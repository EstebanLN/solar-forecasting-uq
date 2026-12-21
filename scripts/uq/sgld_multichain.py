#!/usr/bin/env python
"""
scripts/uq/sgld_multichain.py — multi-chain SGLD with R-hat + ESS (Daniel's protocol).

Reunión 2026-10-06: run M independent SGLD chains (default 4) for E epochs
(default 2500) warm-started from the Optuna MAP, and diagnose convergence with
split-R-hat and ESS, the standard multi-chain MCMC diagnostics. The optimizer is
validated on closed-form posteriors in scripts/uq/sgld_naive_validation.py, and
run_chain itself, with its likelihood scale, in tests/test_sgld.py.

Parallel chains (Daniel: 4 in parallel)
---------------------------------------
Each chain is an independent process so the 4 run concurrently on one GPU
(share ~16 GB; ~2.5 GB each). Orchestration is in scripts/uq/run_sgld_protocol.sh:
it launches ``--chain_only {0..3} --run_dir DIR`` in parallel, waits, then runs
``--combine --run_dir DIR`` for the cross-chain R-hat/ESS. Running without
``--chain_only`` keeps the old single-process sequential behaviour.

What is monitored
-----------------
Parameter-space R-hat is ill-defined for neural nets (weight-space symmetries),
so we monitor the PREDICTIVE FUNCTION: the model's prediction at a fixed set of
``n_monitor`` validation inputs, recorded every epoch for each chain. R-hat/ESS
are computed per monitored point and summarised (max/median R-hat, min/median
ESS). We also record the per-sample validation RMSE_day trace as a scalar
chain to visualise (non)stationarity / divergence.

Output: runs/{arch}_sgld_multichain/{site}_H{H}_L{L}_P{patch}_seed{seed}_{ts}/
        summary.json + diagnostics.png  (+ per-chain chain_{i}.npz, meta.json)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


from solar_uq import paths
from solar_uq.data import (
    GraphSeqDataset, PatchSeqDataset, TargetNormalizer,
    make_loader, preload_patch_cache, read_history_steps_from_manifest,
)
from solar_uq.metrics import eval_persistence
from solar_uq.provenance import provenance
from solar_uq.sgld import SGLD, active_dropout, likelihood_scale
from solar_uq.train import seed_everything, eval_model
from solar_uq.mcmc_diag import split_rhat, ess_bulk

from solar_uq import input_std, lora, zoo
from solar_uq.run_select import find_optuna_best_params
from solar_uq.zoo import SAT_ONLY_RUNS
# Architectures outside the satellite-only registry (two-input fusion models and
# ConvGraph) find their runs through zoo.canonical_run and yield
# (input_a, input_b, y) batches.
ZOO_ONLY = [a for a in zoo.ARCHS if a not in SAT_ONLY_RUNS]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-chain SGLD + R-hat/ESS",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--arch", required=True, choices=list(SAT_ONLY_RUNS) + ZOO_ONLY)
    p.add_argument("--site", default="uniandes", choices=["uniandes", "elpaso"])
    p.add_argument("--hours_ahead", type=int, default=6, choices=[1, 3, 6])
    p.add_argument("--seed", type=int, default=42, help="Optuna source seed (warm-start checkpoint)")
    p.add_argument("--patch", type=int, default=16)
    p.add_argument("--optuna_version", default="v2", choices=["v1", "v2"])
    p.add_argument("--warm_start_ckpt", default=None,
                   help="explicit warm-start .pt (overrides the path stored in the Optuna "
                        "summary, whose absolute path is machine-specific)")
    # multi-chain protocol
    p.add_argument("--n_chains", type=int, default=4, help="independent chains (Daniel: 4)")
    p.add_argument("--epochs", type=int, default=2500, help="epochs per chain (Daniel: 2500)")
    p.add_argument("--burn_in", type=int, default=500, help="epochs discarded before diagnostics")
    p.add_argument("--n_monitor", type=int, default=64, help="fixed val points whose predictions are tracked")
    p.add_argument("--val_every", type=int, default=25, help="epochs between full-val RMSE_day records")
    # parallel orchestration
    p.add_argument("--chain_only", type=int, default=-1,
                   help=">=0 runs ONLY that chain index and saves chain_{i}.npz into --run_dir (parallel mode)")
    p.add_argument("--combine", action="store_true",
                   help="load chain_*.npz from --run_dir and write diagnostics (no training)")
    p.add_argument("--run_dir", default=None,
                   help="explicit shared run dir for parallel chains / combine")
    # SGLD hyperparameters (same meaning as scripts/uq/sgld.py)
    p.add_argument("--sgld_lr", type=float, default=1e-8)
    p.add_argument("--sgld_lr_final", type=float, default=1e-9)
    p.add_argument("--k_neighbors", type=int, default=8, help="convgraph only")
    p.add_argument("--ticket", default=None,
                   help="ticket_round{r}.pt from scripts/uq/lottery_ticket.py: warm-start from the pruned, "
                        "trained subnetwork and sample only its surviving weights")
    p.add_argument("--lora_rank", type=int, default=0,
                   help=">0: freeze the whole warm-started model and sample with SGLD only "
                        "LoRA adapters of this rank on its last --lora_layers Linear layers "
                        "(advisor, 2026-11-25). 0 = sample the weights themselves")
    p.add_argument("--lora_layers", type=int, default=2,
                   help="how many of the last nn.Linear layers get an adapter (2 = the head)")
    p.add_argument("--lora_alpha", type=float, default=None,
                   help="LoRA scale numerator; default = rank, i.e. scale 1")
    p.add_argument("--chain_data_order", action="store_true",
                   help="give every chain its own minibatch order. Without it all chains see "
                        "the same shuffles (the loader is seeded with --seed), which correlates "
                        "them and can make R-hat look better than it is (found 2026-11-26)")
    p.add_argument("--sgld_schedule", default="poly", choices=["poly", "geom"])
    p.add_argument("--sgld_gamma", type=float, default=0.55)
    p.add_argument("--precond", action="store_true",
                   help="pSGLD: diagonal RMSprop preconditioner, adapted during --precond_freeze_epochs and "
                        "then fixed (see solar_uq.sgld). Its --sgld_lr is on another scale than plain SGLD's: "
                        "screen it first. Validated in scripts/uq/sgld_naive_validation.py --sampler psgld")
    p.add_argument("--map_start_epochs", type=int, default=0,
                   help=">0 = before sampling, run this many epochs of Adam (cosine decay) on the same "
                        "negative log-posterior, so the chains start at the posterior mode instead of the "
                        "early-stopped checkpoint")
    p.add_argument("--map_lr", type=float, default=1e-3, help="Adam step for --map_start_epochs")
    p.add_argument("--hold_lr_after_burn_in", action="store_true",
                   help="decay the step from --sgld_lr to --sgld_lr_final over the burn-in only, then keep "
                        "it constant. With a step that keeps decaying the chains target a distribution that "
                        "changes while they are monitored, and the slow directions slow down further")
    p.add_argument("--precond_freeze_epochs", type=int, default=None,
                   help="epochs during which the preconditioner adapts (default: --burn_in)")
    p.add_argument("--sgld_sigma2", type=float, default=1.0,
                   help="observation noise variance in NORMALISED target units; the loss is "
                        "scaled by n_train/(2*sigma2) so the chain samples the posterior")
    p.add_argument("--clip_grad_norm", type=float, default=0.0,
                   help="0 = off. Clipping biases a Langevin sampler and, once the loss is "
                        "correctly scaled by n_train, a threshold of 1.0 would clip every step")
    p.add_argument("--sgld_prior_precision", type=float, default=10.0,
                   help="precision of the zero-mean Gaussian prior on the sampled parameters")
    p.add_argument("--ckpt_every", type=int, default=25,
                   help="write a partial chain_{i}.npz every N epochs so a crash cannot "
                        "discard days of sampling; 0 = only save when the chain finishes")
    p.add_argument("--resume", action="store_true",
                   help="continue each chain from <run_dir>/chain_<i>_state.pt (parameters, sampler "
                        "state, step counter and trace, written every --ckpt_every epochs) when it exists")
    p.add_argument("--save_predictions", type=int, default=0,
                   help=">0 = every N epochs after the burn-in, predict the whole validation and test sets "
                        "and keep the draws (W/m^2) in chain_<i>.npz, with the targets in targets.npz, so the "
                        "predictive band can be scored. 0 = only the monitored points")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--day_threshold", type=float, default=20.0)
    p.add_argument("--runs_root", default=None)
    p.add_argument("--debug", action="store_true")
    return p.parse_args()


@torch.no_grad()
def _predict_subset(model, x_mon, normalizer, device):
    model.eval()
    if isinstance(x_mon, (tuple, list)):
        yhat = model(*[x.to(device, non_blocking=True) for x in x_mon])
    else:
        yhat = model(x_mon.to(device, non_blocking=True))
    return normalizer.denormalize(yhat.detach().cpu().numpy())


@torch.no_grad()
def _predict_loader(model, loader, normalizer, device):
    model.eval()
    out = [model(*[x.to(device, non_blocking=True) for x in xs]).detach().cpu().numpy().reshape(-1)
           for *xs, _ in loader]
    return normalizer.denormalize(np.concatenate(out)).astype(np.float32)


def _map_start(model, sampled, masks, lora_info, train_loader, val_loader, normalizer, DEVICE, two,
               lik_scale, l1_reg, prior, args, chain_idx):
    """Move the sampled parameters to the posterior mode before sampling.

    The warm-start checkpoint was early-stopped on validation, so it sits short of the
    posterior mode, and the chains spent the whole protocol travelling towards it (pSGLD
    on the El Paso MLP, 2026-12-15: train MSE 0.43 -> 0.34 and still falling at epoch
    2500). Adam on the same negative log-posterior the sampler targets, with a cosine
    decay so it settles. The pSGLD preconditioner is then adapted at the mode.
    """
    opt = torch.optim.Adam(sampled, lr=args.map_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.map_start_epochs)
    loss_fn = nn.MSELoss()
    t0 = time.time()
    for ep in range(args.map_start_epochs):
        model.train()
        if lora_info is not None:
            lora.freeze_norm_stats(model)
        tl = []
        for batch in train_loader:
            *xs, y = batch
            xs = [x.to(DEVICE, non_blocking=True) for x in xs]
            y = y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            mse = loss_fn(model(*xs), y)
            loss = lik_scale * mse + 0.5 * prior * sum((p ** 2).sum() for p in sampled)
            if l1_reg > 0.0:
                loss = loss + l1_reg * sum(p.abs().sum() for p in sampled)
            loss.backward()
            opt.step()
            if masks is not None:
                with torch.no_grad():
                    for p_, m_ in masks:
                        p_.mul_(m_.to(p_.dtype))
            tl.append(mse.item())
        sched.step()
        if ep % 25 == 0 or ep == args.map_start_epochs - 1:
            vm = eval_model(model, val_loader, normalizer, args.day_threshold, DEVICE, fusion=two)
            print(f"    [chain {chain_idx}] MAP ep {ep:04d}/{args.map_start_epochs} train={np.mean(tl):.4f} "
                  f"val_rmse_day={vm['rmse_day']:.1f} ({time.time()-t0:.0f}s)", flush=True)


def run_chain(chain_idx, args, best_params, mean_ckpt_path, L, DEVICE,
              train_loader, val_loader, x_mon, normalizer, n_train, run_dir=None, pred_loaders=None):
    """Run one SGLD chain; return per-epoch monitored preds + scalar traces."""
    seed_everything(args.seed * 1000 + 17 * (chain_idx + 1))   # chain-specific RNG
    if args.chain_data_order:
        train_loader.generator.manual_seed(args.seed * 1000 + 17 * (chain_idx + 1))
    two = getattr(args, "_two_input", False)
    model = zoo.build_model(args.arch, best_params, args.patch, L,
                            getattr(args, "_d_tab", 0), args.k_neighbors).to(DEVICE)
    masks = None
    if args.ticket:
        # Pruned subnetwork: start from its trained weights and keep the removed
        # ones at exactly zero, so the chain samples the posterior restricted to
        # the surviving coordinates.
        tk = torch.load(args.ticket, map_location=DEVICE, weights_only=False)
        model = input_std.wrap_like(model, tk["model_state"]).to(DEVICE)   # tickets from --input_std
        model.load_state_dict(tk["model_state"])
        named = dict(model.named_parameters())
        masks = [(named[n], m.to(DEVICE)) for n, m in tk["masks"].items()]
    else:
        state = torch.load(mean_ckpt_path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state["model_state"] if "model_state" in state else state)

    lora_info = None
    if args.lora_rank > 0:
        # Everything frozen except the adapters (advisor, 2026-11-25). B starts at 0, so
        # the chain starts exactly at the warm-start function.
        lora_info = lora.apply_lora(model, args.lora_rank, args.lora_layers, args.lora_alpha)
        model.to(DEVICE)
        sampled = lora.lora_parameters(model)
        print(f"    [chain {chain_idx}] LoRA r={args.lora_rank} on {lora_info} | sampled params "
              f"{sum(p.numel() for p in sampled)} of {sum(p.numel() for p in model.parameters())}",
              flush=True)
    else:
        sampled = list(model.parameters())

    l1_reg = float(best_params.get("l1_reg", 0.0))
    sgld_wd = args.sgld_prior_precision

    loss_fn = nn.MSELoss()
    # Negative log-posterior: the likelihood term carries the FULL dataset.
    # Without this factor the sampled density is ~prior, not posterior.
    lik_scale = likelihood_scale(n_train, args.sgld_sigma2)
    sampled_ids = {id(p) for p in sampled}
    n_pruned = sum(int((m == 0).sum()) for p, m in (masks or []) if id(p) in sampled_ids)
    target = {"prior_precision": sgld_wd, "sigma2_normalised": args.sgld_sigma2, "n_train": n_train,
              "likelihood_scale": lik_scale, "l1_reg": l1_reg, "clip_grad_norm": args.clip_grad_norm,
              "dropout": active_dropout(model),
              "n_sampled_params": sum(p.numel() for p in sampled) - n_pruned}
    state_path = run_dir / f"chain_{chain_idx}_state.pt" if run_dir is not None else None
    resume = bool(args.resume and state_path is not None and state_path.is_file())
    if args.map_start_epochs > 0 and not resume:
        _map_start(model, sampled, masks, lora_info, train_loader, val_loader, normalizer, DEVICE, two,
                   lik_scale, l1_reg, sgld_wd, args, chain_idx)

    total_steps = (args.burn_in if args.hold_lr_after_burn_in else args.epochs) * max(1, len(train_loader))
    opt = SGLD(sampled, lr=args.sgld_lr, weight_decay=sgld_wd,
               lr_final=args.sgld_lr_final, total_steps=total_steps,
               schedule=args.sgld_schedule, gamma=args.sgld_gamma, precond=args.precond,
               precond_freeze=(args.precond_freeze_epochs if args.precond_freeze_epochs is not None
                               else args.burn_in) * max(1, len(train_loader)) if args.precond else None)

    n_mon_ = (x_mon[0] if isinstance(x_mon, (tuple, list)) else x_mon).shape[0]
    mon_preds = np.empty((args.epochs, n_mon_), dtype=np.float64)
    val_rmse_day = []   # (epoch_recorded, value)
    draws = {"eps": [], "val": [], "test": []} if pred_loaders else None
    start_ep, t_prev = 0, 0.0
    if resume:
        st = torch.load(state_path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        opt._t = int(st["t"])
        start_ep, t_prev = int(st["epoch"]), float(st["seconds"])
        mon_preds[:start_ep] = st["mon_preds"].numpy()
        val_rmse_day = list(zip(st["val_eps"].tolist(), st["val_vals"].tolist()))
        if draws is not None and "draw_eps" in st:
            draws = {"eps": st["draw_eps"].tolist(), "val": list(st["val_draws"].numpy()),
                     "test": list(st["test_draws"].numpy())}
        # A fresh noise stream and minibatch order for the continuation: reusing the chain's
        # initial seed would replay the noise of its first epochs.
        seed_everything(args.seed * 1000 + 17 * (chain_idx + 1) + 7919 * start_ep)
        if args.chain_data_order:
            train_loader.generator.manual_seed(args.seed * 1000 + 17 * (chain_idx + 1) + 7919 * start_ep)
        print(f"    [chain {chain_idx}] resumed at epoch {start_ep} from {state_path.name}", flush=True)
    t0 = time.time() - t_prev
    for ep in range(start_ep, args.epochs):
        model.train()
        if lora_info is not None:
            lora.freeze_norm_stats(model)
        tl = []
        for batch in train_loader:
            *xs, y = batch
            xs = [x.to(DEVICE, non_blocking=True) for x in xs]
            y = y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            mse = loss_fn(model(*xs), y)                # mean MSE, normalised units
            loss = lik_scale * mse                        # -log likelihood over the dataset
            if l1_reg > 0.0:
                loss = loss + l1_reg * sum(p.abs().sum() for p in sampled)
            loss.backward()
            if args.clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(sampled, args.clip_grad_norm)
            opt.step()
            if masks is not None:
                with torch.no_grad():
                    for p_, m_ in masks:
                        p_.mul_(m_.to(p_.dtype))
            tl.append(mse.item())                         # log the raw MSE, comparable across runs
        mon_preds[ep] = _predict_subset(model, x_mon, normalizer, DEVICE)
        if draws is not None and ep >= args.burn_in and (ep + 1 - args.burn_in) % args.save_predictions == 0:
            draws["eps"].append(ep)
            for k in ("val", "test"):
                draws[k].append(_predict_loader(model, pred_loaders[k], normalizer, DEVICE))
        if ep % args.val_every == 0 or ep == args.epochs - 1:
            vm = eval_model(model, val_loader, normalizer, args.day_threshold, DEVICE, fusion=two)
            val_rmse_day.append((ep, float(vm["rmse_day"])))
            print(f"    [chain {chain_idx}] ep {ep:04d}/{args.epochs} "
                  f"train={np.mean(tl):.4f} val_rmse_day={vm['rmse_day']:.1f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        # Partial checkpoint: the sampled trace is the result here, and it used to live
        # only in RAM until all chains were done (days). Writing it as we go means a
        # crash costs at most ckpt_every epochs of one chain.
        if run_dir is not None and args.ckpt_every > 0 and (ep + 1) % args.ckpt_every == 0:
            _save_chain_npz(run_dir, chain_idx,
                            {"mon_preds": mon_preds[:ep + 1], "val_rmse_day": val_rmse_day,
                             "seconds": time.time() - t0, "target": target, "draws": draws}, done=False)
            _save_chain_state(state_path, ep + 1, model, opt, mon_preds, val_rmse_day, time.time() - t0,
                              draws)
    return {"mon_preds": mon_preds, "val_rmse_day": val_rmse_day,
            "seconds": time.time() - t0, "target": target, "draws": draws}


def _draw_arrays(draws) -> dict:
    """Predictive draws as arrays: (n_draws,) epochs and (n_draws, n) predictions per split."""
    return {"draw_eps": np.asarray(draws["eps"], dtype=np.int64),
            "val_draws": np.asarray(draws["val"], dtype=np.float32),
            "test_draws": np.asarray(draws["test"], dtype=np.float32)}


def _save_chain_state(path: Path, epoch: int, model, opt, mon_preds, val_rmse_day, seconds,
                      draws=None) -> None:
    """Everything needed to continue a chain after a crash, written atomically."""
    eps = [e for e, _ in val_rmse_day]
    vals = [v for _, v in val_rmse_day]
    tmp = path.with_suffix(".tmp")
    extra = ({k: torch.from_numpy(v) for k, v in _draw_arrays(draws).items()}
             if draws is not None and draws["eps"] else {})
    torch.save({"epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict(), "t": opt._t,
                "mon_preds": torch.from_numpy(mon_preds[:epoch].copy()),
                "val_eps": torch.tensor(eps, dtype=torch.int64),
                "val_vals": torch.tensor(vals, dtype=torch.float64), "seconds": seconds, **extra}, tmp)
    os.replace(tmp, path)


def _save_chain_npz(run_dir: Path, idx: int, res: dict, done: bool = True) -> None:
    """Write chain_{idx}.npz atomically. done=False marks a partial (still-running) trace."""
    eps = np.array([e for e, _ in res["val_rmse_day"]], dtype=np.int64)
    vals = np.array([v for _, v in res["val_rmse_day"]], dtype=np.float64)
    mon = np.asarray(res["mon_preds"])
    draws = res.get("draws")
    extra = _draw_arrays(draws) if draws is not None and draws["eps"] else {}
    tmp = run_dir / f"chain_{idx}.tmp.npz"   # must end in .npz: savez appends it otherwise
    np.savez_compressed(tmp, mon_preds=mon, val_eps=eps, val_vals=vals, **extra,
                        seconds=np.array([res["seconds"]]),
                        epochs_done=np.array([mon.shape[0]]),
                        complete=np.array([bool(done)]),
                        target=np.array(json.dumps(res.get("target"))),
                        provenance=np.array(json.dumps(provenance())))
    tmp.replace(run_dir / f"chain_{idx}.npz")   # rename -> never a half-written npz


def _load_chains(run_dir: Path, n_chains: int) -> list:
    chains = []
    for c in range(n_chains):
        f = run_dir / f"chain_{c}.npz"
        if not f.exists():
            print(f"  [combine] missing {f.name}, skipping")
            continue
        d = np.load(f)
        mon = d["mon_preds"]
        if "complete" in d and not bool(d["complete"][0]):
            print(f"  [combine] WARNING {f.name} is a PARTIAL trace "
                  f"({mon.shape[0]} epochs) - the chain did not finish", flush=True)
        chains.append({"mon_preds": mon,
                       "val_rmse_day": list(zip(d["val_eps"].tolist(), d["val_vals"].tolist())),
                       "seconds": float(d["seconds"][0]),
                       "target": json.loads(str(d["target"])) if "target" in d else None,
                       "provenance": json.loads(str(d["provenance"])) if "provenance" in d else None})
    return chains


def diagnose(args, chains, baseline_rmse_day, run_dir, n_mon, L, H, horizon_hours, mean_ckpt_path):
    """Cross-chain R-hat/ESS on the monitored predictive function + figure + summary."""
    # clamp burn-in to the actual recorded length (robust when chains ran fewer
    # epochs than args.epochs, e.g. an interrupted or debug chain)
    actual_epochs = min(ch["mon_preds"].shape[0] for ch in chains)
    bi = min(args.burn_in, max(0, actual_epochs - 4))
    mon = np.stack([ch["mon_preds"][bi:actual_epochs] for ch in chains], axis=0)   # (M, N, n_mon)
    rhat = np.asarray(split_rhat(mon))
    ess = np.asarray(ess_bulk(mon))
    rhat = rhat[np.isfinite(rhat)]
    ess = ess[np.isfinite(ess)]

    # scalar chain: full-val RMSE_day trace (common record grid across chains)
    rec_len = min(len(ch["val_rmse_day"]) for ch in chains)
    vtrace = np.stack([[v for _, v in ch["val_rmse_day"][:rec_len]] for ch in chains], axis=0)  # (M, rec_len)
    v_bi = max(1, int(bi / max(1, args.val_every)))
    vt_post = vtrace[:, v_bi:] if vtrace.shape[1] - v_bi >= 4 else vtrace
    rhat_val = float(split_rhat(vt_post))
    ess_val = float(ess_bulk(vt_post))
    drift = float(np.mean(vtrace[:, -1] - vtrace[:, 0]))

    ok_rhat = bool(np.all(rhat < 1.1))
    # R-hat says whether the chains agree, not whether they stayed near the solution they
    # started from; a chain that left it is the first sign of a wrong target or step.
    left = [bool(v[-1] > 1.2 * v[0]) for v in vtrace]
    print("\n" + "=" * 70)
    print(f"MULTI-CHAIN SGLD DIAGNOSTICS — {args.arch} {args.site} h{args.hours_ahead} "
          f"({len(chains)} chains)")
    print(f"  monitored predictive function ({len(rhat)} points):")
    print(f"    split-R-hat: max={rhat.max():.3f} median={np.median(rhat):.3f}  "
          f"(<1.1 for all: {ok_rhat})")
    print(f"    ESS:         min={ess.min():.0f} median={np.median(ess):.0f}  "
          f"(of {mon.shape[0]*mon.shape[1]} draws)")
    print(f"  val RMSE_day scalar chain: R-hat={rhat_val:.3f} ESS={ess_val:.0f} "
          f"| mean drift first->last = {drift:+.1f} W/m^2")
    verdict = ("chains mix to a common stationary predictive dist (R-hat<1.1)"
               if ok_rhat and abs(drift) < 0.1 * baseline_rmse_day
               else "chains NOT stationary / diverge (R-hat>=1.1 or large drift) "
                    "-> SGLD does not converge on this net")
    print(f"  VERDICT: {verdict}")
    if any(left):
        print(f"  WARNING: {sum(left)} of {len(left)} chains end >20 % above their first validation RMSE_day; "
              "check the likelihood scale, the prior and the step before reading this as a result")
    print("=" * 70)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        M = len(chains)
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        xs = [e for e, _ in chains[0]["val_rmse_day"][:rec_len]]
        for c in range(M):
            ax[0].plot(xs, vtrace[c], lw=1.0, alpha=0.85, label=f"chain {c}")
        ax[0].axhline(baseline_rmse_day, color="k", ls="--", lw=1, label="persistence")
        ax[0].axvline(bi, color="r", ls=":", lw=1, label="burn-in end")
        ax[0].set_title(f"(a) Val RMSE_day per chain (R-hat={rhat_val:.2f})")
        ax[0].set_xlabel("epoch"); ax[0].set_ylabel("val RMSE_day"); ax[0].legend(fontsize=7)
        for c in range(M):
            ax[1].plot(mon[c, :, 0], lw=0.6, alpha=0.8)
        ax[1].set_title("(b) Monitored prediction #0 (post burn-in)")
        ax[1].set_xlabel("post-burn-in epoch"); ax[1].set_ylabel("pred (W/m²)")
        ax[2].hist(rhat, bins=30, color="tab:blue", alpha=0.75)
        ax[2].axvline(1.1, color="r", ls=":", lw=1.2, label="1.1")
        ax[2].axvline(1.01, color="g", ls=":", lw=1.2, label="1.01")
        ax[2].set_title(f"(c) R-hat over {len(rhat)} monitored preds")
        ax[2].set_xlabel("split-R-hat"); ax[2].legend(fontsize=8)
        fig.suptitle(f"Multi-chain SGLD ({M}×{args.epochs}ep) — {args.arch} "
                     f"{args.site} h{args.hours_ahead}: max R-hat {rhat.max():.2f}, min ESS {ess.min():.0f}",
                     fontweight="bold")
        fig.tight_layout()
        fig.savefig(run_dir / "diagnostics.png", dpi=130, bbox_inches="tight")
    except Exception as e:
        print(f"[fig] skipped ({e})")

    summary = {
        "arch": args.arch, "site": args.site, "seed": args.seed,
        "optuna_version": args.optuna_version, "n_chains_used": len(chains),
        "temporal": {"horizon_hours": horizon_hours, "history_steps": L, "horizon_steps_H": H},
        "protocol": {"n_chains": args.n_chains, "epochs": args.epochs, "burn_in": args.burn_in,
                     "n_monitor": n_mon, "val_every": args.val_every,
                     "sgld_lr": args.sgld_lr, "sgld_lr_final": args.sgld_lr_final,
                     "sgld_schedule": args.sgld_schedule, "sgld_gamma": args.sgld_gamma,
                     "hold_lr_after_burn_in": bool(args.hold_lr_after_burn_in),
                     "save_predictions": args.save_predictions,
                     "warm_start_ckpt": paths.rel(mean_ckpt_path), "parallel": True,
                     "chain_data_order": bool(args.chain_data_order),
                     "map_start": ({"epochs": args.map_start_epochs, "lr": args.map_lr}
                                   if args.map_start_epochs > 0 else None),
                     "precond": ({"freeze_epochs": args.precond_freeze_epochs if args.precond_freeze_epochs
                                  is not None else args.burn_in} if args.precond else None)},
        "ticket": args.ticket,
        "lora": ({"rank": args.lora_rank, "n_last_linear": args.lora_layers,
                  "alpha": args.lora_alpha or args.lora_rank} if args.lora_rank > 0 else None),
        "diagnostics": {
            "pred_rhat_max": float(rhat.max()), "pred_rhat_median": float(np.median(rhat)),
            "pred_ess_min": float(ess.min()), "pred_ess_median": float(np.median(ess)),
            "val_rmse_day_rhat": rhat_val, "val_rmse_day_ess": ess_val,
            "val_rmse_day_drift": drift, "persistence_val_rmse_day": baseline_rmse_day,
            "all_rhat_below_1p1": ok_rhat,
            "val_rmse_day_first": vtrace[:, 0].tolist(), "val_rmse_day_last": vtrace[:, -1].tolist(),
            "chain_left_solution": left,
        },
        "target": chains[0].get("target"),
        "chain_provenance": [ch.get("provenance") for ch in chains],
        "provenance": provenance(),
        "chain_seconds": [ch["seconds"] for ch in chains],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved → {run_dir}")


def main():
    args = parse_args()
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    horizon_hours = {1: 1.0, 3: 3.0, 6: 6.0}[args.hours_ahead]
    cfg = SAT_ONLY_RUNS.get(args.arch, {"v1": zoo.ARCHS.get(args.arch, {}).get("runs"),
                                    "v2": zoo.ARCHS.get(args.arch, {}).get("runs"), "dataset": "zoo"})

    # ---- combine mode: no data/training, just load per-chain npz + diagnose ----
    if args.combine:
        if not args.run_dir:
            raise SystemExit("--combine requires --run_dir")
        run_dir = Path(args.run_dir)
        meta = json.loads((run_dir / "meta.json").read_text())
        chains = _load_chains(run_dir, args.n_chains)
        if len(chains) < 2:
            raise SystemExit(f"need >=2 chains to combine, found {len(chains)}")
        diagnose(args, chains, meta["persistence_val_rmse_day"], run_dir,
                 meta["n_monitor"], meta["L"], meta["H"], meta["horizon_hours"],
                 meta["warm_start_ckpt"])
        return

    print(f"\nMULTI-CHAIN SGLD | arch={args.arch} optuna={args.optuna_version} "
          f"site={args.site} h={args.hours_ahead} seed={args.seed} device={DEVICE} "
          f"{'chain_only='+str(args.chain_only) if args.chain_only >= 0 else 'all-sequential'}")
    print(f"  chains={args.n_chains} epochs={args.epochs} burn_in={args.burn_in} "
          f"| lr {args.sgld_lr:.1e}->{args.sgld_lr_final:.1e} poly(gamma={args.sgld_gamma})"
          f"{' over the burn-in, then constant' if args.hold_lr_after_burn_in else ''}"
          f"{' | pSGLD' if args.precond else ''}", flush=True)

    DATASET_ROOT = paths.MANIFESTS
    PATCHES_ROOT = paths.patch_dir(args.site, args.patch)
    OPTUNA_ROOT = paths.RUNS / cfg[args.optuna_version]
    OUT_ROOT = Path(args.runs_root) if args.runs_root else paths.RUNS / f"{args.arch}_sgld_multichain"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    SITE_DIR = DATASET_ROOT / args.site / f"h{args.hours_ahead}"
    assert SITE_DIR.exists() and PATCHES_ROOT.exists()
    preload_patch_cache(PATCHES_ROOT)

    if args.arch in ZOO_ONLY:
        cell = zoo.canonical_run(args.arch, args.site, args.hours_ahead, args.seed)
        best_params, found_ckpt = cell["best_params"], (str(cell["ckpt"]) if cell["ckpt"] else None)
    else:
        best_params, found_ckpt = find_optuna_best_params(OPTUNA_ROOT, args.site, horizon_hours, args.seed)
    if args.ticket and found_ckpt is None:
        found_ckpt = args.ticket          # the ticket carries its own weights
    mean_ckpt_path = args.warm_start_ckpt or found_ckpt
    if mean_ckpt_path is None or not Path(mean_ckpt_path).exists():
        raise FileNotFoundError(
            f"No usable warm-start checkpoint. found={found_ckpt} override={args.warm_start_ckpt}. "
            "Pass --warm_start_ckpt pointing to the .pt on this machine.")

    with open(SITE_DIR / "dataset_meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    H = int(meta["horizon_steps"])
    train_man = pd.read_parquet(SITE_DIR / "manifest_train.parquet")
    val_man = pd.read_parquet(SITE_DIR / "manifest_val.parquet")
    test_man = pd.read_parquet(SITE_DIR / "manifest_test.parquet")
    L = read_history_steps_from_manifest(train_man)

    if args.debug:
        train_man = train_man.sample(n=400, random_state=args.seed).reset_index(drop=True)
        val_man = val_man.sample(n=160, random_state=args.seed).reset_index(drop=True)
        test_man = test_man.sample(n=160, random_state=args.seed).reset_index(drop=True)
        args.epochs, args.burn_in, args.val_every = 12, 4, 2
        args.n_monitor = 32

    seed_everything(args.seed)
    ground = pd.read_parquet(paths.ground_parquet(args.site))
    baseline_val = eval_persistence(val_man, ground, args.day_threshold)
    normalizer = TargetNormalizer.from_train(train_man["y"].astype(float).to_numpy())

    args._two_input = zoo.ARCHS.get(args.arch, {}).get("two_input", False)
    if args.arch in ZOO_ONLY:
        if args.debug:
            raise SystemExit("--debug is not supported for zoo architectures")
        D = zoo.build_data(args.arch, args.site, args.hours_ahead, args.seed, args.patch,
                           args.k_neighbors, args.day_threshold)
        train_ds, val_ds, test_ds = D["train"], D["val"], D["test"]
        normalizer, args._d_tab = D["normalizer"], D["d_tab"]
        baseline_val = D["baseline_val"]
    else:
        DS = GraphSeqDataset if cfg["dataset"] == "graph" else PatchSeqDataset
        train_ds = DS(train_man, PATCHES_ROOT, normalizer)
        val_ds = DS(val_man, PATCHES_ROOT, normalizer)
        test_ds = DS(test_man, PATCHES_ROOT, normalizer) if args.save_predictions > 0 else None
        if args.arch == "mlp":
            # FlatMLP only consumes the spatial mean of each patch; cache it once
            # so an epoch is seconds instead of ~500 s (see MeanPatchCache).
            from solar_uq.data import MeanPatchCache
            print("  [mlp] cacheando medias espaciales de los parches ...")
            train_ds, val_ds = MeanPatchCache(train_ds), MeanPatchCache(val_ds)
            test_ds = MeanPatchCache(test_ds) if test_ds is not None else None
    batch_size = int(best_params.get("batch_size", 32))
    train_loader = make_loader(train_ds, batch_size, shuffle=True, num_workers=args.num_workers, seed=args.seed, device=DEVICE)
    val_loader = make_loader(val_ds, batch_size, shuffle=False, num_workers=0, seed=args.seed, device=DEVICE)
    pred_loaders = None
    if args.save_predictions > 0:
        pred_loaders = {k: make_loader(ds, 256, shuffle=False, num_workers=0, seed=args.seed, device=DEVICE)
                        for k, ds in (("val", val_ds), ("test", test_ds))}

    n_mon = min(args.n_monitor, len(val_ds))
    if args._two_input:
        items = [val_ds[i] for i in range(n_mon)]
        x_mon = tuple(torch.stack([it[k] for it in items], dim=0) for k in range(len(items[0]) - 1))
    else:
        x_mon = torch.stack([val_ds[i][0] for i in range(n_mon)], dim=0)
    print(f"  H={H} L={L} | warm-start={Path(mean_ckpt_path).name} | n_monitor={n_mon} "
          f"| persistence val_rmse_day={baseline_val['rmse_day']:.1f}", flush=True)

    # resolve the shared run dir (parallel chains + combine all point here)
    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        run_ts = pd.Timestamp.now("UTC").strftime("%Y%m%d_%H%M%S")
        run_dir = OUT_ROOT / f"{args.site}_H{H}_L{L}_P{args.patch}_seed{args.seed}_{run_ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "meta.json").write_text(json.dumps({
        "persistence_val_rmse_day": baseline_val["rmse_day"], "n_monitor": n_mon,
        "L": L, "H": H, "horizon_hours": horizon_hours, "warm_start_ckpt": paths.rel(mean_ckpt_path)}))
    if pred_loaders is not None:
        y = {f"y_{k}": normalizer.denormalize(np.concatenate([b[-1].numpy().reshape(-1) for b in ld]))
             .astype(np.float32) for k, ld in pred_loaders.items()}
        np.savez_compressed(run_dir / "targets.npz", **y, day_threshold=np.array([args.day_threshold]))

    # ---- parallel: run ONLY one chain, save its npz, exit ----
    if args.chain_only >= 0:
        res = run_chain(args.chain_only, args, best_params, mean_ckpt_path, L, DEVICE,
                        train_loader, val_loader, x_mon, normalizer, len(train_ds),
                        run_dir=run_dir, pred_loaders=pred_loaders)
        _save_chain_npz(run_dir, args.chain_only, res)
        (run_dir / f"chain_{args.chain_only}_state.pt").unlink(missing_ok=True)   # the npz is final
        print(f"[chain {args.chain_only}] done in {res['seconds']:.0f}s → {run_dir}/chain_{args.chain_only}.npz",
              flush=True)
        return

    # ---- default: all chains sequentially in one process ----
    chains = []
    for c in range(args.n_chains):
        print(f"\n  === chain {c+1}/{args.n_chains} ===", flush=True)
        res = run_chain(c, args, best_params, mean_ckpt_path, L, DEVICE,
                        train_loader, val_loader, x_mon, normalizer, len(train_ds),
                        run_dir=run_dir, pred_loaders=pred_loaders)
        _save_chain_npz(run_dir, c, res)      # on disk before the next chain starts
        chains.append(res)
    diagnose(args, chains, baseline_val["rmse_day"], run_dir, n_mon, L, H, horizon_hours, mean_ckpt_path)


if __name__ == "__main__":
    main()
