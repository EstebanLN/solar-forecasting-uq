#!/usr/bin/env python
"""Multi-chain SGLD on a tuned model, with split-R-hat and effective sample size, for any architecture.

Protocol, the same for every cell: 4 independent chains of 2500 epochs, 500 of them burn-in, warm-started
from the canonical tuned model, each with its own noise and minibatch order. What is sampled is an arm:

    dense          every weight of the network
    ticket_r<r>    the surviving weights of a lottery ticket (--ticket_round, scripts/uq/lottery_ticket.py)
    lora_r<k>      rank-k adapters on the last two linear layers, the rest frozen (--lora_rank)

--precond, --map_start_epochs and --hold_lr_after_burn_in change the sampler itself (solar_uq.sgld).
Give each combination its own --arm name; chains with different settings cannot share a run directory.

    python scripts/uq/sgld_multichain.py --arch mlp --site uniandes --hours_ahead 6 --arm dense --chain 0
    ...                                                                             --chain 3
    python scripts/uq/sgld_multichain.py --arch mlp --site uniandes --hours_ahead 6 --arm dense --combine

Each chain is one process and saves its whole state every --ckpt_every epochs, so running the same
command again continues it. scripts/run_grid.py launches the chains and the final --combine.

Parameter-space R-hat is ill-defined for neural networks (weight-space symmetries), so the monitored
quantity is the predictive function: the forecast of --n_monitor daytime validation samples, recorded
every epoch. The validation RMSE_day is tracked too, because chains can agree with one another and still
leave the trained solution together. The optimiser is validated on closed-form posteriors in
scripts/uq/sgld_naive_validation.py, and run_chain with its likelihood scale in tests/test_sgld.py.

Output: runs/<arch>_sgld/<site>_H<H>_seed<seed>_<arm>_<timestamp of the tuned run>/ with summary.json,
diagnostics.png, val_pred.npz and test_pred.npz (y, mu, sigma_epi per sample) and chain_<i>.npz.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from solar_uq import lora, paths, zoo
from solar_uq.data import make_loader
from solar_uq.intervals import ensemble_metrics
from solar_uq.mcmc_diag import ess_bulk, split_rhat
from solar_uq.metrics import skill_score
from solar_uq.provenance import provenance, save_json
from solar_uq.sgld import SGLD, likelihood_scale, sampling_mode
from solar_uq.run_select import derived_runs, sgld_dir
from solar_uq.train import eval_model, seed_everything

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-chain SGLD with split-R-hat and ESS",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--arch", required=True, choices=list(zoo.ARCHS))
    p.add_argument("--site", default="uniandes", choices=["uniandes", "elpaso"])
    p.add_argument("--hours_ahead", type=int, default=6, choices=[1, 3, 6])
    p.add_argument("--seed", type=int, default=42, help="seed of the tuned run the chains start from")
    p.add_argument("--patch", type=int, default=16)
    p.add_argument("--k_neighbors", type=int, default=8, help="convgraph only")
    p.add_argument("--arm", required=True, help="name of what is sampled and how; part of the run directory")
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--chain", type=int, help="run this chain (0 to n_chains - 1), or continue it")
    what.add_argument("--combine", action="store_true", help="diagnose the finished chains")
    # multi-chain protocol
    p.add_argument("--n_chains", type=int, default=4)
    p.add_argument("--epochs", type=int, default=2500, help="epochs per chain")
    p.add_argument("--burn_in", type=int, default=500, help="epochs discarded before diagnostics")
    p.add_argument("--n_monitor", type=int, default=64,
                   help="daytime validation samples, evenly spread over the period, whose predictions are tracked")
    p.add_argument("--val_every", type=int, default=25, help="epochs between full-validation RMSE_day records")
    p.add_argument("--save_predictions", type=int, default=10,
                   help="every N epochs after the burn-in, predict the whole validation and test splits: "
                        "the draws that make the predictive band. 0 = only the monitored points")
    p.add_argument("--ckpt_every", type=int, default=25, help="epochs between saved states of the chain")
    # SGLD hyperparameters (solar_uq.sgld)
    p.add_argument("--sgld_lr", type=float, default=1e-8)
    p.add_argument("--sgld_lr_final", type=float, default=1e-9)
    p.add_argument("--ticket_round", type=int, default=None,
                   help="start from this round of the cell's lottery ticket and sample only its surviving weights")
    p.add_argument("--lora_rank", type=int, default=0,
                   help=">0: freeze the whole warm-started model and sample with SGLD only "
                        "LoRA adapters of this rank on its last --lora_layers Linear layers. "
                        "0 = sample the weights themselves")
    p.add_argument("--lora_layers", type=int, default=2,
                   help="how many of the last nn.Linear layers get an adapter (2 = the head)")
    p.add_argument("--lora_alpha", type=float, default=None,
                   help="LoRA scale numerator; default = rank, i.e. scale 1")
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
    p.add_argument("--day_threshold", type=float, default=20.0)
    return p.parse_args()


@torch.no_grad()
def _predict_subset(model, x_mon, normalizer, device):
    model.eval()
    yhat = model(*[x.to(device, non_blocking=True) for x in x_mon])
    return normalizer.denormalize(yhat.detach().cpu().numpy())


@torch.no_grad()
def _predict_loader(model, loader, normalizer, device):
    model.eval()
    out = [model(*[x.to(device, non_blocking=True) for x in xs]).detach().cpu().numpy().reshape(-1)
           for *xs, _ in loader]
    return normalizer.denormalize(np.concatenate(out)).astype(np.float32)


def _map_start(model, sampled, masks, train_loader, val_loader, normalizer, DEVICE, lik_scale, prior, args, chain_idx):
    """Move the sampled parameters to the posterior mode before sampling.

    The warm-start checkpoint was early-stopped on validation, so it sits short of the
    posterior mode and a chain can spend the whole protocol travelling towards it. Adam on the
    same negative log-posterior the sampler targets, with a cosine decay so it settles. The pSGLD
    preconditioner is then adapted at the mode.
    """
    opt = torch.optim.Adam(sampled, lr=args.map_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.map_start_epochs)
    loss_fn = nn.MSELoss()
    t0 = time.time()
    for ep in range(args.map_start_epochs):
        sampling_mode(model)
        tl = []
        for *xs, y in train_loader:
            xs = [x.to(DEVICE, non_blocking=True) for x in xs]
            y = y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            mse = loss_fn(model(*xs), y)
            loss = lik_scale * mse + 0.5 * prior * sum((p ** 2).sum() for p in sampled)
            loss.backward()
            opt.step()
            if masks is not None:
                with torch.no_grad():
                    for p_, m_ in masks:
                        p_.mul_(m_.to(p_.dtype))
            tl.append(mse.item())
        sched.step()
        if ep % 25 == 0 or ep == args.map_start_epochs - 1:
            vm = eval_model(model, val_loader, normalizer, args.day_threshold, DEVICE)
            print(f"    [chain {chain_idx}] MAP ep {ep:04d}/{args.map_start_epochs} train={np.mean(tl):.4f} "
                  f"val_rmse_day={vm['rmse_day']:.1f} ({time.time()-t0:.0f}s)", flush=True)


def _head_only(model, train_loader, val_loader, x_mon, pred_loaders, device):
    """The head of a network with adapters and its loaders, reading the frozen features (solar_uq.lora).

    The features are computed on ``device``; the chain then runs on the CPU, where steps this small are
    faster than on the card."""
    sampling_mode(model)
    head = lora.Head(model)
    loaders = dict(train=train_loader, val=val_loader, **({"test": pred_loaders["test"]} if pred_loaders else {}))
    stored = {name: lora.frozen_features(model, head, DataLoader(
                  dl.dataset, batch_size=256, num_workers=dl.num_workers,
                  multiprocessing_context=dl.multiprocessing_context), device) for name, dl in loaders.items()}
    monitored, _ = lora.frozen_features(model, head, [(*x_mon, torch.zeros(len(x_mon[0])))], device)
    train = lora.Batches(*stored.pop("train"), train_loader.batch_size, train_loader.generator)
    evaluate = {name: lora.Batches(*xy, 4096) for name, xy in stored.items()}
    return head.cpu(), train, evaluate["val"], (monitored,), evaluate if pred_loaders else None


def run_chain(chain_idx, args, make_model, ckpt, DEVICE,
              train_loader, val_loader, x_mon, normalizer, n_train, run_dir=None, pred_loaders=None, ticket=None):
    """Run one SGLD chain; return per-epoch monitored preds + scalar traces."""
    # Its own noise and its own minibatch order: chains that share the shuffles are correlated, and
    # R-hat then looks better than it is.
    seed_everything(args.seed * 1000 + 17 * (chain_idx + 1))
    train_loader.generator.manual_seed(args.seed * 1000 + 17 * (chain_idx + 1))
    model = make_model().to(DEVICE)
    masks = None
    if ticket is not None:
        # Pruned subnetwork: start from its trained weights and keep the removed
        # ones at exactly zero, so the chain samples the posterior restricted to
        # the surviving coordinates.
        tk = torch.load(ticket, map_location=DEVICE, weights_only=False)
        model.load_state_dict(tk["model_state"])
        named = dict(model.named_parameters())
        masks = [(named[n], m.to(DEVICE)) for n, m in tk["masks"].items()]
    else:
        zoo.load_state(model, ckpt)

    lora_info = None
    if args.lora_rank > 0:
        # Everything frozen except the adapters. B starts at 0, so
        # the chain starts exactly at the warm-start function.
        lora_info = lora.apply_lora(model, args.lora_rank, args.lora_layers, args.lora_alpha)
        model.to(DEVICE)
        sampled = lora.lora_parameters(model)
        print(f"    [chain {chain_idx}] LoRA r={args.lora_rank} on {lora_info} | sampled params "
              f"{sum(p.numel() for p in sampled)} of {sum(p.numel() for p in model.parameters())}",
              flush=True)
        model, train_loader, val_loader, x_mon, pred_loaders = _head_only(
            model, train_loader, val_loader, x_mon, pred_loaders, DEVICE)
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        DEVICE = "cpu"
    else:
        sampled = list(model.parameters())

    sgld_wd = args.sgld_prior_precision

    loss_fn = nn.MSELoss()
    # Negative log-posterior: the likelihood term carries the FULL dataset.
    # Without this factor the sampled density is ~prior, not posterior.
    lik_scale = likelihood_scale(n_train, args.sgld_sigma2)
    sampled_ids = {id(p) for p in sampled}
    n_pruned = sum(int((m == 0).sum()) for p, m in (masks or []) if id(p) in sampled_ids)
    target = {"prior_precision": sgld_wd, "sigma2_normalised": args.sgld_sigma2, "n_train": n_train,
              "likelihood_scale": lik_scale, "clip_grad_norm": args.clip_grad_norm,
              "network": "deterministic: no dropout, BatchNorm statistics fixed at the starting model",
              "n_sampled_params": sum(p.numel() for p in sampled) - n_pruned}
    state_path = run_dir / f"chain_{chain_idx}_state.pt" if run_dir is not None else None
    resume = state_path is not None and state_path.is_file()
    if args.map_start_epochs > 0 and not resume:
        _map_start(model, sampled, masks, train_loader, val_loader, normalizer, DEVICE, lik_scale, sgld_wd, args,
                   chain_idx)

    total_steps = (args.burn_in if args.hold_lr_after_burn_in else args.epochs) * max(1, len(train_loader))
    opt = SGLD(sampled, lr=args.sgld_lr, weight_decay=sgld_wd,
               lr_final=args.sgld_lr_final, total_steps=total_steps,
               schedule=args.sgld_schedule, gamma=args.sgld_gamma, precond=args.precond,
               precond_freeze=(args.precond_freeze_epochs if args.precond_freeze_epochs is not None
                               else args.burn_in) * max(1, len(train_loader)) if args.precond else None)

    mon_preds = np.empty((args.epochs, len(x_mon[0])), dtype=np.float64)
    val_rmse_day = []   # (epoch_recorded, value)
    draws = {"eps": [], "val": [], "test": []} if pred_loaders else None
    start_ep, t_prev = 0, 0.0
    if resume:
        st = torch.load(state_path, map_location="cpu", weights_only=True)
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
        train_loader.generator.manual_seed(args.seed * 1000 + 17 * (chain_idx + 1) + 7919 * start_ep)
        print(f"    [chain {chain_idx}] resumed at epoch {start_ep} from {state_path.name}", flush=True)
    t0 = time.time() - t_prev
    for ep in range(start_ep, args.epochs):
        sampling_mode(model)
        tl = []
        for *xs, y in train_loader:
            xs = [x.to(DEVICE, non_blocking=True) for x in xs]
            y = y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            mse = loss_fn(model(*xs), y)                # mean MSE, normalised units
            loss = lik_scale * mse                        # -log likelihood over the dataset
            loss.backward()
            if args.clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(sampled, args.clip_grad_norm)
            opt.step()
            if masks is not None:
                with torch.no_grad():
                    for p_, m_ in masks:
                        p_.mul_(m_.to(p_.dtype))
            tl.append(mse.detach())                       # log the raw MSE, comparable across runs
        mon_preds[ep] = _predict_subset(model, x_mon, normalizer, DEVICE)
        if draws is not None and ep >= args.burn_in and (ep + 1 - args.burn_in) % args.save_predictions == 0:
            draws["eps"].append(ep)
            for k in ("val", "test"):
                draws[k].append(_predict_loader(model, pred_loaders[k], normalizer, DEVICE))
        if ep % args.val_every == 0 or ep == args.epochs - 1:
            vm = eval_model(model, val_loader, normalizer, args.day_threshold, DEVICE)
            val_rmse_day.append((ep, float(vm["rmse_day"])))
            print(f"    [chain {chain_idx}] ep {ep:04d}/{args.epochs} "
                  f"train={torch.stack(tl).mean().item():.4f} val_rmse_day={vm['rmse_day']:.1f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        # A crash costs at most ckpt_every epochs of one chain.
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


def _load_chains(run_dir: Path, n_chains: int) -> list[dict]:
    chains = []
    for c in range(n_chains):
        f = run_dir / f"chain_{c}.npz"
        if not f.is_file():
            raise SystemExit(f"chain {c} has not started: {f}")
        d = np.load(f)
        if not bool(d["complete"][0]):
            raise SystemExit(f"chain {c} is at epoch {int(d['epochs_done'][0])}: run it to the end first")
        chains.append({"mon_preds": d["mon_preds"],
                       "val_rmse_day": list(zip(d["val_eps"].tolist(), d["val_vals"].tolist())),
                       "seconds": float(d["seconds"][0]), "target": json.loads(str(d["target"])),
                       "provenance": json.loads(str(d["provenance"])),
                       **{k: d[k] for k in ("val_draws", "test_draws") if k in d}})
    return chains


def _predictive_band(chains, run_dir, meta, thr) -> dict:
    """Pool the draws of every chain, save the band of each split and score it."""
    targets, out = np.load(run_dir / "targets.npz"), {}
    for split in ("val", "test"):
        draws, y = np.concatenate([ch[f"{split}_draws"] for ch in chains]), targets[f"y_{split}"]
        np.savez_compressed(run_dir / f"{split}_pred.npz", y=y, mu=draws.mean(0), sigma_epi=draws.std(0))
        out[f"final_{split}"] = ensemble_metrics(y, draws, thr)
        out[f"final_{split}"]["skill_day_vs_persistence"] = skill_score(
            out[f"final_{split}"]["rmse_day"], meta[f"persistence_{split}_rmse_day"])
    return out


def diagnose(args, chains, run_dir, meta):
    """Cross-chain R-hat and ESS on the monitored predictive function, figure, band and summary."""
    baseline_rmse_day = meta["persistence_val_rmse_day"]
    actual_epochs = chains[0]["mon_preds"].shape[0]
    bi = args.burn_in
    mon = np.stack([ch["mon_preds"][bi:actual_epochs] for ch in chains], axis=0)   # (M, N, n_mon)
    # A point without a finite value (a chain diverged or never moved) counts as not converged.
    rhat = np.nan_to_num(split_rhat(mon), nan=np.inf, posinf=np.inf)
    ess = np.nan_to_num(ess_bulk(mon), nan=0.0)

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
    left = [not v[-1] <= 1.2 * v[0] for v in vtrace]      # also true of a forecast that is no longer finite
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
                    "-> SGLD does not converge on this network")
    print(f"  VERDICT: {verdict}")
    if any(left):
        print(f"  WARNING: {sum(left)} of {len(left)} chains end >20 % above their first validation RMSE_day; "
              "check the likelihood scale, the prior and the step before reading this as a result")
    print("=" * 70)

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
    ax[2].hist(rhat[np.isfinite(rhat)], bins=30, color="tab:blue", alpha=0.75)
    ax[2].axvline(1.1, color="r", ls=":", lw=1.2, label="1.1")
    ax[2].axvline(1.01, color="g", ls=":", lw=1.2, label="1.01")
    ax[2].set_title(f"(c) R-hat over {len(rhat)} monitored preds")
    ax[2].set_xlabel("split-R-hat"); ax[2].legend(fontsize=8)
    fig.suptitle(f"Multi-chain SGLD ({M}×{args.epochs}ep) — {args.arch} "
                 f"{args.site} h{args.hours_ahead}: max R-hat {rhat.max():.2f}, min ESS {ess.min():.0f}",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(run_dir / "diagnostics.png", dpi=130, bbox_inches="tight")

    summary = {
        "provenance": provenance(), "method": "sgld", **{k: meta[k] for k in (
            "arch", "site", "hours_ahead", "seed", "arm", "source_runs", "ticket", "protocol")},
        **(_predictive_band(chains, run_dir, meta, args.day_threshold) if "test_draws" in chains[0] else {}),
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
        "chain_seconds": [ch["seconds"] for ch in chains],
    }
    save_json(run_dir / "summary.json", summary)
    print(f"\nSaved -> {paths.rel(run_dir)}")


def ticket_file(args) -> Path:
    """The requested round of the newest complete lottery run of the cell."""
    runs = [r for r in derived_runs(f"{args.arch}_lottery", args.site, args.hours_ahead, args.seed)
            if len(r["rounds"]) > args.ticket_round and not r["rounds"][args.ticket_round]["collapsed"]]
    if not runs:
        raise SystemExit(f"NO_TICKET {args.arch} {args.site} h{args.hours_ahead} s{args.seed}: no trained round {args.ticket_round}")
    return runs[-1]["run_dir"] / f"ticket_round{args.ticket_round}.pt"


def main():
    args = parse_args()
    cell = zoo.canonical_run(args.arch, args.site, args.hours_ahead, args.seed, need_ckpt=not args.combine)
    run_dir = sgld_dir(cell, args.arch, args.arm)
    protocol = {k: v for k, v in vars(args).items() if k not in (
        "arch", "site", "hours_ahead", "seed", "arm", "chain", "combine", "ckpt_every", "day_threshold")}

    if args.combine:
        meta = json.loads((run_dir / "meta.json").read_text())
        for name, value in meta["protocol"].items():      # as the chains were run
            setattr(args, name, value)
        return diagnose(args, _load_chains(run_dir, args.n_chains), run_dir, meta)

    npz = run_dir / f"chain_{args.chain}.npz"
    if npz.is_file() and bool(np.load(npz)["complete"][0]):
        print(f"chain {args.chain} is already complete: {paths.rel(npz)}")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ticket = ticket_file(args) if args.ticket_round is not None else None
    # A ticket carries its own weights and the configuration they belong to.
    best_params = torch.load(ticket, map_location="cpu", weights_only=False)["best_params"] if ticket \
        else cell["best_params"]
    print(f"\nSGLD | {args.arch} {args.site} h{args.hours_ahead} s{args.seed} | arm {args.arm} | chain {args.chain} "
          f"| {device} | from {ticket.relative_to(paths.RUNS) if ticket else cell['run_dir'].name}\n  {protocol}", flush=True)

    seed_everything(args.seed)
    D = zoo.build_data(args.arch, args.site, args.hours_ahead, args.seed, args.patch, args.k_neighbors,
                       args.day_threshold)
    train_ds, val_ds, test_ds, normalizer = D["train"], D["val"], D["test"], D["normalizer"]
    zoo.freeze_inputs(train_ds)
    if ticket is None:
        zoo.load_canonical(args.arch, cell, D, args.patch, args.k_neighbors, device)      # stops if it is not the tuned model
    batch_size = int(best_params["batch_size"])
    train_loader = make_loader(train_ds, batch_size, shuffle=True, num_workers=zoo.loader_workers(args.arch),
                               seed=args.seed, device=device)
    val_loader = make_loader(val_ds, batch_size, shuffle=False, num_workers=0, seed=args.seed, device=device)
    pred_loaders = None
    if args.save_predictions > 0:
        pred_loaders = {k: make_loader(ds, 256, shuffle=False, num_workers=0, seed=args.seed, device=device)
                        for k, ds in (("val", val_ds), ("test", test_ds))}

    day = np.flatnonzero(normalizer.denormalize(np.asarray(val_ds.y)) >= args.day_threshold)
    n_mon = min(args.n_monitor, len(day))
    items = [val_ds[int(i)] for i in day[np.linspace(0, len(day) - 1, n_mon).round().astype(int)]]
    x_mon = tuple(torch.stack(xs) for xs in list(zip(*items))[:-1])

    # The first chain to start writes what the run is; a chain with other settings must not join it.
    meta = json.loads(json.dumps(dict(
        arch=args.arch, site=args.site, hours_ahead=args.hours_ahead, seed=args.seed, arm=args.arm,
        source_runs={args.seed: cell["run_dir"].name}, ticket=paths.rel(ticket) if ticket else None, protocol=protocol,
        n_monitor=n_mon, persistence_val_rmse_day=D["baseline_val"]["rmse_day"],
        persistence_test_rmse_day=D["baseline_test"]["rmse_day"])))
    run_dir.mkdir(parents=True, exist_ok=True)
    mine = run_dir / f"meta_{args.chain}.tmp"
    save_json(mine, meta)
    try:
        os.link(mine, run_dir / "meta.json")            # appears complete, and fails if it is already there
    except FileExistsError:
        if json.loads((run_dir / "meta.json").read_text()) != meta:
            raise SystemExit(f"{paths.rel(run_dir)} holds chains with other settings: use another --arm name")
    finally:
        mine.unlink()
    if pred_loaders is not None and not (run_dir / "targets.npz").is_file():
        y = {f"y_{k}": normalizer.denormalize(np.asarray(ds.y)).astype(np.float32)
             for k, ds in (("val", val_ds), ("test", test_ds))}
        np.savez_compressed(run_dir / f"targets_{args.chain}.tmp.npz", **y)
        (run_dir / f"targets_{args.chain}.tmp.npz").replace(run_dir / "targets.npz")

    def make_model():
        return zoo.build_model(args.arch, best_params, args.patch, D["L"], D["d_tab"], args.k_neighbors)

    res = run_chain(args.chain, args, make_model, cell["ckpt"], device, train_loader, val_loader, x_mon, normalizer,
                    len(train_ds), run_dir=run_dir, pred_loaders=pred_loaders, ticket=ticket)
    _save_chain_npz(run_dir, args.chain, res)
    (run_dir / f"chain_{args.chain}_state.pt").unlink(missing_ok=True)   # the npz is final
    print(f"[chain {args.chain}] done in {res['seconds']:.0f}s -> {paths.rel(run_dir)}", flush=True)


if __name__ == "__main__":
    main()
