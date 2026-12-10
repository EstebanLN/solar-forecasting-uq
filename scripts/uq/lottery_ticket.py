#!/usr/bin/env python
"""
scripts/uq/lottery_ticket.py — iterative magnitude pruning with rewinding to the
original initialisation (Frankle & Carbin, "The Lottery Ticket Hypothesis",
ICLR 2019, arXiv:1803.03635).

Each round: train the masked network from the SAME initial weights theta_0,
prune a fraction of the smallest-magnitude surviving weights (globally, over
weight matrices and kernels; biases and normalisation parameters are never
pruned), reset the survivors to theta_0, repeat. The output is the skill of the
"winning ticket" as a function of the fraction of weights remaining.

Two purposes, both asked for on 2026-11-10. As a result in itself: how small a
subnetwork keeps the skill of the tuned model. And for SGLD: the chains did not
mix on the full networks (0.5-1M parameters); a ticket with a tenth of the
weights is a far lower-dimensional posterior to sample.

Pruned weights are held at exactly zero by zeroing them and masking their
gradients: AdamW's decoupled weight decay and its moment estimates leave a zero
weight with zero gradient at zero, so solar_uq.train.train_one_model is used
unchanged and the dense round is the ordinary training recipe.

    .venv/bin/python scripts/uq/lottery_ticket.py --arch mlp --site uniandes --hours_ahead 6 --seed 42

Output: runs/{arch}_lottery/{site}_H{H}_L{L}_P{patch}_seed{seed}_{ts}/
        summary.json (one row per round) + ticket_round{r}.pt (theta_0, mask, trained weights)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from solar_uq import zoo
from solar_uq.data import make_loader
from solar_uq.metrics import skill_score
from solar_uq.train import eval_model, seed_everything, train_one_model


def parse_args():
    p = argparse.ArgumentParser(description="Lottery-ticket iterative magnitude pruning",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--arch", required=True, choices=sorted(zoo.ARCHS))
    p.add_argument("--site", default="uniandes", choices=["uniandes", "elpaso"])
    p.add_argument("--hours_ahead", type=int, default=6, choices=[1, 3, 6])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patch", type=int, default=16)
    p.add_argument("--k_neighbors", type=int, default=8)
    p.add_argument("--rounds", type=int, default=10, help="pruning rounds after the dense one")
    p.add_argument("--prune_frac", type=float, default=0.2, help="fraction of surviving weights removed per round")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--day_threshold", type=float, default=20.0)
    p.add_argument("--max_attempts", type=int, default=1,
                   help="trainings per round; a round whose training loss never drops below --collapse_loss "
                        "is retried with a new data order. 1 = the original protocol (no retry)")
    p.add_argument("--collapse_loss", type=float, default=0.95,
                   help="normalised train MSE that a round must go below to count as trained")
    p.add_argument("--resume_from", default=None,
                   help="existing lottery run directory to continue from (it is left untouched)")
    p.add_argument("--resume_round", type=int, default=None,
                   help="first round to redo; its mask is pruned from the trained ticket of the round before")
    p.add_argument("--input_std", action="store_true",
                   help="standardise each satellite band with its train-set mean/std before the model "
                        "(the trained models do not; this tests whether it prevents the collapse)")
    return p.parse_args()


class InputStd(torch.nn.Module):
    """Per-band standardisation of the satellite tensor (B, L, C, H, W) in front of a model."""

    def __init__(self, model, mu, sd):
        super().__init__()
        self.m = model
        self.register_buffer("mu", mu.view(1, 1, -1, 1, 1))
        self.register_buffer("sd", sd.view(1, 1, -1, 1, 1))

    def forward(self, x, *rest):
        return self.m((x - self.mu) / self.sd, *rest)


def band_stats(train_ds, n_batches=16, bs=512):
    """Mean and std of each band over ~8k training samples (fixed order, so reproducible)."""
    acc = []
    for i, b in enumerate(make_loader(train_ds, bs, shuffle=True, num_workers=0, seed=0, device="cpu")):
        x = b[0].float()
        acc.append(x.transpose(0, 2).reshape(x.shape[2], -1))
        if i + 1 == n_batches:
            break
    X = torch.cat(acc, 1)
    return X.mean(1), X.std(1).clamp_min(1e-6)


def prunable(model):
    """Weight matrices and kernels only: never biases or normalisation parameters."""
    norm_ids = {id(p) for m in model.modules()
                if isinstance(m, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.LayerNorm))
                for p in m.parameters()}
    return {n: p for n, p in model.named_parameters() if p.ndim >= 2 and id(p) not in norm_ids}


def prune_step(model, masks, frac):
    """Global magnitude pruning of the survivors: drop `frac` of the smallest live weights."""
    with torch.no_grad():
        mags = torch.cat([p.detach().abs()[masks[n]] for n, p in prunable(model).items()])
        k = int(frac * mags.numel())
        thr = torch.kthvalue(mags.float().cpu(), k).values.item() if k > 0 else -1.0
        for n, p in prunable(model).items():
            masks[n] &= (p.detach().abs() > thr)


def main():
    args = parse_args()
    if (args.resume_from is None) != (args.resume_round is None):
        raise SystemExit("--resume_from y --resume_round van juntos")
    two = zoo.ARCHS[args.arch]["two_input"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cell = zoo.canonical_run(args.arch, args.site, args.hours_ahead, args.seed)
    bp = cell["best_params"]
    D = zoo.build_data(args.arch, args.site, args.hours_ahead, args.seed, args.patch,
                       args.k_neighbors, args.day_threshold)
    norm, L = D["normalizer"], D["L"]
    bs = bp["batch_size"]
    tl = make_loader(D["train"], bs, shuffle=True, num_workers=args.num_workers, seed=args.seed, device=dev)
    vl = make_loader(D["val"], bs, shuffle=False, num_workers=0, seed=args.seed, device=dev)
    te = make_loader(D["test"], bs, shuffle=False, num_workers=0, seed=args.seed, device=dev)
    base = D["baseline_test"]["rmse_day"]

    seed_everything(args.seed)
    model = zoo.build_model(args.arch, bp, args.patch, L, D["d_tab"], args.k_neighbors)
    if args.input_std:
        model = InputStd(model, *band_stats(D["train"]))
    model = model.to(dev)
    theta0 = {k: v.detach().clone() for k, v in model.state_dict().items()}
    masks = {n: torch.ones_like(p, dtype=torch.bool) for n, p in prunable(model).items()}
    n_prunable = sum(m.numel() for m in masks.values())
    n_total = sum(p.numel() for p in model.parameters())
    # A gradient hook per prunable tensor keeps removed weights at exactly zero.
    for n, p in prunable(model).items():
        p.register_hook(lambda g, n=n: g * masks[n].to(g.dtype))

    ts = pd.Timestamp.now("UTC").strftime("%Y%m%d_%H%M%S")
    H = int(round(args.hours_ahead * 6))
    family = f"{args.arch}_lottery" + ("_inputstd" if args.input_std else "")
    out = PROJECT_ROOT / "runs" / family / f"{args.site}_H{H}_L{L}_P{args.patch}_seed{args.seed}_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"\nLOTTERY TICKET | {args.arch} {args.site} h{args.hours_ahead} seed{args.seed} dev={dev}")
    print(f"  parametros: {n_total:,} total, {n_prunable:,} podables | {args.rounds} rondas al {args.prune_frac:.0%}"
          f" | intentos por ronda: {args.max_attempts} | input_std: {args.input_std}")

    rows, start = [], 0
    if args.resume_from:
        # Continue an earlier run from round R: rounds 0..R-1 are copied as they are (theta_0 and
        # their tickets), and round R's mask is pruned from the TRAINED weights of round R-1,
        # exactly as the uninterrupted loop would have done. The earlier directory is not touched.
        src = Path(args.resume_from)
        start = args.resume_round
        prev = torch.load(src / f"ticket_round{start - 1}.pt", map_location=dev, weights_only=False)
        theta0 = {k: v.to(dev) for k, v in prev["theta0"].items()}
        for n in masks:
            masks[n] = prev["masks"][n].to(dev)          # same dict object: the gradient hooks see it
        model.load_state_dict(prev["model_state"])
        old = json.load(open(src / "summary.json"))
        rows = [dict(r, copied_from=src.name) for r in old["rounds"][:start]]
        for r in range(start):
            (out / f"ticket_round{r}.pt").write_bytes((src / f"ticket_round{r}.pt").read_bytes())
        prune_step(model, masks, args.prune_frac)
        print(f"  retomando {src.name} desde la ronda {start}")

    for r in range(start, args.rounds + 1):
        alive = sum(int(m.sum()) for m in masks.values())
        attempts = []
        for a in range(args.max_attempts):
            # rewind: survivors back to theta_0, removed weights to zero
            model.load_state_dict(theta0)
            with torch.no_grad():
                for n, p in prunable(model).items():
                    p.mul_(masks[n].to(p.dtype))
            # Attempt 0 is the original protocol (same loader, same seeding). A retry gets a
            # loader with its own generator: the order comes from the loader, not the global seed.
            order_seed = args.seed if a == 0 else args.seed + 1000 * a + r
            loader = tl if a == 0 else make_loader(D["train"], bs, shuffle=True, num_workers=args.num_workers,
                                                   seed=order_seed, device=dev)
            seed_everything(args.seed + r if a == 0 else order_seed)
            res = train_one_model(model=model, train_loader=loader, val_loader=vl, normalizer=norm,
                                  lr=bp["lr"], weight_decay=bp["weight_decay"], l1_reg=bp.get("l1_reg", 0.0),
                                  use_amp=(dev == "cuda"), epochs=args.epochs, patience=args.patience,
                                  day_threshold=args.day_threshold, device=dev, fusion=two)
            min_loss = min(e["train_mse_norm"] for e in res["train_log"])
            collapsed = min_loss >= args.collapse_loss
            attempts.append(dict(attempt=a, data_order_seed=order_seed, min_train_mse_norm=min_loss,
                                 collapsed=collapsed, val_rmse_day=res["final_val"]["rmse_day"]))
            if not collapsed:
                break
            print(f"  ronda {r:2d}, intento {a}: colapso (train_mse_norm min {min_loss:.4f})")
        with torch.no_grad():                 # the restored best state: re-assert the mask
            for n, p in prunable(model).items():
                p.mul_(masks[n].to(p.dtype))
        test = eval_model(model, te, norm, args.day_threshold, dev, fusion=two)
        row = dict(round=r, remaining_frac=alive / n_prunable, remaining_weights=alive,
                   best_epoch=res["best_epoch"], val_rmse_day=res["final_val"]["rmse_day"],
                   test_rmse_day=test["rmse_day"], test_skill_day=skill_score(test["rmse_day"], base),
                   collapsed=attempts[-1]["collapsed"], attempts=attempts)
        rows.append(row)
        print(f"  ronda {r:2d}: quedan {row['remaining_frac']:6.1%} ({alive:,}) | ep {row['best_epoch']:2d} | "
              f"val {row['val_rmse_day']:.2f} | test skill_day {row['test_skill_day']:.3f}"
              f"{' | COLAPSADA' if row['collapsed'] else ''} | intentos {len(attempts)}")
        torch.save(dict(theta0=theta0, masks={k: v.cpu() for k, v in masks.items()},
                        model_state=model.state_dict(), best_params=bp, row=row),
                   out / f"ticket_round{r}.pt")
        json.dump(dict(method="lottery_ticket", arch=args.arch, site=args.site, hours_ahead=args.hours_ahead,
                       seed=args.seed, source_run=cell["run_dir"].name, n_params_total=n_total,
                       n_params_prunable=n_prunable, prune_frac=args.prune_frac,
                       max_attempts=args.max_attempts, collapse_loss=args.collapse_loss,
                       resumed_from=(Path(args.resume_from).name if args.resume_from else None),
                       resume_round=args.resume_round, input_std=args.input_std,
                       persistence_test_rmse_day=base, rounds=rows),
                  open(out / "summary.json", "w"), indent=2)
        if r == args.rounds:
            break
        prune_step(model, masks, args.prune_frac)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
