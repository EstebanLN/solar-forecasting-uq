#!/usr/bin/env python
"""Iterative magnitude pruning with rewinding to the original initialisation (Frankle and Carbin,
"The Lottery Ticket Hypothesis", ICLR 2019, arXiv:1803.03635), for any architecture in solar_uq.zoo.

Each round trains the masked network from the SAME initial weights theta_0, prunes a fraction of the
smallest surviving weights (globally, over weight matrices and kernels; biases and normalisation
parameters are never pruned) and rewinds the survivors to theta_0. The result is the skill of the
"winning ticket" as a function of the fraction of weights left, and a low-dimensional subnetwork whose
posterior SGLD can sample (scripts/uq/sgld_multichain.py --ticket_round).

Pruned weights are held at exactly zero by zeroing them and masking their gradients: AdamW's decoupled
weight decay and its moment estimates leave a zero weight with zero gradient at zero, so
solar_uq.train.train_one_model is used unchanged and the dense round is the ordinary training recipe.

A pruned network sometimes ends up predicting the mean. The mask taken from such weights would spoil
every later round, so the round is trained again with another data order, from the same theta_0 and mask.

    python scripts/uq/lottery_ticket.py --arch mlp --site uniandes --hours_ahead 6 --seed 42

An interrupted run continues from its last finished round with --resume; its directory is reused.
Output: runs/<arch>_lottery/<site>_H<H>_L<L>_P<patch>_seed<seed>_<timestamp>/ with summary.json (one row
per round) and ticket_round<r>.pt (theta_0, mask, trained weights)
"""
from __future__ import annotations

import argparse

import pandas as pd
import torch

from solar_uq import paths, zoo
from solar_uq.data import make_loader
from solar_uq.metrics import skill_score
from solar_uq.train import eval_model, seed_everything, train_one_model
from solar_uq.provenance import provenance, save_json
from solar_uq.run_select import derived_runs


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
    p.add_argument("--day_threshold", type=float, default=20.0)
    p.add_argument("--max_attempts", type=int, default=3,
                   help="trainings per round; a round whose training loss never drops below --collapse_loss "
                        "is retried with a new data order")
    p.add_argument("--collapse_loss", type=float, default=0.95,
                   help="normalised train MSE that a round must go below to count as trained")
    p.add_argument("--resume", action="store_true",
                   help="continue the newest unfinished run of the cell, if there is one")
    return p.parse_args()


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
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cell = zoo.canonical_run(args.arch, args.site, args.hours_ahead, args.seed, need_ckpt=False)
    bp = cell["best_params"]
    D = zoo.build_data(args.arch, args.site, args.hours_ahead, args.seed, args.patch,
                       args.k_neighbors, args.day_threshold)
    norm, L = D["normalizer"], D["L"]
    bs = bp["batch_size"]
    tl = make_loader(D["train"], bs, shuffle=True, num_workers=zoo.loader_workers(args.arch), seed=args.seed, device=dev)
    vl = make_loader(D["val"], bs, shuffle=False, num_workers=0, seed=args.seed, device=dev)
    te = make_loader(D["test"], bs, shuffle=False, num_workers=0, seed=args.seed, device=dev)
    base = D["baseline_test"]["rmse_day"]

    seed_everything(args.seed)
    model = zoo.build_model(args.arch, bp, args.patch, L, D["d_tab"], args.k_neighbors, D["bands"]).to(dev)
    theta0 = {k: v.detach().clone() for k, v in model.state_dict().items()}
    masks = {n: torch.ones_like(p, dtype=torch.bool) for n, p in prunable(model).items()}
    n_prunable = sum(m.numel() for m in masks.values())
    n_total = sum(p.numel() for p in model.parameters())
    # A gradient hook per prunable tensor keeps removed weights at exactly zero.
    for n, p in prunable(model).items():
        p.register_hook(lambda g, n=n: g * masks[n].to(g.dtype))

    unfinished = [r for r in derived_runs(f"{args.arch}_lottery", args.site, args.hours_ahead, args.seed)
                  if len(r["rounds"]) <= args.rounds and r["prune_frac"] == args.prune_frac] if args.resume else []
    if unfinished:
        out = unfinished[-1]["run_dir"]
    else:
        ts = pd.Timestamp.now("UTC").strftime("%Y%m%d_%H%M%S")
        out = paths.RUNS / f"{args.arch}_lottery" / f"{args.site}_H{args.hours_ahead * 6}_L{L}_P{args.patch}_seed{args.seed}_{ts}"
        out.mkdir(parents=True)
    print(f"\nLOTTERY TICKET | {args.arch} {args.site} h{args.hours_ahead} seed{args.seed} dev={dev}")
    print(f"  parameters: {n_total:,} total, {n_prunable:,} prunable | {args.rounds} rounds at {args.prune_frac:.0%}"
          f" | attempts per round: {args.max_attempts}")

    rows, start = [], 0
    if unfinished:
        # The next round's mask is pruned from the trained weights of the last finished one, exactly as
        # the uninterrupted loop would have done.
        rows = unfinished[-1]["rounds"]
        start = len(rows)
        prev = torch.load(out / f"ticket_round{start - 1}.pt", map_location=dev, weights_only=False)
        theta0 = {k: v.to(dev) for k, v in prev["theta0"].items()}
        for n in masks:
            masks[n] = prev["masks"][n].to(dev)          # same dict object: the gradient hooks see it
        model.load_state_dict(prev["model_state"])
        prune_step(model, masks, args.prune_frac)
        print(f"  resuming {out.name} at round {start}")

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
            loader = tl if a == 0 else make_loader(D["train"], bs, shuffle=True, num_workers=zoo.loader_workers(args.arch),
                                                   seed=order_seed, device=dev)
            seed_everything(args.seed + r if a == 0 else order_seed)
            res = train_one_model(model=model, train_loader=loader, val_loader=vl, normalizer=norm,
                                  lr=bp["lr"], weight_decay=bp["weight_decay"], l1_reg=bp.get("l1_reg", 0.0),
                                  use_amp=(dev == "cuda"), epochs=args.epochs, patience=args.patience,
                                  day_threshold=args.day_threshold, device=dev)
            min_loss = min(e["train_mse_norm"] for e in res["train_log"])
            collapsed = min_loss >= args.collapse_loss
            attempts.append(dict(attempt=a, data_order_seed=order_seed, min_train_mse_norm=min_loss,
                                 collapsed=collapsed, val_rmse_day=res["final_val"]["rmse_day"]))
            if not collapsed:
                break
            print(f"  round {r:2d}, attempt {a}: collapsed (train_mse_norm min {min_loss:.4f})")
        with torch.no_grad():                 # the restored best state: re-assert the mask
            for n, p in prunable(model).items():
                p.mul_(masks[n].to(p.dtype))
        test = eval_model(model, te, norm, args.day_threshold, dev)
        row = dict(round=r, remaining_frac=alive / n_prunable, remaining_weights=alive,
                   best_epoch=res["best_epoch"], val_rmse_day=res["final_val"]["rmse_day"],
                   test_rmse_day=test["rmse_day"], test_skill_day=skill_score(test["rmse_day"], base),
                   collapsed=attempts[-1]["collapsed"], attempts=attempts)
        rows.append(row)
        print(f"  round {r:2d}: {row['remaining_frac']:6.1%} ({alive:,}) | ep {row['best_epoch']:2d} | "
              f"val {row['val_rmse_day']:.2f} | test skill_day {row['test_skill_day']:.3f}"
              f"{' | COLLAPSED' if row['collapsed'] else ''} | attempts {len(attempts)}")
        torch.save(dict(theta0=theta0, masks={k: v.cpu() for k, v in masks.items()},
                        model_state=model.state_dict(), best_params=bp, row=row),
                   out / f"ticket_round{r}.pt")
        save_json(out / "summary.json", dict(method="lottery_ticket", provenance=provenance(), arch=args.arch, site=args.site, hours_ahead=args.hours_ahead,
            seed=args.seed, source_runs={args.seed: cell["run_dir"].name}, n_params_total=n_total,
            n_params_prunable=n_prunable, prune_frac=args.prune_frac,
            max_attempts=args.max_attempts, collapse_loss=args.collapse_loss,
            rounds_planned=args.rounds, resumed_at_round=start or None,
            persistence_test_rmse_day=base, rounds=rows))
        if r == args.rounds:
            break
        prune_step(model, masks, args.prune_frac)
    print(f"Saved -> {paths.rel(out)}")


if __name__ == "__main__":
    main()
