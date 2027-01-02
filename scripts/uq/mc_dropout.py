#!/usr/bin/env python
"""MC dropout epistemic uncertainty of a tuned model, for any architecture in solar_uq.zoo.

The canonical tuned model of the cell is put in evaluation mode, so its normalisation layers stay
deterministic, and every dropout it was trained with is switched back on for T stochastic passes over
the test split. The spread across passes is the epistemic estimate.

Outside the FlatMLP dropout sits in the prediction head and, when the LSTM has two layers, between
them. The spatial encoder has none, so its uncertainty is not sampled.

    python scripts/uq/mc_dropout.py --arch resnet --site uniandes --hours_ahead 6 --seed 42

Output: runs/<arch>_mc_dropout/<site>_H<H>_L<L>_P<patch>_seed<seed>_T<passes>/
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from solar_uq import paths, zoo
from solar_uq.cli import add_cell
from solar_uq.data import make_loader
from solar_uq.intervals import ensemble_metrics
from solar_uq.metrics import skill_score
from solar_uq.provenance import provenance, save_json


def enable_mc_dropout(model) -> int:
    """Evaluation mode everywhere except where the network has dropout. Returns in how many modules."""
    model.eval()
    # A recurrent module applies its dropout itself, between its layers, and in training mode does nothing else.
    drops = [m for m in model.modules() if isinstance(m, torch.nn.modules.dropout._DropoutNd)
             or isinstance(m, torch.nn.RNNBase) and m.dropout > 0]
    for m in drops:
        m.train()
    return len(drops)


@torch.no_grad()
def mc_predict(model, loader, normalizer, device, n_passes: int, seed: int):
    """(T, n) stochastic predictions and the (n,) targets, in W/m2."""
    torch.manual_seed(seed)
    preds = [np.concatenate([model(*(x.to(device) for x in xs)).cpu().numpy() for *xs, _ in loader])
             for _ in range(n_passes)]
    y = np.concatenate([b[-1].numpy() for b in loader])
    return normalizer.denormalize(np.stack(preds)), normalizer.denormalize(y)


def main() -> None:
    p = argparse.ArgumentParser(description="MC dropout epistemic uncertainty of a tuned model")
    add_cell(p)
    p.add_argument("--n_passes", type=int, default=50)
    p.add_argument("--mc_seed", type=int, default=0, help="seed of the dropout masks")
    args = p.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cell = zoo.canonical_run(args.arch, args.site, args.hours_ahead, args.seed)
    bp = cell["best_params"]
    D = zoo.build_data(args.arch, args.site, args.hours_ahead, args.seed, args.patch, args.k_neighbors,
                       args.day_threshold)
    model = zoo.load_canonical(args.arch, cell, D, args.patch, args.k_neighbors, dev)
    n_drop = enable_mc_dropout(model)
    loader = make_loader(D["test"], 64, shuffle=False, num_workers=zoo.loader_workers(args.arch, training=False), seed=0, device=dev)
    print(f"MC DROPOUT | {args.arch} {args.site} h{args.hours_ahead} s{args.seed} | {cell['run_dir'].name} | "
          f"dropout={zoo.tuned_dropout(bp)} in {n_drop} modules | T={args.n_passes}", flush=True)

    preds, y = mc_predict(model, loader, D["normalizer"], dev, args.n_passes, args.mc_seed)
    base = D["baseline_test"]
    et = ensemble_metrics(y, preds, args.day_threshold)
    et["skill_vs_persistence"] = skill_score(et["rmse"], base["rmse"])
    et["skill_day_vs_persistence"] = skill_score(et["rmse_day"], base["rmse_day"])
    print(f"  skill_day={et['skill_day_vs_persistence']:.3f} sigma_epi_day={et['ensemble_std_day_mean']:.1f} "
          f"cov_day90={et['coverage_day_90']:.3f}")

    H = args.hours_ahead * 6
    run_dir = (paths.RUNS / f"{args.arch}_mc_dropout"
               / f"{args.site}_H{H}_L{D['L']}_P{args.patch}_seed{args.seed}_T{args.n_passes}")
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run_dir / "test_pred.npz", y=y, mu=preds.mean(0), sigma_epi=preds.std(0))
    save_json(run_dir / "summary.json", {
        "provenance": provenance(), "run_name": run_dir.name, "method": "mc_dropout", "arch": args.arch,
        "site": args.site, "hours_ahead": args.hours_ahead, "seed": args.seed, "day_threshold": args.day_threshold,
        "source_runs": {args.seed: cell["run_dir"].name},
        "mc_dropout": {"n_passes": args.n_passes, "tuned_dropout": zoo.tuned_dropout(bp), "dropout_modules": n_drop,
                       "mc_seed": args.mc_seed},
        "baselines": {"persistence_test": base}, "final_test": et})
    print(f"Saved -> {paths.rel(run_dir)}")


if __name__ == "__main__":
    main()
