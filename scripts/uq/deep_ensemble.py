#!/usr/bin/env python
"""
Deep-ensemble epistemic uncertainty from the independently tuned seed checkpoints, for any
architecture in solar_uq.zoo. Inference only.

The members are the canonical tuned model (lowest validation RMSE_day) of each report seed, each
with its own best_params, so they are independent optima. The ensemble mean is the forecast and
the spread across members the epistemic uncertainty; the metrics are those of the SGLD pipeline
(solar_uq.train_sgld._ensemble_metrics), so the two are directly comparable.

    python scripts/uq/deep_ensemble.py --arch fusion_graphsage --site elpaso --hours_ahead 6

Output: runs/<arch>_deep_ensemble/<site>_H<H>_L<L>_P<patch>_<arch>_v2_M<members>/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from solar_uq import paths, zoo
from solar_uq.metrics import skill_score
from solar_uq.provenance import provenance
from solar_uq.run_select import REPORT_SEEDS
from solar_uq.train_sgld import _ensemble_metrics


def main() -> None:
    p = argparse.ArgumentParser(description="Deep-ensemble epistemic UQ from seed checkpoints")
    p.add_argument("--arch", required=True, choices=list(zoo.ARCHS))
    p.add_argument("--site", default="uniandes", choices=["uniandes", "elpaso"])
    p.add_argument("--hours_ahead", type=int, default=6, choices=[1, 3, 6])
    p.add_argument("--patch", type=int, default=16)
    p.add_argument("--k_neighbors", type=int, default=8, help="convgraph only")
    p.add_argument("--seeds", type=int, nargs="+", default=list(REPORT_SEEDS))
    p.add_argument("--day_threshold", type=float, default=20.0)
    p.add_argument("--runs_root", default=None, help="default runs/<arch>_deep_ensemble")
    args = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = sorted(args.seeds)
    print(f"\nDEEP ENSEMBLE | {args.arch} {args.site} h{args.hours_ahead} seeds {seeds} dev={dev}")

    P = zoo.member_test_predictions(args.arch, args.site, args.hours_ahead, seeds, args.patch,
                                    args.k_neighbors, args.day_threshold, dev)
    preds = np.stack([P["mu"][s] for s in seeds])
    base = P["persistence_test"]
    et = _ensemble_metrics(P["y"], preds, args.day_threshold)
    et["skill_vs_persistence"] = skill_score(et["rmse"], base["rmse"])
    et["skill_day_vs_persistence"] = skill_score(et["rmse_day"], base["rmse_day"])
    print(f"  RMSE_day={et['rmse_day']:.2f}  skill_day={et['skill_day_vs_persistence']:.3f}  "
          f"sigma_epi_day={et.get('ensemble_std_day_mean', float('nan')):.2f}  "
          f"cov_day90={et.get('coverage_day_90', float('nan')):.2f}")

    H, L = int(round(args.hours_ahead * 6)), P["L"]
    root = Path(args.runs_root) if args.runs_root else paths.RUNS / f"{args.arch}_deep_ensemble"
    run_dir = root / f"{args.site}_H{H}_L{L}_P{args.patch}_{args.arch}_v2_M{len(seeds)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    json.dump({
        "provenance": provenance(), "run_name": run_dir.name, "method": "deep_ensemble", "arch": args.arch,
        "site": args.site, "optuna_version": "v2", "day_threshold": args.day_threshold,
        "temporal": {"history_steps_L": L, "horizon_steps_H": H, "horizon_hours": float(args.hours_ahead)},
        "ensemble": {"n_members": len(seeds), "seeds": seeds,
                     "member_ckpts": [paths.rel(P["cells"][s]["ckpt"]) for s in seeds]},
        "baselines": {"persistence_test": base},
        "best_model": {"inference_method": "deep_ensemble_mean", "final_test": et},
    }, open(run_dir / "summary.json", "w", encoding="utf-8"), indent=2, default=str)
    np.savez_compressed(run_dir / "per_sample.npz", y=P["y"], preds=preds, seeds=np.array(seeds))
    print(f"Saved -> {run_dir}")


if __name__ == "__main__":
    main()
