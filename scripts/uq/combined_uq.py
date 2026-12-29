#!/usr/bin/env python
"""
Combine epistemic and aleatoric uncertainty into one band.

The epistemic part is the deep ensemble of the three canonical members and the aleatoric part
their variance networks:

    mu(x)        = mean over the deep-ensemble members
    sigma_epi(x) = std  over the deep-ensemble members
    sigma_a(x)   = variance network (Gamma mean, sqrt)
    sigma_tot(x) = sqrt(sigma_a^2 + sigma_epi^2)

and reports coverage for each of the three bands so the decomposition is
explicit.

Usage (any architecture in solar_uq.zoo):
    .venv/bin/python scripts/uq/combined_uq.py --arch fusion_resnet --site uniandes --hours_ahead 6
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from solar_uq import paths, zoo
from solar_uq.metrics import metrics_from_arrays, skill_score
from solar_uq.intervals import coverage, sharpness
from solar_uq.provenance import provenance, save_json
from solar_uq.run_select import REPORT_SEEDS, variance_run
from solar_uq.variance_net import aleatoric_variance, gamma_params, make_variance_model


def main():
    p = argparse.ArgumentParser(description="Combined aleatoric + epistemic predictive band")
    p.add_argument("--arch", required=True, choices=list(zoo.ARCHS))
    p.add_argument("--site", default="uniandes", choices=["uniandes", "elpaso"])
    p.add_argument("--hours_ahead", type=int, default=6, choices=[1, 3, 6])
    p.add_argument("--patch", type=int, default=16)
    p.add_argument("--k_neighbors", type=int, default=8, help="convgraph only")
    p.add_argument("--day_threshold", type=float, default=20.0)
    p.add_argument("--seeds", type=int, nargs="+", default=list(REPORT_SEEDS),
                   help="ensemble members (default: the three seeds every reported number uses)")
    args = p.parse_args()

    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = sorted(args.seeds)
    if len(seeds) < 2:
        raise SystemExit("Need >= 2 ensemble members")
    print(f"\nCOMBINED UQ | {args.arch} {args.site} h{args.hours_ahead} seeds {seeds} dev={DEV}")

    variance = {}

    def variance_head(seed, cell, D):
        run = variance[seed] = variance_run(args.arch, args.site, args.hours_ahead, seed)
        if run is None:
            raise SystemExit(f"NO_VARIANCE {args.arch} {args.site} h{args.hours_ahead} s{seed}: no variance network "
                             f"fitted on {cell['run_dir'].name}; train it with scripts/uq/variance_net.py")
        vm = make_variance_model(zoo.build_model(args.arch, cell["best_params"], args.patch, D["L"],
                                                 D["d_tab"], args.k_neighbors))
        zoo.load_state(vm, run["run_dir"] / "best_variance_model.pt")
        print(f"  seed {seed}: mean {cell['run_dir'].name} | variance {run['run_dir'].name}")
        return vm.to(DEV).eval()

    P = zoo.member_test_predictions(args.arch, args.site, args.hours_ahead, seeds, args.patch,
                                    args.k_neighbors, args.day_threshold, DEV, heads=variance_head)
    y_true, base, L = P["y"], P["persistence_test"], P["L"]
    preds = np.stack([P["mu"][s] for s in seeds])
    mu, sigma_epi = preds.mean(0), preds.std(0)
    std = float(P["normalizer"].std)
    sig_a = [(std * torch.sqrt(aleatoric_variance(*gamma_params(P["raw"][s])))).numpy() for s in seeds]
    # Law of total variance over an equal-weight mixture of the members: mean of their variances.
    sigma_a = np.sqrt(np.mean(np.square(sig_a), axis=0))
    H = args.hours_ahead * 6

    sigma_tot = np.sqrt(sigma_a ** 2 + sigma_epi ** 2)
    day = y_true >= args.day_threshold
    pt = metrics_from_arrays(y_true, mu, day_threshold=args.day_threshold)

    cov_e = coverage(y_true, mu, sigma_epi, day)
    cov_a = coverage(y_true, mu, sigma_a, day)
    cov_t = coverage(y_true, mu, sigma_tot, day)

    print(f"\n  RMSE_day={pt['rmse_day']:.1f}  skill_day={skill_score(pt['rmse_day'], base['rmse_day']):.3f}")
    print(f"  mean sd (daytime):  sigma_epi={sigma_epi[day].mean():.1f}  "
          f"sigma_a={sigma_a[day].mean():.1f}  sigma_tot={sigma_tot[day].mean():.1f}")
    print(f"\n  {'band':12s} {'cov80':>7s} {'cov90':>7s} {'cov95':>7s}")
    for name, c in (("epistemic", cov_e), ("aleatoric", cov_a), ("COMBINED", cov_t)):
        print(f"  {name:12s} {c['80']:7.3f} {c['90']:7.3f} {c['95']:7.3f}")

    sharp = sharpness(y_true, mu, sigma_tot, day, "90")
    print("\n  sharpness at 90% (combined band)")
    print(f"    interval score   model={sharp['interval_score_model']:.1f}  "
          f"constant width={sharp['interval_score_constant_width']:.1f}  "
          f"skill={sharp['interval_score_skill_vs_constant']:+.3f}")
    print(f"    width            mean={sharp['mean_width']:.1f}  cv={sharp['width_cv']:.3f}  "
          f"(flat band would be {sharp['constant_width']:.1f})")
    print(f"    corr(sigma,|err|)={sharp['corr_sigma_vs_abs_error']:+.3f}  "
          f"ceiling={sharp['corr_ceiling_if_perfectly_specified']:.3f}  "
          f"({sharp['corr_fraction_of_ceiling']:.0%} of achievable)")

    run_dir = paths.RUNS / f"{args.arch}_combined_uq" / f"{args.site}_H{H}_L{L}_P{args.patch}_M{len(seeds)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run_dir / "test_pred.npz", y=y_true, mu=mu, sigma_a=sigma_a, sigma_epi=sigma_epi, day=day)
    save_json(run_dir / "summary.json", {
        "provenance": provenance(),
        "method": "combined_uq", "arch": args.arch, "site": args.site, "hours_ahead": args.hours_ahead,
        "source_runs": {s: P["cells"][s]["run_dir"].name for s in seeds},
        "variance_runs": {s: r["run_dir"].name for s, r in variance.items()},
        "baselines": {"persistence_test": base},
        "final_test": {**pt,
                       "skill_day_vs_persistence": skill_score(pt["rmse_day"], base["rmse_day"]),
                       "sigma_epi_day_mean": float(sigma_epi[day].mean()),
                       "sigma_a_day_mean": float(sigma_a[day].mean()),
                       "sigma_tot_day_mean": float(sigma_tot[day].mean()),
                       "coverage_day_epistemic": cov_e,
                       "coverage_day_aleatoric": cov_a,
                       "coverage_day_combined": cov_t,
                       "sharpness_day_combined": sharp},
    })
    print(f"\nSaved -> {run_dir}")


if __name__ == "__main__":
    main()
