#!/usr/bin/env python
"""Score the predictive band of SGLD runs saved with --save_predictions, next to the deep ensemble.

The test draws of every chain are pooled: mu is their mean and sigma_epi their standard deviation.
The band is scored on the daytime test samples exactly as scripts/uq/combined_uq.py scores the
three-member ensemble of the same cell: coverage of mu +- z sigma_epi, and of the combined band
sqrt(sigma_epi^2 + sigma_a^2) with the ensemble's aleatoric sigma_a (one variance network per member,
fitted on the residuals of the tuned networks). The two sources must hold the same test samples in the
same order, which is checked through y. Writes band.json in every run directory.

    python scripts/analysis/sgld_band.py runs/sgld_protocol/mlp_*_preds/uniandes_*
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from solar_uq import paths
from solar_uq.intervals import coverage, gaussian_crps, sharpness
from solar_uq.metrics import metrics_from_arrays
from solar_uq.provenance import provenance


def scores(y, mu, sigma_epi, sigma_a, day, thr):
    sigma_tot = np.sqrt(sigma_epi ** 2 + sigma_a ** 2)
    sharp = sharpness(y, mu, sigma_tot, day, "90")
    return {
        "rmse_day": metrics_from_arrays(y, mu, day_threshold=thr)["rmse_day"],
        "sigma_epi_day_mean": float(sigma_epi[day].mean()),
        "sigma_a_day_mean": float(sigma_a[day].mean()),
        "sigma_tot_day_mean": float(sigma_tot[day].mean()),
        "coverage_day_epistemic": coverage(y, mu, sigma_epi, day),
        "coverage_day_combined": coverage(y, mu, sigma_tot, day),
        "crps_day_epistemic": gaussian_crps(y[day], mu[day], sigma_epi[day]),
        "crps_day_combined": gaussian_crps(y[day], mu[day], sigma_tot[day]),
        "interval_score_skill_vs_constant": sharp["interval_score_skill_vs_constant"],
        "corr_sigma_vs_abs_error": sharp["corr_sigma_vs_abs_error"],
        "corr_fraction_of_ceiling": sharp["corr_fraction_of_ceiling"],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--combined", type=Path, default=None,
                   help="per_sample.npz of the ensemble (default: runs/<arch>_combined_uq/<site>_H<H>_*_M3)")
    args = p.parse_args()

    rows = []
    for rd in args.run_dirs:
        s = json.loads((rd / "summary.json").read_text())
        arch, site, H = s["arch"], s["site"], s["temporal"]["horizon_steps_H"]
        chains = []
        for f in sorted(rd.glob("chain_*.npz")):
            d = np.load(f)
            if "test_draws" not in d.files or not bool(d["complete"][0]):
                raise SystemExit(f"{f}: no complete predictive draws (run with --save_predictions)")
            chains.append(d["test_draws"].astype(np.float64))
        draws = np.concatenate(chains)                                    # (n_chains * n_draws, n_test)
        t = np.load(rd / "targets.npz")
        y, thr = t["y_test"].astype(np.float64), float(t["day_threshold"][0])
        comb = args.combined or next(iter(sorted((paths.RUNS / f"{arch}_combined_uq").glob(
            f"{site}_H{H}_*_{arch}_v2_M3/per_sample.npz"))), None)
        if comb is None:
            raise SystemExit(f"no M3 combined band for {arch} {site} H{H}: run scripts/uq/run_variance_grid.sh")
        e = np.load(comb)
        if e["y"].shape != y.shape or not np.allclose(e["y"], y, atol=1e-2):
            raise SystemExit(f"{comb} and {rd} do not hold the same test samples")
        day = y >= thr
        if not np.array_equal(day, e["day"].astype(bool)):
            raise SystemExit(f"{comb} uses another daytime threshold")
        sgld = scores(y, draws.mean(0), draws.std(0), e["sigma_a"], day, thr)
        ens = scores(y, e["mu"], e["sigma_epi"], e["sigma_a"], day, thr)
        out = {"run": paths.rel(rd), "ensemble": paths.rel(comb), "n_draws": int(draws.shape[0]),
               "n_chains": len(chains), "converged": s["diagnostics"]["all_rhat_below_1p1"],
               "pred_rhat_max": s["diagnostics"]["pred_rhat_max"], "n_day_test": int(day.sum()),
               "sgld": sgld, "ensemble_M3": ens, "provenance": provenance()}
        (rd / "band.json").write_text(json.dumps(out, indent=2))
        rows.append((rd.parent.name, out))

    hdr = (f"{'run':34s} {'draws':>5s} {'Rhat':>5s} {'RMSE':>6s} {'s_epi':>6s} {'cov90e':>6s} "
           f"{'cov80c':>6s} {'cov90c':>6s} {'cov95c':>6s} {'CRPSc':>6s} {'dIS':>6s}")
    print(hdr)
    for name, o in rows:
        for lab, r in (("SGLD " + name, o["sgld"]), ("  ensemble M3", o["ensemble_M3"])):
            print(f"{lab[:34]:34s} {o['n_draws'] if lab.startswith('SGLD') else 3:5d} "
                  f"{o['pred_rhat_max'] if lab.startswith('SGLD') else float('nan'):5.2f} "
                  f"{r['rmse_day']:6.1f} {r['sigma_epi_day_mean']:6.1f} {r['coverage_day_epistemic']['90']:6.3f} "
                  f"{r['coverage_day_combined']['80']:6.3f} {r['coverage_day_combined']['90']:6.3f} "
                  f"{r['coverage_day_combined']['95']:6.3f} {r['crps_day_combined']:6.1f} "
                  f"{r['interval_score_skill_vs_constant']:+6.3f}")


if __name__ == "__main__":
    main()
