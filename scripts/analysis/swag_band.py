#!/usr/bin/env python
"""Score the MultiSWAG band alone and combined with the ensemble's aleatoric sigma, next to the deep ensemble.

The mixture is rebuilt from the test predictions of the three SWAG runs named in the MultiSWAG summary
(mu = mean of the members' means, sigma^2 = mean member variance + variance of the means), and must
reproduce the sigma that summary reports. Its sigma is epistemic, so the combined band adds the sigma_a of
the variance networks of the same cell, sqrt(sigma_swag^2 + sigma_a^2), exactly as scripts/uq/combined_uq.py
does for the three-member ensemble; both bands are scored on the same daytime test samples, which is
checked through y. Writes band.json in every MultiSWAG directory.

    python scripts/analysis/swag_band.py runs/*_swag/multi_*_M3_*
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from solar_uq import paths
from solar_uq.intervals import band_scores
from solar_uq.provenance import provenance


def mixture(members):
    P = [np.load(d / "test_pred.npz") for d in members]
    y = P[0]["y"].astype(np.float64)
    if any(not np.allclose(p["y"], y, atol=1e-2) for p in P):
        raise SystemExit(f"members of {members[0].parent} do not hold the same test samples")
    mus = np.stack([p["mu"] for p in P]).astype(np.float64)
    sig = np.stack([p["sigma"] for p in P]).astype(np.float64)
    return y, mus.mean(0), np.sqrt((sig ** 2).mean(0) + mus.var(0))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("multi_dirs", nargs="+", type=Path)
    args = p.parse_args()

    rows = []
    for md in args.multi_dirs:
        s = json.loads((md / "summary.json").read_text())
        arch, site, h = s["arch"], s["site"], s["hours_ahead"]
        members = [md.parent / m for m in s["members"]]
        y, mu, sigma = mixture(members)
        thr = s["final_test"]["day_threshold"]
        day = y >= thr
        if not np.isclose(sigma[day].mean(), s["final_test"]["sigma_day_mean"], rtol=1e-4):
            raise SystemExit(f"{md}: the rebuilt mixture does not reproduce the summary's sigma")
        comb = next(iter(sorted((paths.RUNS / f"{arch}_combined_uq").glob(
            f"{site}_H{h * 6}_*_{arch}_v2_M3/per_sample.npz"))), None)
        if comb is None:
            print(f"-- {md.name} ({arch}): no M3 combined band yet, skipped")
            continue
        e = np.load(comb)
        if e["y"].shape != y.shape or not np.allclose(e["y"], y, atol=1e-2):
            raise SystemExit(f"{comb} and {md} do not hold the same test samples")
        if not np.array_equal(day, e["day"].astype(bool)):
            raise SystemExit(f"{comb} uses another daytime threshold")
        out = {"run": paths.rel(md), "ensemble": paths.rel(comb), "arch": arch, "site": site, "hours_ahead": h,
               "swa_lr": s["protocol"]["swa_lr"], "members": s["members"], "n_day_test": int(day.sum()),
               "multiswag": band_scores(y, mu, sigma, e["sigma_a"], day, thr),
               "ensemble_M3": band_scores(y, e["mu"], e["sigma_epi"], e["sigma_a"], day, thr),
               "provenance": provenance()}
        (md / "band.json").write_text(json.dumps(out, indent=2))
        rows.append(out)

    print(f"{'cell':26s} {'band':9s} {'RMSE':>6s} {'s_epi':>6s} {'cov90e':>6s} {'cov80c':>6s} {'cov90c':>6s} "
          f"{'cov95c':>6s} {'CRPSc':>6s} {'dIS':>6s} {'r':>5s}")
    for o in rows:
        for lab in ("multiswag", "ensemble_M3"):
            r = o[lab]
            print(f"{o['arch'] + ' ' + o['site'] + ' ' + str(o['hours_ahead']) + 'h':26s} {lab[:9]:9s} "
                  f"{r['rmse_day']:6.1f} {r['sigma_epi_day_mean']:6.1f} {r['coverage_day_epistemic']['90']:6.3f} "
                  f"{r['coverage_day_combined']['80']:6.3f} {r['coverage_day_combined']['90']:6.3f} "
                  f"{r['coverage_day_combined']['95']:6.3f} {r['crps_day_combined']:6.1f} "
                  f"{r['interval_score_skill_vs_constant']:+6.3f} {r['corr_sigma_vs_abs_error']:5.2f}")


if __name__ == "__main__":
    main()
