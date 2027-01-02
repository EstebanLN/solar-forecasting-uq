#!/usr/bin/env python
"""Would a larger deep ensemble have a more useful epistemic term?

    python scripts/analysis/ensemble_size.py

Scores, in the cells where scripts/uq/ensemble_members.py has trained nine more members per seed (draws 4 to 12):

  3    the ensemble that is reported
  12   those three and nine new members, each the best of three draws in validation, as the reported ones are
  30   those three and the 27 new draws, without choosing

For each size, two readings. With the centre and the sigma_a of the reported band, only sigma_epi changes: does it mark
the forecasts that fail (solar_uq.paired.epistemic_value)? And as a band of its own, with its own mean and the same
sigma_a: does its CRPS improve? rank_correlation compares the sigma_epi of the reported three with that of the 27 new
draws, which share no network with them: how much of the ranking of three members is noise.

Output: results/ensemble_size.csv, one row per network, cell and size.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from solar_uq import paths
from solar_uq.intervals import band_crps
from solar_uq.metrics import DAY_GHI, metrics_from_arrays
from solar_uq.paired import epistemic_value
from solar_uq.run_select import HOURS, REPORT_SEEDS, SITES, derived_runs, model_forecasts, reference_forecasts
from solar_uq.zoo import ARCHS

NEW_DRAWS = range(4, 13)


def new_members(arch: str, site: str, hours: int) -> dict[tuple[int, int], dict] | None:
    """{(seed, draw): run} of the 27 new draws of a cell, or None while one is missing."""
    runs = {(s, r["draw"]): r for s in REPORT_SEEDS for r in derived_runs(f"{arch}_ensemble_members", site, hours, s)}
    wanted = [(s, d) for s in REPORT_SEEDS for d in NEW_DRAWS]
    return {k: runs[k] for k in wanted} if all(k in runs for k in wanted) else None


def chosen(runs: dict[tuple[int, int], dict]) -> list[tuple[int, int]]:
    """The best draw in validation of each three in a row, as tune.py keeps one of its three."""
    threes = [[(s, d) for d in NEW_DRAWS[i:i + 3]] for s in REPORT_SEEDS for i in range(0, len(NEW_DRAWS), 3)]
    return [min(three, key=lambda k: runs[k]["val_rmse_day"]) for three in threes]


def cell_rows(arch: str, site: str, hours: int, runs: dict, rng) -> list[dict]:
    ref = reference_forecasts(site, hours)
    day = (ref["y"] >= DAY_GHI).to_numpy()
    y, origins = ref["y"].to_numpy()[day], ref.index[day]
    reported = model_forecasts(arch, site, hours)[list(REPORT_SEEDS)].to_numpy().T[:, day].astype(float)
    new = {k: np.load(r["run_dir"] / "test_pred.npz")["yhat"][day].astype(float) for k, r in runs.items()}
    sigma_a = np.load(derived_runs(f"{arch}_combined_uq", site, hours)[-1]["run_dir"] / "test_pred.npz")["sigma_a"][day].astype(float)
    every = np.stack(list(new.values()))
    ensembles = {3: reported, 12: np.vstack([reported, [new[k] for k in chosen(runs)]]), 30: np.vstack([reported, every])}
    rank_correlation = pd.Series(reported.std(0)).corr(pd.Series(every.std(0)), method="spearman")
    rows = []
    for size, members in ensembles.items():
        mu, sigma_epi = members.mean(0), members.std(0)
        rows.append(dict(arch=arch, site=site, hours_ahead=hours, members=size, sigma_epi_day_mean=sigma_epi.mean(),
                         rank_correlation=rank_correlation,
                         **epistemic_value(y, reported.mean(0), sigma_epi, sigma_a, origins, rng),
                         rmse_day_own_mean=metrics_from_arrays(y, mu)["rmse_day"],
                         crps_day_own_band=band_crps(y, mu, np.hypot(sigma_epi, sigma_a)).mean()))
    return rows


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    rows, rng = [], np.random.default_rng(20270102)
    for arch in ARCHS:
        for site in SITES:
            for hours in HOURS:
                if runs := new_members(arch, site, hours):
                    rows += cell_rows(arch, site, hours, runs, rng)
    table = pd.DataFrame(rows)
    paths.RESULTS.mkdir(exist_ok=True)
    table.to_csv(paths.RESULTS / "ensemble_size.csv", index=False, float_format="%.6f")
    print(table.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
