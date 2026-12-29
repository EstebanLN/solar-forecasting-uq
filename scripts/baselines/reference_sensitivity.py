#!/usr/bin/env python
"""How much the clear-sky model and the rule for failing sensors weigh on the reference forecasts.

    python scripts/baselines/reference_sensitivity.py

Test RMSE_day of persistence and CLIPER in every cell, as reported and after one change at a time:

  scaled_sky       the clear-sky GHI multiplied by 1.15 at every time. CLIPER divides by it and multiplies
                   by it again, so a constant bias can only act through the CLEAR_MIN and K_MAX limits
  monthly_sky      the clear-sky GHI corrected by calendar month with the 90th percentile of the index in
                   training: what a bias that changes along the year costs
  erratic_kept     the test samples that the rule for erratic days leaves out are scored too; the parameters
                   of CLIPER stay as reported

It also prints the median clear-sky index of the hours without clouds, which is 1 for an unbiased model.
Output: results/reference_sensitivity.csv.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from solar_uq import paths
from solar_uq.baselines.reference import ReferenceForecaster
from solar_uq.clearsky import unmeasured_reasons
from solar_uq.data import FrameStore
from solar_uq.ground import STEP, ground_record
from solar_uq.metrics import DAY_GHI, metrics_from_arrays
from solar_uq.run_select import HOURS, SITES

SCALE = 1.15
HIGH_SUN = 300.0        # W/m2 of clear-sky GHI: the index is read under a high sun only
CLEAR_LEVEL, CLEAR_STD = 0.7, 0.015      # an hour without clouds: a high index that hardly moves


def period(index: pd.DatetimeIndex, dates: list[str]) -> np.ndarray:
    start, end = (pd.Timestamp(d, tz="UTC") for d in dates)
    return (index >= start) & (index < end)


def monthly_factor(k: pd.Series, train: np.ndarray) -> pd.Series:
    by_month = k[train].groupby(k.index[train].month).quantile(0.9)
    return pd.Series(by_month.reindex(k.index.month).to_numpy(), k.index)


def samples(usable: pd.Series, imaged: pd.Series, hours: int, steps: int) -> pd.DatetimeIndex:
    """Origins with a whole usable history and a usable target, as scripts/data/build_manifests.py takes them."""
    history = (usable & imaged).astype(int).rolling(steps).sum() == steps
    return usable.index[history & usable.shift(-hours * (pd.Timedelta(hours=1) // STEP), fill_value=False)]


def site_rows(site: str) -> list[dict]:
    g, rows = ground_record(site), []
    meta = json.loads((paths.manifest_dir(site, 1) / "dataset_meta.json").read_text())
    train, test = (period(g.index, meta["splits"][s]) for s in ("train", "test"))
    k = (g["ghi"] / g["clear_sky"]).where(g["measured"] & (g["clear_sky"] > HIGH_SUN))
    cloudless = k[(k.rolling(7, center=True).std() < CLEAR_STD) & (k > CLEAR_LEVEL)]
    print(f"{site}: clear-sky index without clouds, median {cloudless.median():.2f} "
          f"(train {cloudless[train[k.index.get_indexer(cloudless.index)]].median():.2f}, "
          f"test {cloudless[test[k.index.get_indexer(cloudless.index)]].median():.2f}, n = {len(cloudless):,})")

    skies = {"reported": g["clear_sky"], "scaled_sky": SCALE * g["clear_sky"],
             "monthly_sky": g["clear_sky"] * monthly_factor(k, train)}
    all_but_erratic = ~unmeasured_reasons(g["ghi"], g["clear_sky"]).drop(columns="erratic").any(axis=1)
    imaged = pd.Series(g.index.isin(FrameStore(paths.patch_dir(site)).timestamps()), g.index)

    for hours in HOURS:
        t = {s: pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(paths.manifest_dir(site, hours) / f"manifest_{s}.parquet",
                                                                columns=["t_label"])["t_label"], utc=True)) for s in ("train", "test")}
        if not samples(g["measured"][test], imaged[test], hours, meta["history_steps"]).equals(t["test"].as_unit(g.index.unit)):
            raise SystemExit(f"{site} h{hours}: the samples built here are not those of the manifest")
        wider = samples(all_but_erratic[test], imaged[test], hours, meta["history_steps"])
        for case, sky, origins in (*((c, s, t["test"]) for c, s in skies.items()), ("erratic_kept", g["clear_sky"], wider)):
            forecast = ReferenceForecaster(g["ghi"], sky, ~g["measured"], hours).fit(t["train"]).point(origins)
            y = g["ghi"].reindex(origins + pd.Timedelta(hours=hours)).to_numpy()
            rows.append(dict(site=site, hours_ahead=hours, case=case, n_day=int((y >= DAY_GHI).sum()),
                             **{f"rmse_day_{m}": metrics_from_arrays(y, forecast[m])["rmse_day"] for m in ("persistence", "cliper")}))
    return rows


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    table = pd.DataFrame([row for site in SITES for row in site_rows(site)])
    paths.RESULTS.mkdir(exist_ok=True)
    table.to_csv(paths.RESULTS / "reference_sensitivity.csv", index=False, float_format="%.4f")
    print(table.pivot(index="case", columns=["site", "hours_ahead"], values=["n_day", "rmse_day_persistence", "rmse_day_cliper"])
          .stack(0, future_stack=True).round(1).to_string())


if __name__ == "__main__":
    main()
