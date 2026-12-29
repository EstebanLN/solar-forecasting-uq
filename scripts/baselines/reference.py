#!/usr/bin/env python
"""Reference forecasts of every cell, fitted on its training split (solar_uq.baselines.reference).

They are what the networks and their bands are measured against, so they are computed once, on the very
samples of the test manifest, and every table reads them from here:

  point          persistence, smart persistence, climatology and climatology-persistence (CLIPER)
  probabilistic  complete-history persistence ensemble (CH-PeEn) and dressed CLIPER

    python scripts/baselines/reference.py

Output: runs/reference/<site>_h<hours>/ with summary.json and test_pred.npz: t, y, one array per point
forecast, and <name>_lo90, <name>_hi90, <name>_crps per sample for each probabilistic one (W/m2).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from solar_uq import paths
from solar_uq.baselines.reference import LEVELS, ReferenceForecaster
from solar_uq.ground import ground_record
from solar_uq.intervals import quantile_crps
from solar_uq.metrics import metrics_from_arrays
from solar_uq.provenance import provenance, save_json
from solar_uq.run_select import HOURS, SITES


def score_cell(site: str, hours: int) -> None:
    man = {k: pd.read_parquet(paths.manifest_dir(site, hours) / f"manifest_{k}.parquet") for k in ("train", "test")}
    if paths.REHEARSAL:
        man["test"] = paths.rehearsal_draw("test", man["test"])
    t = {k: pd.DatetimeIndex(pd.to_datetime(m["t_label"], utc=True)) for k, m in man.items()}
    ground = ground_record(site)
    ref = ReferenceForecaster(ground["ghi"], ground["clear_sky"], ~ground["measured"], hours).fit(t["train"])
    y = man["test"]["y"].to_numpy(float)
    point, arrays = ref.point(t["test"]), {}
    for name, q in ref.quantiles(t["test"]).items():
        lo, hi = (np.array([np.interp(p, LEVELS, row) for row in q]) for p in (0.05, 0.95))
        arrays |= {f"{name}_lo90": lo, f"{name}_hi90": hi, f"{name}_crps": quantile_crps(y, q)}
    out = paths.RUNS / "reference" / f"{site}_h{hours}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "test_pred.npz", t=t["test"].tz_localize(None).to_numpy(), y=y, **point, **arrays)
    scores = {name: metrics_from_arrays(y, p) for name, p in point.items()}
    save_json(out / "summary.json", dict(
        provenance=provenance(), method="reference", site=site, hours_ahead=hours, cliper_alpha=ref.alpha, mean_k=ref.mean_k,
        n_train=len(t["train"]), final_test=scores))
    print(f"{site} h{hours}: alpha={ref.alpha:.3f} mean k={ref.mean_k:.3f} | RMSE_day "
          + " ".join(f"{k}={m['rmse_day']:.1f}" for k, m in scores.items()), flush=True)


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    for site in SITES:
        for hours in HOURS:
            score_cell(site, hours)


if __name__ == "__main__":
    main()
