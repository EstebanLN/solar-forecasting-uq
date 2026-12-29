#!/usr/bin/env python
"""SARIMA benchmark on hourly GHI, evaluated by rolling origin.

    python scripts/baselines/sarima.py --site elpaso

The candidate orders (solar_uq.baselines.sarima.CANDIDATES) are fitted by maximum likelihood on the GHI of
the training period sampled at each full hour; a daily season of 144 steps at the native 10-minute
resolution cannot be estimated. With its parameters fixed, the Kalman filter then advances one hourly
observation at a time, and at every on-the-hour origin of the manifests it issues the forecasts of the three
horizons from what it has seen up to and including that origin. GHI that was not measured is a missing
observation. Forecasts are clipped at zero.

As for the networks, the order is the one with the lowest validation RMSE_day, here averaged over the three
horizons because one model forecasts them all. Only that one forecasts the test period.

SARIMA therefore covers only the on-the-hour origins; scripts/analysis/results_table.py compares it with
every other model on exactly those samples.

Output: runs/sarima/<site>/ with summary.json and forecasts.parquet (index: origin in UTC; columns "1",
"3", "6": the forecast that many hours ahead, W/m2).
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from solar_uq import paths
from solar_uq.baselines.sarima import CANDIDATES, fit_train, hourly_on_the_hour, rolling_forecasts
from solar_uq.ground import ground_record
from solar_uq.metrics import metrics_from_arrays
from solar_uq.provenance import provenance, save_json
from solar_uq.run_select import HOURS, SITES


def targets(site: str, split: str) -> dict[int, pd.Series]:
    """{hours: measured GHI at the horizon, indexed by origin} of a split."""
    mans = {h: pd.read_parquet(paths.manifest_dir(site, h) / f"manifest_{split}.parquet", columns=["t_label", "y"]) for h in HOURS}
    return {h: pd.Series(m["y"].to_numpy(float), pd.DatetimeIndex(pd.to_datetime(m["t_label"], utc=True))).sort_index()
            for h, m in mans.items()}


def on_the_hour(y: dict[int, pd.Series]) -> pd.DatetimeIndex:
    """The full-hour origins of a split, all horizons together."""
    origins = pd.DatetimeIndex(np.unique(np.concatenate([s.index.to_numpy() for s in y.values()])), tz="UTC")
    return origins[origins.minute == 0]


def forecast_table(fit, ghi: pd.Series, origins: pd.DatetimeIndex) -> pd.DataFrame:
    issued = rolling_forecasts(fit, ghi, origins, max(HOURS))
    return pd.DataFrame({str(h): [float(f.loc[t + pd.Timedelta(hours=h)]) for t, f in issued.items()] for h in HOURS},
                        index=pd.DatetimeIndex(list(issued), name="t"))


def try_order(window: pd.Series, ghi: pd.Series, y_val: dict[int, pd.Series], candidate: tuple) -> dict:
    """Fit one candidate on the training window and score it on the validation split."""
    t0, (order, seasonal) = time.time(), candidate
    fit = fit_train(window.copy(), order, seasonal)
    table = forecast_table(fit, ghi, on_the_hour(y_val))
    rmse = {}
    for h, y in y_val.items():
        y = y[y.index.minute == 0]
        rmse[str(h)] = metrics_from_arrays(y.to_numpy(), table.loc[y.index, str(h)].to_numpy())["rmse_day"]
    out = dict(order=order, seasonal_order=seasonal, converged=bool(fit.mle_retvals["converged"]), log_likelihood=float(fit.llf),
               aic=float(fit.aic), val_rmse_day=rmse, val_rmse_day_mean=float(np.mean(list(rmse.values()))),
               parameters=fit.params.to_dict())
    print(f"SARIMA{order}{seasonal}: validation RMSE_day {out['val_rmse_day_mean']:.2f} "
          f"({' / '.join(f'{v:.1f}' for v in rmse.values())}), converged {out['converged']}, {time.time() - t0:.0f} s", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--site", required=True, choices=SITES)
    p.add_argument("--workers", type=int, default=3, help="candidates fitted at once")
    a = p.parse_args()

    ground = ground_record(a.site)
    ghi = hourly_on_the_hour(ground["ghi"].where(ground["measured"]))
    y_train, y_val, y_test = (targets(a.site, split) for split in ("train", "val", "test"))
    window = ghi.loc[min(s.index[0] for s in y_train.values()).floor("1h"):max(s.index[-1] for s in y_train.values()).floor("1h")]
    print(f"{a.site}: {len(window):,} hours of training ({int(window.isna().sum()):,} missing)", flush=True)

    with ProcessPoolExecutor(a.workers) as ex:
        tried = list(ex.map(partial(try_order, window, ghi, y_val), CANDIDATES))
    best = min((c for c in tried if c["converged"]), key=lambda c: c["val_rmse_day_mean"])
    print(f"chosen: SARIMA{best['order']}{best['seasonal_order']}", flush=True)

    fit = fit_train(window.copy(), best["order"], best["seasonal_order"], params=list(best["parameters"].values()))
    table = forecast_table(fit, ghi, on_the_hour(y_test))
    out = paths.RUNS / "sarima" / a.site
    out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / "forecasts.parquet")
    save_json(out / "summary.json", dict(
        provenance=provenance(), method="sarima", site=a.site, **best, candidates=tried,
        train=[str(window.index[0]), str(window.index[-1])], n_origins=len(table)))
    print(f"{len(table):,} test origins, saved to {paths.rel(out)}")


if __name__ == "__main__":
    main()
