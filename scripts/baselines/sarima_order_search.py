#!/usr/bin/env python
"""Shortlist of SARIMA orders for the GHI sampled at each full hour, by AIC on the training split.

    python scripts/baselines/sarima_order_search.py --workers 8

Fits SARIMA(p,1,q)(P,1,Q)[24] with p, q in 0..3 and P, Q in 0..1 (60 orders) on the last 18 months of training
of each site. The AIC only shortens the list: with the gaps of El Paso many estimations do not converge, and
the likelihoods of those are not comparable. An order is kept if it converges at both sites, and orders are
ranked by their distance to the lowest AIC at the site where that distance is larger. The first six are
solar_uq.baselines.sarima.CANDIDATES, among which scripts/baselines/sarima.py chooses on validation.

Output: results/sarima_orders.csv.
"""
from __future__ import annotations

import argparse
import itertools
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from solar_uq import paths
from solar_uq.baselines.sarima import hourly_on_the_hour
from solar_uq.ground import ground_record
from solar_uq.run_select import SITES

HOURS_USED = 18 * 30 * 24
ORDERS = [((p, 1, q), (P, 1, Q, 24)) for p, q, P, Q in itertools.product(range(4), range(4), range(2), range(2)) if p or q]


def fit(site: str, order: tuple, seasonal: tuple) -> dict:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    t0, ground = time.time(), ground_record(site)
    ghi = hourly_on_the_hour(ground["ghi"].where(ground["measured"]))
    t = pd.to_datetime(pd.read_parquet(paths.manifest_dir(site, 1) / "manifest_train.parquet")["t_label"], utc=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = SARIMAX(ghi.loc[t.min():t.max()].iloc[-HOURS_USED:], order=order, seasonal_order=seasonal, enforce_stationarity=False,
                    enforce_invertibility=False).fit(disp=False, maxiter=150, low_memory=True)
    print(f"{site} SARIMA{order}{seasonal}: AIC {r.aic:.1f}, converged {r.mle_retvals['converged']}, {time.time() - t0:.0f} s", flush=True)
    return dict(site=site, order=str(order), seasonal=str(seasonal), aic=r.aic, bic=r.bic, converged=r.mle_retvals["converged"])


def shortlist(fits: pd.DataFrame) -> pd.DataFrame:
    """Orders that converge at every site, by their largest distance to the lowest AIC."""
    good = fits[fits["converged"]].pivot(index=["order", "seasonal"], columns="site", values="aic").dropna()
    return (good - good.min()).assign(worst=lambda d: d.max(axis=1)).sort_values("worst")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    jobs = [(site, *o) for site in SITES for o in ORDERS]
    with ProcessPoolExecutor(a.workers) as ex:
        fits = pd.DataFrame(ex.map(fit, *zip(*jobs)))
    paths.RESULTS.mkdir(exist_ok=True)
    fits.to_csv(paths.RESULTS / "sarima_orders.csv", index=False)
    print(shortlist(fits).head(10).round(1).to_string())


if __name__ == "__main__":
    main()
