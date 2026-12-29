"""SARIMA reference forecaster: hourly series, one fit on train, rolling-origin forecasts.

Used by scripts/baselines/sarima.py (the benchmark) and sarima_order_search.py.

Parameters are estimated ONCE on the training window and never re-estimated; the
Kalman filter state is then advanced one hourly observation at a time, so the forecast
issued at origin t sees observations up to and including t, never later.
"""
from __future__ import annotations

import time
import warnings

import pandas as pd

# The orders scripts/baselines/sarima.py chooses from: of the 60 fitted by sarima_order_search.py, those whose
# estimation converges at both sites, by the distance to the lowest AIC at the site where it is larger.
CANDIDATES = [((3, 1, 1), (1, 1, 1, 24)), ((1, 1, 2), (1, 1, 1, 24)), ((2, 1, 1), (1, 1, 1, 24)),
              ((3, 1, 1), (0, 1, 1, 24)), ((2, 1, 1), (0, 1, 1, 24)), ((1, 1, 1), (1, 1, 1, 24))]


def hourly_on_the_hour(ghi: pd.Series) -> pd.Series:
    """The 10-min GHI sampled AT each full hour, on a regular hourly index.

    Causal (the value at t is known at origin t) and the very quantity the manifests
    score. Missing hours stay NaN, which the Kalman filter treats as missing
    observations, so ``.extend()`` advances exactly one hour per value.

    Do not use ``resample("1h").mean()``: it labels the mean of [t, t+50 min] as t and
    leaks the future into every forecast origin (found 2026-11-30).
    """
    return ghi.reindex(pd.date_range(ghi.index.min().ceil("1h"), ghi.index.max(), freq="1h"))


def fit_train(ghi_train: pd.Series, order: tuple, seasonal: tuple, params=None):
    """SARIMAX on the hourly GHI training series, estimated by maximum likelihood unless ``params`` are given."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(ghi_train, order=order, seasonal_order=seasonal,
                        enforce_stationarity=False, enforce_invertibility=False)
        return model.fit(disp=False, maxiter=200) if params is None else model.filter(params)


def rolling_forecasts(result_train, ghi_hourly: pd.Series, origins: pd.DatetimeIndex,
                      max_h: int) -> dict[pd.Timestamp, pd.Series]:
    """h-step-ahead forecasts from each origin with parameters fixed at the training fit.

    Args:
        result_train: fitted SARIMAXResults on the training slice.
        ghi_hourly:   full regular hourly series (NaN = missing), from the start of
                      training through at least the last origin.
        origins:      on-the-hour forecast origins. The forecast issued at t uses
                      observations up to and INCLUDING t.
        max_h:        longest horizon needed, in hours.

    Returns:
        {origin: forecast Series of length max_h, indexed t+1h ... t+max_h, clipped at 0}.
    """
    origins = pd.DatetimeIndex(origins).sort_values()
    first_origin, last_origin = origins[0], origins[-1]
    origin_set = set(origins)
    train_end = result_train.model.data.dates[-1]

    # Advance the filter through the gap (validation period etc.) in one call.
    res = result_train
    gap = ghi_hourly.loc[train_end + pd.Timedelta(hours=1): first_origin - pd.Timedelta(hours=1)]
    if len(gap) > 0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = res.extend(gap)

    fc_by_origin: dict[pd.Timestamp, pd.Series] = {}
    t0 = time.time()
    hours = ghi_hourly.loc[first_origin:last_origin].index
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, t in enumerate(hours):
            res = res.extend(ghi_hourly.loc[[t]])        # NaN handled as missing
            if t in origin_set:
                fc = res.forecast(steps=max_h)
                if not isinstance(fc.index, pd.DatetimeIndex):
                    fc.index = pd.date_range(t + pd.Timedelta(hours=1), periods=max_h,
                                             freq="1h", tz=t.tz)
                fc_by_origin[t] = fc.clip(lower=0.0)
            if (i + 1) % 500 == 0:
                print(f"    rolling: {i+1}/{len(hours)} hours "
                      f"({len(fc_by_origin)} origins done, {time.time()-t0:.0f}s)", flush=True)

    print(f"  Rolling forecasts: {len(fc_by_origin)} origins in {time.time()-t0:.0f}s")
    return fc_by_origin
