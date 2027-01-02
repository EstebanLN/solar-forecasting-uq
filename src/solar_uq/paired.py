"""Paired comparison of two forecasts over the same days: circular block bootstrap and Holm's correction.

Days are resampled in blocks of consecutive local days, the same days for every series, so the weather both
forecasts share cancels out and the dependence between neighbouring days is kept.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from solar_uq.intervals import Z, band_crps

BLOCK, RESAMPLES = 5, 10000


def daily_sums(values: np.ndarray, origins: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """((days, series) sums, (days,) number of samples) by local day (UTC-5) of the forecast origin."""
    by_day = pd.DataFrame(values).groupby((origins - pd.Timedelta(hours=5)).floor("D"))
    return by_day.sum().to_numpy(), by_day.size().to_numpy()


def resampled_means(sums: np.ndarray, n: np.ndarray, rng) -> np.ndarray:
    """(RESAMPLES, series) mean of each resample of days."""
    days = len(n)
    starts = rng.integers(0, days, (RESAMPLES, -(-days // BLOCK), 1))
    pick = ((starts + np.arange(BLOCK)) % days).reshape(RESAMPLES, -1)[:, :days]
    return sums[pick].sum(1) / n[pick].sum(1)[:, None]


def interval_and_p(difference: float, draws: np.ndarray) -> dict:
    """95 % interval, and the two-sided p-value of the bootstrap distribution centred at zero."""
    return dict(difference=difference, ci95=np.percentile(draws, [2.5, 97.5]).tolist(),
                p=float((1 + (np.abs(draws - difference) >= abs(difference)).sum()) / (RESAMPLES + 1)))


def holm(tests: list[dict]) -> None:
    """Add p_holm to each test of a family."""
    running = 0.0
    for i, t in enumerate(sorted(tests, key=lambda t: t["p"])):
        running = max(running, min(1.0, (len(tests) - i) * t["p"]))
        t["p_holm"] = running


def epistemic_value(y, mu, sigma_epi, sigma_a, origins: pd.DatetimeIndex, rng) -> dict:
    """Does a large sigma_epi mark the forecasts that fail more than their sigma_a says? Daytime samples only."""
    tenth = pd.Series(sigma_a).rank(method="first", pct=True).mul(10).apply(np.ceil)
    top = (pd.Series(sigma_epi).groupby(tenth).rank(method="first", pct=True) > 0.8).to_numpy()

    def ratio(square):
        return np.sqrt(square[top].mean() / square[~top].mean())

    squared_error = (y - mu) ** 2
    sums, n = daily_sums(np.column_stack([squared_error * top, top, squared_error * ~top, ~top]).astype(float), origins)
    draws = resampled_means(sums, n, rng)
    lower, upper = np.quantile(np.sqrt(draws[:, 0] / draws[:, 1] / (draws[:, 2] / draws[:, 3])), [0.025, 0.975])
    return dict(crps_day_aleatoric=float(band_crps(y, mu, sigma_a).mean()),
                coverage_day_aleatoric_90=float((np.abs(y - mu) <= Z["90"] * sigma_a).mean()),
                rmse_ratio_top_epistemic=float(ratio(squared_error)), rmse_ratio_lower=float(lower), rmse_ratio_upper=float(upper),
                rmse_ratio_announced=float(ratio(sigma_epi ** 2 + sigma_a ** 2)))
