"""Coverage, interval score and CRPS of the predictive bands."""
import math

import numpy as np
import pytest

from solar_uq.intervals import coverage, gaussian_crps
from solar_uq.metrics import metrics_from_arrays


def test_gaussian_crps_closed_form():
    assert math.isclose(gaussian_crps(np.zeros(1), np.zeros(1), np.ones(1)).item(),
                        2 / math.sqrt(2 * math.pi) - 1 / math.sqrt(math.pi), rel_tol=1e-9)
    rng = np.random.default_rng(0)
    y, d = rng.normal(size=4000), rng.normal(size=(4000, 4000))
    empirical = np.mean(np.abs(d - y).mean(1)) - 0.5 * np.mean(np.abs(d[:, :2000] - d[:, 2000:]))
    assert math.isclose(gaussian_crps(y, np.zeros_like(y), np.ones_like(y)).mean(), empirical, rel_tol=0.02)
    # a vanishing band reduces to the absolute error
    assert math.isclose(gaussian_crps(np.array([3.0]), np.array([1.0]), np.array([1e-9])).item(), 2.0, rel_tol=1e-6)


def test_coverage_of_a_calibrated_band():
    rng = np.random.default_rng(1)
    y = rng.normal(size=200_000)
    cov = coverage(y, np.zeros_like(y), np.ones_like(y), np.ones_like(y, dtype=bool))
    for lvl, c in cov.items():
        assert abs(c - int(lvl) / 100) < 0.005


def test_a_forecast_that_is_not_finite_is_never_left_out_of_a_score():
    y = np.array([100.0, 200.0, 300.0])
    assert metrics_from_arrays(y, y + 10)["rmse_day"] == pytest.approx(10)
    assert np.isnan(metrics_from_arrays(y, np.array([110.0, np.nan, 310.0]))["rmse_day"])
