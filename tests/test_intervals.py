"""Coverage, interval score and CRPS of the predictive bands."""
import math

import numpy as np
import pytest

from solar_uq.intervals import band_crps, coverage, gaussian_crps, interval, interval_score, sharpness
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


def test_the_crps_of_a_band_cut_at_zero_is_its_integral():
    x = np.linspace(0, 1500, 300_001)
    for y, mu, sigma in ((30.0, 40.0, 100.0), (400.0, 150.0, 120.0), (25.0, -60.0, 80.0), (500.0, 480.0, 30.0)):
        F = 0.5 * (1 + np.vectorize(math.erf)((x - mu) / sigma / math.sqrt(2)))
        integral = np.trapezoid((F - (x >= y)) ** 2, x)
        assert band_crps(*map(np.atleast_1d, (y, mu, sigma))).item() == pytest.approx(integral, abs=0.01)
    assert band_crps(np.array([500.0]), np.array([480.0]), np.array([30.0])) == pytest.approx(
        gaussian_crps(np.array([500.0]), np.array([480.0]), np.array([30.0])))          # far from zero nothing changes
    assert band_crps(np.array([30.0]), np.array([-50.0]), np.array([0.0])).item() == pytest.approx(30, abs=1e-3)


def test_no_constant_band_beats_the_one_that_sharpness_compares_with():
    rng = np.random.default_rng(2)
    mu = rng.uniform(0, 900, 5000)
    y = np.maximum(mu + rng.normal(0, 150, 5000), 20)
    s = sharpness(y, mu, np.full(5000, 150.0), np.ones(5000, bool))
    scores = [interval_score(y, *interval(mu, w), 0.1) for w in range(150, 500, 2)]
    assert s["interval_score_constant_width"] <= min(scores) + 0.1
    assert interval_score(y, *interval(mu, 250), 0.1) < interval_score(y, mu - 250, mu + 250, 0.1)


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
