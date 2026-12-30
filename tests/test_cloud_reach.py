"""The reach analysis finds a signal where it was planted, and finds none in noise."""
import importlib.util

import numpy as np

from solar_uq import paths

spec = importlib.util.spec_from_file_location("cloud_reach", paths.PROJECT_ROOT / "scripts/analysis/cloud_reach.py")
reach = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reach)


def explained(x, y, fold):
    mean, ridge = reach.ridge_errors(x, y, fold)
    return 1 - ridge.sum() / mean.sum()


def test_ridge_explains_only_what_the_blocks_hold():
    rng = np.random.default_rng(0)
    x, fold = rng.standard_normal((4000, 40)).astype(np.float32), np.repeat(np.arange(4000 // 50), 50) % reach.FOLDS
    y = 0.6 * x[:, 30] + 0.8 * rng.standard_normal(4000)          # 36 % of the variance, in block 30
    assert abs(explained(x, y, fold) - 0.36) < 0.05
    assert abs(explained(x[:, :30], y, fold)) < 0.01


def test_station_lies_in_the_central_blocks():
    for site in reach.SITES:
        north, east = reach.offsets_km(site)
        assert np.abs(north).min() <= 8 and np.abs(east).min() <= 8 and north[0] > 0 > east[0]
        assert np.sum(np.abs(north) <= 16) == np.sum(np.abs(east) <= 16) == 2     # the 32 km window: 2 x 2 blocks
