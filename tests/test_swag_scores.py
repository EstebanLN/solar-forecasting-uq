import importlib.util
import math
import sys
from pathlib import Path

import numpy as np


def _swag_script():
    spec = importlib.util.spec_from_file_location(
        "swag_script", Path(__file__).resolve().parents[1] / "scripts" / "uq" / "swag.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["swag_script"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_gaussian_crps_known_values():
    crps = _swag_script().gaussian_crps
    # at the mean: sigma * (2 phi(0) - 1/sqrt(pi))
    assert math.isclose(crps(np.array([0.0]), np.array([0.0]), np.array([2.0])),
                        2.0 * (2 / math.sqrt(2 * math.pi) - 1 / math.sqrt(math.pi)), rel_tol=1e-9)
    # a vanishing band reduces to the absolute error
    assert math.isclose(crps(np.array([3.0]), np.array([1.0]), np.array([1e-9])), 2.0, rel_tol=1e-6)


def test_gaussian_crps_matches_sampling():
    rng = np.random.default_rng(0)
    y, mu, s = 1.3, 0.2, 0.7
    x = rng.normal(mu, s, 400_000)
    x2 = rng.normal(mu, s, 400_000)
    mc = np.abs(x - y).mean() - 0.5 * np.abs(x - x2).mean()
    assert math.isclose(_swag_script().gaussian_crps(np.array([y]), np.array([mu]), np.array([s])), mc,
                        rel_tol=5e-3)
