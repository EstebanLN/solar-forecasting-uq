import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

from solar_uq.intervals import coverage, gaussian_crps

ROOT = Path(__file__).resolve().parents[1]


def test_gaussian_crps_closed_form():
    assert math.isclose(gaussian_crps(np.zeros(1), np.zeros(1), np.ones(1)),
                        2 / math.sqrt(2 * math.pi) - 1 / math.sqrt(math.pi), rel_tol=1e-9)
    rng = np.random.default_rng(0)
    y, d = rng.normal(size=4000), rng.normal(size=(4000, 4000))
    empirical = np.mean(np.abs(d - y).mean(1)) - 0.5 * np.mean(np.abs(d[:, :2000] - d[:, 2000:]))
    assert math.isclose(gaussian_crps(y, np.zeros_like(y), np.ones_like(y)), empirical, rel_tol=0.02)


def test_coverage_of_a_calibrated_band():
    rng = np.random.default_rng(1)
    y = rng.normal(size=200_000)
    cov = coverage(y, np.zeros_like(y), np.ones_like(y), np.ones_like(y, dtype=bool))
    for lvl, c in cov.items():
        assert abs(c - int(lvl) / 100) < 0.005


def test_swag_band_rebuilds_the_multiswag_mixture(tmp_path):
    """Two members at mu -+ 10 with sigma 30 mix to mu with sigma sqrt(30^2 + 10^2)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("swag_band", ROOT / "scripts" / "analysis" / "swag_band.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    y = np.linspace(0, 900, 50)
    members = []
    for k, shift in enumerate((-10.0, 10.0)):
        d = tmp_path / f"m{k}"
        d.mkdir()
        np.savez(d / "test_pred.npz", y=y, mu=y + 5 + shift, sigma=np.full_like(y, 30.0))
        members.append(d)
    yy, mu, sigma = mod.mixture(members)
    assert np.allclose(yy, y) and np.allclose(mu, y + 5)
    assert np.allclose(sigma, math.sqrt(30.0 ** 2 + 10.0 ** 2))


def test_sgld_band_scores_draws_like_the_ensemble(tmp_path):
    """Draws with exactly the ensemble's mean and spread must score as the ensemble does."""
    rng = np.random.default_rng(2)
    n = 500
    y = np.abs(rng.normal(300, 200, n)).astype(np.float32)
    y[:50] = 0.0
    mu = y + rng.normal(0, 80, n)
    sigma_epi, sigma_a = np.full(n, 30.0), rng.uniform(50, 150, n)
    ens = tmp_path / "per_sample.npz"
    np.savez(ens, y=y, mu=mu, sigma_a=sigma_a, sigma_epi=sigma_epi, day=y >= 20)
    run = tmp_path / "run"
    run.mkdir()
    np.savez(run / "targets.npz", y_test=y, y_val=y, day_threshold=np.array([20.0]))
    for c in range(2):                       # +-sigma around mu: mean mu, population sd sigma_epi
        draws = np.stack([mu + sigma_epi, mu - sigma_epi]).astype(np.float32)
        np.savez(run / f"chain_{c}.npz", test_draws=draws, complete=np.array([True]))
    (run / "summary.json").write_text(json.dumps({
        "arch": "mlp", "site": "uniandes", "temporal": {"horizon_steps_H": 36},
        "diagnostics": {"all_rhat_below_1p1": True, "pred_rhat_max": 1.01}}))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "analysis" / "sgld_band.py"), str(run),
                        "--combined", str(ens)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = json.loads((run / "band.json").read_text())
    assert out["n_draws"] == 4
    for k, v in out["ensemble_M3"].items():
        got = out["sgld"][k]
        if isinstance(v, dict):
            assert all(math.isclose(got[q], v[q], abs_tol=1e-4) for q in v), k
        else:
            assert math.isclose(got, v, rel_tol=1e-4, abs_tol=1e-4), k
