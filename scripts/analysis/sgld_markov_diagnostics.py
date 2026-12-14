"""Treat an SGLD run as a Markov chain and report convergence/performance
diagnostics (advisor's suggestion): trace, autocorrelation + integrated
autocorrelation time, effective sample size (ESS), and Geweke stationarity z.

Scalar chain used = per-epoch daytime val RMSE from train_log.json (a natural
scalar summary of the chain). Point it at an SGLD run dir; with the
decreasing-step-size schedule the chain should be stationary (small Geweke |z|,
ESS not tiny) — a fixed-step drifting chain fails both.

Usage:
    .venv/bin/python scripts/analysis/sgld_markov_diagnostics.py <run_dir>
    .venv/bin/python scripts/analysis/sgld_markov_diagnostics.py --selftest
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

from solar_uq.mcmc_diag import diagnose


def from_run(run_dir: Path) -> np.ndarray:
    tl = json.load(open(run_dir / "train_log.json"))
    rows = tl if isinstance(tl, list) else tl.get("train_log", [])
    key = "val_rmse_day" if rows and "val_rmse_day" in rows[0] else "val_rmse"
    return np.array([r[key] for r in rows if key in r], float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        rng = np.random.default_rng(0)
        # AR(1) phi=0.9 (sticky → low ESS) and iid (ESS≈N) sanity checks
        ar = np.zeros(500)
        for t in range(1, 500):
            ar[t] = 0.9 * ar[t-1] + rng.normal()
        iid = rng.normal(size=500)
        drift = np.linspace(0, 10, 500) + rng.normal(0, 0.3, 500)  # non-stationary
        for c, lbl in [(ar, "AR(1) phi=0.9"), (iid, "iid"), (drift, "drift")]:
            print(diagnose(c, lbl))
        return
    rd = Path(a.run_dir)
    chain = from_run(rd)
    print(f"run: {rd.name}")
    print(diagnose(chain, "val_rmse_day chain"))


if __name__ == "__main__":
    main()
