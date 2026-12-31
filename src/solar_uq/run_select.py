"""Which run stands for a cell (architecture, site, horizon, seed): one rule, used everywhere.

A cell can hold several finished runs. The one with the lowest validation RMSE_day is the canonical
one, the newest breaking an exact tie: it is the criterion the search optimises, and the test split
never takes part. Tables, comparisons, ensembles, variance networks and samplers all come through
here, so they always refer to the same model.

Run directories live in runs/<architecture>/ and hold summary.json, best_model.pt, val_pred.npz and
test_pred.npz (scripts/tuning/tune.py). A leading underscore archives a run or a family.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from solar_uq import paths

SITES = ("elpaso", "uniandes")
HOURS = (1, 3, 6)
REPORT_SEEDS = (1, 7, 42)        # every reported number averages over these


@lru_cache(maxsize=None)
def _parse(f: Path, mtime_ns: int) -> dict:
    return json.loads(f.read_text(encoding="utf-8"))


def read_summary(f: Path) -> dict:
    """The parsed file, read again only when it changes: the scheduler looks at every run each minute."""
    return _parse(f, f.stat().st_mtime_ns)


def tuned_runs(arch: str, runs_root: Path | None = None) -> list[dict]:
    """Finished runs of an architecture, oldest first."""
    root = (runs_root or paths.RUNS) / arch
    out = []
    for f in sorted(root.glob("[!_]*/summary.json"), key=lambda f: f.parent.name[-15:]):
        s = read_summary(f)
        ckpt = f.parent / "best_model.pt"
        out.append({"run_dir": f.parent, "summary": s, "site": s["site"], "seed": s["seed"],
                    "hours": s["hours_ahead"], "val": s["best_model"]["final_val"]["rmse_day"],
                    "best_params": s["optuna"]["best_params"], "ckpt": ckpt if ckpt.is_file() else None})
    return out


def canonical_runs(arch: str, runs_root: Path | None = None) -> dict[tuple[str, int, int], dict]:
    """{(site, hours, seed): canonical run} of an architecture."""
    best: dict[tuple[str, int, int], dict] = {}
    for r in tuned_runs(arch, runs_root):
        cell = (r["site"], r["hours"], r["seed"])
        if cell not in best or r["val"] <= best[cell]["val"]:
            best[cell] = r
    return best


def canonical_run(arch: str, site: str, hours: int, seed: int, need_ckpt: bool = True) -> dict:
    """The canonical run of one cell; stops if there is none or if its checkpoint is not here."""
    run = canonical_runs(arch).get((site, hours, seed))
    if run is None:
        raise SystemExit(f"NO_RUN {arch} {site} h{hours} s{seed}: tune it with scripts/tuning/tune.py")
    if need_ckpt and run["ckpt"] is None:
        raise SystemExit(f"NO_CKPT {arch} {site} h{hours} s{seed}: {run['run_dir'].name} has no best_model.pt here")
    return run


# ---------------------------------------------------------------------------
# Test forecasts, all on the samples of the test manifest
# ---------------------------------------------------------------------------

def _forecasts(npz: Path) -> pd.DataFrame:
    z = np.load(npz)
    return pd.DataFrame({k: z[k] for k in z.files if k != "t"}, index=pd.to_datetime(z["t"], utc=True))


def reference_forecasts(site: str, hours: int) -> pd.DataFrame:
    """y and every reference forecast of a cell (scripts/baselines/reference.py), indexed by origin (UTC)."""
    return _forecasts(paths.RUNS / "reference" / f"{site}_h{hours}" / "test_pred.npz")


def model_forecasts(arch: str, site: str, hours: int) -> pd.DataFrame:
    """Forecasts of the canonical runs of a cell, one column per report seed that has one.

    Stops if a run was not scored on the samples of the current manifest: models are only ever
    compared on the same ones.
    """
    ref, runs, out = reference_forecasts(site, hours), canonical_runs(arch), {}
    for seed in REPORT_SEEDS:
        if (site, hours, seed) in runs:
            run = runs[site, hours, seed]
            f = _forecasts(run["run_dir"] / "test_pred.npz")
            if not f.index.equals(ref.index) or not np.allclose(f["y"], ref["y"], atol=0.01):
                raise SystemExit(f"{arch}/{run['run_dir'].name} was scored on other test samples than runs/reference")
            if not np.isfinite(f["yhat"]).all():
                raise SystemExit(f"{arch}/{run['run_dir'].name} has forecasts that are not finite")
            out[seed] = f["yhat"]
    return pd.DataFrame(out, index=ref.index)


def sarima_forecasts(site: str, hours: int) -> pd.Series:
    """SARIMA forecasts, issued only at the on-the-hour origins (scripts/baselines/sarima.py)."""
    return pd.read_parquet(paths.RUNS / "sarima" / site / "forecasts.parquet")[str(hours)]


# ---------------------------------------------------------------------------
# Runs built on tuned models: variance networks, ensembles, SWAG, tickets, SGLD
# ---------------------------------------------------------------------------

def is_current(summary: dict) -> bool:
    """Whether a derived run still refers to the canonical models. Its summary names them in source_runs."""
    canon = canonical_runs(summary["arch"])
    cell = summary["site"], summary["hours_ahead"]
    return all((run := canon.get((*cell, int(seed)))) is not None and run["run_dir"].name == name
               for seed, name in summary["source_runs"].items())


def derived_runs(family: str, site: str, hours: int, seed: int | None = None) -> list[dict]:
    """Current runs of runs/<family>/ for a cell, oldest first; each is its summary plus run_dir."""
    out = []
    for f in (paths.RUNS / family).glob("[!_]*/summary.json"):
        s = read_summary(f)
        if (s["site"], s["hours_ahead"], s.get("seed")) == (site, hours, seed) and is_current(s):
            out.append({**s, "run_dir": f.parent})
    return sorted(out, key=lambda s: s["provenance"]["written_utc"])


def variance_run(arch: str, site: str, hours: int, seed: int) -> dict | None:
    """The newest variance network fitted on the canonical model of a cell."""
    return next(reversed(derived_runs(f"{arch}_variance", site, hours, seed)), None)


def swag_runs(arch: str, site: str, hours: int, seed: int, lr: float | None = None) -> list[dict]:
    """Current SWAG runs of a cell, oldest first; only those at one step if lr is given."""
    return [r for r in derived_runs(f"{arch}_swag", site, hours, seed) if lr is None or r["protocol"]["swa_lr"] == lr]


def swag_step_file(arch: str, hours: int) -> Path:
    """Where scripts/uq/swag.py --select records the step it chose for an architecture and horizon."""
    return paths.RUNS / f"{arch}_swag" / f"selected_lr_h{hours}.json"


def swag_step(arch: str, hours: int) -> float | None:
    """The step chosen for an architecture and horizon, if the variance networks it was scored with are the current ones."""
    f = swag_step_file(arch, hours)
    chosen = read_summary(f) if f.is_file() else {}
    if "variance_runs" not in chosen:
        return None
    current = all((r := variance_run(arch, site, hours, chosen["seed"])) is not None and r["run_dir"].name == name
                  for site, name in chosen["variance_runs"].items())
    return chosen["swa_lr"] if current else None


def multiswag_run(arch: str, site: str, hours: int) -> dict | None:
    """The MultiSWAG mixture of a cell at the step chosen for it; one made at another step does not count."""
    runs = [r for r in derived_runs(f"{arch}_swag", site, hours) if r["protocol"]["swa_lr"] == swag_step(arch, hours)]
    return runs[-1] if runs else None


def sgld_dir(run: dict, arch: str, arm: str) -> Path:
    """Directory shared by the chains of an SGLD arm. It names the tuned run, so another one gets another directory."""
    return paths.RUNS / f"{arch}_sgld" / (f"{run['site']}_H{run['hours'] * 6}_seed{run['seed']}_{arm}_"
                                          f"{run['run_dir'].name[-15:]}")
