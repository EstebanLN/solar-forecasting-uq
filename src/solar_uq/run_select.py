"""Canonical selection of a tuned Optuna run for a (site, horizon, seed) cell.

Why this exists
---------------
A cell can hold more than one completed Optuna run for the same seed: elpaso h6
seed 42 has two, with hidden_t 256 (val_rmse_day 260.2) and hidden_t 128
(250.3). Before this module each consumer broke the tie on its own, and in
opposite directions:

  scripts/uq/variance_net.py, scripts/uq/sgld.py    return the FIRST match in sorted order
  scripts/uq/deep_ensemble.py, scripts/uq/combined_uq.py   keep the LAST match in sorted order

So the variance network and SGLD warm-started from the WORSE model while the
deep ensemble used the better one, and combined_uq then tried to load a variance net
trained on a 256-wide model into a 128-wide one and died on every parameter.

The rule here is the same criterion the search itself optimises: lowest
validation RMSE wins, with the newer run breaking an exact tie. Sort order is
an accident of file naming and is never the criterion.
"""
from __future__ import annotations

import json
from pathlib import Path

# Seeds every reported number averages over (decision of 2026-11-29): the
# results table, the paired comparison, the combined UQ ensemble and the run
# auditor all read this one constant. Runs with other seeds (13, and 100 in
# the pre-Optuna baselines) stay on disk as backup but are never reported.
REPORT_SEEDS: tuple[int, ...] = (1, 7, 42)


def _resolve_ckpt(recorded: str | None, run_dir: Path) -> str | None:
    """The checkpoint of a run on THIS machine, or None.

    summary.json records the absolute path where the run was trained. A run
    synced from the other machine records a path that does not exist here, and
    checking only that path silently dropped the run: on 2026-12-09 the SGLD
    warm start of the El Paso MLP found no checkpoint although best_model.pt sat
    in its run directory. Fall back to the same file name inside run_dir.
    """
    if not recorded:
        return None
    p = Path(recorded)
    if p.is_file():
        return str(p)
    local = Path(run_dir) / p.name
    return str(local) if local.is_file() else None


def _val_rmse_day(meta: dict) -> float | None:
    fv = (meta.get("best_model") or {}).get("final_val") or {}
    v = fv.get("rmse_day")
    return float(v) if isinstance(v, (int, float)) else None


def scan_cell_runs(runs_root: Path, site: str, horizon_hours: float, seed=None) -> list[dict]:
    """Completed runs for the cell that have best_params and a checkpoint on disk.

    Each entry: {run_dir, name, seed, best_params, ckpt, val_rmse_day}.
    """
    found = []
    for d in sorted(Path(runs_root).iterdir()) if Path(runs_root).exists() else []:
        sj = d / "summary.json"
        if not sj.exists():
            continue
        try:
            m = json.loads(sj.read_text(encoding="utf-8"))
        except Exception:
            continue
        if m.get("site") != site:
            continue
        if m.get("temporal", {}).get("horizon_hours") != horizon_hours:
            continue
        if seed is not None and m.get("seed") != seed:
            continue
        bp = m.get("optuna", {}).get("best_params")
        ck = _resolve_ckpt((m.get("best_model") or {}).get("best_ckpt_path"), d)
        if not bp or ck is None:
            continue
        found.append({"run_dir": d, "name": d.name, "seed": int(m["seed"]),
                      "best_params": bp, "ckpt": ck, "val_rmse_day": _val_rmse_day(m)})
    return found


def pick_best(runs: list[dict], label: str = "") -> dict | None:
    """Lowest validation RMSE; newest run breaks a tie. Announces a real tie-break."""
    if not runs:
        return None
    if len(runs) > 1:
        scored = [r for r in runs if r["val_rmse_day"] is not None]
        if scored:
            # Pre-sort by name DESCENDING so that min(), which returns the first
            # minimal element, yields the NEWEST run among exact ties. Sorting
            # ascending here would silently prefer the oldest.
            by_newest = sorted(scored, key=lambda r: r["name"], reverse=True)
            best = min(by_newest, key=lambda r: r["val_rmse_day"])
        else:
            best = runs[-1]
        losers = [r for r in runs if r is not best]
        print(f"  [run_select] {label}: {len(runs)} runs for seed {best['seed']}, "
              f"keeping {best['name']} (val_rmse_day={best['val_rmse_day']})")
        for r in losers:
            print(f"  [run_select]   discarding {r['name']} (val_rmse_day={r['val_rmse_day']})")
        return best
    return runs[0]


def best_members(runs_root: Path, site: str, horizon_hours: float) -> dict:
    """{seed: (best_params, ckpt)} using the canonical rule, one entry per seed."""
    by_seed: dict[int, list] = {}
    for r in scan_cell_runs(runs_root, site, horizon_hours):
        by_seed.setdefault(r["seed"], []).append(r)
    out = {}
    for seed, runs in sorted(by_seed.items()):
        b = pick_best(runs, label=f"{site} h{horizon_hours:g}")
        if b:
            out[seed] = (b["best_params"], b["ckpt"])
    return out


def find_optuna_best_params(
    runs_root: Path,
    site: str,
    horizon_hours: float,
    seed: int,
) -> tuple[dict, str | None]:
    """Scan runs_root for a summary.json matching (site, horizon_hours, seed).

    Returns ``(optuna.best_params, best_ckpt_path)`` from the CANONICAL run for
    the cell: the one with the lowest validation RMSE. ``best_ckpt_path`` is the
    trained mean-network checkpoint used for warm-starting SGLD (None if the run
    has no usable checkpoint). Raises FileNotFoundError if no matching run is
    found.

    This used to return the first match in sorted order. elpaso h6 has two runs
    for seed 42 with different architectures, so that rule warm-started SGLD from
    the worse one (val_rmse_day 260.2 against 250.3) while the deep ensemble used
    the better one.
    """
    best = pick_best(scan_cell_runs(runs_root, site, horizon_hours, seed=seed),
                     label=f"{site} h{horizon_hours:g}")
    if best is not None:
        print(f"  Optuna source: {best['name']}")
        print(f"  best_params:   {best['best_params']}")
        print(f"  checkpoint:    {best['ckpt']}")
        return best["best_params"], best["ckpt"]
    if not runs_root.exists():
        raise FileNotFoundError(
            f"Optuna runs directory not found: {runs_root}\n"
            f"Run the corresponding Optuna script first."
        )

    for run_dir in sorted(runs_root.iterdir()):
        sj = run_dir / "summary.json"
        if not sj.exists():
            continue
        meta = json.loads(sj.read_text(encoding="utf-8"))
        if (
            meta.get("site") == site
            and meta.get("temporal", {}).get("horizon_hours") == horizon_hours
            and meta.get("seed") == seed
        ):
            bp = meta.get("optuna", {}).get("best_params")
            if bp is None:
                raise ValueError(f"summary.json in {run_dir} has no optuna.best_params")
            ckpt = meta.get("best_model", {}).get("best_ckpt_path")
            if ckpt is not None and not Path(ckpt).exists():
                ckpt = None
            print(f"  Optuna source: {run_dir.name}")
            print(f"  best_params:   {bp}")
            print(f"  checkpoint:    {ckpt if ckpt else '(none — warm-start unavailable)'}")
            return bp, ckpt

    raise FileNotFoundError(
        f"No completed Optuna run found in {runs_root} "
        f"for site={site}, horizon_hours={horizon_hours}, seed={seed}.\n"
        f"Check that the run finished and has a summary.json."
    )
