#!/usr/bin/env python
"""Point-forecast table: every model and reference, in every cell, on the same test samples.

    python scripts/analysis/results_table.py

Everything is computed here from the saved forecasts (solar_uq.run_select), never copied from a summary:
RMSE_day and MAE_day over the daytime samples (y >= 20 W/m2), and the skill 1 - RMSE_day / RMSE_day of the
reference, against persistence and against climatology-persistence (CLIPER). Two samples: "all", every row
of the test manifest, and "on_the_hour", the rows whose origin is a full hour, which are the only ones
SARIMA forecasts.

It stops if scripts/analysis/audit_runs.py finds an error (--skip_audit to look at a partial grid).
Output: results/master.csv (one row per seed), results/summary.csv and results/summary.md (mean and
standard deviation over the seeds).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from solar_uq import paths
from solar_uq.metrics import metrics_from_arrays, skill_score
from solar_uq.run_select import (
    HOURS, REPORT_SEEDS, SITES, canonical_runs, model_forecasts, reference_forecasts, sarima_forecasts,
)
from solar_uq.zoo import ARCHS

REFERENCES = {"persistence": "Persistence", "smart_persistence": "Smart persistence", "climatology": "Climatology",
              "cliper": "CLIPER"}
LABELS = {**REFERENCES, "sarima": "SARIMA", **ARCHS}


def cell_rows(site: str, hours: int) -> list[dict]:
    ref, rows = reference_forecasts(site, hours), []

    def add(model, seed, forecast, samples):
        for sample in samples:
            use = np.ones(len(ref), bool) if sample == "all" else ref.index.minute == 0
            use &= np.isfinite(forecast.to_numpy())
            y = ref["y"].to_numpy()[use]
            m = metrics_from_arrays(y, forecast.to_numpy()[use])
            base = {k: metrics_from_arrays(y, ref[k].to_numpy()[use])["rmse_day"] for k in ("persistence", "cliper")}
            rows.append(dict(model=model, site=site, hours_ahead=hours, sample=sample, seed=seed, n_day=m["n_day"],
                             rmse_day=m["rmse_day"], mae_day=m["mae_day"],
                             skill_day=skill_score(m["rmse_day"], base["persistence"]),
                             skill_day_vs_cliper=skill_score(m["rmse_day"], base["cliper"])))

    for name in REFERENCES:
        add(name, None, ref[name], ("all", "on_the_hour"))
    if (paths.RUNS / "sarima" / site / "forecasts.parquet").is_file():
        add("sarima", None, sarima_forecasts(site, hours).reindex(ref.index), ("on_the_hour",))
    for arch in ARCHS:
        for seed, forecast in model_forecasts(arch, site, hours).items():
            add(arch, seed, forecast, ("all", "on_the_hour"))
            stored = canonical_runs(arch)[site, hours, seed]["summary"]["best_model"]["final_test"]["rmse_day"]
            if not np.isclose(stored, rows[-2]["rmse_day"], rtol=1e-4):
                raise SystemExit(f"{arch} {site} h{hours} s{seed}: test_pred.npz gives {rows[-2]['rmse_day']:.2f}, its summary {stored:.2f}")
    return rows


def markdown(table: pd.DataFrame) -> str:
    out = ["# Results", "",
           f"Test set, daytime samples (GHI >= 20 W/m2); mean ± standard deviation over the seeds {', '.join(map(str, REPORT_SEEDS))}. "
           "Skill = 1 - RMSE / RMSE of the reference. Written by scripts/analysis/results_table.py."]

    def cell(r, col, fmt):
        std = r[f"{col}_std"]
        return f"{r[f'{col}_mean']:{fmt}}" + (f" ± {std:{fmt}}" if np.isfinite(std) else "")

    for sample, title in (("all", "Every test sample"), ("on_the_hour", "On-the-hour origins, with SARIMA")):
        out += ["", f"## {title}"]
        for (site, hours), part in table[table["sample"] == sample].groupby(["site", "hours_ahead"]):
            out += ["", f"### {site}, {hours} h ({int(part['n_day'].iloc[0])} samples)", "",
                    "| Model | RMSE (W/m2) | Skill vs persistence | Skill vs CLIPER | Seeds |", "|---|---|---|---|---|"]
            out += [f"| {LABELS[r['model']]} | {cell(r, 'rmse_day', '.1f')} | {cell(r, 'skill_day', '.3f')} | "
                    f"{cell(r, 'skill_day_vs_cliper', '.3f')} | {r['n_seeds'] or '-'} |" for _, r in part.iterrows()]
    return "\n".join(out) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skip_audit", action="store_true")
    if not p.parse_args().skip_audit:
        audit = subprocess.run([sys.executable, str(Path(__file__).with_name("audit_runs.py"))], capture_output=True, text=True)
        if audit.returncode:
            raise SystemExit(audit.stdout + "\nthe table is not built while the audit reports errors")

    runs = pd.DataFrame([row for site in SITES for hours in HOURS for row in cell_rows(site, hours)])
    order = {m: i for i, m in enumerate(LABELS)}
    runs = runs.sort_values(["sample", "site", "hours_ahead", "model", "seed"],
                            key=lambda c: c.map(order) if c.name == "model" else c)
    scores = ["rmse_day", "mae_day", "skill_day", "skill_day_vs_cliper"]
    table = runs.groupby(["sample", "site", "hours_ahead", "model"], sort=False).agg(
        n_seeds=("seed", "count"), n_day=("n_day", "first"),
        **{f"{s}_{f}": (s, f) for s in scores for f in ("mean", "std")}).reset_index()
    results = paths.RUNS / "results" if paths.REHEARSAL else paths.RESULTS
    results.mkdir(exist_ok=True)
    runs.to_csv(results / "master.csv", index=False, float_format="%.4f")
    table.to_csv(results / "summary.csv", index=False, float_format="%.4f")
    text = markdown(table)
    (results / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
