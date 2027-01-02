#!/usr/bin/env python
"""Point-forecast table: every model and reference, in every cell, on the same test samples.

    python scripts/analysis/results_table.py

Everything is computed here from the saved forecasts (solar_uq.run_select), never copied from a summary:
RMSE_day and MAE_day over the daytime samples (y >= 20 W/m2), and the skill 1 - RMSE_day / RMSE_day of the
reference, against persistence and against climatology-persistence (CLIPER). Four samples:

  all            every row of the test manifest
  on_the_hour    the rows whose origin is a full hour, the only ones SARIMA forecasts
  day_origin     the rows whose last image was taken with the sun up
  night_origin   the others: the reflective channels of that image (1-6) are dark

The last two answer how much an image-only network loses when it starts from the night. Their targets fall at
different hours of the day, so their errors are not compared with each other but each with CLIPER, which from a
night origin is the climatology.

Does a forecast know the hour? CLIPER does, and the image-only networks are not told. results/clock.csv gives what
each one forecasts for the last three hours before sunrise, where any GHI is an error about the clock, and how much
of its daytime squared error is a mean error that repeats at the same time of day.

It stops if scripts/analysis/audit_runs.py finds an error (--skip_audit to look at a partial grid).
Output: results/master.csv and results/clock.csv (one row per seed), results/summary.csv and results/summary.md
(mean and standard deviation over the seeds).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from solar_uq import paths
from solar_uq.clearsky import clear_sky_ghi
from solar_uq.ground import STEP
from solar_uq.metrics import DAY_GHI, metrics_from_arrays, skill_score
from solar_uq.run_select import (
    HOURS, REPORT_SEEDS, SITES, canonical_runs, model_forecasts, reference_forecasts, sarima_forecasts,
)
from solar_uq.zoo import ARCHS

REFERENCES = {"persistence": "Persistence", "smart_persistence": "Smart persistence", "climatology": "Climatology",
              "cliper": "CLIPER"}
LABELS = {**REFERENCES, "sarima": "SARIMA", **ARCHS}
SAMPLES = {"all": "Every test sample", "on_the_hour": "On-the-hour origins, with SARIMA",
           "day_origin": "Origins with the sun up",
           "night_origin": "Origins with the sun down (persistence is close to zero: read the skill against CLIPER)"}


def sample_masks(site: str, origins: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    sun_up = (clear_sky_ghi(site, origins + STEP / 2) > 0).to_numpy()
    return {"all": np.ones(len(origins), bool), "on_the_hour": np.asarray(origins.minute == 0),
            "day_origin": sun_up, "night_origin": ~sun_up}


def clock_scores(site: str, target: pd.DatetimeIndex, y: np.ndarray, yhat: np.ndarray) -> dict:
    """What a forecast says before sunrise, and the part of its daytime error that repeats at the same time of day."""
    light, light_soon = (clear_sky_ghi(site, target + STEP / 2 + pd.Timedelta(hours=h)).to_numpy() > 0 for h in (0, 3))
    before_sunrise = yhat[~light & light_soon]
    day = y >= DAY_GHI
    error = pd.Series(yhat[day] - y[day])
    repeated = error.groupby((target.hour * 60 + target.minute).to_numpy()[day]).transform("mean")
    return dict(n_before_sunrise=len(before_sunrise), before_sunrise_mean=before_sunrise.mean(),
                before_sunrise_over_100_pct=100 * (before_sunrise > 100).mean(),
                repeated_error_pct=100 * (repeated**2).sum() / (error**2).sum(),
                rmse_day_without_it=np.sqrt(((error - repeated)**2).mean()))


def clock_rows(site: str, hours: int) -> list[dict]:
    ref = reference_forecasts(site, hours)
    forecasts = [("cliper", None, ref["cliper"])]
    forecasts += [(arch, seed, f) for arch in ARCHS for seed, f in model_forecasts(arch, site, hours).items()]
    return [dict(model=model, site=site, hours_ahead=hours, seed=seed,
                 **clock_scores(site, ref.index + pd.Timedelta(hours=hours), ref["y"].to_numpy(), f.to_numpy()))
            for model, seed, f in forecasts]


def cell_rows(site: str, hours: int) -> list[dict]:
    ref, rows = reference_forecasts(site, hours), []
    masks = sample_masks(site, ref.index)

    def add(model, seed, forecast, samples=tuple(SAMPLES)):
        for sample in samples:
            use = masks[sample] & np.isfinite(forecast.to_numpy())
            y = ref["y"].to_numpy()[use]
            m = metrics_from_arrays(y, forecast.to_numpy()[use])
            base = {k: metrics_from_arrays(y, ref[k].to_numpy()[use])["rmse_day"] for k in ("persistence", "cliper")}
            rows.append(dict(model=model, site=site, hours_ahead=hours, sample=sample, seed=seed, n_day=m["n_day"],
                             rmse_day=m["rmse_day"], mae_day=m["mae_day"],
                             skill_day=skill_score(m["rmse_day"], base["persistence"]),
                             skill_day_vs_cliper=skill_score(m["rmse_day"], base["cliper"])))

    for name in REFERENCES:
        add(name, None, ref[name])
    if (paths.RUNS / "sarima" / site / "forecasts.parquet").is_file():
        add("sarima", None, sarima_forecasts(site, hours).reindex(ref.index), ("on_the_hour",))
    for arch in ARCHS:
        for seed, forecast in model_forecasts(arch, site, hours).items():
            add(arch, seed, forecast)
            scored = next(r["rmse_day"] for r in reversed(rows) if r["sample"] == "all")
            stored = canonical_runs(arch)[site, hours, seed]["summary"]["best_model"]["final_test"]["rmse_day"]
            if not np.isclose(stored, scored, rtol=1e-4):
                raise SystemExit(f"{arch} {site} h{hours} s{seed}: test_pred.npz gives {scored:.2f}, its summary {stored:.2f}")
    return rows


def markdown(table: pd.DataFrame) -> str:
    out = ["# Results", "",
           f"Test set, daytime samples (GHI >= 20 W/m2); mean ± standard deviation over the seeds {', '.join(map(str, REPORT_SEEDS))}. "
           "Skill = 1 - RMSE / RMSE of the reference. Written by scripts/analysis/results_table.py."]

    def cell(r, col, fmt):
        std = r[f"{col}_std"]
        return f"{r[f'{col}_mean']:{fmt}}" + (f" ± {std:{fmt}}" if np.isfinite(std) else "")

    for sample, title in SAMPLES.items():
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
    paths.RESULTS.mkdir(exist_ok=True)
    runs.to_csv(paths.RESULTS / "master.csv", index=False, float_format="%.6f")
    table.to_csv(paths.RESULTS / "summary.csv", index=False, float_format="%.6f")
    clock = pd.DataFrame([row for site in SITES for hours in HOURS for row in clock_rows(site, hours)])
    clock.astype({"seed": "Int64"}).to_csv(paths.RESULTS / "clock.csv", index=False, float_format="%.6f")
    text = markdown(table)
    (paths.RESULTS / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
