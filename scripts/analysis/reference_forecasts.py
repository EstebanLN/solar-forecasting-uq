#!/usr/bin/env python
"""
scripts/analysis/reference_forecasts.py — score the stored test predictions against the
reference forecasts of the solar literature (src/solar_uq/baselines/reference.py).

Nothing is trained and no GPU is used. It reads, on a machine that holds data/:
  runs/paired_comparison/pred/*.npz              point forecasts (paired_comparison.py predict)
  runs/paired_comparison/sarima/instant_*.parquet causal SARIMA
  runs/*_combined_uq/*_M3/per_sample.npz         predictive bands (combined_uq.py)

Two test samples, both with y >= 20 W/m2:
  reported   every row of the manifest, as in the tables published so far
  measured   without the rows whose origin or target is not a measurement (GHI interpolated
             across a gap, or daytime irradiance with the sun below the horizon)

The references are fitted on the training split, always without the unmeasured values.
SARIMA is scored on the on-the-hour rows, with every reference recomputed on those rows.

Usage:
    python scripts/analysis/reference_forecasts.py      # -> runs/reference_forecasts/summary.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from solar_uq import paths
from solar_uq.baselines.reference import LEVELS, ReferenceForecaster
from solar_uq.clearsky import clear_sky_ghi, not_measured
from solar_uq.intervals import Z, gaussian_crps, interval_score, quantile_crps
from solar_uq.provenance import provenance
from solar_uq.run_select import REPORT_SEEDS

DAY = 20.0
PRED = paths.RUNS / "paired_comparison"
FAMILIES = ("surface", "fusion_resnet", "fusion_graphsage", "resnet", "graphsage")


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def skills(y, p, refs):
    r = rmse(y, p)
    return {"rmse_day": r, **{f"skill_vs_{n}": 1 - r / rmse(y, q) for n, q in refs.items()}}


def points(site, h, origins, y, refs, rows):
    """Scores of every reference and model on the rows selected by the mask."""
    out = {"n": int(rows.sum()),
           "references": {n: skills(y[rows], p[rows], {k: v[rows] for k, v in refs.items()}) for n, p in refs.items()}}
    for fam in FAMILIES:
        per_seed = []
        for seed in REPORT_SEEDS:
            f = PRED / "pred" / f"{fam}_{site}_h{h}_s{seed}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            p = pd.Series(z["yhat"], pd.to_datetime(z["t"], utc=True)).reindex(origins).to_numpy()
            ok = rows & np.isfinite(p)
            per_seed.append(skills(y[ok], p[ok], {k: v[ok] for k, v in refs.items()}))
        if per_seed:
            out[fam] = {k: [float(np.mean([s[k] for s in per_seed])), float(np.std([s[k] for s in per_seed], ddof=1))]
                        for k in per_seed[0]}
    s = pd.read_parquet(PRED / "sarima" / f"instant_{site}.parquet")[str(h)].reindex(origins).to_numpy()
    ok = rows & (origins.minute == 0) & np.isfinite(s)
    out["sarima_on_the_hour"] = {"n": int(ok.sum()), **skills(y[ok], s[ok], {k: v[ok] for k, v in refs.items()})}
    return out


def band(y, mu, sigma):
    z = Z["90"]
    return {"coverage90": float(np.mean(np.abs(y - mu) <= z * sigma)), "width90": float(np.mean(2 * z * sigma)),
            "interval_score90": interval_score(y, mu - z * sigma, mu + z * sigma, 0.1), "crps": gaussian_crps(y, mu, sigma)}


def quantile_band(y, q):
    lo, hi = (np.stack([np.interp(p, LEVELS, r) for r in q]) for p in (0.05, 0.95))
    return {"coverage90": float(np.mean((y >= lo) & (y <= hi))), "width90": float(np.mean(hi - lo)),
            "interval_score90": interval_score(y, lo, hi, 0.1), "crps": quantile_crps(y, q)}


def satellite_rows(site, h, origins):
    """Manifest rows the satellite models score: those with every patch of the history on disk."""
    z = np.load(PRED / "pred" / f"resnet_{site}_h{h}_s{REPORT_SEEDS[0]}.npz")
    return origins.isin(pd.to_datetime(z["t"], utc=True))


def bands(site, h, origins, y, quant, rows):
    """Every band of a cell, references included, on the rows the satellite models score."""
    sat = satellite_rows(site, h, origins)
    y, rows, quant = y[sat], rows[sat], {n: q[sat] for n, q in quant.items()}
    out = {n: quantile_band(y[rows], q[rows]) for n, q in quant.items()}
    for d in sorted(paths.RUNS.glob(f"*_combined_uq/{site}_H{h * 6}_*_M3")):
        f = d / "per_sample.npz"
        if not f.exists():
            continue
        z = np.load(f)
        if len(z["y"]) != len(y) or not np.allclose(z["y"], y, atol=0.01):
            raise SystemExit(f"{paths.rel(d)} does not match the test manifest")
        mu, epi = z["mu"][rows], z["sigma_epi"][rows]
        arch = d.parent.name.removesuffix("_combined_uq")
        out[f"{arch}_epistemic"] = band(y[rows], mu, epi)
        s = band(y[rows], mu, np.hypot(epi, z["sigma_a"][rows]))
        w = np.quantile(np.abs(y[rows] - mu), 0.9)
        s["interval_score90_constant_width"] = interval_score(y[rows], mu - w, mu + w, 0.1)
        for n in quant:
            s[f"crps_skill_vs_{n}"] = 1 - s["crps"] / out[n]["crps"]
            s[f"interval_skill_vs_{n}"] = 1 - s["interval_score90"] / out[n]["interval_score90"]
        out[f"{arch}_combined"] = s
    return out


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    res = {"provenance": provenance(), "cells": {}}
    for site in ("elpaso", "uniandes"):
        ghi = pd.read_parquet(paths.ground_parquet(site))["ghi"]
        assert (ghi.index.to_series().diff().dropna() == pd.Timedelta("10min")).all()
        cs = clear_sky_ghi(site, ghi.index)
        bad = not_measured(ghi, cs)
        for h in (1, 3, 6):
            man = {k: pd.read_parquet(paths.manifest_dir(site, h) / f"manifest_{k}.parquet") for k in ("train", "val", "test")}
            t = {k: pd.DatetimeIndex(pd.to_datetime(m["t_label"], utc=True)) for k, m in man.items()}
            step = pd.Timedelta(hours=h)
            ref = ReferenceForecaster(ghi, cs, bad, h).fit(t["train"])
            origins, y = t["test"], man["test"]["y"].to_numpy(float)
            point, quant = ref.point(origins), ref.quantiles(origins)
            flagged = {k: (bad.reindex(i).to_numpy() | bad.reindex(i + step).to_numpy()) for k, i in t.items()}
            seen = (y >= DAY) & np.isfinite(point["persistence"])
            cell = {"alpha": ref.alpha, "mean_k": ref.mean_k,
                    "unmeasured_daytime_share": {k: float(flagged[k][man[k]["y"] >= DAY].mean()) for k in man}}
            for name, rows in (("reported", seen), ("measured", seen & ~flagged["test"])):
                cell[name] = {"point": points(site, h, origins, y, point, rows), "bands": bands(site, h, origins, y, quant, rows)}
            res["cells"][f"{site}_h{h}"] = cell
            show(site, h, cell)
    out = paths.RUNS / "reference_forecasts"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=2))


def show(site, h, cell):
    print(f"\n== {site} {h} h  alpha={cell['alpha']:.3f} mean_k={cell['mean_k']:.3f} "
          f"sin medir={ {k: round(v, 3) for k, v in cell['unmeasured_daytime_share'].items()} }")
    for name in ("reported", "measured"):
        P, B = cell[name]["point"], cell[name]["bands"]
        print(f" {name} n={P['n']}  RMSE refs:", {k: round(v["rmse_day"], 1) for k, v in P["references"].items()})
        for m in (*FAMILIES, "sarima_on_the_hour"):
            if m in P:
                g = lambda k: P[m][k][0] if isinstance(P[m][k], list) else P[m][k]
                print(f"   {m:20s} rmse {g('rmse_day'):6.1f}  skill pers {g('skill_vs_persistence'):+.3f}  "
                      f"smart {g('skill_vs_smart_persistence'):+.3f}  cliper {g('skill_vs_cliper'):+.3f}")
        for m, s in B.items():
            print(f"   band {m:22s} cov {s['coverage90']:.3f} width {s['width90']:6.0f} IS {s['interval_score90']:6.0f} crps {s['crps']:6.1f}"
                  + (f"  CRPSS chpeen {s['crps_skill_vs_ch_peen']:+.3f} dressed {s['crps_skill_vs_dressed_cliper']:+.3f}"
                     f"  ISS dressed {s['interval_skill_vs_dressed_cliper']:+.3f}" if "crps_skill_vs_ch_peen" in s else ""))


if __name__ == "__main__":
    main()
