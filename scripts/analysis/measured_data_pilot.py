#!/usr/bin/env python
"""
scripts/analysis/measured_data_pilot.py — do the unmeasured El Paso values change the models?

Part of the El Paso GHI record is not a measurement (solar_uq.clearsky.not_measured): gaps filled
by linear interpolation, and daytime-level readings with the sun below the horizon. This pilot
retrains two models of every horizon and report seed with their tuned hyperparameters, in two arms
that share the code, the protocol and the random seeds of every draw:

  all        the manifests as used so far
  measured   training and validation rows whose target, origin and whole history are measured;
             target and feature statistics are recomputed on them

Each arm keeps, of 3 draws, the one with the lowest daytime RMSE on its own validation rows, the
protocol of the tuned runs. Both are scored on the same measured test rows (origin and target).

Criterion, fixed on 2026-12-27 before any run: a cell is affected if the difference measured - all
in test daytime RMSE has the same sign in the three seeds and its mean exceeds 1 % of the RMSE of
the arm 'all', the size of the smallest effects the comparison between models reports.

Usage:
    python scripts/analysis/measured_data_pilot.py train --model surface_only --hours_ahead 6 --seed 42 --arm measured
    python scripts/analysis/measured_data_pilot.py compare      # -> runs/measured_data_pilot/summary.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from solar_uq import paths
from solar_uq.clearsky import clear_sky_ghi, not_measured
from solar_uq.metrics import metrics_from_arrays
from solar_uq.provenance import provenance
from solar_uq.run_select import REPORT_SEEDS

SITE, DAY = "elpaso", 20.0
OUT = paths.RUNS / "measured_data_pilot"
MODELS = ("surface_only", "fusion_resnet")


def flags() -> pd.Series:
    ghi = pd.read_parquet(paths.ground_parquet(SITE))["ghi"]
    return not_measured(ghi, clear_sky_ghi(SITE, ghi.index))


def cell_name(model, hours, seed, arm):
    return f"{model}_{SITE}_h{hours}_s{seed}_{arm}"


def tuned_params(model, hours, seed):
    """Hyperparameters of the canonical run (lowest validation RMSE_day among refitted runs)."""
    if model == "fusion_resnet":
        from solar_uq.zoo import canonical_run
        c = canonical_run(model, SITE, hours, seed)
        return c["best_params"], c["run_dir"].name
    best = None
    for f in sorted((paths.RUNS / "surface_only").glob(f"{SITE}_H{hours * 6}_*_seed{seed}_*/summary.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        v = (s.get("final_val") or {}).get("rmse_day")
        if v is not None and (best is None or v < best[0]):
            best = (v, s["optuna"]["best_params"], f.parent.name)
    return best[1], best[2]


def train(a):
    import torch

    from solar_uq import zoo
    from solar_uq.data import (TargetNormalizer, drop_unmeasured, make_loader, preload_patch_cache,
                               read_history_steps_from_manifest)
    from solar_uq.loaders import FusionPatchSeqDataset
    from solar_uq.loaders.fusion_dataset import SurfaceSeqDataset
    from solar_uq.models.surface_only_lstm import SurfaceOnlyLSTM
    from solar_uq.train import collect_predictions, eval_model, fit_surface_only, seed_everything, train_one_model

    out = OUT / cell_name(a.model, a.hours_ahead, a.seed, a.arm)
    if (out / "summary.json").exists():
        print("ya hecha:", out.name)
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fusion = a.model == "fusion_resnet"
    bp, source = tuned_params(a.model, a.hours_ahead, a.seed)
    sd, patches, ground = paths.manifest_dir(SITE, a.hours_ahead), paths.patch_dir(SITE, 16), paths.ground_parquet(SITE)
    preload_patch_cache(patches)
    man = {k: pd.read_parquet(sd / f"manifest_{k}.parquet") for k in ("train", "val", "test")}
    rows = {f"{k}_all": len(m) for k, m in man.items()}
    if a.arm == "measured":
        bad = flags()
        man.update({k: drop_unmeasured(man[k], bad) for k in ("train", "val")})
    rows.update({k: len(m) for k, m in man.items()})
    print(out.name, rows, source, flush=True)

    norm = TargetNormalizer.from_train(man["train"]["y"].astype(float).to_numpy())
    L = read_history_steps_from_manifest(man["train"])
    extra = dict(n_samples=5_000, seed=a.seed) if fusion else {}     # as each tuning script does
    stats = FusionPatchSeqDataset.compute_tab_stats(man["train"], patches, norm, ground, **extra)
    DS = FusionPatchSeqDataset if fusion else SurfaceSeqDataset
    ds = {k: DS(m, patches, norm, ground, tab_stats=stats) for k, m in man.items()}
    loader = lambda k, shuffle=False: make_loader(ds[k], bp["batch_size"], shuffle=shuffle, seed=a.seed, device=dev,
                                                  num_workers=a.num_workers if shuffle else 0)
    t0, best, draws = time.time(), None, []
    for draw in range(1, a.draws + 1):
        seed_everything(a.seed + 1000 * draw)
        if fusion:
            model = zoo.build_model("fusion_resnet", bp, 16, L, stats["d_tab"]).to(dev)
            v = train_one_model(model=model, train_loader=loader("train", True), val_loader=loader("val"),
                                normalizer=norm, lr=bp["lr"], weight_decay=bp["weight_decay"],
                                l1_reg=bp.get("l1_reg", 0.0), use_amp=dev == "cuda", epochs=a.epochs or 30, patience=8,
                                day_threshold=DAY, device=dev, fusion=True)["final_val"]["rmse_day"]
        else:
            model = SurfaceOnlyLSTM(d_tab=ds["train"].d_tab, emb_dim=bp["emb_dim"], hidden_t=bp["hidden_t"],
                                    n_lstm_layers=bp["n_lstm_layers"], dropout=bp["dropout"]).to(dev)
            v = fit_surface_only(model, ds["train"], ds["val"], norm, bp, a.seed, dev, epochs=a.epochs or 60,
                                 num_workers=a.num_workers, day_threshold=DAY)
        draws.append(float(v))
        print(f"  tirada {draw}: val_rmse_day={v:.2f}  {time.time() - t0:.0f}s", flush=True)
        if best is None or v < best[0]:
            best = (float(v), {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}, draw)
    model.load_state_dict(best[1])
    _, yhat = collect_predictions(model, loader("test"), norm, dev, fusion=fusion)
    test = ds["test"].man
    y = test["y"].to_numpy(float)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "test_pred.npz", y=y, yhat=yhat,
                        t=pd.DatetimeIndex(pd.to_datetime(test["t_label"], utc=True)).as_unit("ns").asi8)
    torch.save({"model_state": best[1]}, out / "best_model.pt")
    (out / "summary.json").write_text(json.dumps({
        "provenance": provenance(), "model": a.model, "site": SITE, "horizon_hours": a.hours_ahead, "seed": a.seed,
        "arm": a.arm, "hyperparameters_from": source, "best_params": bp, "rows": rows,
        "target_norm": {"mean": norm.mean, "std": norm.std},
        "draws_val_rmse_day": draws, "kept_draw": best[2], "epochs_cap": a.epochs,
        "final_test_every_row": metrics_from_arrays(y, yhat, DAY), "train_seconds_total": time.time() - t0}, indent=2))
    print("guardado", paths.rel(out), flush=True)


def compare():
    from solar_uq.baselines.reference import ReferenceForecaster

    ghi = pd.read_parquet(paths.ground_parquet(SITE))["ghi"]
    cs, bad = clear_sky_ghi(SITE, ghi.index), flags()
    res = {"provenance": provenance(), "cells": {}}
    for h in (1, 3, 6):
        tr = pd.read_parquet(paths.manifest_dir(SITE, h) / "manifest_train.parquet")
        ref = ReferenceForecaster(ghi, cs, bad, h).fit(pd.DatetimeIndex(pd.to_datetime(tr["t_label"], utc=True)))
        for model in MODELS:
            per_seed = {}
            for seed in REPORT_SEEDS:
                r = {}
                for arm in ("all", "measured"):
                    d = OUT / cell_name(model, h, seed, arm)
                    if not (d / "summary.json").exists() or json.loads((d / "summary.json").read_text())["epochs_cap"]:
                        break
                    z = np.load(d / "test_pred.npz")
                    t = pd.to_datetime(z["t"], utc=True)
                    ok = ((z["y"] >= DAY) & ~bad.reindex(t).to_numpy(bool)
                          & ~bad.reindex(t + pd.Timedelta(hours=h)).to_numpy(bool))
                    rmse = lambda p: float(np.sqrt(np.mean((p[ok] - z["y"][ok]) ** 2)))
                    r[arm] = rmse(z["yhat"])
                    r[f"skill_vs_cliper_{arm}"] = 1 - r[arm] / rmse(ref.point(t)["cliper"])
                if len(r) == 4:
                    per_seed[seed] = {**r, "diff": r["measured"] - r["all"]}
            if not per_seed:
                continue
            d = [v["diff"] for v in per_seed.values()]
            base = float(np.mean([v["all"] for v in per_seed.values()]))
            cell = {"per_seed": per_seed, "mean_diff": float(np.mean(d)), "mean_diff_pct": 100 * float(np.mean(d)) / base,
                    "complete": len(d) == len(REPORT_SEEDS)}
            cell["affected"] = bool(cell["complete"] and len({np.sign(x) for x in d}) == 1 and abs(cell["mean_diff_pct"]) > 1)
            res["cells"][f"{model}_h{h}"] = cell
            print(f"{model:14s} {h} h  all {base:6.1f}  dif {cell['mean_diff']:+5.1f} W/m2 ({cell['mean_diff_pct']:+.1f} %)  "
                  f"por semilla {[round(x, 1) for x in d]}  skill CLIPER "
                  f"{np.mean([v['skill_vs_cliper_all'] for v in per_seed.values()]):+.3f} -> "
                  f"{np.mean([v['skill_vs_cliper_measured'] for v in per_seed.values()]):+.3f}  "
                  f"{'AFECTADA' if cell['affected'] else 'sin cambio' if cell['complete'] else 'incompleta'}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["train", "compare"])
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--hours_ahead", type=int, choices=[1, 3, 6])
    p.add_argument("--seed", type=int, choices=REPORT_SEEDS)
    p.add_argument("--arm", choices=["all", "measured"])
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--epochs", type=int, default=None, help="cap for a smoke test; such a run is left out of compare")
    p.add_argument("--num_workers", type=int, default=2)
    a = p.parse_args()
    if a.step == "compare":
        compare()
    elif None in (a.model, a.hours_ahead, a.seed, a.arm):
        p.error("train needs --model, --hours_ahead, --seed and --arm")
    else:
        train(a)
