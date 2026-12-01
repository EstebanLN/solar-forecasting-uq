#!/usr/bin/env python
"""
15_paired_comparison.py — SARIMA on the models' own sample, and paired tests.

Three steps, each resumable (results are cached in runs/paired_comparison/):

  predict   Per-sample TEST predictions of the canonical run (lowest validation
            RMSE_day, refitted runs only) of every family, cell and seed in SEEDS.
            Networks are loaded from their checkpoint. Surface-only never saved one,
            so its kept draw is retrained from the stored best_params and RNG seed.
            The RMSE_day obtained is stored next to the published one.
  sarima    Rolling-origin SARIMA in three versions:
              leaky    the published one: resample("1h").mean() labels the mean of
                       [t, t+50 min] as t, so the filter assimilates up to 50 min of
                       future at every origin (found 2026-11-30). Kept for reference.
              causal   mean of (t-50 min, t], labelled t.
              instant  10-min GHI at the full hour: causal AND the same quantity the
                       manifests score. This is the version to report.
  compare   (a) every model on the same on-the-hour test rows as SARIMA;
            (b) paired tests fusion - surface-only on the full 10-min test set.

Paired test, fixed before seeing any result: statistic = mean over seeds of
(skill_day fusion - skill_day surface); circular block bootstrap over days (blocks of
5 consecutive days, 10000 resamples) applied to both models alike; two-sided p-value
from the bootstrap distribution centred at zero; Holm over the 12 comparisons. It
treats the 3 trained networks of each family as fixed: it answers whether the
difference survives other weather, not other training seeds.
"""
from __future__ import annotations

import argparse, importlib.util, json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from solar_uq.metrics import metrics_from_arrays

SEEDS = (1, 7, 42)
CELLS = [(s, h) for s in ("elpaso", "uniandes") for h in (1, 3, 6)]
FAMS = {"surface": "surface_only", "fusion_resnet": "fusion_resnet_lstm",
        "fusion_graphsage": "fusion_graphsage_lstm", "resnet": "resnet_lstm_optuna_v2",
        "graphsage": "graphsage_lstm_optuna_v2"}
OUT = ROOT / "runs" / "paired_comparison"
DAY, BLOCK, B = 20.0, 5, 10000


def canonical(fam, site, h, seed):
    best = None
    for f in (ROOT / "runs" / FAMS[fam]).glob("*/summary.json"):
        if f.parent.name.startswith("_"):
            continue
        s = json.loads(f.read_text())
        bm = s.get("best_model") or {}
        v, t = bm.get("final_val") or s.get("final_val"), bm.get("final_test") or s.get("final_test")
        if not v or not t or s["site"] != site or s["seed"] != seed or round(s["temporal"]["horizon_hours"]) != h:
            continue
        if best is None or v["rmse_day"] < best["val"]:
            best = dict(val=v["rmse_day"], test=t["rmse_day"], s=s, dir=f.parent)
    return best


def paths(site, h):
    return (ROOT / f"data/datasets/manifest_v1/{site}/h{h}", ROOT / f"data/patches_v1/{site}/P16",
            ROOT / f"data/ground_aligned/ground_10min_utc_{site}.parquet")


def predict(fams):
    import torch, torch.nn as nn
    from solar_uq import zoo
    from solar_uq.data import (GraphSeqDataset, PatchSeqDataset, TargetNormalizer, make_loader,
                               preload_patch_cache, read_history_steps_from_manifest)
    from solar_uq.loaders import FusionGraphSeqDataset, FusionPatchSeqDataset
    from solar_uq.loaders.fusion_dataset import SurfaceSeqDataset
    from solar_uq.models.surface_only_lstm import SurfaceOnlyLSTM
    from solar_uq.train import collect_predictions, eval_model, seed_everything
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.08)   # shares the GPU with running jobs
    for site, h in CELLS:
        sd, patches, gpath = paths(site, h)
        man = {k: pd.read_parquet(sd / f"manifest_{k}.parquet") for k in ("train", "val", "test")}
        norm = TargetNormalizer.from_train(man["train"]["y"].astype(float).to_numpy())
        L = read_history_steps_from_manifest(man["train"])
        for fam in fams:
            for seed in SEEDS:
                fn = OUT / "pred" / f"{fam}_{site}_h{h}_s{seed}.npz"
                c = canonical(fam, site, h, seed)
                if fn.exists() or c is None:
                    if c is None:
                        print("sin corrida:", fam, site, h, seed, flush=True)
                    continue
                preload_patch_cache(patches)
                bp = c["s"]["optuna"]["best_params"]
                two = fam.startswith("fusion")
                if fam == "surface":
                    ts = FusionPatchSeqDataset.compute_tab_stats(man["train"], patches, norm, gpath)
                    mk = lambda m: SurfaceSeqDataset(m, patches, norm, gpath, tab_stats=ts)
                    tr, va, te = mk(man["train"]), mk(man["val"]), mk(man["test"])
                    seed_everything(seed + 1000 * c["s"]["refit"]["kept_draw"])
                    model = SurfaceOnlyLSTM(d_tab=tr.d_tab, emb_dim=bp["emb_dim"], hidden_t=bp["hidden_t"],
                                            n_lstm_layers=bp["n_lstm_layers"], dropout=bp["dropout"]).to(dev)
                    # same loop as 06e_surface_only_optuna.fit
                    tl = make_loader(tr, bp["batch_size"], shuffle=True, num_workers=2, seed=seed, device=dev)
                    vl = make_loader(va, bp["batch_size"], shuffle=False, num_workers=0, seed=seed, device=dev)
                    opt = torch.optim.Adam(model.parameters(), lr=bp["lr"], weight_decay=bp["weight_decay"])
                    best, bad, state = float("inf"), 0, None
                    for _ in range(60):
                        model.train()
                        for x, y in tl:
                            opt.zero_grad(set_to_none=True)
                            nn.functional.mse_loss(model(x.to(dev)), y.to(dev)).backward()
                            opt.step()
                        v = eval_model(model, vl, norm, DAY, dev)["rmse_day"]
                        if v < best:
                            best, bad = v, 0
                            state = {k: t.detach().clone() for k, t in model.state_dict().items()}
                        else:
                            bad += 1
                            if bad >= 8:
                                break
                    model.load_state_dict(state)
                else:
                    d_tab = 0
                    if two:
                        ts = FusionPatchSeqDataset.compute_tab_stats(man["train"], patches, norm, gpath,
                                                                     n_samples=5_000, seed=seed)
                        d_tab = ts["d_tab"]
                        DS = FusionGraphSeqDataset if fam == "fusion_graphsage" else FusionPatchSeqDataset
                        te = DS(man["test"], patches, norm, gpath, tab_stats=ts)
                    else:
                        te = (GraphSeqDataset if fam == "graphsage" else PatchSeqDataset)(man["test"], patches, norm)
                    model = zoo.build_model(fam, bp, 16, L, d_tab)
                    if not zoo.load_state(model, c["dir"] / "best_model.pt"):
                        raise SystemExit(f"sin checkpoint {c['dir']}")
                    model.to(dev)
                y, yh = collect_predictions(model, make_loader(te, 8 if "graphsage" in fam else 16, shuffle=False, num_workers=0, seed=seed,
                                                               device=dev), norm, dev, fusion=two)
                got = metrics_from_arrays(y, yh, DAY)["rmse_day"]
                tl_ns = pd.to_datetime(te.man["t_label"], utc=True).astype("int64").to_numpy() \
                    if str(te.man["t_label"].dtype).startswith("object") else \
                    pd.DatetimeIndex(pd.to_datetime(te.man["t_label"], utc=True)).as_unit("ns").asi8
                fn.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(fn, t=tl_ns, y=te.man["y"].astype(float).to_numpy(), yhat=yh,
                                    rmse_day=got, published=c["test"])
                print(f"{fam:17s}{site} h{h} s{seed} rmse_day={got:.2f} publicado={c['test']:.2f} "
                      f"dif={got - c['test']:+.2f}", flush=True)


def sarima():
    spec = importlib.util.spec_from_file_location("sar", ROOT / "scripts/05_sarima_baseline.py")
    sar = importlib.util.module_from_spec(spec); spec.loader.exec_module(sar)
    for site in ("elpaso", "uniandes"):
        g = pd.read_parquet(paths(site, 1)[2])["ghi"]
        series = {"leaky": g.resample("1h").mean(),
                  "causal": g.resample("1h", label="right", closed="right").mean(),
                  "instant": g.reindex(pd.date_range(g.index.min().ceil("1h"), g.index.max(), freq="1h"))}
        tr = [pd.to_datetime(pd.read_parquet(paths(site, h)[0] / "manifest_train.parquet")["t_label"], utc=True) for h in (1, 3, 6)]
        te = [pd.to_datetime(pd.read_parquet(paths(site, h)[0] / "manifest_test.parquet")["t_label"], utc=True) for h in (1, 3, 6)]
        t0, t1 = min(x.min() for x in tr).floor("1h"), max(x.max() for x in tr).floor("1h")
        origins = pd.DatetimeIndex(sorted(set().union(*[set(x[x.dt.minute == 0]) for x in te])))
        for name, s in series.items():
            fn = OUT / "sarima" / f"{name}_{site}.parquet"
            if fn.exists():
                continue
            s = s.asfreq("1h")
            fc = sar.rolling_forecasts(sar.fit_train(s.loc[t0:t1].copy()), s, origins, 6)
            fn.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({h: [float(fc[t].loc[t + pd.Timedelta(hours=h)]) for t in fc] for h in (1, 3, 6)},
                         index=pd.DatetimeIndex(list(fc))).rename(columns=str).to_parquet(fn)
            print("sarima", name, site, len(fc), flush=True)


def load(fam, site, h, seed):
    f = OUT / "pred" / f"{fam}_{site}_h{h}_s{seed}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return pd.DataFrame({"y": z["y"], "p": z["yhat"]}, index=pd.to_datetime(z["t"], utc=True))


def rm(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def boot(days_sse, days_n, rng):
    """days_sse: (n_days, k) daytime SSE per series; returns (B, k) RMSE by circular block bootstrap."""
    D = len(days_n)
    nb = int(np.ceil(D / BLOCK))
    out = np.empty((B, days_sse.shape[1]))
    for b in range(B):
        idx = ((rng.integers(0, D, nb)[:, None] + np.arange(BLOCK)) % D).ravel()[:D]
        out[b] = np.sqrt(days_sse[idx].sum(0) / days_n[idx].sum())
    return out


def compare():
    rng = np.random.default_rng(20261130)
    res = {"same_sample": {}, "paired": {}}
    print("== misma muestra (origenes en punto, y >= 20), skill_day vs persistencia")
    for site, h in CELLS:
        g = pd.read_parquet(paths(site, h)[2])["ghi"]
        base = load("surface", site, h, SEEDS[0])
        S = {n: pd.read_parquet(OUT / "sarima" / f"{n}_{site}.parquet")[str(h)] for n in ("leaky", "causal", "instant")}
        cols = {f"sarima_{n}": s.reindex(base.index) for n, s in S.items()}
        for fam in FAMS:
            for sd in SEEDS:
                d = load(fam, site, h, sd)
                if d is not None:
                    cols[f"{fam}|{sd}"] = d["p"].reindex(base.index)
        X = pd.DataFrame(cols); X["pers"] = g.reindex(base.index); X["y"] = base["y"]
        X = X[(X.index.minute == 0) & (X["y"] >= DAY)].dropna()
        p = rm(X["y"], X["pers"])
        row = {"n": len(X)}
        for c in X:
            if c.startswith("sarima"):
                row[c] = 1 - rm(X["y"], X[c]) / p
        for fam in FAMS:
            v = [1 - rm(X["y"], X[c]) / p for c in X if c.startswith(fam + "|")]
            if v:
                row[fam] = [float(np.mean(v)), len(v)]
        res["same_sample"][f"{site}_h{h}"] = row
        print(site, h, {k: (round(v, 3) if isinstance(v, float) else ([round(v[0], 3), v[1]] if isinstance(v, list) else v)) for k, v in row.items()}, flush=True)

    print("== prueba pareada fusion - superficie (test completo a 10 min)")
    tests = []
    for fam in ("fusion_resnet", "fusion_graphsage"):
        for site, h in CELLS:
            g = pd.read_parquet(paths(site, h)[2])["ghi"]
            pairs = [(sd, load(fam, site, h, sd), load("surface", site, h, sd)) for sd in SEEDS]
            pairs = [(sd, a, b) for sd, a, b in pairs if a is not None and b is not None]
            idx = pairs[0][1].index
            E = pd.DataFrame({f"f{sd}": (a["p"] - a["y"]) ** 2 for sd, a, _ in pairs})
            for sd, _, b in pairs:
                E[f"s{sd}"] = (b["p"] - b["y"]).reindex(idx) ** 2
            E["pers"] = (g.reindex(idx) - pairs[0][1]["y"]) ** 2
            E = E[(pairs[0][1]["y"] >= DAY)].dropna()
            day = (E.index - pd.Timedelta(hours=5)).floor("D")       # local days (UTC-5)
            sse, n = E.groupby(day).sum().to_numpy(), E.groupby(day).size().to_numpy()
            k = len(pairs)
            stat = lambda R: ((1 - R[..., :k] / R[..., -1:]) - (1 - R[..., k:2 * k] / R[..., -1:]))
            per = stat(np.sqrt(sse.sum(0) / n.sum()))
            bs = stat(boot(sse, n, rng)).mean(-1)
            d = float(per.mean())
            lo, hi = np.percentile(bs, [2.5, 97.5])
            pv = float((1 + (np.abs(bs - d) >= abs(d)).sum()) / (B + 1))
            tests.append([fam, site, h, k, d, float(lo), float(hi), pv, [round(float(x), 3) for x in per], len(n)])
    order = np.argsort([t[7] for t in tests]); m, run = len(tests), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * tests[j][7])); tests[j].append(run)
    for t in tests:
        print(f"{t[0]:17s}{t[1]:9s}h{t[2]} semillas={t[3]} dias={t[9]} dif={t[4]:+.3f} IC95[{t[5]:+.3f},{t[6]:+.3f}] p={t[7]:.4f} Holm={t[10]:.4f} por semilla {t[8]}")
        res["paired"][f"{t[0]}_{t[1]}_h{t[2]}"] = dict(n_seeds=t[3], diff=t[4], ci=[t[5], t[6]], p=t[7], p_holm=t[10], per_seed=t[8], n_days=t[9])
    (OUT / "summary.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["predict", "sarima", "compare", "all"])
    ap.add_argument("--fams", nargs="+", default=list(FAMS))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore")
    if a.step in ("sarima", "all"):
        sarima()
    if a.step in ("predict", "all"):
        predict(a.fams)
    if a.step in ("compare", "all"):
        compare()
