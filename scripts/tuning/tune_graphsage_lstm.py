#!/usr/bin/env python
"""
scripts/tuning/tune_graphsage_lstm.py — Optuna HPO for the improved GraphSAGE+LSTM.

Extended search space vs the original notebook:
  - n_sage_layers [2, 3, 4]
  - hidden_g up to 256 (was 128)
  - input_bn [True, False]
  - concat_agg [True, False]  — standard SAGEConv vs additive
  - n_lstm_layers [1, 2]
  - k_neighbors [4, 8, 12, 16] — tuned weighted k-NN graph (v2 only)
  - l1_reg [0, 1e-5, 1e-4, 1e-3]
  - LR range extended downward to 5e-5

Objective: minimise val RMSE_day.

Usage (from project root):
    python scripts/tuning/tune_graphsage_lstm.py
    python scripts/tuning/tune_graphsage_lstm.py --site elpaso --seed 7 --n_trials 50
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ------------------------------------------------------------------
# Resolve project root and add src/ to path
# ------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from solar_uq.data import (
    TargetNormalizer,
    GraphSeqDataset,
    make_loader,
    preload_patch_cache,
    read_history_steps_from_manifest,
)
from solar_uq.loaders import FusionGraphSeqDataset, FusionPatchSeqDataset, n_tab_features
from solar_uq.metrics import eval_persistence, skill_score
from solar_uq.models.graphsage_lstm import (
    GraphSAGE_LSTM,
    build_edge_index_8n,
    build_weighted_knn_edge_index,
)
from solar_uq.models.fusion.fusion_graphsage_lstm import FusionGraphSAGE_LSTM
from solar_uq.train import seed_everything, train_one_model, eval_model


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GraphSAGE+LSTM Optuna tuning")
    p.add_argument("--site",          default="uniandes", choices=["uniandes", "elpaso"])
    p.add_argument("--hours_ahead",   type=int,   default=6, choices=[1, 3, 6])
    p.add_argument("--seed",          type=int,   default=42)
    p.add_argument("--patch",         type=int,   default=16)
    p.add_argument("--n_trials",      type=int,   default=75)
    p.add_argument("--refit_draws",   type=int,   default=3,
                   help="draws of the final retraining; the one with the lowest "
                        "validation RMSE_day is kept. 1 restores the old "
                        "single-draw behaviour.")
    p.add_argument("--debug",         action="store_true")
    p.add_argument("--num_workers",   type=int,   default=0)
    p.add_argument("--day_threshold", type=float, default=20.0)
    p.add_argument("--runs_root",       default=None,
                   help="Directorio raíz donde guardar los runs "
                        "(default: runs/graphsage_lstm_optuna or runs/fusion_graphsage_lstm)")
    p.add_argument("--fusion",          action="store_true",
                   help="Use FusionGraphSAGE_LSTM + FusionGraphSeqDataset (satellite + surface)")
    p.add_argument("--surface_parquet", default=None,
                   help="Path to ground_10min_utc_{site}.parquet (required when --fusion)")
    return p.parse_args()


# ------------------------------------------------------------------
# Optuna objective
# ------------------------------------------------------------------
def make_objective(
    train_ds, val_ds,
    normalizer: TargetNormalizer,
    patch: int,
    device: str,
    seed: int,
    day_threshold: float,
    use_amp: bool,
    fusion: bool = False,
    d_tab: int = 0,
):
    def objective(trial: optuna.Trial) -> float:
        hidden_g      = trial.suggest_categorical("hidden_g",      [64, 96, 128, 192, 256])
        n_sage_layers = trial.suggest_categorical("n_sage_layers", [2, 3, 4])
        hidden_t      = trial.suggest_categorical("hidden_t",      [64, 96, 128, 192, 256])
        n_lstm_layers = trial.suggest_categorical("n_lstm_layers", [1, 2])
        input_bn      = trial.suggest_categorical("input_bn",      [True, False])
        concat_agg    = trial.suggest_categorical("concat_agg",    [True, False])
        dropout_head  = trial.suggest_categorical("dropout_head",  [0.0, 0.1, 0.2])
        k_neighbors   = trial.suggest_categorical("k_neighbors",   [4, 8, 12, 16])
        lr            = trial.suggest_float("lr", 5e-5, 2e-3, log=True)
        weight_decay  = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
        l1_reg        = trial.suggest_categorical("l1_reg", [0.0, 1e-5, 1e-4, 1e-3])
        batch_size    = trial.suggest_categorical("batch_size", [8, 16, 32])

        # num_workers=4 + 'spawn' (see scripts/tuning/tune_resnet_lstm.py): spawned
        # workers dodge the fork-after-cuda-init crash and parallelise data
        # loading across idle cores (~2x faster/batch, no extra GPU memory).
        # val_loader uses 0 workers ON PURPOSE: validation runs once per epoch
        # over a smaller split, so extra processes buy little speed but each
        # costs ~0.7 GB of RAM. With persistent_workers, giving both loaders 4
        # workers pinned ~8 processes per job and drove the machine into swap
        # when several jobs ran concurrently.
        train_loader = make_loader(train_ds, batch_size, shuffle=True,  num_workers=4, seed=seed, device=device)
        val_loader   = make_loader(val_ds,   batch_size, shuffle=False, num_workers=0, seed=seed, device=device)

        edge_index, edge_weight = build_weighted_knn_edge_index(patch, k_neighbors)

        if fusion:
            tab_hidden = trial.suggest_categorical("tab_hidden", [32, 64, 128])
            model = FusionGraphSAGE_LSTM(
                in_dim=16,
                hidden_g=hidden_g,
                n_sage_layers=n_sage_layers,
                hidden_t=hidden_t,
                n_lstm_layers=n_lstm_layers,
                dropout_head=dropout_head,
                input_bn=input_bn,
                concat_agg=concat_agg,
                d_tab=d_tab,
                tab_hidden=tab_hidden,
                edge_index=edge_index,
                edge_weight=edge_weight,
            ).to(device)
        else:
            model = GraphSAGE_LSTM(
                in_dim=16,
                hidden_g=hidden_g,
                n_sage_layers=n_sage_layers,
                hidden_t=hidden_t,
                n_lstm_layers=n_lstm_layers,
                dropout_head=dropout_head,
                input_bn=input_bn,
                concat_agg=concat_agg,
                edge_index=edge_index,
                edge_weight=edge_weight,
            ).to(device)

        try:
            out = train_one_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                normalizer=normalizer,
                lr=lr,
                weight_decay=weight_decay,
                l1_reg=l1_reg,
                use_amp=use_amp,
                epochs=20,
                patience=6,
                day_threshold=day_threshold,
                device=device,
                fusion=fusion,
                optuna_trial=trial,
            )
        except torch.cuda.OutOfMemoryError as e:
            del model
            torch.cuda.empty_cache()
            raise optuna.TrialPruned(
                f"CUDA OOM: hidden_g={hidden_g}, n_sage_layers={n_sage_layers}, "
                f"batch_size={batch_size}, patch={patch} (N={patch*patch} graph nodes): {e}"
            )

        vm = out["final_val"]
        trial.set_user_attr("best_epoch",          out["best_epoch"])
        trial.set_user_attr("val_rmse",            float(vm["rmse"]))
        trial.set_user_attr("val_rmse_day",        float(vm["rmse_day"]))
        trial.set_user_attr("val_mae",             float(vm["mae"]))
        trial.set_user_attr("val_mae_day",         float(vm["mae_day"]))
        trial.set_user_attr("train_seconds_total", float(out["train_seconds_total"]))
        trial.set_user_attr("n_params",            int(sum(p.numel() for p in model.parameters())))

        # Suelta la VRAM del trial antes del siguiente. Sin esto el caching
        # allocator conserva cada bloque que llego a reservar, asi que un
        # estudio sube al maximo historico de su trial mas grande y lo mantiene
        # durante dias: el 2026-11-06 un estudio ocupaba 8.4 GB de una GPU de
        # 16.3 GB y dejaba el resto de la maquina sin sitio. empty_cache solo
        # se alcanzaba por la rama de CUDA OOM, es decir cuando ya era tarde.
        result = float(vm["rmse_day"])
        del model, out
        torch.cuda.empty_cache()
        return result

    return objective


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main() -> None:
    args = parse_args()

    # Directories
    DATASET_ROOT = PROJECT_ROOT / "data" / "datasets" / "manifest_v1"
    GROUND_DIR   = PROJECT_ROOT / "data" / "ground_aligned"
    default_runs = "fusion_graphsage_lstm" if args.fusion else "graphsage_lstm_optuna"
    RUNS_ROOT    = Path(args.runs_root) if args.runs_root else PROJECT_ROOT / "runs" / default_runs
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)

    SITE_DIR = DATASET_ROOT / args.site / f"h{args.hours_ahead}"
    assert SITE_DIR.exists(), f"Missing dataset dir: {SITE_DIR}"

    PATCHES_ROOT = PROJECT_ROOT / "data" / "patches_v1" / args.site / f"P{args.patch}"
    assert PATCHES_ROOT.exists(), f"Missing patch store: {PATCHES_ROOT}"
    preload_patch_cache(PATCHES_ROOT)

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP = (DEVICE == "cuda")
    print(f"DEVICE={DEVICE} | site={args.site} | hours_ahead={args.hours_ahead} | seed={args.seed} | n_trials={args.n_trials}")

    # Dataset meta
    with open(SITE_DIR / "dataset_meta.json", encoding="utf-8") as f:
        meta = json.load(f)

    FREQ_MIN  = int(meta["freq_min"])
    H         = int(meta["horizon_steps"])
    GRID_SIZE = int(meta["grid_size"])

    # Manifests
    train_man = pd.read_parquet(SITE_DIR / "manifest_train.parquet")
    val_man   = pd.read_parquet(SITE_DIR / "manifest_val.parquet")
    test_man  = pd.read_parquet(SITE_DIR / "manifest_test.parquet")

    L = read_history_steps_from_manifest(train_man)
    print(f"H={H} ({H*FREQ_MIN/60:.1f}h) | L={L} ({L*FREQ_MIN/60:.1f}h)")

    if args.debug:
        train_man = train_man.sample(n=4000, random_state=args.seed).reset_index(drop=True)
        val_man   = val_man.sample(n=1200,  random_state=args.seed).reset_index(drop=True)
        test_man  = test_man.sample(n=1200, random_state=args.seed).reset_index(drop=True)

    seed_everything(args.seed)

    # Ground truth & persistence baseline
    ground_path = GROUND_DIR / f"ground_10min_utc_{args.site}.parquet"
    ground = pd.read_parquet(ground_path)
    baseline_train = eval_persistence(train_man, ground, args.day_threshold)
    baseline_val   = eval_persistence(val_man,   ground, args.day_threshold)
    baseline_test  = eval_persistence(test_man,  ground, args.day_threshold)
    print(f"Persistence test: RMSE={baseline_test['rmse']:.1f}  RMSE_day={baseline_test['rmse_day']:.1f}")

    # Normalizer, graph structure, datasets
    y_train_arr = train_man["y"].astype(float).to_numpy()
    normalizer  = TargetNormalizer.from_train(y_train_arr)

    N_NODES = args.patch * args.patch
    print(f"Graph: {N_NODES} nodes | k_neighbors in {[4, 8, 12, 16]} (chosen per trial)")

    if args.fusion:
        if args.surface_parquet is None:
            surface_path = PROJECT_ROOT / "data" / "ground_aligned" / f"ground_10min_utc_{args.site}.parquet"
        else:
            surface_path = Path(args.surface_parquet)
        assert surface_path.exists(), f"Missing surface parquet: {surface_path}"
        print(f"Fusion mode: computing tab_stats from training split ...")
        tab_stats = FusionPatchSeqDataset.compute_tab_stats(
            train_man, PATCHES_ROOT, normalizer, surface_path,
            n_samples=5_000, seed=args.seed,
        )
        D_TAB = tab_stats["d_tab"]
        print(f"  d_tab={D_TAB}  feature_cols={tab_stats['feature_cols']}")
        train_ds = FusionGraphSeqDataset(train_man, PATCHES_ROOT, normalizer, surface_path, tab_stats=tab_stats)
        val_ds   = FusionGraphSeqDataset(val_man,   PATCHES_ROOT, normalizer, surface_path, tab_stats=tab_stats)
        test_ds  = FusionGraphSeqDataset(test_man,  PATCHES_ROOT, normalizer, surface_path, tab_stats=tab_stats)
    else:
        tab_stats    = None
        D_TAB        = 0
        surface_path = None
        train_ds = GraphSeqDataset(train_man, PATCHES_ROOT, normalizer)
        val_ds   = GraphSeqDataset(val_man,   PATCHES_ROOT, normalizer)
        test_ds  = GraphSeqDataset(test_man,  PATCHES_ROOT, normalizer)

    # Optuna study with PERSISTENT SQLite storage: an interrupted run resumes
    # from the DB instead of restarting from scratch. STUDY_NAME must be unique
    # per (site, horizon, seed) so different combos never share a study.
    prefix     = "fusion_graphsage_lstm" if args.fusion else "graphsage_lstm"
    STUDY_NAME = f"{prefix}_{args.site}_h{args.hours_ahead}_s{args.seed}_P{args.patch}"
    if args.debug:  # never resume (or pollute) the real study from a smoke run
        STUDY_NAME += "_debug"
    storage_dir = PROJECT_ROOT / "runs" / "optuna_storage"
    storage_dir.mkdir(parents=True, exist_ok=True)
    storage_url = f"sqlite:///{storage_dir / (STUDY_NAME + '.db')}"
    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=storage_url,
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
    )

    # Only count finished trials toward the budget, so a resumed study runs the
    # remaining trials (not n_trials more), and stale RUNNING trials don't inflate it.
    _done_states = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    n_done = sum(1 for t in study.trials if t.state in _done_states)
    n_remaining = max(0, args.n_trials - n_done)
    print(f"\nStarting Optuna ({n_done} finished in storage, {n_remaining} remaining of {args.n_trials}) ...")
    if n_remaining > 0:
        study.optimize(
            make_objective(train_ds, val_ds, normalizer, args.patch, DEVICE, args.seed, args.day_threshold, USE_AMP,
                           fusion=args.fusion, d_tab=D_TAB),
            n_trials=n_remaining,
            n_jobs=1,
            show_progress_bar=True,
            catch=(AssertionError,),
        )

    best = study.best_trial
    print(f"\nBest trial #{best.number}: val_rmse_day={best.value:.2f}")
    for k, v in best.params.items():
        print(f"  {k}: {v}")

    # Trials dataframe
    rows = []
    for t in study.trials:
        row = {"number": t.number, "state": str(t.state), "objective": t.value}
        row.update(t.params)
        row.update(t.user_attrs)
        rows.append(row)
    trials_df = pd.DataFrame(rows).sort_values("objective", ascending=True)
    print("\nTop-5 trials:")
    print(trials_df.head(5).to_string(index=False))

    # Final retraining with best params.
    #
    # Drawn more than once on purpose. study.best_value is the MINIMUM over
    # n_trials draws, so retraining once and reporting that single draw has a
    # positive expected gap against it: across the 110 runs that stored both
    # numbers the median refit was 1.42% worse than its own search. That part is
    # the winner's curse. The tail was not: 23 of them missed by over 5% or
    # stopped by epoch 2, and resnet v2 uniandes h1 seed 42 stopped at epoch 1
    # and reported 0.038 test skill where its sibling seeds reported 0.137,
    # 0.150 and 0.168. Redrawing that cell reached 243.03 against the search's
    # 241.55 and 0.168 test skill, so the configuration had been fine all along
    # and one trajectory was simply unlucky.
    #
    # Keeping the best draw ON VALIDATION is the criterion the search itself
    # minimises and the one solar_uq.run_select applies, so the test split never
    # decides which draw is reported.
    bp = best.params

    best_batch = bp["batch_size"]
    train_loader = make_loader(train_ds, best_batch, shuffle=True,  num_workers=args.num_workers, seed=args.seed, device=DEVICE)
    val_loader   = make_loader(val_ds,   best_batch, shuffle=False, num_workers=0,               seed=args.seed, device=DEVICE)
    test_loader  = make_loader(test_ds,  best_batch, shuffle=False, num_workers=0,               seed=args.seed, device=DEVICE)

    best_k = bp["k_neighbors"]
    best_edge_index, best_edge_weight = build_weighted_knn_edge_index(args.patch, best_k)

    def _build_best_model():
        common = dict(
            in_dim=16,
            hidden_g=bp["hidden_g"],
            n_sage_layers=bp["n_sage_layers"],
            hidden_t=bp["hidden_t"],
            n_lstm_layers=bp["n_lstm_layers"],
            dropout_head=bp["dropout_head"],
            input_bn=bp["input_bn"],
            concat_agg=bp["concat_agg"],
            edge_index=best_edge_index,
            edge_weight=best_edge_weight,
        )
        if args.fusion:
            return FusionGraphSAGE_LSTM(
                d_tab=D_TAB, tab_hidden=bp.get("tab_hidden", 64), **common
            ).to(DEVICE)
        return GraphSAGE_LSTM(**common).to(DEVICE)

    n_draws = max(1, args.refit_draws)
    print(f"\nRetraining with best params (epochs=30, patience=8, draws={n_draws}) ...")
    best_model = None
    out = None
    refit_log = []
    for draw in range(1, n_draws + 1):
        # Offset the seed per draw so each draw is reproducible on its own. The
        # single-draw version inherited whatever RNG state the search left
        # behind, which is why its result could never be reproduced.
        if n_draws > 1:
            seed_everything(args.seed + 1000 * draw)
        cand = _build_best_model()
        cand_out = train_one_model(
            model=cand,
            train_loader=train_loader,
            val_loader=val_loader,
            normalizer=normalizer,
            lr=bp["lr"],
            weight_decay=bp["weight_decay"],
            l1_reg=bp.get("l1_reg", 0.0),
            use_amp=USE_AMP,
            epochs=30,
            patience=8,
            day_threshold=args.day_threshold,
            device=DEVICE,
            fusion=args.fusion,
        )
        cand_val = cand_out["final_val"]["rmse_day"]
        keep = out is None or cand_val < out["final_val"]["rmse_day"]
        gap = 100.0 * (cand_val - best.value) / best.value if best.value else float("nan")
        print(f"  draw {draw}/{n_draws}: val_rmse_day={cand_val:.2f} ({gap:+.2f}% vs search) "
              f"ep={cand_out['best_epoch']} -> {'KEEP' if keep else 'discard'}")
        refit_log.append({"draw": draw, "rng_seed": args.seed + 1000 * draw,
                          "val_rmse_day": cand_val, "best_epoch": cand_out["best_epoch"],
                          "gap_pct_vs_search": gap})
        if keep:
            best_model, out = cand, cand_out

    final_val  = out["final_val"]
    final_test = eval_model(best_model, test_loader, normalizer, args.day_threshold, DEVICE, fusion=args.fusion)

    final_val["skill_vs_persistence"]      = skill_score(final_val["rmse"],      baseline_val["rmse"])
    final_val["skill_day_vs_persistence"]  = skill_score(final_val["rmse_day"],  baseline_val["rmse_day"])
    final_test["skill_vs_persistence"]     = skill_score(final_test["rmse"],     baseline_test["rmse"])
    final_test["skill_day_vs_persistence"] = skill_score(final_test["rmse_day"], baseline_test["rmse_day"])

    print("=== Final evaluation (best Optuna params) ===")
    print(f"Val  RMSE={final_val['rmse']:.2f}  skill={final_val['skill_vs_persistence']:.3f}")
    print(f"Test RMSE={final_test['rmse']:.2f}  skill={final_test['skill_vs_persistence']:.3f}  "
          f"RMSE_day={final_test['rmse_day']:.2f}  skill_day={final_test['skill_day_vs_persistence']:.3f}")

    # Save run artifacts
    run_ts   = pd.Timestamp.now("UTC").strftime("%Y%m%d_%H%M%S")
    run_name = f"{args.site}_H{H}_L{L}_P{args.patch}_seed{args.seed}_{run_ts}"
    RUN_DIR  = RUNS_ROOT / run_name
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    BEST_PATH = RUN_DIR / "best_model.pt"
    arch_hparams = {
        "hidden_g":      bp["hidden_g"],
        "n_sage_layers": bp["n_sage_layers"],
        "hidden_t":      bp["hidden_t"],
        "n_lstm_layers": bp["n_lstm_layers"],
        "dropout_head":  bp["dropout_head"],
        "input_bn":      bp["input_bn"],
        "concat_agg":    bp["concat_agg"],
        "k_neighbors":   bp["k_neighbors"],
        "l1_reg":        bp.get("l1_reg", 0.0),
        "weighted_graph": "knn_inverse_distance",
    }
    if args.fusion:
        arch_hparams["d_tab"]      = D_TAB
        arch_hparams["tab_hidden"] = bp.get("tab_hidden", 64)
    torch.save(
        {
            "epoch":             out["best_epoch"],
            "model_state":       best_model.state_dict(),
            "best_val_rmse_day": out["best_val_rmse_day"],
            "meta": {
                "arch":         "FusionGraphSAGE_LSTM" if args.fusion else "GraphSAGE_LSTM",
                "fusion":       args.fusion,
                "arch_hparams": arch_hparams,
                "site": args.site, "patch": args.patch,
                "L": L, "H": H, "seed": args.seed,
                "y_mean_train": normalizer.mean, "y_std_train": normalizer.std,
            },
        },
        BEST_PATH,
    )

    n_params = int(sum(p.numel() for p in best_model.parameters()))

    summary = {
        "run_name":    run_name,
        "study_name":  STUDY_NAME,
        "site":        args.site,
        "device":      DEVICE,
        "seed":        args.seed,
        "debug":       args.debug,
        "day_threshold": args.day_threshold,
        "data_paths": {
            "site_dir":    str(SITE_DIR),
            "patches_root": str(PATCHES_ROOT),
            "ground_path": str(ground_path),
            "run_dir":     str(RUN_DIR),
        },
        "temporal": {
            "freq_min":        FREQ_MIN,
            "history_steps_L": L,
            "horizon_steps_H": H,
            "history_hours":   L * FREQ_MIN / 60.0,
            "horizon_hours":   H * FREQ_MIN / 60.0,
        },
        "spatial": {
            "grid_size":      GRID_SIZE,
            "patch":          args.patch,
            "site_center_rc": meta.get("site_center_pix"),
            "n_nodes":        N_NODES,
            "n_edges":        int(best_edge_index.shape[1]),
            "channels":       16,
            "graph_type":     "knn weighted (1/distance)",
            "k_neighbors":    best_k,
        },
        "target_norm": {
            "y_mean_train":        normalizer.mean,
            "y_std_train":         normalizer.std,
            "y_percentiles_train": np.percentile(y_train_arr, [0, 50, 90, 95, 99]).tolist(),
        },
        "baselines": {
            "persistence_train": baseline_train,
            "persistence_val":   baseline_val,
            "persistence_test":  baseline_test,
        },
        "optuna": {
            "n_trials":                args.n_trials,
            "best_trial_number":       int(best.number),
            "best_value_val_rmse_day": float(best.value),
            "best_params":             best.params,
        },
        # Every draw is recorded, not just the winner, so the spread of the
        # final retraining stays auditable from the run itself.
        "refit": {
            "draws":      n_draws,
            "kept_draw":  min(refit_log, key=lambda r: r["val_rmse_day"])["draw"],
            "epochs":     30,
            "patience":   8,
            "all_draws":  refit_log,
        },
        "best_model": {
            "arch":                "GraphSAGE_LSTM (improved)",
            "best_epoch":          out["best_epoch"],
            "train_seconds_total": out["train_seconds_total"],
            "n_params":            n_params,
            "best_ckpt_path":      str(BEST_PATH),
            "final_val":           final_val,
            "final_test":          final_test,
        },
    }

    with open(RUN_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    trials_df.to_csv(RUN_DIR / "trials.csv", index=False)
    print(f"Saved to: {RUN_DIR}")


if __name__ == "__main__":
    main()
