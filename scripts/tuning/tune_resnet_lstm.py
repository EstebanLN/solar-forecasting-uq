#!/usr/bin/env python
"""
scripts/tuning/tune_resnet_lstm.py — Optuna HPO for ResNet+LSTM, then final retraining.

Objective: minimise val RMSE_day (GHI >= day_threshold).

Usage (from project root):
    python scripts/tuning/tune_resnet_lstm.py
    python scripts/tuning/tune_resnet_lstm.py --site elpaso --seed 7 --n_trials 50
"""
from __future__ import annotations

import argparse
import json
import os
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
    PatchSeqDataset,
    make_loader,
    preload_patch_cache,
    read_history_steps_from_manifest,
)
from solar_uq.loaders import FusionPatchSeqDataset, n_tab_features, DEFAULT_FEATURE_COLS
from solar_uq.metrics import eval_persistence, skill_score
from solar_uq.models.resnet_lstm import ResNetLSTM
from solar_uq.models.fusion.fusion_resnet_lstm import FusionResNetLSTM
from solar_uq.train import seed_everything, train_one_model, eval_model


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ResNet+LSTM Optuna tuning")
    p.add_argument("--site",          default="uniandes", choices=["uniandes", "elpaso"])
    p.add_argument("--hours_ahead",   type=int, default=6, choices=[1, 3, 6])
    p.add_argument("--seed",          type=int, default=42)
    p.add_argument("--patch",         type=int, default=16)
    p.add_argument("--n_trials",      type=int, default=75)
    p.add_argument("--refit_draws",   type=int, default=3,
                   help="draws of the final retraining; the one with the lowest "
                        "validation RMSE_day is kept. 1 restores the old "
                        "single-draw behaviour.")
    p.add_argument("--debug",         action="store_true")
    p.add_argument("--num_workers",   type=int, default=0)
    p.add_argument("--optuna_jobs", type=int, default=2,
                   help="concurrent Optuna trials. 2 is the tuned default but it doubles "
                        "the dataloader workers and is this project's largest memory "
                        "consumer; pass 1 when sharing the machine (see scripts/uq/ram_guard.sh)")
    p.add_argument("--day_threshold", type=float, default=20.0)
    p.add_argument("--runs_root",       default=None,
                   help="Directorio raíz donde guardar los runs "
                        "(default: runs/resnet_lstm_optuna or runs/fusion_resnet_lstm)")
    p.add_argument("--fusion",          action="store_true",
                   help="Use FusionResNetLSTM + FusionPatchSeqDataset (satellite + surface)")
    p.add_argument("--surface_parquet", default=None,
                   help="Path to ground_10min_utc_{site}.parquet (required when --fusion)")
    return p.parse_args()


# ------------------------------------------------------------------
# Optuna objective (closure over shared loaders / normalizer)
# ------------------------------------------------------------------
def make_objective(
    train_ds, val_ds,
    normalizer: TargetNormalizer,
    device: str,
    seed: int,
    day_threshold: float,
    use_amp: bool,
    fusion: bool = False,
    d_tab: int = 0,
):
    def objective(trial: optuna.Trial) -> float:
        base          = trial.suggest_categorical("base",          [16, 24, 32, 48])
        emb_dim       = trial.suggest_categorical("emb_dim",       [64, 128, 192, 256])
        hidden_t      = trial.suggest_categorical("hidden_t",      [64, 128, 192, 256])
        n_lstm_layers = trial.suggest_categorical("n_lstm_layers", [1, 2])
        dropout       = trial.suggest_categorical("dropout",       [0.0, 0.1, 0.2, 0.3])
        lr            = trial.suggest_float("lr", 3e-4, 3e-3, log=True)
        weight_decay  = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
        l1_reg        = trial.suggest_categorical("l1_reg", [0.0, 1e-5, 1e-4, 1e-3])
        batch_size    = trial.suggest_categorical("batch_size", [16, 32, 64])

        # num_workers=4 with the 'spawn' start method (set in make_loader):
        # spawned workers avoid the fork-after-cuda-init hazard that forced
        # num_workers=0 before, and parallelise data loading across the
        # otherwise-idle CPU cores -- ~2x faster per batch on this data, with
        # no extra GPU memory (workers only feed the model). Running jobs on
        # the old code are unaffected; only new launches pick this up.
        # val_loader uses 0 workers ON PURPOSE: validation runs once per epoch
        # over a smaller split, so extra processes buy little speed but each
        # costs ~0.7 GB of RAM. With persistent_workers, giving both loaders 4
        # workers pinned ~8 processes per job and drove the machine into swap
        # when several jobs ran concurrently.
        _train_nw = int(os.environ.get("TRAIN_NUM_WORKERS", "4"))
        train_loader = make_loader(train_ds, batch_size, shuffle=True,  num_workers=_train_nw, seed=seed, device=device)
        val_loader   = make_loader(val_ds,   batch_size, shuffle=False, num_workers=0, seed=seed, device=device)

        if fusion:
            tab_hidden = trial.suggest_categorical("tab_hidden", [32, 64, 128])
            model = FusionResNetLSTM(
                in_ch=16, base=base, emb_dim=emb_dim, d_tab=d_tab,
                tab_hidden=tab_hidden, hidden_t=hidden_t,
                dropout=dropout, n_lstm_layers=n_lstm_layers,
            ).to(device)
        else:
            model = ResNetLSTM(
                in_ch=16, base=base, emb_dim=emb_dim,
                hidden_t=hidden_t, dropout=dropout, n_lstm_layers=n_lstm_layers,
            ).to(device)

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

        vm = out["final_val"]
        trial.set_user_attr("best_epoch",           out["best_epoch"])
        trial.set_user_attr("val_rmse",             float(vm["rmse"]))
        trial.set_user_attr("val_rmse_day",         float(vm["rmse_day"]))
        trial.set_user_attr("val_mae",              float(vm["mae"]))
        trial.set_user_attr("val_mae_day",          float(vm["mae_day"]))
        trial.set_user_attr("train_seconds_total",  float(out["train_seconds_total"]))
        trial.set_user_attr("n_params",             int(sum(p.numel() for p in model.parameters())))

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
    default_runs = "fusion_resnet_lstm" if args.fusion else "resnet_lstm_optuna"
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

    # Normalizer & datasets
    y_train_arr = train_man["y"].astype(float).to_numpy()
    normalizer  = TargetNormalizer.from_train(y_train_arr)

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
        train_ds = FusionPatchSeqDataset(train_man, PATCHES_ROOT, normalizer, surface_path, tab_stats=tab_stats)
        val_ds   = FusionPatchSeqDataset(val_man,   PATCHES_ROOT, normalizer, surface_path, tab_stats=tab_stats)
        test_ds  = FusionPatchSeqDataset(test_man,  PATCHES_ROOT, normalizer, surface_path, tab_stats=tab_stats)
    else:
        tab_stats = None
        D_TAB     = 0
        surface_path = None
        train_ds = PatchSeqDataset(train_man, PATCHES_ROOT, normalizer)
        val_ds   = PatchSeqDataset(val_man,   PATCHES_ROOT, normalizer)
        test_ds  = PatchSeqDataset(test_man,  PATCHES_ROOT, normalizer)

    # Optuna study
    # Study on disk, named per (site, horizon, seed) so different combos never
    # share one. The in-memory version lost a 30-hour El Paso h1 seed-13 study
    # when the machine rebooted for a kernel upgrade on 2026-10-29; that was the
    # fifth unattended reboot since August.
    prefix     = "fusion_resnet_lstm" if args.fusion else "resnet_lstm"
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
            make_objective(train_ds, val_ds, normalizer, DEVICE, args.seed, args.day_threshold, USE_AMP,
                           fusion=args.fusion, d_tab=D_TAB),
            n_trials=n_remaining,
            n_jobs=args.optuna_jobs,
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

    def _build_best_model():
        if args.fusion:
            return FusionResNetLSTM(
                in_ch=16,
                base=bp["base"],
                emb_dim=bp["emb_dim"],
                d_tab=D_TAB,
                tab_hidden=bp.get("tab_hidden", 64),
                hidden_t=bp["hidden_t"],
                dropout=bp["dropout"],
                n_lstm_layers=bp.get("n_lstm_layers", 1),
            ).to(DEVICE)
        return ResNetLSTM(
            in_ch=16,
            base=bp["base"],
            emb_dim=bp["emb_dim"],
            hidden_t=bp["hidden_t"],
            dropout=bp["dropout"],
            n_lstm_layers=bp.get("n_lstm_layers", 1),
        ).to(DEVICE)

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
                          "gap_pct_vs_search": gap, "kept": keep})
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
        "base":          bp["base"],
        "emb_dim":       bp["emb_dim"],
        "hidden_t":      bp["hidden_t"],
        "dropout":       bp["dropout"],
        "n_lstm_layers": bp.get("n_lstm_layers", 1),
        "l1_reg":        bp.get("l1_reg", 0.0),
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
                "arch":        "FusionResNetLSTM" if args.fusion else "ResNetLSTM",
                "fusion":      args.fusion,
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
            "grid_size":    GRID_SIZE,
            "patch":        args.patch,
            "site_center_rc": meta.get("site_center_pix"),
            "channels":     16,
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
            "all_draws":  [{k: v for k, v in r.items() if k != "kept"} for r in refit_log],
        },
        "best_model": {
            "arch":               "SmallResNetEncoder + LayerNorm + LSTM + MLP head",
            "best_epoch":         out["best_epoch"],
            "train_seconds_total": out["train_seconds_total"],
            "n_params":           n_params,
            "best_ckpt_path":     str(BEST_PATH),
            "final_val":          final_val,
            "final_test":         final_test,
        },
    }

    with open(RUN_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    trials_df.to_csv(RUN_DIR / "trials.csv", index=False)
    print(f"Saved to: {RUN_DIR}")


if __name__ == "__main__":
    main()
