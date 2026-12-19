#!/usr/bin/env python
"""
scripts/uq/sgld.py — SGLD posterior sampling for all neural solar-forecasting architectures.

Unified entry point: one script handles ResNet+LSTM, GraphSAGE+LSTM, and FlatMLP.
Hyperparameters are loaded automatically from the corresponding Optuna run
(v1 or v2), so no manual tuning is needed to start sampling.

Protocol
--------
1. Find the Optuna run for (arch, optuna_version, site, hours_ahead, seed).
2. Instantiate the model and WARM-START it from the Optuna-trained checkpoint
   (default), so SGLD samples the local posterior around the good solution
   rather than trying to train from scratch under the tiny SGLD step size
   (fresh init underfits -- pass --fresh_init to force it).
3. Run SGLD burn-in (default 20 epochs, samples discarded) to let the Langevin
   noise equilibrate into the local posterior.
4. Run SGLD sampling (default 10 checkpoints × 5 epochs apart).
5. Evaluate the ensemble mean on the test set → write summary.json compatible
   with scripts/analysis/results_table.py.

Usage (from project root):
    .venv/bin/python scripts/uq/sgld.py --arch resnet --site elpaso --hours_ahead 3 --seed 42
    .venv/bin/python scripts/uq/sgld.py --arch graphsage --site uniandes --hours_ahead 1 --seed 7
    .venv/bin/python scripts/uq/sgld.py --arch mlp --site elpaso --hours_ahead 6 --seed 13
    .venv/bin/python scripts/uq/sgld.py --arch resnet --optuna_version v1 --site elpaso --hours_ahead 3 --seed 42

Output directory: runs/{arch}_sgld/{site}_H{H}_L{L}_P{patch}_seed{seed}_{timestamp}/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


from solar_uq import paths
from solar_uq.data import (
    GraphSeqDataset,
    PatchSeqDataset,
    TargetNormalizer,
    make_loader,
    preload_patch_cache,
    read_history_steps_from_manifest,
)
from solar_uq.metrics import eval_persistence, skill_score
from solar_uq.train import seed_everything
from solar_uq.sgld import active_dropout, likelihood_scale
from solar_uq.train_sgld import train_sgld
from solar_uq.run_select import find_optuna_best_params
from solar_uq.zoo import SAT_ONLY_RUNS, build_model
from solar_uq.provenance import provenance


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SGLD posterior sampling — all architectures",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--arch",            required=True, choices=list(SAT_ONLY_RUNS))
    p.add_argument("--site",            default="uniandes", choices=["uniandes", "elpaso"])
    p.add_argument("--hours_ahead",     type=int, default=6, choices=[1, 3, 6])
    p.add_argument("--seed",            type=int, default=42)
    p.add_argument("--patch",           type=int, default=16)
    p.add_argument("--optuna_version",  default="v2", choices=["v1", "v2"],
                   help="Which Optuna run to read best_params from")
    # SGLD hyperparameters
    p.add_argument("--sgld_lr",         type=float, default=1e-8,
                   help="SGLD step size ε on the full negative log-posterior (the "
                        "protocol's value; larger steps leave the solution)")
    p.add_argument("--sgld_lr_final",   type=float, default=None,
                   help="If set, decay the SGLD step size from "
                        "--sgld_lr to this value over all steps (Welling & Teh "
                        "decreasing schedule → the chain converges instead of "
                        "random-walking off the mode). Recommended for a proper "
                        "long run, e.g. --sgld_lr 1e-8 --sgld_lr_final 1e-9.")
    p.add_argument("--sgld_schedule",   type=str, default="poly", choices=["poly", "geom"],
                   help="Decreasing-step-size schedule shape. 'poly' (default) is "
                        "the valid Welling & Teh polynomial schedule "
                        "eps_t = eps_0 (1+t/t0)^(-gamma) with Sum eps=inf, "
                        "Sum eps^2<inf; 'geom' (Sum eps<inf) is kept only for "
                        "backward compatibility and is NOT a valid W&T schedule.")
    p.add_argument("--sgld_gamma",      type=float, default=0.55,
                   help="Polynomial-schedule exponent gamma in (0.5, 1]; smaller "
                        "decays more slowly (keeps exploring longer). Default 0.55.")
    p.add_argument("--sgld_prior_precision", type=float, default=10.0,
                   help="precision of the zero-mean Gaussian prior on the weights (NOT the "
                        "Adam weight_decay tuned by Optuna)")
    p.add_argument("--sgld_sigma2",     type=float, default=1.0,
                   help="observation noise variance in normalised target units")
    p.add_argument("--clip_grad_norm",  type=float, default=0.0,
                   help="0 = off; clipping biases a Langevin sampler")
    p.add_argument("--burn_in",         type=int, default=20,
                   help="Epochs to discard before collecting samples. One chain cannot show "
                        "that it was enough: use sgld_multichain.py for R-hat and ESS")
    p.add_argument("--sample_every",    type=int, default=5,
                   help="Epochs between consecutive checkpoint saves")
    p.add_argument("--n_samples",       type=int, default=10,
                   help="Number of posterior checkpoints to collect")
    p.add_argument("--fresh_init",      action="store_true",
                   help="Start SGLD from a fresh random init instead of warm-starting "
                        "from the Optuna checkpoint. NOT recommended: the SGLD step is too "
                        "small to train from scratch")
    # Training misc
    p.add_argument("--num_workers",     type=int, default=0)
    p.add_argument("--day_threshold",   type=float, default=20.0)
    p.add_argument("--runs_root",       default=None,
                   help="Override output directory (default: runs/{arch}_sgld)")
    p.add_argument("--debug",           action="store_true",
                   help="Subsample data for fast smoke-test")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Optuna run finder
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    cfg        = SAT_ONLY_RUNS[args.arch]
    DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
    FREQ_MIN   = 10  # fixed across all datasets

    # Compute horizon_hours for matching Optuna runs
    horizon_hours = {1: 1.0, 3: 3.0, 6: 6.0}[args.hours_ahead]

    print(
        f"\nSGLD | arch={args.arch} | optuna={args.optuna_version} | "
        f"site={args.site} | hours={args.hours_ahead} | seed={args.seed} | "
        f"device={DEVICE}"
    )
    _lrf = f"{args.sgld_lr_final:.1e}" if args.sgld_lr_final is not None else "None(constant)"
    print(
        f"  burn_in={args.burn_in} | sample_every={args.sample_every} | "
        f"n_samples={args.n_samples} | sgld_lr={args.sgld_lr:.1e} -> {_lrf} | "
        f"schedule={args.sgld_schedule} gamma={args.sgld_gamma}"
    )

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------
    DATASET_ROOT = paths.MANIFESTS
    PATCHES_ROOT = paths.patch_dir(args.site, args.patch)
    OPTUNA_ROOT  = paths.RUNS / cfg[args.optuna_version]
    SGLD_ROOT    = Path(args.runs_root) if args.runs_root else paths.RUNS / cfg["sgld"]
    SGLD_ROOT.mkdir(parents=True, exist_ok=True)

    SITE_DIR = DATASET_ROOT / args.site / f"h{args.hours_ahead}"
    assert SITE_DIR.exists(), f"Missing dataset dir: {SITE_DIR}"
    assert PATCHES_ROOT.exists(), f"Missing patch store: {PATCHES_ROOT}"
    preload_patch_cache(PATCHES_ROOT)

    # ------------------------------------------------------------------
    # Optuna best_params
    # ------------------------------------------------------------------
    print(f"\nLooking for Optuna run in: {OPTUNA_ROOT}")
    best_params, mean_ckpt_path = find_optuna_best_params(
        OPTUNA_ROOT, args.site, horizon_hours, args.seed
    )
    if not args.fresh_init and mean_ckpt_path is None:
        raise FileNotFoundError(
            "Warm-start requested (default) but the Optuna run has no usable "
            "checkpoint on this machine. Either run where the .pt exists, or "
            "pass --fresh_init (not recommended — underfits)."
        )
    l1_reg           = float(best_params.get("l1_reg", 0.0))
    batch_size       = int(best_params.get("batch_size", 32))

    # ------------------------------------------------------------------
    # Dataset & loaders
    # ------------------------------------------------------------------
    with open(SITE_DIR / "dataset_meta.json", encoding="utf-8") as f:
        meta = json.load(f)

    H         = int(meta["horizon_steps"])
    GRID_SIZE = int(meta["grid_size"])

    train_man = pd.read_parquet(SITE_DIR / "manifest_train.parquet")
    val_man   = pd.read_parquet(SITE_DIR / "manifest_val.parquet")
    test_man  = pd.read_parquet(SITE_DIR / "manifest_test.parquet")

    L = read_history_steps_from_manifest(train_man)
    print(f"  H={H} ({H * FREQ_MIN / 60:.1f}h) | L={L} ({L * FREQ_MIN / 60:.1f}h)")

    if args.debug:
        train_man = train_man.sample(n=400, random_state=args.seed).reset_index(drop=True)
        val_man   = val_man.sample(n=120,  random_state=args.seed).reset_index(drop=True)
        test_man  = test_man.sample(n=120, random_state=args.seed).reset_index(drop=True)
        # Override SGLD schedule for a fast end-to-end smoke-test
        args.burn_in      = 3
        args.n_samples    = 2
        args.sample_every = 2

    seed_everything(args.seed)

    ground_path = paths.ground_parquet(args.site)
    ground      = pd.read_parquet(ground_path)

    baseline_train = eval_persistence(train_man, ground, args.day_threshold)
    baseline_val   = eval_persistence(val_man,   ground, args.day_threshold)
    baseline_test  = eval_persistence(test_man,  ground, args.day_threshold)
    print(f"  Persistence test RMSE_day={baseline_test['rmse_day']:.1f}")

    y_train_arr = train_man["y"].astype(float).to_numpy()
    normalizer  = TargetNormalizer.from_train(y_train_arr)

    # Dataset class is architecture-specific
    DS = GraphSeqDataset if cfg["dataset"] == "graph" else PatchSeqDataset
    train_ds = DS(train_man, PATCHES_ROOT, normalizer)
    val_ds   = DS(val_man,   PATCHES_ROOT, normalizer)
    test_ds  = DS(test_man,  PATCHES_ROOT, normalizer)

    # num_workers=0 by default: forking a DataLoader worker after this process
    # has touched CUDA can crash with "CUDA error: initialization error"
    # (c10::cuda::ExchangeDevice) -- a real risk here given SGLD chains run
    # for up to 1500 epochs in one process. Patches are already preloaded to
    # RAM via preload_patch_cache(), so this costs little.
    train_loader = make_loader(train_ds, batch_size, shuffle=True,  num_workers=args.num_workers, seed=args.seed, device=DEVICE)
    val_loader   = make_loader(val_ds,   batch_size, shuffle=False, num_workers=0,               seed=args.seed, device=DEVICE)
    test_loader  = make_loader(test_ds,  batch_size, shuffle=False, num_workers=0,               seed=args.seed, device=DEVICE)

    # ------------------------------------------------------------------
    # Model instantiation (+ warm-start from the Optuna-trained checkpoint)
    # ------------------------------------------------------------------
    model = build_model(args.arch, best_params, args.patch, L).to(DEVICE)
    n_params = int(sum(p.numel() for p in model.parameters()))
    print(f"  Model params: {n_params:,}")

    if args.fresh_init:
        print("  Init: FRESH random (--fresh_init) -- NOT recommended, underfits")
    else:
        # Warm-start: load the Optuna-trained weights so SGLD samples the
        # LOCAL posterior around the good solution instead of trying (and
        # failing) to train from scratch under the tiny SGLD step size.
        state = torch.load(mean_ckpt_path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state["model_state"] if "model_state" in state else state)
        print(f"  Init: WARM-START from {Path(mean_ckpt_path).name}")

    # ------------------------------------------------------------------
    # Run directory (created inside train_sgld)
    # ------------------------------------------------------------------
    run_ts   = pd.Timestamp.now("UTC").strftime("%Y%m%d_%H%M%S")
    run_name = f"{args.site}_H{H}_L{L}_P{args.patch}_seed{args.seed}_{run_ts}"
    RUN_DIR  = SGLD_ROOT / run_name
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # SGLD training
    # ------------------------------------------------------------------
    print(f"\nStarting SGLD — total epochs: {args.burn_in + args.n_samples * args.sample_every}")
    sgld_out = train_sgld(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        normalizer=normalizer,
        run_dir=RUN_DIR,
        sgld_lr=args.sgld_lr,
        sgld_lr_final=args.sgld_lr_final,
        sgld_schedule=args.sgld_schedule,
        sgld_gamma=args.sgld_gamma,
        prior_precision=args.sgld_prior_precision,
        sigma2=args.sgld_sigma2,
        grad_clip_norm=args.clip_grad_norm,
        l1_reg=l1_reg,
        burn_in=args.burn_in,
        sample_every=args.sample_every,
        n_samples=args.n_samples,
        day_threshold=args.day_threshold,
        device=DEVICE,
    )

    # ------------------------------------------------------------------
    # Skill scores (need baseline reference)
    # ------------------------------------------------------------------
    et = sgld_out["ensemble_test"]
    et["skill_vs_persistence"]     = skill_score(et["rmse"],     baseline_test["rmse"])
    et["skill_day_vs_persistence"] = skill_score(et["rmse_day"], baseline_test["rmse_day"])

    print(
        f"\n=== Final ensemble test ===\n"
        f"  RMSE={et['rmse']:.2f}  RMSE_day={et['rmse_day']:.2f}\n"
        f"  skill={et['skill_vs_persistence']:.3f}  skill_day={et['skill_day_vs_persistence']:.3f}\n"
        f"  uncertainty std_mean={et['ensemble_std_mean']:.2f}  "
        f"std_day_mean={et.get('ensemble_std_day_mean', float('nan')):.2f}"
    )

    # ------------------------------------------------------------------
    # summary.json — compatible with scripts/analysis/results_table.py
    # ------------------------------------------------------------------
    ARCH_LABELS = {
        "resnet":    "SmallResNetEncoder + LayerNorm + LSTM + MLP head",
        "graphsage": "GraphSAGE + LSTM + MLP head (weighted k-NN graph)",
        "mlp":       "FlatMLP (spatial avg-pool)",
    }

    summary = {
        "provenance": provenance(),
        "run_name":       run_name,
        "arch":           args.arch,
        "site":           args.site,
        "device":         DEVICE,
        "seed":           args.seed,
        "debug":          args.debug,
        "day_threshold":  args.day_threshold,
        "optuna_source": {
            "version":    args.optuna_version,
            "runs_root":  paths.rel(OPTUNA_ROOT),
            "best_params": best_params,
        },
        "data_paths": {
            "site_dir":    paths.rel(SITE_DIR),
            "patches_root": paths.rel(PATCHES_ROOT),
            "ground_path": paths.rel(ground_path),
            "run_dir":     paths.rel(RUN_DIR),
        },
        "temporal": {
            "freq_min":        FREQ_MIN,
            "history_steps_L": L,
            "horizon_steps_H": H,
            "history_hours":   L * FREQ_MIN / 60.0,
            "horizon_hours":   H * FREQ_MIN / 60.0,
        },
        "spatial": {
            "grid_size": GRID_SIZE,
            "patch":     args.patch,
            "channels":  16,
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
        "sgld": {
            "init":               "fresh" if args.fresh_init else "warm_start",
            "warm_start_ckpt":    None if args.fresh_init else paths.rel(mean_ckpt_path),
            "sgld_lr":            args.sgld_lr,
            "sgld_lr_final":      args.sgld_lr_final,
            "sgld_schedule":      args.sgld_schedule,
            "sgld_gamma":         args.sgld_gamma,
            "prior_precision":    args.sgld_prior_precision,
            "sigma2_normalised":  args.sgld_sigma2,
            "likelihood_scale":   likelihood_scale(len(train_ds), args.sgld_sigma2),
            "clip_grad_norm":     args.clip_grad_norm,
            "l1_reg":             l1_reg,
            "dropout":            active_dropout(model),
            "burn_in":         args.burn_in,
            "sample_every":    args.sample_every,
            "n_samples":       args.n_samples,
            "total_epochs":    args.burn_in + args.n_samples * args.sample_every,
            "n_collected":     sgld_out["n_samples_collected"],
            "checkpoint_paths": sgld_out["checkpoint_paths"],
            "train_seconds_total": sgld_out["train_seconds_total"],
        },
        # "best_model" key mirrors Optuna summary structure → scripts/analysis/results_table.py works as-is
        "best_model": {
            "arch":              ARCH_LABELS[args.arch],
            "n_params":          n_params,
            "train_seconds_total": sgld_out["train_seconds_total"],
            "inference_method":  "ensemble_mean",
            "final_val":         None,   # not computed; SGLD has no val-based selection
            "final_test":        et,
        },
    }

    with open(RUN_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved → {RUN_DIR}")


if __name__ == "__main__":
    main()
