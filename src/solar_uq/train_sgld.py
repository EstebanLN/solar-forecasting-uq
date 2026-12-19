"""SGLD training loop: burn-in phase + posterior sampling phase.

Two-phase protocol
------------------
Phase 1 — Burn-in (epochs 1 … burn_in):
    Run SGLD but discard all parameter samples.  The chain must travel far
    enough from its initialisation (the Optuna best checkpoint or random init)
    before samples are representative of the posterior.  Typical: 300–500 epochs.

Phase 2 — Sampling (epochs burn_in+1 … burn_in + n_samples*sample_every):
    Every `sample_every` epochs, save a checkpoint.  These checkpoints are
    (approximately) i.i.d. draws from p(θ | D_train).  Typical: 10 checkpoints
    spaced 100 epochs apart (1 000 additional epochs).

Ensemble inference
------------------
After sampling, each checkpoint is loaded and run on the test set.  The ensemble
mean is the point prediction (reported to scripts/analysis/results_table.py via summary.json).
The per-sample standard deviation is the empirical posterior uncertainty.

AMP
---
Disabled intentionally.  SGLD noise must be injected at the same fp32 scale as
the gradients; mixing fp16 loss scaling with fp32 noise injection produces
incorrectly scaled posteriors.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import paths
from .data import TargetNormalizer
from .metrics import metrics_from_arrays
from .sgld import SGLD, likelihood_scale
from .train import eval_model


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def train_sgld(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    normalizer: TargetNormalizer,
    run_dir: Path,
    *,
    sgld_lr: float = 1e-8,
    sgld_lr_final: float | None = None,
    sgld_schedule: str = "poly",
    sgld_gamma: float = 0.55,
    prior_precision: float = 10.0,
    sigma2: float = 1.0,
    l1_reg: float = 0.0,
    burn_in: int = 500,
    sample_every: int = 100,
    n_samples: int = 10,
    grad_clip_norm: float = 0.0,
    day_threshold: float = 20.0,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Run SGLD burn-in + sampling and evaluate the posterior ensemble on test.

    Args:
        model:          Instantiated nn.Module already on ``device``.
        train_loader:   DataLoader for training split (yields (x_seq, y)).
        val_loader:     DataLoader for validation split.
        test_loader:    DataLoader for test split.
        normalizer:     TargetNormalizer fitted on training targets.
        run_dir:        Directory where checkpoints and logs are saved.
        sgld_lr:        SGLD step size ε (see sgld.py).
        prior_precision: Precision of the zero-mean Gaussian prior on the weights.
        sigma2:         Observation noise variance in normalised target units.
        l1_reg:         L1 penalty coefficient from Optuna (0.0 = disabled).
        burn_in:        Epochs to run before saving any checkpoint.
        sample_every:   Epochs between consecutive checkpoint saves.
        n_samples:      Number of checkpoints to collect.
        grad_clip_norm: 0 = off. Clipping biases a Langevin sampler.
        day_threshold:  GHI threshold (W/m²) for daytime-only metrics.
        device:         "cuda" or "cpu".

    Returns:
        dict with keys:
            checkpoint_paths     : list of saved checkpoint paths (strings)
            train_log            : list of per-epoch metric dicts
            train_seconds_total  : float
            ensemble_test        : metrics dict from ensemble mean on test set
            n_samples_collected  : int (== len(checkpoint_paths))
    """
    run_dir.mkdir(parents=True, exist_ok=True)

    total_epochs = burn_in + n_samples * sample_every
    # Decreasing step-size schedule (Welling & Teh 2011): decay sgld_lr ->
    # sgld_lr_final over all optimizer steps so the chain converges instead of
    # random-walking off the mode. Default "poly" is the valid W&T polynomial
    # schedule (Sum eps=inf, Sum eps^2<inf); see sgld.py.
    total_steps = total_epochs * max(1, len(train_loader))
    opt = SGLD(model.parameters(), lr=sgld_lr, weight_decay=prior_precision,
               lr_final=sgld_lr_final, total_steps=total_steps,
               schedule=sgld_schedule, gamma=sgld_gamma)
    loss_fn = nn.MSELoss()
    lik_scale = likelihood_scale(len(train_loader.dataset), sigma2)

    checkpoint_paths: List[str] = []
    train_log: List[dict] = []

    # Running ensemble on val: track the MEAN converging while individual
    # weight samples wander (SGLD does not converge parameters, only the mean).
    run_val_sum: np.ndarray | None = None
    run_val_y: np.ndarray | None = None
    n_ens = 0
    # Previous posterior sample, flattened, for inter-sample distance.
    prev_sample_flat: np.ndarray | None = None

    t_total = time.time()

    for epoch in range(1, total_epochs + 1):
        t0 = time.time()
        model.train()
        tr_losses: List[float] = []
        grad_norms: List[float] = []

        for x_seq, y in train_loader:
            x_seq = x_seq.to(device, non_blocking=True)
            y     = y.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            yhat = model(x_seq)
            mse = loss_fn(yhat, y)
            loss = lik_scale * mse
            if l1_reg > 0.0:
                loss = loss + l1_reg * sum(p.abs().sum() for p in model.parameters())
            loss.backward()

            if grad_clip_norm > 0:
                # clip_grad_norm_ returns the total norm BEFORE clipping.
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                grad_norms.append(float(gnorm))

            opt.step()
            tr_losses.append(mse.item())

        phase = "burn-in" if epoch <= burn_in else "sample"
        val_m = eval_model(model, val_loader, normalizer, day_threshold, device)

        entry: dict = {
            "epoch":          epoch,
            "phase":          phase,
            "train_mse_norm": float(np.mean(tr_losses)),
            "val_rmse":       float(val_m["rmse"]),
            "val_rmse_day":   float(val_m["rmse_day"]),
            "grad_norm_mean": (float(np.mean(grad_norms)) if grad_norms else None),
            "epoch_seconds":  float(time.time() - t0),
        }

        # Checkpoint during sampling phase
        sampling_epoch = epoch > burn_in
        is_save = sampling_epoch and (epoch - burn_in) % sample_every == 0
        if is_save:
            sample_idx = (epoch - burn_in) // sample_every
            ckpt_path  = run_dir / f"checkpoint_e{epoch:04d}.pt"
            torch.save(
                {
                    "epoch":       epoch,
                    "sample_idx":  sample_idx,
                    "model_state": {k: v.cpu().clone() for k, v in model.state_dict().items()},
                },
                ckpt_path,
            )
            checkpoint_paths.append(paths.rel(ckpt_path))
            entry["checkpoint_saved"] = paths.rel(ckpt_path)

            # Running ensemble mean on val. Individual samples (val_rmse_day)
            # wander; the ensemble mean (ens_val_rmse_day) is what should
            # converge — this is the criterion to judge the chain by.
            yhat_v, y_v = _predict_phys(model, val_loader, normalizer, device)
            if run_val_sum is None:
                run_val_sum, run_val_y = yhat_v.copy(), y_v
            else:
                run_val_sum += yhat_v
            n_ens += 1
            ens_val_m = metrics_from_arrays(
                run_val_y, run_val_sum / n_ens, day_threshold=day_threshold
            )
            entry["ens_val_rmse_day"] = float(ens_val_m["rmse_day"])
            entry["n_ens"] = n_ens

            # Inter-sample weight distance: L2 between consecutive posterior
            # samples in flat parameter space. A stationary, well-mixing chain
            # gives roughly stable distances; monotonically growing distances
            # signal divergence rather than exploration of a fixed posterior.
            sample_flat = np.concatenate(
                [p.detach().cpu().numpy().ravel() for p in model.parameters()]
            )
            if prev_sample_flat is not None:
                entry["weight_l2_from_prev_sample"] = float(
                    np.linalg.norm(sample_flat - prev_sample_flat)
                )
            prev_sample_flat = sample_flat

        train_log.append(entry)

        ckpt_tag = (
            f" | CKPT #{n_ens} | ens_val_rmse_day={entry['ens_val_rmse_day']:.2f}"
            if is_save else ""
        )
        print(
            f"[{phase}] {epoch:04d}/{total_epochs} | "
            f"train={entry['train_mse_norm']:.5f} | "
            f"val_rmse_day={entry['val_rmse_day']:.2f} | "
            f"{entry['epoch_seconds']:.1f}s"
            f"{ckpt_tag}"
        )

    train_seconds_total = float(time.time() - t_total)

    # Ensemble inference
    print(f"\nRunning ensemble inference over {len(checkpoint_paths)} checkpoints ...")
    ensemble_preds, y_true = _ensemble_predict(
        model, checkpoint_paths, test_loader, normalizer, device
    )
    ensemble_test = _ensemble_metrics(y_true, ensemble_preds, day_threshold)
    print(
        f"Ensemble test: RMSE_day={ensemble_test['rmse_day']:.2f} | "
        f"skill_day={ensemble_test.get('skill_day_vs_persistence', float('nan')):.3f} | "
        f"std_mean={ensemble_test['ensemble_std_mean']:.2f}"
    )

    # Persist training log
    with open(run_dir / "train_log.json", "w", encoding="utf-8") as f:
        json.dump(train_log, f, indent=2)

    return {
        "checkpoint_paths":    checkpoint_paths,
        "train_log":           train_log,
        "train_seconds_total": train_seconds_total,
        "ensemble_test":       ensemble_test,
        "n_samples_collected": len(checkpoint_paths),
    }


# ---------------------------------------------------------------------------
# Ensemble helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def _predict_phys(
    model: nn.Module,
    loader: DataLoader,
    normalizer: TargetNormalizer,
    device: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict with the CURRENT model on a loader, in physical units (W/m²).

    Used to accumulate a running ensemble mean during the sampling phase, so we
    can watch the *ensemble mean* converge even while individual weight samples
    wander (SGLD samples the posterior; the parameters are not expected to
    converge, only the predictive mean).
    """
    model.eval()
    ys: List[np.ndarray] = []
    yhats: List[np.ndarray] = []
    for x_seq, y in loader:
        x_seq = x_seq.to(device, non_blocking=True)
        yhat  = model(x_seq)
        ys.append(y.numpy())
        yhats.append(yhat.detach().cpu().numpy())
    return (
        normalizer.denormalize(np.concatenate(yhats)),
        normalizer.denormalize(np.concatenate(ys)),
    )


@torch.no_grad()
def _ensemble_predict(
    model: nn.Module,
    checkpoint_paths: List[str],
    loader: DataLoader,
    normalizer: TargetNormalizer,
    device: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load each checkpoint and collect test predictions.

    Returns:
        ensemble_preds : shape (n_checkpoints, N) in physical units (W/m²)
        y_true         : shape (N,) in physical units
    """
    all_preds: List[np.ndarray] = []
    y_true: np.ndarray | None = None

    for ckpt_path in checkpoint_paths:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        ys: List[np.ndarray] = []
        yhats: List[np.ndarray] = []
        for x_seq, y in loader:
            x_seq = x_seq.to(device, non_blocking=True)
            yhat  = model(x_seq)
            ys.append(y.numpy())
            yhats.append(yhat.detach().cpu().numpy())

        y_phys    = normalizer.denormalize(np.concatenate(ys))
        yhat_phys = normalizer.denormalize(np.concatenate(yhats))

        if y_true is None:
            y_true = y_phys
        all_preds.append(yhat_phys)

    assert y_true is not None, "No checkpoints found — nothing to evaluate."
    return np.stack(all_preds, axis=0), y_true  # (n_ckpt, N), (N,)


def _ensemble_metrics(
    y_true: np.ndarray,
    ensemble_preds: np.ndarray,
    day_threshold: float,
) -> Dict[str, Any]:
    """Point metrics from ensemble mean + empirical uncertainty statistics.

    The returned dict is intentionally compatible with the ``final_test`` block
    expected by scripts/analysis/results_table.py (rmse, rmse_day, mae, mae_day, skill_*).
    Additional keys (ensemble_std_*) carry UQ information.
    """
    mean_pred = ensemble_preds.mean(axis=0)   # (N,)
    std_pred  = ensemble_preds.std(axis=0)    # (N,)

    metrics = metrics_from_arrays(y_true, mean_pred, day_threshold=day_threshold)

    day_mask = y_true >= day_threshold
    metrics["ensemble_std_mean"]     = float(std_pred.mean())
    metrics["ensemble_std_day_mean"] = (
        float(std_pred[day_mask].mean()) if day_mask.any() else None
    )
    metrics["n_checkpoints"] = int(ensemble_preds.shape[0])

    # ------------------------------------------------------------------
    # Predictive-band coverage: the SGLD ensemble turns the point forecast
    # into an interval  mean +/- z_{1-alpha/2} * sigma_epi.  We report the
    # empirical coverage (fraction of targets inside the band) at nominal
    # 80/90/95%, overall and daytime-only.  These fill the epistemic-UQ
    # decomposition table (sigma_epi + coverage) in the paper.
    # ------------------------------------------------------------------
    Z = {"80": 1.281552, "90": 1.644854, "95": 1.959964}  # z_{1-alpha/2}
    for lvl, z in Z.items():
        lo = mean_pred - z * std_pred
        hi = mean_pred + z * std_pred
        inside = (y_true >= lo) & (y_true <= hi)
        metrics[f"coverage_{lvl}"] = float(inside.mean())
        metrics[f"coverage_day_{lvl}"] = (
            float(inside[day_mask].mean()) if day_mask.any() else None
        )

    # ------------------------------------------------------------------
    # Empirical (non-parametric) percentile band from the ensemble members
    # (advisor's construction): for each t, the median plus the
    # [alpha/2, 1-alpha/2] percentiles across the T samples. Non-symmetric,
    # no Gaussian assumption. Reported alongside the Gaussian band above.
    # ------------------------------------------------------------------
    metrics["ensemble_median_day_mean"] = (
        float(np.median(ensemble_preds, axis=0)[day_mask].mean()) if day_mask.any() else None
    )
    PCT = {"80": (10.0, 90.0), "90": (5.0, 95.0), "95": (2.5, 97.5)}
    for lvl, (p_lo, p_hi) in PCT.items():
        lo = np.percentile(ensemble_preds, p_lo, axis=0)
        hi = np.percentile(ensemble_preds, p_hi, axis=0)
        inside = (y_true >= lo) & (y_true <= hi)
        metrics[f"coverage_pct_{lvl}"] = float(inside.mean())
        metrics[f"coverage_day_pct_{lvl}"] = (
            float(inside[day_mask].mean()) if day_mask.any() else None
        )
        if lvl == "95" and day_mask.any():
            metrics["band_pct95_width_day_mean"] = float((hi - lo)[day_mask].mean())

    # ------------------------------------------------------------------
    # Probabilistic scores for the Gaussian predictive N(mean, sigma_epi):
    # negative log-likelihood and closed-form CRPS (Gneiting & Raftery,
    # 2007).  Plus the central UQ diagnostic: if sigma_epi is informative,
    # the daytime points the model is least sure about should carry the
    # largest errors.  We bin daytime points by sigma quartile (ascending)
    # and report the mean |error| per bin.  All reported daytime-only,
    # where the band is non-degenerate.
    # ------------------------------------------------------------------
    if day_mask.any():
        yv = y_true[day_mask]
        mv = mean_pred[day_mask]
        sv = np.maximum(std_pred[day_mask], 1e-6)
        zt = (yv - mv) / sv

        metrics["nll_day"] = float(
            (0.5 * np.log(2.0 * math.pi * sv ** 2) + 0.5 * zt ** 2).mean()
        )
        verf = np.vectorize(math.erf)
        Phi = 0.5 * (1.0 + verf(zt / math.sqrt(2.0)))
        phi = np.exp(-0.5 * zt ** 2) / math.sqrt(2.0 * math.pi)
        crps = sv * (zt * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))
        metrics["crps_day"] = float(crps.mean())

        abs_err = np.abs(yv - mv)
        order = np.argsort(sv)
        quart = np.array_split(order, 4)
        metrics["err_by_sigma_quartile_day"] = [
            float(abs_err[idx].mean()) for idx in quart
        ]
        metrics["sigma_by_quartile_day"] = [float(sv[idx].mean()) for idx in quart]
    else:
        metrics["nll_day"] = None
        metrics["crps_day"] = None
        metrics["err_by_sigma_quartile_day"] = None
        metrics["sigma_by_quartile_day"] = None

    return metrics
