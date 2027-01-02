"""Seeding, training loop, and evaluation utilities."""
from __future__ import annotations

import random
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from solar_uq.data import TargetNormalizer
from solar_uq.metrics import DAY_GHI, metrics_from_arrays

OUT_OF_MEMORY = 75       # exit code of a search that other jobs left without GPU memory: the scheduler tries it again


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    """Set all relevant seeds and the numerical settings every training shares."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Adam's averages of a vanishing gradient decay into denormal numbers (below 1e-38), which a CPU
    # multiplies up to fifty times slower. Rounded to zero, the epochs keep their speed.
    torch.set_flush_denormal(True)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_predictions(model: nn.Module, loader: DataLoader, normalizer: TargetNormalizer,
                        device: str = "cpu") -> Tuple[np.ndarray, np.ndarray]:
    """(y, yhat) in W/m2. A batch is the model's inputs, one or two tensors, followed by the target."""
    model.eval()
    ys, yhats = [], []
    for *xs, y in loader:
        yhats.append(model(*(x.to(device, non_blocking=True) for x in xs)).cpu().numpy())
        ys.append(y.numpy())
    return normalizer.denormalize(np.concatenate(ys)), normalizer.denormalize(np.concatenate(yhats))


def eval_model(model: nn.Module, loader: DataLoader, normalizer: TargetNormalizer,
               day_threshold: float = DAY_GHI, device: str = "cpu") -> Dict[str, float]:
    """Metrics in physical units (W/m2)."""
    return metrics_from_arrays(*collect_predictions(model, loader, normalizer, device), day_threshold=day_threshold)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

class Diverged(RuntimeError):
    """No epoch gave finite validation forecasts."""


def train_one_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    normalizer: TargetNormalizer,
    lr: float,
    weight_decay: float,
    l1_reg: float = 0.0,
    optimizer: str = "adamw",      # "adamw" | "adam"
    grad_clip_norm: float = 1.0,
    use_amp: bool = True,
    epochs: int = 30,
    patience: int = 8,
    min_delta: float = 0.0,
    day_threshold: float = DAY_GHI,
    device: str = "cpu",
    optuna_trial: Optional[Any] = None,
) -> Dict[str, Any]:
    """Train model with early stopping on val RMSE_day.

    Best weights are saved in-memory and reloaded before returning.

    When optuna_trial is given, reports val_rmse_day to it after every epoch
    and raises optuna.TrialPruned() if the trial should be pruned — lets a
    configured pruner (e.g. MedianPruner) actually stop clearly-bad trials
    early instead of always running the full early-stopping loop.

    Returns:
        model               : model with best weights loaded
        best_epoch          : epoch at which best val RMSE_day was achieved
        best_val_rmse_day   : best val RMSE_day (W/m²)
        final_val           : metrics dict from eval on val set with best model
        train_log           : list of per-epoch dicts
        train_seconds_total : float
    """
    opt_cls = torch.optim.AdamW if optimizer == "adamw" else torch.optim.Adam
    opt = opt_cls(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=3
    )
    loss_fn = nn.MSELoss()
    scaler  = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_log: list = []
    best_val_rmse_day = float("inf")
    best_state: Optional[dict] = None
    best_epoch = 0
    bad_epochs = 0

    t_train0 = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_losses: list = []

        for *xs, y in train_loader:
            xs = [x.to(device, non_blocking=True) for x in xs]
            y = y.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                mse = loss = loss_fn(model(*xs), y)
                if l1_reg > 0.0:
                    l1 = sum(p.abs().sum() for p in model.parameters())
                    loss = loss + l1_reg * l1

            scaler.scale(loss).backward()

            if grad_clip_norm > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

            scaler.step(opt)
            scaler.update()

            tr_losses.append(mse.item())          # without the penalty, which says nothing about the fit

        val_metrics  = eval_model(model, val_loader, normalizer, day_threshold, device)
        val_rmse     = float(val_metrics["rmse"])
        val_rmse_day = float(val_metrics["rmse_day"])

        scheduler.step(val_rmse_day)

        epoch_out = {
            "epoch": epoch,
            "train_mse_norm": float(np.mean(tr_losses)),
            "val_rmse_phys": val_rmse,
            "val_mae_phys": float(val_metrics["mae"]),
            "val_rmse_day_phys": val_rmse_day,
            "val_mae_day_phys": float(val_metrics["mae_day"]),
            "lr": float(opt.param_groups[0]["lr"]),
            "epoch_seconds": float(time.time() - t0),
        }
        train_log.append(epoch_out)

        improved = (best_val_rmse_day - val_rmse_day) > min_delta
        if improved:
            best_val_rmse_day = val_rmse_day
            best_epoch        = epoch
            bad_epochs        = 0
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
        else:
            bad_epochs += 1

        if optuna_trial is not None:
            import optuna
            optuna_trial.report(val_rmse_day, epoch)
            if optuna_trial.should_prune():
                raise optuna.TrialPruned()

        print(
            f"Epoch {epoch:02d} | "
            f"train_mse_norm={epoch_out['train_mse_norm']:.5f} | "
            f"val_rmse={val_rmse:.2f} | val_rmse_day={val_rmse_day:.2f} | "
            f"lr={epoch_out['lr']:.2e} | "
            f"time={epoch_out['epoch_seconds']:.1f}s | "
            f"best={best_val_rmse_day:.2f} (ep {best_epoch}) | "
            f"bad={bad_epochs}/{patience}"
        )

        if bad_epochs >= patience:
            print(f"Early stop at epoch {epoch}. Best: ep {best_epoch}, val_rmse_day={best_val_rmse_day:.2f}")
            break

    total_train_seconds = float(time.time() - t_train0)

    if best_state is None:
        raise Diverged("no epoch gave finite validation forecasts")
    model.load_state_dict(best_state)

    final_val = eval_model(model, val_loader, normalizer, day_threshold, device)

    return {
        "model": model,
        "best_epoch": int(best_epoch),
        "best_val_rmse_day": float(best_val_rmse_day),
        "final_val": final_val,
        "train_log": train_log,
        "train_seconds_total": total_train_seconds,
    }
