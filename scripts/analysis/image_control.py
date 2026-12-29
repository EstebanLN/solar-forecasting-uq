#!/usr/bin/env python
"""Negative control of an image-only network: does it forecast from the clouds it is shown?

The tuned configuration of a cell is trained twice from the same seed. Once with its images, and once with
the history of every sample replaced by that of another day at the same time of day, in the three splits.
Images of another day still tell the time but nothing about the weather, so with them the network cannot do
better than the mean GHI of the training split at that time of day. Two failures are possible:

  LEAK    with images of another day it beats that mean: the target reaches the network some other way
  BLIND   its own images give no advantage over those of another day: they do not show the station's weather

    python scripts/analysis/image_control.py --arch resnet --site uniandes --hours_ahead 1 --seed 42

Output: runs/<arch>_image_control/<site>_H<H>_seed<seed>_<timestamp of the tuned run>/ with summary.json and
test_pred.npz (t, y, own, other_day, time_of_day). Exit code 1 if either failure is found.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from solar_uq import paths, zoo
from solar_uq.data import make_loader
from solar_uq.metrics import metrics_from_arrays
from solar_uq.paired import daily_sums, resampled_means
from solar_uq.provenance import provenance, save_json
from solar_uq.train import collect_predictions, seed_everything, train_one_model

ARCHS = ("mlp", "resnet", "graphsage", "graphsage_fixed", "convgraph")
LEAK_MARGIN = 0.02      # the mean of the training years is not the best constant for the test year


def clock(origins: pd.DatetimeIndex) -> np.ndarray:
    return (origins.hour * 60 + origins.minute).to_numpy()


def other_day(origins: pd.DatetimeIndex, rng) -> np.ndarray:
    """For each sample, the index of one from another day at the same time of day; each is used once."""
    donor = np.empty(len(origins), dtype=int)
    for members in pd.Series(np.arange(len(origins))).groupby(clock(origins)):
        cycle = rng.permutation(members[1].to_numpy())
        if len(cycle) == 1 and not paths.REHEARSAL:
            raise ValueError("a time of day with a single sample has no other day to borrow from")
        donor[cycle] = np.roll(cycle, 1)
    return donor


def lend_images(ds, donor: np.ndarray) -> None:
    """Give each sample the image history of its donor. Its target stays."""
    name = "row" if hasattr(ds, "row") else "frames"
    setattr(ds, name, getattr(ds, name)[donor])


def compare(y: np.ndarray, a: np.ndarray, b: np.ndarray, origins, day_threshold: float) -> dict:
    """Relative difference in daytime RMSE of a against b (negative: a is better), with its 95 % interval."""
    day = y >= day_threshold
    errors = np.stack([(a - y)[day] ** 2, (b - y)[day] ** 2], axis=1)
    draws = np.sqrt(resampled_means(*daily_sums(errors, origins[day]), np.random.default_rng(0)))
    here = np.sqrt(errors.mean(0))
    return dict(relative_difference=float(here[0] / here[1] - 1),
                ci95=np.percentile(draws[:, 0] / draws[:, 1] - 1, [2.5, 97.5]).tolist())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", required=True, choices=ARCHS)
    p.add_argument("--site", required=True, choices=["elpaso", "uniandes"])
    p.add_argument("--hours_ahead", type=int, required=True, choices=[1, 3, 6])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patch", type=int, default=16)
    p.add_argument("--k_neighbors", type=int, default=8, help="convgraph: neighbour tiles per frame")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--day_threshold", type=float, default=20.0)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cell = zoo.canonical_run(a.arch, a.site, a.hours_ahead, a.seed, need_ckpt=False)
    bp = cell["best_params"]

    forecasts, epochs = {}, {}
    for arm in ("own", "other_day"):
        D = zoo.build_data(a.arch, a.site, a.hours_ahead, a.seed, a.patch, a.k_neighbors, a.day_threshold)
        if arm == "other_day":
            rng = np.random.default_rng(a.seed)
            for split in ("train", "val", "test"):
                lend_images(D[split], other_day(D["origins"][split], rng))
        seed_everything(a.seed)
        loaders = {k: make_loader(D[k], bp["batch_size"], shuffle=k == "train", seed=a.seed, device=device,
                                  num_workers=zoo.loader_workers(a.arch) if k == "train" else 0)
                   for k in ("train", "val", "test")}
        model = zoo.build_model(a.arch, bp, a.patch, D["L"], D["d_tab"], a.k_neighbors, D["bands"]).to(device)
        print(f"{a.arch} {a.site} h{a.hours_ahead} s{a.seed}: images of {arm}", flush=True)
        out = train_one_model(model, loaders["train"], loaders["val"], D["normalizer"], lr=bp["lr"],
                              weight_decay=bp["weight_decay"], l1_reg=bp.get("l1_reg", 0.0), epochs=a.epochs,
                              patience=a.patience, use_amp=device == "cuda", day_threshold=a.day_threshold, device=device)
        y, forecasts[arm] = collect_predictions(out["model"], loaders["test"], D["normalizer"], device)
        epochs[arm] = out["best_epoch"]

    origins = D["origins"]
    y_train = D["normalizer"].denormalize(np.asarray(D["train"].y, dtype=float))
    by_time = pd.Series(y_train).groupby(clock(origins["train"])).mean()
    forecasts["time_of_day"] = np.interp(clock(origins["test"]), by_time.index, by_time)

    tests = dict(own_vs_other_day=compare(y, forecasts["own"], forecasts["other_day"], origins["test"], a.day_threshold),
                 other_day_vs_time_of_day=compare(y, forecasts["other_day"], forecasts["time_of_day"], origins["test"],
                                                  a.day_threshold))
    leak = tests["other_day_vs_time_of_day"]
    failures = [name for name, found in (
        ("LEAK", leak["ci95"][1] < 0 and leak["relative_difference"] < -LEAK_MARGIN),
        ("BLIND", not tests["own_vs_other_day"]["ci95"][1] < 0)) if found]

    out_dir = paths.RUNS / f"{a.arch}_image_control" / f"{a.site}_H{a.hours_ahead * 6}_seed{a.seed}_{cell['run_dir'].name[-15:]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "test_pred.npz", t=origins["test"].tz_localize(None).to_numpy(), y=y, **forecasts)
    scores = {k: metrics_from_arrays(y, f, a.day_threshold) for k, f in forecasts.items()}
    save_json(out_dir / "summary.json", dict(
        provenance=provenance(), method="image_control", arch=a.arch, site=a.site, hours_ahead=a.hours_ahead, seed=a.seed,
        source_runs={a.seed: cell["run_dir"].name}, best_params=bp, protocol=dict(epochs=a.epochs, patience=a.patience),
        best_epoch=epochs, final_test=scores, tests=tests, failures=failures))
    print("test RMSE_day: " + " | ".join(f"{k} {m['rmse_day']:.1f}" for k, m in scores.items()))
    for name, t in tests.items():
        print(f"{name}: {100 * t['relative_difference']:+.1f} % [{100 * t['ci95'][0]:+.1f}, {100 * t['ci95'][1]:+.1f}]")
    print("control " + (f"FAILED: {', '.join(failures)}" if failures else "passed") + f" -> {paths.rel(out_dir)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
