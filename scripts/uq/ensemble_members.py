#!/usr/bin/env python
"""One more member for the deep ensemble of a cell: the tuned configuration of a seed, trained again from a new start.

The reported ensemble has three members, one per seed, each the best of the three retrainings of
scripts/tuning/tune.py. Is its spread a poor measure of the epistemic uncertainty because three are few?
More retrainings answer that. They follow the protocol of tune.py and go on with its numbering: draw n of
seed s starts from the random state s + 1000 n, and also visits the minibatches in an order of its own.
Draws 1 to 3 are those of tune.py and repeat them exactly. Nothing that is reported on three seeds changes.

    python scripts/uq/ensemble_members.py --arch mlp --site elpaso --hours_ahead 6 --seed 42 --draw 4

Output: runs/<arch>_ensemble_members/<site>_H<H>_L<L>_P<patch>_seed<seed>_draw<n>/, scored by
scripts/analysis/ensemble_size.py. The weights are not kept.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from solar_uq import paths, zoo
from solar_uq.cli import add_cell
from solar_uq.data import make_loader
from solar_uq.metrics import metrics_from_arrays
from solar_uq.provenance import provenance, save_json
from solar_uq.train import collect_predictions, seed_everything, train_one_model


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_cell(p)
    p.add_argument("--draw", type=int, required=True, help="number of the retraining; those of tune.py are 1 to 3")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cell = zoo.canonical_run(a.arch, a.site, a.hours_ahead, a.seed, need_ckpt=False)
    bp, refit = cell["best_params"], cell["summary"]["refit"]
    start = a.seed + 1000 * a.draw
    order = a.seed if a.draw <= len(refit["all_draws"]) else start

    D = zoo.build_data(a.arch, a.site, a.hours_ahead, a.seed, a.patch, a.k_neighbors, a.day_threshold)

    def loader(split: str, batch: int):
        train = split == "train"
        return make_loader(D[split], batch, shuffle=train, num_workers=zoo.loader_workers(a.arch, training=train), seed=order, device=device)

    seed_everything(start)
    train, val = loader("train", bp["batch_size"]), loader("val", bp["batch_size"])
    model = zoo.build_model(a.arch, bp, a.patch, D["L"], D["d_tab"], a.k_neighbors, D["bands"]).to(device)
    out = train_one_model(model, train, val, D["normalizer"], lr=bp["lr"], weight_decay=bp["weight_decay"],
                          l1_reg=bp.get("l1_reg", 0.0), use_amp=device == "cuda", day_threshold=a.day_threshold, device=device,
                          epochs=refit["epochs"], patience=refit["patience"])

    run_dir = (paths.RUNS / f"{a.arch}_ensemble_members"
               / f"{a.site}_H{a.hours_ahead * 6}_L{D['L']}_P{a.patch}_seed{a.seed}_draw{a.draw:02d}")
    run_dir.mkdir(parents=True, exist_ok=True)
    y, yhat = collect_predictions(out["model"], loader("test", 64), D["normalizer"], device)
    np.savez_compressed(run_dir / "test_pred.npz", t=D["origins"]["test"].tz_localize(None).to_numpy(), y=y, yhat=yhat)
    test = metrics_from_arrays(y, yhat, a.day_threshold)
    save_json(run_dir / "summary.json", dict(
        provenance=provenance(), method="ensemble_member", arch=a.arch, site=a.site, hours_ahead=a.hours_ahead, seed=a.seed,
        draw=a.draw, rng_seed=start, device=device, source_runs={a.seed: cell["run_dir"].name}, best_epoch=out["best_epoch"],
        train_seconds_total=out["train_seconds_total"], val_rmse_day=out["best_val_rmse_day"], final_test=test))
    print(f"{run_dir.name}: val RMSE_day = {out['best_val_rmse_day']:.6f} | test RMSE_day = {test['rmse_day']:.6f}")


if __name__ == "__main__":
    main()
