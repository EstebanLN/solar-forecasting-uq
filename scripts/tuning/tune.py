#!/usr/bin/env python
"""Tune one cell (architecture, site, horizon, seed) and retrain the configuration it chooses.

    python scripts/tuning/tune.py --arch fusion_resnet --site elpaso --hours_ahead 3 --seed 1

Every architecture goes through the same protocol, so a difference between two of them is never a
difference in effort: 75 trials of TPE with median pruning, then three retrainings of the best
configuration from different seeds, of which the best on validation is kept. The search value is the
minimum over 75 draws and a single retraining can land in a bad trajectory, hence the three. Both
choices minimise the validation RMSE_day; the test split is only scored at the end.

The study is a SQLite file in runs/optuna_storage/, so an interrupted search resumes where it was.
A configuration too large for the whole GPU is pruned; if it failed because other jobs held the memory,
it is queued again and the script exits with code 75, so sharing a GPU never changes a search.
Output: runs/<arch>/<site>_H<H>_L<L>_P<patch>_seed<seed>_<timestamp>/ with summary.json, best_model.pt,
val_pred.npz, test_pred.npz and trials.csv.
"""
from __future__ import annotations

import argparse

import numpy as np
import optuna
import pandas as pd
import torch

from solar_uq import paths, zoo
from solar_uq.data import make_loader
from solar_uq.metrics import metrics_from_arrays, skill_score
from solar_uq.provenance import provenance, save_json
from solar_uq.train import Diverged, collect_predictions, seed_everything, train_one_model

FREQ_MIN = 10
OUT_OF_MEMORY = 75
SEARCH = dict(epochs=20, patience=6)
REFIT = dict(epochs=30, patience=8)
# The surface-only references train in seconds, so they get the longest schedule in both stages: a
# reference must not lose for lack of training.
SURFACE = dict(epochs=60, patience=8)
# The same rates for every architecture, and never zero: a network without dropout has no Monte Carlo
# dropout band, and that comparison would lose the cell.
DROPOUT = [0.05, 0.1, 0.2, 0.3]
L1 = [0.0, 1e-5, 1e-4, 1e-3]


def learning_rate(t):
    return t.suggest_float("lr", 5e-5, 5e-3, log=True)


def weight_decay(t, most=1e-3):
    return t.suggest_float("weight_decay", 1e-6, most, log=True)


def space_mlp(t):
    return dict(n_layers=t.suggest_categorical("n_layers", [1, 2, 3, 4]),
                hidden_dim=t.suggest_categorical("hidden_dim", [64, 128, 256, 512]),
                dropout=t.suggest_categorical("dropout", DROPOUT),
                lr=learning_rate(t),
                weight_decay=weight_decay(t),
                batch_size=t.suggest_categorical("batch_size", [16, 32, 64, 128]))


def space_surface(t):
    return dict(emb_dim=t.suggest_categorical("emb_dim", [64, 128, 192]),
                hidden_t=t.suggest_categorical("hidden_t", [64, 128, 256]),
                n_lstm_layers=t.suggest_categorical("n_lstm_layers", [1, 2]),
                dropout=t.suggest_categorical("dropout", DROPOUT),
                lr=learning_rate(t),
                weight_decay=weight_decay(t, 1e-2),      # small network: its best trials pile up at 1e-3
                batch_size=t.suggest_categorical("batch_size", [32, 64, 128]))


def space_resnet(t):
    return dict(base=t.suggest_categorical("base", [16, 24, 32, 48]),
                emb_dim=t.suggest_categorical("emb_dim", [64, 128, 192, 256]),
                hidden_t=t.suggest_categorical("hidden_t", [64, 128, 192, 256]),
                n_lstm_layers=t.suggest_categorical("n_lstm_layers", [1, 2]),
                dropout=t.suggest_categorical("dropout", DROPOUT),
                lr=learning_rate(t),
                weight_decay=weight_decay(t),
                l1_reg=t.suggest_categorical("l1_reg", L1),
                batch_size=t.suggest_categorical("batch_size", [16, 32, 64]))


def space_graphsage_fixed(t):
    return dict(hidden_g=t.suggest_categorical("hidden_g", [64, 96, 128, 192, 256]),
                n_sage_layers=t.suggest_categorical("n_sage_layers", [2, 3, 4]),
                hidden_t=t.suggest_categorical("hidden_t", [64, 96, 128, 192, 256]),
                n_lstm_layers=t.suggest_categorical("n_lstm_layers", [1, 2]),
                concat_agg=t.suggest_categorical("concat_agg", [True, False]),
                dropout_head=t.suggest_categorical("dropout_head", DROPOUT),
                lr=learning_rate(t),
                weight_decay=weight_decay(t),
                l1_reg=t.suggest_categorical("l1_reg", L1),
                batch_size=t.suggest_categorical("batch_size", [8, 16, 32]))


def space_graphsage(t):
    return dict(space_graphsage_fixed(t), k_neighbors=t.suggest_categorical("k_neighbors", [4, 8, 12, 20]))


def space_convgraph(t):
    return dict(base_c=t.suggest_categorical("base_c", [16, 32, 48]),
                emb_c=t.suggest_categorical("emb_c", [64, 128, 192]),
                base_n=t.suggest_categorical("base_n", [8, 16, 32]),
                emb_n=t.suggest_categorical("emb_n", [32, 64, 96]),
                hidden_g=t.suggest_categorical("hidden_g", [48, 64, 128]),
                n_sage_layers=t.suggest_categorical("n_sage_layers", [1, 2, 3]),
                concat_agg=t.suggest_categorical("concat_agg", [True, False]),
                hidden_t=t.suggest_categorical("hidden_t", [64, 128, 192]),
                n_lstm_layers=t.suggest_categorical("n_lstm_layers", [1, 2]),
                dropout=t.suggest_categorical("dropout", DROPOUT),
                lr=learning_rate(t),
                weight_decay=weight_decay(t),
                l1_reg=t.suggest_categorical("l1_reg", L1),
                batch_size=t.suggest_categorical("batch_size", [8, 16, 32]))


def with_surface_branch(space):
    return lambda t: dict(space(t), tab_hidden=t.suggest_categorical("tab_hidden", [32, 64, 128]))


SPACES = {
    "surface_only": space_surface, "surface_mlp": space_mlp, "mlp": space_mlp,
    "resnet": space_resnet, "graphsage": space_graphsage,
    "graphsage_fixed": space_graphsage_fixed, "convgraph": space_convgraph,
    "fusion_resnet": with_surface_branch(space_resnet), "fusion_graphsage": with_surface_branch(space_graphsage),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", required=True, choices=list(zoo.ARCHS))
    p.add_argument("--site", required=True, choices=["elpaso", "uniandes"])
    p.add_argument("--hours_ahead", type=int, required=True, choices=[1, 3, 6])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n_trials", type=int, default=75)
    p.add_argument("--refit_draws", type=int, default=3)
    p.add_argument("--patch", type=int, default=16)
    p.add_argument("--k_neighbors", type=int, default=8, help="convgraph: neighbour tiles per frame")
    p.add_argument("--day_threshold", type=float, default=20.0)
    return p.parse_args()


def main() -> None:
    a = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    search, refit = (SURFACE, SURFACE) if a.arch in zoo.SURFACE_ONLY else (SEARCH, REFIT)
    if paths.REHEARSAL:
        search = refit = dict(epochs=2, patience=2)

    seed_everything(a.seed)
    D = zoo.build_data(a.arch, a.site, a.hours_ahead, a.seed, a.patch, a.k_neighbors, a.day_threshold)
    norm, L, H = D["normalizer"], D["L"], a.hours_ahead * 60 // FREQ_MIN
    cell = f"{a.arch}_{a.site}_h{a.hours_ahead}_s{a.seed}_P{a.patch}"
    print(f"{cell} | {device} | train/val/test = {len(D['train'])}/{len(D['val'])}/{len(D['test'])} | "
          f"persistence test RMSE_day = {D['baseline_test']['rmse_day']:.1f}", flush=True)

    def fit(bp: dict, schedule: dict, trial=None) -> dict:
        train = make_loader(D["train"], bp["batch_size"], shuffle=True, num_workers=zoo.loader_workers(a.arch), seed=a.seed, device=device)
        # Validation is a small part of an epoch and each extra worker costs about 0.7 GB of RAM.
        val = make_loader(D["val"], bp["batch_size"], shuffle=False, num_workers=0, seed=a.seed, device=device)
        model = zoo.build_model(a.arch, bp, a.patch, L, D["d_tab"], a.k_neighbors, D["bands"]).to(device)
        return train_one_model(model, train, val, norm, lr=bp["lr"], weight_decay=bp["weight_decay"],
                               l1_reg=bp.get("l1_reg", 0.0), use_amp=device == "cuda",
                               day_threshold=a.day_threshold, device=device, optuna_trial=trial, **schedule)

    def objective(trial: optuna.Trial) -> float:
        try:
            out = fit(SPACES[a.arch](trial), search, trial)
        except torch.cuda.OutOfMemoryError:
            free, total = torch.cuda.mem_get_info()
            if total - free - torch.cuda.memory_reserved() < 0.1 * total:      # nobody else holds the card
                raise optuna.TrialPruned("does not fit in the GPU")
            study.enqueue_trial(trial.params)
            print("out of memory while sharing the GPU: configuration queued again", flush=True)
            raise SystemExit(OUT_OF_MEMORY)
        except Diverged as e:
            raise optuna.TrialPruned(str(e))
        finally:
            torch.cuda.empty_cache()      # otherwise the study keeps the memory of its largest trial for days
        trial.set_user_attr("best_epoch", out["best_epoch"])
        trial.set_user_attr("train_seconds_total", out["train_seconds_total"])
        return out["best_val_rmse_day"]

    storage = paths.RUNS / "optuna_storage"
    storage.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=cell, storage=f"sqlite:///{storage / (cell + '.db')}", load_if_exists=True,
        direction="minimize", pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5))
    # A search is only continued on the samples it started with: trials on other data are not comparable.
    samples = dict(manifests=paths.rel(paths.manifest_dir(a.site, a.hours_ahead)), y_mean_train=norm.mean, y_std_train=norm.std,
                   sizes=[len(D[k]) for k in ("train", "val", "test")])
    if not study.trials:
        study.set_user_attr("samples", samples)
    elif study.user_attrs.get("samples") != samples:
        raise SystemExit(f"{storage / (cell + '.db')} holds a search on other samples: archive it before tuning this cell")
    # A resumed search must not draw again the random configurations it started with.
    study.sampler = optuna.samplers.TPESampler(seed=a.seed + 1000 * len(study.trials))
    finished = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    left = a.n_trials - sum(t.state in finished for t in study.trials)
    print(f"study {cell}: {left} of {a.n_trials} trials left", flush=True)
    if left > 0:
        study.optimize(objective, n_trials=left)
    best = study.best_trial
    print(f"best trial #{best.number}: val RMSE_day = {best.value:.2f} | {best.params}", flush=True)

    kept, draws = None, []
    for draw in range(1, a.refit_draws + 1):
        rng = a.seed + 1000 * draw
        seed_everything(rng)
        out = fit(best.params, refit)
        val = out["best_val_rmse_day"]
        draws.append(dict(draw=draw, rng_seed=rng, val_rmse_day=val, best_epoch=out["best_epoch"],
                          gap_pct_vs_search=100 * (val / best.value - 1)))
        print(f"retraining {draw}/{a.refit_draws}: val RMSE_day = {val:.2f} "
              f"({draws[-1]['gap_pct_vs_search']:+.2f} % vs search)", flush=True)
        if kept is None or val < kept[1]["best_val_rmse_day"]:
            kept = (draw, out)
    kept_draw, out = kept
    model = out["model"]

    stamp = pd.Timestamp.now("UTC").strftime("%Y%m%d_%H%M%S")
    run_dir = paths.RUNS / a.arch / f"{a.site}_H{H}_L{L}_P{a.patch}_seed{a.seed}_{stamp}"
    run_dir.mkdir(parents=True)
    ckpt = run_dir / "best_model.pt"
    torch.save({"model_state": model.state_dict(), "epoch": out["best_epoch"],
                "meta": dict(arch=a.arch, best_params=best.params, site=a.site, patch=a.patch, L=L, H=H, seed=a.seed,
                             d_tab=D["d_tab"], k_neighbors=a.k_neighbors, y_mean_train=norm.mean,
                             y_std_train=norm.std)}, ckpt)
    final = {}
    for split in ("val", "test"):
        loader = make_loader(D[split], 64, shuffle=False, num_workers=0, seed=a.seed, device=device)
        y, yhat = collect_predictions(model, loader, norm, device)
        np.savez_compressed(run_dir / f"{split}_pred.npz", t=D["origins"][split].tz_localize(None).to_numpy(),
                            y=y, yhat=yhat)
        m, base = metrics_from_arrays(y, yhat, a.day_threshold), D[f"baseline_{split}"]
        m["skill_vs_persistence"] = skill_score(m["rmse"], base["rmse"])
        m["skill_day_vs_persistence"] = skill_score(m["rmse_day"], base["rmse_day"])
        final[split] = m
        print(f"{split}: RMSE_day = {m['rmse_day']:.2f} | skill = {m['skill_day_vs_persistence']:.3f}", flush=True)

    summary = dict(
        provenance=provenance(), run_name=run_dir.name, study_name=cell, arch=a.arch, site=a.site,
        hours_ahead=a.hours_ahead, seed=a.seed, device=device, day_threshold=a.day_threshold,
        data_paths=dict(manifests=paths.rel(paths.manifest_dir(a.site, a.hours_ahead)),
                        patches=paths.rel(paths.patch_dir(a.site, a.patch)),
                        ground=paths.rel(paths.ground_parquet(a.site))),
        temporal=dict(freq_min=FREQ_MIN, history_steps_L=L, horizon_steps_H=H, history_hours=L * FREQ_MIN / 60,
                      horizon_hours=float(a.hours_ahead)),
        spatial=dict(patch=a.patch, channels=16, k_neighbors=a.k_neighbors if a.arch == "convgraph" else None),
        target_norm=dict(y_mean_train=norm.mean, y_std_train=norm.std),
        baselines=dict(persistence_val=D["baseline_val"], persistence_test=D["baseline_test"]),
        optuna=dict(n_trials=a.n_trials, **search, best_trial_number=best.number,
                    best_value_val_rmse_day=best.value, best_params=best.params),
        refit=dict(**refit, kept_draw=kept_draw, all_draws=draws),
        best_model=dict(best_epoch=out["best_epoch"], train_seconds_total=out["train_seconds_total"],
                        n_params=sum(p.numel() for p in model.parameters()), best_ckpt_path=paths.rel(ckpt),
                        final_val=final["val"], final_test=final["test"]))
    pd.DataFrame([dict(number=t.number, state=t.state.name, val_rmse_day=t.value, **t.params, **t.user_attrs)
                  for t in study.trials]).sort_values("val_rmse_day").to_csv(run_dir / "trials.csv", index=False)
    save_json(run_dir / "summary.json", summary)
    print(f"saved to {paths.rel(run_dir)}")


if __name__ == "__main__":
    main()
