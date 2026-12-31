#!/usr/bin/env python
"""SWAG and MultiSWAG epistemic uncertainty of a tuned cell, for any architecture in solar_uq.zoo.

SWAG (Maddox et al. 2019, arXiv:1902.02476): starting from the tuned model, run SGD at a constant
learning rate, keep the running moments of the weights plus a low-rank deviation matrix, and sample
weights from the resulting Gaussian. MultiSWAG (Wilson and Izmailov 2020) is the equal-weight mixture
of the SWAG posteriors of the reported seeds.

    # 1) step search: every step of LRS at both sites with seed 42, then choose
    python scripts/uq/swag.py --arch mlp --site uniandes --hours_ahead 6 --seed 42 --swa_lr 1e-3
    python scripts/uq/swag.py --arch mlp --hours_ahead 6 --select
    # 2) the other seeds at the chosen step
    python scripts/uq/swag.py --arch mlp --site uniandes --hours_ahead 6 --seed 1
    # 3) the mixture
    python scripts/uq/swag.py --arch mlp --site uniandes --hours_ahead 6 --multi

The step is chosen per architecture and horizon as the one whose band, combined with the aleatoric sigma_a of
the variance networks of seed 42, has the lowest daytime validation CRPS averaged over the two sites; the test
split takes no part. It needs those networks (scripts/uq/variance_net.py). scripts/run_grid.py runs the three steps.

Output: runs/<arch>_swag/<site>_H<H>_L<L>_P<patch>_seed<seed>_lr<step>_<timestamp>/, one per run, with
val_pred.npz and test_pred.npz (y, mu, sigma_epi per sample); selected_lr_h<h>.json; and
multi_<site>_h<h>_M3/ for the mixture.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from solar_uq import paths, zoo
from solar_uq.cli import add_cell
from solar_uq.data import make_loader
from solar_uq.intervals import band_crps, coverage
from solar_uq.metrics import metrics_from_arrays, skill_score
from solar_uq.provenance import provenance, save_json
from solar_uq.run_select import REPORT_SEEDS, SITES, swag_runs, swag_step, swag_step_file
from solar_uq.swag import LRS, SEARCH_SEED, SWAG, bn_update
from solar_uq.train import collect_predictions, eval_model, seed_everything
from solar_uq.variance_net import aleatoric_variance, gamma_params


def parse_args():
    p = argparse.ArgumentParser(description="SWAG / MultiSWAG",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_cell(p, required=False)
    p.add_argument("--swa_epochs", type=int, default=20, help="constant-LR epochs, one collection each")
    p.add_argument("--swa_lr", type=float, default=None,
                   help="constant SGD learning rate; by default the one --select chose for the architecture and horizon")
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--rank", type=int, default=20, help="columns of the low-rank deviation matrix")
    p.add_argument("--n_samples", type=int, default=30)
    p.add_argument("--scale", type=float, default=1.0, help="covariance factor on top of the 1/2 of Maddox et al. Eq. 1 (1 = their Eq. 1)")
    p.add_argument("--select", action="store_true", help="choose the step of the architecture and horizon")
    p.add_argument("--multi", action="store_true", help="mix the SWAG runs of the three reported seeds")
    a = p.parse_args()
    if a.site is None and not a.select or a.seed is None and not (a.select or a.multi):
        p.error("--site and --seed name the run (--select pools the sites and --multi the seeds)")
    return a


def band_metrics(y, mu, sigma, base_rmse_day, thr):
    m = metrics_from_arrays(y, mu, thr)
    day = y >= thr
    out = dict(m, skill_day_vs_persistence=skill_score(m["rmse_day"], base_rmse_day),
               sigma_day_mean=float(sigma[day].mean()),
               corr_sigma_abs_err_day=float(np.corrcoef(sigma[day], np.abs(y[day] - mu[day]))[0, 1]))
    out["coverage_day"] = coverage(y, mu, sigma, day)
    out["crps_day"] = float(band_crps(y[day], mu[day], sigma[day]).mean())
    return out


def chosen_step(arch, hours):
    lr = swag_step(arch, hours)
    if lr is None:
        raise SystemExit(f"NO_STEP {arch} h{hours}: run the step search and then --select")
    return lr


@torch.no_grad()
def validation_sigma_a(args, site):
    """y and sigma_a (W/m^2) of the validation samples, from the variance network of the search seed, and its run."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cell = zoo.canonical_run(args.arch, site, args.hours_ahead, SEARCH_SEED)
    D = zoo.build_data(args.arch, site, args.hours_ahead, SEARCH_SEED, args.patch, args.k_neighbors, args.day_threshold)
    net, run = zoo.load_variance(args.arch, cell, D, args.patch, args.k_neighbors, dev)
    loader = make_loader(D["val"], cell["best_params"]["batch_size"], shuffle=False,
                         num_workers=zoo.loader_workers(args.arch, training=False), seed=SEARCH_SEED, device=dev)
    raw, y = zip(*((net(*(x.to(dev) for x in xs)).cpu(), y) for *xs, y in loader))
    variance = aleatoric_variance(*gamma_params(torch.cat(raw)))
    return (D["normalizer"].denormalize(torch.cat(y).numpy()), float(D["normalizer"].std) * torch.sqrt(variance).numpy(),
            run["run_dir"].name)


def select(args):
    """The step whose band, with sigma_a added, has the lowest daytime validation CRPS averaged over the two sites.

    The band is scored as it is reported. On its own, the epistemic band would score best at the step wide
    enough to imitate the noise as well, which sigma_a would then count a second time.
    """
    aleatoric = {site: validation_sigma_a(args, site) for site in SITES}
    crps, alone = {}, {}
    for lr in LRS:
        found = {site: swag_runs(args.arch, site, args.hours_ahead, SEARCH_SEED, lr) for site in SITES}
        missing = [site for site, runs in found.items() if not runs]
        if missing:
            raise SystemExit(f"step search incomplete: {args.arch} h{args.hours_ahead} lr {lr:g} at {missing}")
        crps[lr] = {}
        for site, runs in found.items():
            band = np.load(runs[-1]["run_dir"] / "val_pred.npz")
            y, sigma_a, _ = aleatoric[site]
            if len(y) != len(band["y"]) or not np.allclose(y, band["y"], atol=0.01):
                raise SystemExit(f"{runs[-1]['run_dir'].name} was scored on other validation samples than its variance network")
            day = band["y"] >= args.day_threshold
            crps[lr][site] = float(band_crps(band["y"][day], band["mu"][day], np.hypot(band["sigma_epi"], sigma_a)[day]).mean())
        alone[lr] = {site: runs[-1]["final_val"]["crps_day"] for site, runs in found.items()}
    best = min(crps, key=lambda lr: np.mean(list(crps[lr].values())))
    out = swag_step_file(args.arch, args.hours_ahead)
    save_json(out, dict(
        provenance=provenance(), arch=args.arch, hours_ahead=args.hours_ahead, seed=SEARCH_SEED, swa_lr=best,
        at_edge=best in (LRS[0], LRS[-1]), variance_runs={site: name for site, (_, _, name) in aleatoric.items()},
        val_crps_day={f"{lr:g}": c for lr, c in crps.items()}, val_crps_day_epistemic={f"{lr:g}": c for lr, c in alone.items()}))
    print(f"{args.arch} h{args.hours_ahead}: step {best:g}, validation CRPS "
          f"{np.mean(list(crps[best].values())):.2f} W/m2 -> {paths.rel(out)}")


def _mix(members, split, base, thr):
    """Equal-weight mixture of the members' Gaussian bands on one split."""
    P = [np.load(d / f"{split}_pred.npz") for d in members]
    y = P[0]["y"]
    mus = np.stack([p["mu"] for p in P]); sig = np.stack([p["sigma_epi"] for p in P])
    mu = mus.mean(0)
    # mixture variance = mean of the component variances + variance of the component means
    sigma = np.sqrt((sig ** 2).mean(0) + mus.var(0))
    res = band_metrics(y, mu, sigma, base, thr)
    res["sigma_within_day_mean"] = float(np.sqrt((sig ** 2).mean(0))[y >= thr].mean())
    res["sigma_between_day_mean"] = float(mus.std(0)[y >= thr].mean())
    return res, dict(y=y, mu=mu, sigma_epi=sigma)


def run_multi(args):
    lr = chosen_step(args.arch, args.hours_ahead)
    runs = {seed: swag_runs(args.arch, args.site, args.hours_ahead, seed, lr) for seed in REPORT_SEEDS}
    missing = [seed for seed, found in runs.items() if not found]
    if missing:   # a mixture of fewer members is another estimator, not the reported one
        raise SystemExit(f"MultiSWAG {args.arch} {args.site} h{args.hours_ahead}: no SWAG run at step {lr:g} for seeds {missing}")
    runs = {seed: found[-1] for seed, found in runs.items()}
    dirs, first = [r["run_dir"] for r in runs.values()], next(iter(runs.values()))
    out = paths.RUNS / f"{args.arch}_swag" / f"multi_{args.site}_h{args.hours_ahead}_M{len(runs)}"
    out.mkdir(parents=True, exist_ok=True)
    scores = {}
    for split in ("val", "test"):
        scores[split], band = _mix(dirs, split, first[f"persistence_{split}_rmse_day"], args.day_threshold)
        np.savez_compressed(out / f"{split}_pred.npz", **band)
    save_json(out / "summary.json", dict(
        provenance=provenance(), method="multiswag", arch=args.arch, site=args.site, hours_ahead=args.hours_ahead,
        source_runs={seed: r["source_runs"][str(seed)] for seed, r in runs.items()},
        swag_runs={seed: r["run_dir"].name for seed, r in runs.items()}, protocol=first["protocol"],
        final_val=scores["val"], final_test=scores["test"]))
    res = scores["test"]
    print(f"MultiSWAG {args.arch} {args.site} h{args.hours_ahead} M={len(runs)} step {lr:g}")
    print(f"  skill_day={res['skill_day_vs_persistence']:.3f} sigma={res['sigma_day_mean']:.1f} "
          f"(within {res['sigma_within_day_mean']:.1f} / between {res['sigma_between_day_mean']:.1f}) "
          f"cov90={res['coverage_day']['90']:.3f} corr={res['corr_sigma_abs_err_day']:.3f}")
    print(f"Saved -> {paths.rel(out)}")


def main():
    args = parse_args()
    if args.select:
        return select(args)
    if args.multi:
        return run_multi(args)
    if args.swa_lr is None:
        args.swa_lr = chosen_step(args.arch, args.hours_ahead)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seed_everything(args.seed)
    cell = zoo.canonical_run(args.arch, args.site, args.hours_ahead, args.seed)
    bp = cell["best_params"]
    D = zoo.build_data(args.arch, args.site, args.hours_ahead, args.seed, args.patch,
                       args.k_neighbors, args.day_threshold)
    norm, L = D["normalizer"], D["L"]
    bs = bp["batch_size"]
    tl = make_loader(D["train"], bs, shuffle=True, num_workers=zoo.loader_workers(args.arch), seed=args.seed, device=dev)
    vl = make_loader(D["val"], bs, shuffle=False, num_workers=zoo.loader_workers(args.arch, training=False), seed=args.seed, device=dev)
    te = make_loader(D["test"], bs, shuffle=False, num_workers=zoo.loader_workers(args.arch, training=False), seed=args.seed, device=dev)
    model = zoo.load_canonical(args.arch, cell, D, args.patch, args.k_neighbors, dev)
    print(f"\nSWAG | {args.arch} {args.site} h{args.hours_ahead} seed{args.seed} dev={dev} "
          f"| from {cell['run_dir'].name}")

    v0 = eval_model(model, vl, norm, args.day_threshold, dev)
    t0m = eval_model(model, te, norm, args.day_threshold, dev)
    print(f"  start: val RMSE_day={v0['rmse_day']:.2f} test RMSE_day={t0m['rmse_day']:.2f}")

    # --- collection phase: SGD, constant learning rate, one collection per epoch ---
    opt = torch.optim.SGD(model.parameters(), lr=args.swa_lr, momentum=args.momentum,
                          weight_decay=bp.get("weight_decay", 0.0))
    lossf = nn.MSELoss(); swag = SWAG(model, rank=args.rank); trace = []
    t_start = time.time()
    for ep in range(1, args.swa_epochs + 1):
        model.train()
        for *xs, y in tl:
            opt.zero_grad(set_to_none=True)
            lossf(model(*(x.to(dev) for x in xs)), y.to(dev)).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        swag.collect()
        v = eval_model(model, vl, norm, args.day_threshold, dev)["rmse_day"]
        trace.append(v)
        print(f"  swa ep {ep:02d}/{args.swa_epochs} val_rmse_day={v:.2f} ({time.time()-t_start:.0f}s)")

    # --- SWA mean ---
    swag.set_mean(); bn_update(model, tl, dev)
    v_swa = eval_model(model, vl, norm, args.day_threshold, dev)
    y_true, mu_swa = collect_predictions(model, te, norm, dev)
    y_val, _ = collect_predictions(model, vl, norm, dev)

    # --- SWAG samples, scored on validation (to choose the step) and on test ---
    g = torch.Generator().manual_seed(args.seed)
    preds, preds_val = [], []
    for s_i in range(args.n_samples):
        swag.sample(scale=args.scale, generator=g); bn_update(model, tl, dev)
        preds.append(collect_predictions(model, te, norm, dev)[1])
        preds_val.append(collect_predictions(model, vl, norm, dev)[1])
    preds = np.stack(preds); mu = preds.mean(0); sigma = preds.std(0)
    preds_val = np.stack(preds_val); mu_val = preds_val.mean(0); sigma_val = preds_val.std(0)
    base = D["baseline_test"]["rmse_day"]; base_val = D["baseline_val"]["rmse_day"]
    res = band_metrics(y_true, mu, sigma, base, args.day_threshold)
    res_val = band_metrics(y_val, mu_val, sigma_val, base_val, args.day_threshold)
    swa = metrics_from_arrays(y_true, mu_swa, args.day_threshold)

    ts = pd.Timestamp.now("UTC").strftime("%Y%m%d_%H%M%S")
    H = args.hours_ahead * 6
    out = paths.RUNS / f"{args.arch}_swag" / f"{args.site}_H{H}_L{L}_P{args.patch}_seed{args.seed}_lr{args.swa_lr:g}_{ts}"
    out.mkdir(parents=True)          # the steps of a search run at once: two of them must never share a folder
    np.savez_compressed(out / "test_pred.npz", y=y_true, mu=mu, sigma_epi=sigma, mu_swa=mu_swa)
    np.savez_compressed(out / "val_pred.npz", y=y_val, mu=mu_val, sigma_epi=sigma_val)
    summary = dict(provenance=provenance(),
        method="swag", arch=args.arch, site=args.site, hours_ahead=args.hours_ahead, seed=args.seed,
        source_runs={args.seed: cell["run_dir"].name}, n_params=int(sum(p.numel() for p in swag.params)),
        protocol=dict(swa_epochs=args.swa_epochs, swa_lr=args.swa_lr, momentum=args.momentum,
                      rank=args.rank, n_samples=args.n_samples, scale=args.scale),
        persistence_test_rmse_day=base, persistence_val_rmse_day=base_val,
        start_point=dict(val_rmse_day=v0["rmse_day"], test_rmse_day=t0m["rmse_day"],
                         test_skill_day=skill_score(t0m["rmse_day"], base)),
        swa_val_trace=trace,
        swa_mean=dict(val_rmse_day=v_swa["rmse_day"], test_rmse_day=swa["rmse_day"],
                      test_skill_day=skill_score(swa["rmse_day"], base)),
        final_val=res_val,
        final_test=res,
    )
    save_json(out / "summary.json", summary)
    print(f"\n=== SWAG {args.arch} {args.site} h{args.hours_ahead} seed{args.seed} ===")
    print(f"  start    skill_day={summary['start_point']['test_skill_day']:.3f}")
    print(f"  SWA      skill_day={summary['swa_mean']['test_skill_day']:.3f}")
    print(f"  SWAG     skill_day={res['skill_day_vs_persistence']:.3f} sigma_epi={res['sigma_day_mean']:.1f} W/m2 "
          f"cov80/90/95={res['coverage_day']['80']:.3f}/{res['coverage_day']['90']:.3f}/{res['coverage_day']['95']:.3f} "
          f"corr(sigma,|err|)={res['corr_sigma_abs_err_day']:.3f} crps={res['crps_day']:.1f}")
    print(f"  val      cov90={res_val['coverage_day']['90']:.3f} crps={res_val['crps_day']:.1f}")
    print(f"Saved -> {paths.rel(out)}")


if __name__ == "__main__":
    main()
