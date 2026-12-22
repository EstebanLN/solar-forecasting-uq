#!/usr/bin/env python
"""
scripts/uq/combined_uq.py — combine epistemic and aleatoric uncertainty into one band.

Every epistemic-only method tried here is badly under-covered on this data
(90% nominal: SGLD gives no band at all, deep ensembles 0.10-0.47, MC Dropout
0.08). The reason is that the dominant term is ALEATORIC: the variance network
returns sigma_a of order 300 W/m^2 against a sigma_epi of 11-96. No amount of
sampling over weights can recover the missing term.

This script forms the predictive band that uses both:

    mu(x)        = mean over the deep-ensemble members
    sigma_epi(x) = std  over the deep-ensemble members
    sigma_a(x)   = variance network (Gamma mean, sqrt)
    sigma_tot(x) = sqrt(sigma_a^2 + sigma_epi^2)

and reports coverage for each of the three bands so the decomposition is
explicit.

IMPORTANT — unit convention: variance networks trained BEFORE 2026-10-21 fitted
the squared residual in physical units; from that date they fit it in
normalised units and sigma_a must be rescaled by the normaliser's std. This
script assumes the NEW convention and therefore only accepts --variance_version
v2 runs. Mixing an old run in would silently scale sigma_a wrong.

Usage (any architecture in solar_uq.zoo):
    .venv/bin/python scripts/uq/combined_uq.py --arch fusion_resnet --site uniandes --hours_ahead 6
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


from solar_uq import paths, zoo
from solar_uq.metrics import metrics_from_arrays, skill_score
from solar_uq.intervals import Z, coverage, sharpness
from solar_uq.provenance import provenance
from solar_uq.run_select import REPORT_SEEDS
from solar_uq.variance_net import aleatoric_variance, gamma_params, make_variance_model



def find_variance_run(var_root: Path, site: str, horizon: float, seed: int):
    """Latest variance-net run for the cell that carries a checkpoint."""
    best = None
    for d in sorted(var_root.iterdir()) if var_root.exists() else []:
        sj, ck = d / "summary.json", d / "best_variance_model.pt"
        if not (sj.exists() and ck.exists()):
            continue
        m = json.loads(sj.read_text(encoding="utf-8"))
        if m.get("site") != site or m.get("seed") != seed:
            continue
        if float(m.get("horizon_hours", -1)) != float(horizon):
            continue
        best = (m, str(ck))          # sorted order -> last wins
    return best


def main():
    p = argparse.ArgumentParser(description="Combined aleatoric + epistemic predictive band")
    p.add_argument("--arch", required=True, choices=list(zoo.ARCHS))
    p.add_argument("--site", default="uniandes", choices=["uniandes", "elpaso"])
    p.add_argument("--hours_ahead", type=int, default=6, choices=[1, 3, 6])
    p.add_argument("--patch", type=int, default=16)
    p.add_argument("--k_neighbors", type=int, default=8, help="convgraph only")
    p.add_argument("--day_threshold", type=float, default=20.0)
    p.add_argument("--variance_root", default=None)
    p.add_argument("--runs_root", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=list(REPORT_SEEDS),
                   help="ensemble members (default: the three seeds every reported number uses)")
    args = p.parse_args()

    horizon = float(args.hours_ahead)
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    VAR_ROOT = Path(args.variance_root) if args.variance_root else paths.RUNS / zoo.variance_family(args.arch)
    OUT_ROOT = Path(args.runs_root) if args.runs_root else paths.RUNS / f"{args.arch}_combined_uq"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    seeds = sorted(args.seeds)
    if len(seeds) < 2:
        raise SystemExit("Need >= 2 ensemble members")
    print(f"\nCOMBINED UQ | {args.arch} {args.site} h{args.hours_ahead} seeds {seeds} dev={DEV}")

    def variance_head(seed, cell, D):
        # The variance net is a swapped head on ONE specific mean model: one fitted on another
        # run of this seed would not even load, so it must have been fitted on the canonical one.
        found = find_variance_run(VAR_ROOT, args.site, horizon, seed)
        if not found:
            raise SystemExit(f"No variance net for {args.arch} {args.site} h{args.hours_ahead} seed {seed} "
                             f"under {VAR_ROOT}: train it with scripts/uq/variance_net.py")
        vmeta, vck = found
        src = vmeta.get("source_mean_ckpt")
        if not src or paths.resolve(src).resolve() != Path(cell["ckpt"]).resolve():
            raise SystemExit(f"variance net {Path(vck).parent.name} was fitted on {src}, not on the "
                             f"canonical member {cell['run_dir'].name}: retrain it")
        vm = make_variance_model(zoo.build_model(args.arch, cell["best_params"], args.patch, D["L"],
                                                 D["d_tab"], args.k_neighbors))
        st = torch.load(vck, map_location="cpu", weights_only=False)
        vm.load_state_dict(st.get("model_state", st))
        print(f"  seed {seed}: media {cell['run_dir'].name} | varianza {Path(vck).parent.name}")
        return vm.to(DEV).eval()

    P = zoo.member_test_predictions(args.arch, args.site, args.hours_ahead, seeds, args.patch,
                                    args.k_neighbors, args.day_threshold, DEV, heads=variance_head)
    y_true, base, L = P["y"], P["persistence_test"], P["L"]
    preds = np.stack([P["mu"][s] for s in seeds])
    mu, sigma_epi = preds.mean(0), preds.std(0)
    std = float(P["normalizer"].std)
    sig_a = [(std * torch.sqrt(aleatoric_variance(*gamma_params(P["raw"][s])))).numpy() for s in seeds]
    sigma_a = np.mean(sig_a, axis=0)
    used = seeds
    H = int(round(args.hours_ahead * 6))

    sigma_tot = np.sqrt(sigma_a ** 2 + sigma_epi ** 2)
    day = y_true >= args.day_threshold
    pt = metrics_from_arrays(y_true, mu, day_threshold=args.day_threshold)

    cov_e = coverage(y_true, mu, sigma_epi, day)
    cov_a = coverage(y_true, mu, sigma_a, day)
    cov_t = coverage(y_true, mu, sigma_tot, day)

    print(f"\n  RMSE_day={pt['rmse_day']:.1f}  skill_day={skill_score(pt['rmse_day'], base['rmse_day']):.3f}")
    print(f"  mean sd (daytime):  sigma_epi={sigma_epi[day].mean():.1f}  "
          f"sigma_a={sigma_a[day].mean():.1f}  sigma_tot={sigma_tot[day].mean():.1f}")
    print(f"\n  {'band':12s} {'cov80':>7s} {'cov90':>7s} {'cov95':>7s}")
    for name, c in (("epistemic", cov_e), ("aleatoric", cov_a), ("COMBINED", cov_t)):
        print(f"  {name:12s} {c['80']:7.3f} {c['90']:7.3f} {c['95']:7.3f}")

    sharp = sharpness(y_true, mu, sigma_tot, day, "90")
    print("\n  sharpness at 90% (combined band)")
    print(f"    interval score   model={sharp['interval_score_model']:.1f}  "
          f"constant width={sharp['interval_score_constant_width']:.1f}  "
          f"skill={sharp['interval_score_skill_vs_constant']:+.3f}")
    print(f"    width            mean={sharp['mean_width']:.1f}  cv={sharp['width_cv']:.3f}  "
          f"(flat band would be {sharp['constant_width']:.1f})")
    print(f"    corr(sigma,|err|)={sharp['corr_sigma_vs_abs_error']:+.3f}  "
          f"ceiling={sharp['corr_ceiling_if_perfectly_specified']:.3f}  "
          f"({sharp['corr_fraction_of_ceiling']:.0%} of achievable)")

    # Per-sample arrays for the figures and for any later recalibration. Gitignored
    # by the *.npz rule, so this stays out of the repo.
    np.savez_compressed(OUT_ROOT / "_tmp_arrays.npz", y=y_true, mu=mu,
                        sigma_a=sigma_a, sigma_epi=sigma_epi, day=day)

    run_dir = OUT_ROOT / f"{args.site}_H{H}_L{L}_P{args.patch}_{args.arch}_v2_M{len(seeds)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps({
        "provenance": provenance(),
        "method": "combined_uq", "arch": args.arch, "site": args.site,
        "optuna_version": "v2",
        "member_runs": {s: P["cells"][s]["run_dir"].name for s in seeds},
        "temporal": {"horizon_hours": horizon, "history_steps": L, "horizon_steps_H": H},
        "ensemble_seeds": seeds, "variance_net_seeds": used,
        "baselines": {"persistence_test": base},
        "final_test": {**pt,
                       "skill_day_vs_persistence": skill_score(pt["rmse_day"], base["rmse_day"]),
                       "sigma_epi_day_mean": float(sigma_epi[day].mean()),
                       "sigma_a_day_mean": float(sigma_a[day].mean()),
                       "sigma_tot_day_mean": float(sigma_tot[day].mean()),
                       "coverage_day_epistemic": cov_e,
                       "coverage_day_aleatoric": cov_a,
                       "coverage_day_combined": cov_t,
                       "sharpness_day_combined": sharp},
    }, indent=2))
    (OUT_ROOT / "_tmp_arrays.npz").replace(run_dir / "per_sample.npz")
    print(f"\nSaved -> {run_dir}")


if __name__ == "__main__":
    main()
