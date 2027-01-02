#!/usr/bin/env python
"""Score every predictive band of every cell on the same daytime test samples, and test the differences.

Epistemic estimators, each saved by its tool as test_pred.npz (y, mu, sigma_epi per sample):

  deep_ensemble   three seeds (scripts/uq/combined_uq.py)
  multiswag       mixture of three SWAG posteriors (scripts/uq/swag.py --multi)
  mc_dropout      dropout passes of the three seeds pooled as an equal-weight mixture (mc_dropout.py)
  sgld_<arm>      pooled draws of the four chains of each seed (sgld_multichain.py), the three seeds
                  as a mixture; sgld_<arm>_s<seed> is each seed on its own

Every estimator therefore speaks for the same three tuned models.

Each is scored alone and combined with the aleatoric sigma_a of the variance networks of the cell,
sqrt(sigma_epi^2 + sigma_a^2), the same sigma_a for all of them, so they differ only in the epistemic
part. The combined band is also scored against the two probabilistic references of the cell
(scripts/baselines/reference.py) and against the best band of constant width. Like the references, the
bands of the networks are cut at zero (solar_uq.intervals).

What the epistemic part is worth is measured in two ways. The band is scored with sigma_a alone too. And, among samples
of about the same sigma_a, the error of the fifth with the largest sigma_epi is compared with that of the rest: the
ratio of their RMSE, its 95 % interval from the same bootstrap, and the ratio that the widths of the band announce.

Paired block bootstrap over days (solar_uq.paired) of the relative difference in daytime CRPS of the
combined bands, in families fixed beforehand, with Holm's correction inside each:

  <estimator>_vs_deep_ensemble        each other estimator, one test per network and cell
  deep_ensemble_vs_dressed_cliper     does the band of a network beat the reference, one per network and cell
  fusion_vs_surface                   what the satellite adds to the band, 12 tests

    python scripts/analysis/predictive_bands.py

Output: runs/predictive_bands/summary.json (scores and tests) and results/bands.csv (one row per architecture,
cell and band).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from solar_uq import paths
from solar_uq.intervals import Z, band_crps, band_scores, interval, interval_score
from solar_uq.metrics import DAY_GHI
from solar_uq.paired import BLOCK, RESAMPLES, daily_sums, holm, interval_and_p, resampled_means
from solar_uq.provenance import provenance, save_json
from solar_uq.run_select import HOURS, REPORT_SEEDS, SITES, derived_runs, multiswag_run, reference_forecasts
from solar_uq.zoo import ARCHS, FUSIONS

REFERENCES = ("ch_peen", "dressed_cliper")


def read_band(run: dict) -> dict[str, np.ndarray]:
    z = np.load(run["run_dir"] / "test_pred.npz")
    return {k: z[k].astype(np.float64) for k in ("y", "mu", "sigma_epi")}


def mixture(members: list[dict]) -> dict[str, np.ndarray]:
    """Equal-weight mixture of Gaussian bands, by its first two moments."""
    mu, sigma = (np.stack([m[k] for m in members]) for k in ("mu", "sigma_epi"))
    return dict(y=members[0]["y"], mu=mu.mean(0), sigma_epi=np.sqrt((sigma ** 2).mean(0) + mu.var(0)))


def bands_of(arch: str, site: str, hours: int, ensemble: dict) -> dict[str, tuple[dict, dict]]:
    """{band: (arrays, facts about its run)} of a cell."""
    out = {"deep_ensemble": (read_band(ensemble), {})}
    if run := multiswag_run(arch, site, hours):
        out["multiswag"] = read_band(run), dict(swa_lr=run["protocol"]["swa_lr"])
    dropout = [runs[-1] for s in REPORT_SEEDS if (runs := derived_runs(f"{arch}_mc_dropout", site, hours, s))]
    if len(dropout) == len(REPORT_SEEDS):
        out["mc_dropout"] = mixture([read_band(r) for r in dropout]), {}
    arms: dict[str, dict[int, dict]] = {}
    for seed in REPORT_SEEDS:
        for run in derived_runs(f"{arch}_sgld", site, hours, seed):
            if "final_test" in run:
                arms.setdefault(run["arm"], {})[seed] = run
    for arm, runs in arms.items():
        facts = {s: dict(rhat_max=r["diagnostics"]["pred_rhat_max"], ess_min=r["diagnostics"]["pred_ess_min"],
                         converged=r["diagnostics"]["all_rhat_below_1p1"]) for s, r in runs.items()}
        out.update({f"sgld_{arm}_s{s}": (read_band(r), facts[s]) for s, r in runs.items()})
        if len(runs) == len(REPORT_SEEDS):
            out[f"sgld_{arm}"] = mixture([read_band(r) for r in runs.values()]), dict(
                rhat_max=max(f["rhat_max"] for f in facts.values()), ess_min=min(f["ess_min"] for f in facts.values()),
                converged=all(f["converged"] for f in facts.values()))
    return out


def compare(a: np.ndarray, b: np.ndarray, origins: pd.DatetimeIndex, rng) -> dict:
    """1 - CRPS(a) / CRPS(b) from the daytime CRPS of each sample: positive when a is better."""
    sums, n = daily_sums(np.column_stack([a, b]), origins)
    draws = resampled_means(sums, n, rng)
    return dict(n_days=len(n), **interval_and_p(float(1 - a.mean() / b.mean()), 1 - draws[:, 0] / draws[:, 1]))


def epistemic_value(y, mu, sigma_epi, sigma_a, origins: pd.DatetimeIndex, rng) -> dict:
    """Does a large sigma_epi mark the forecasts that fail more than their sigma_a says? Daytime samples only."""
    tenth = pd.Series(sigma_a).rank(method="first", pct=True).mul(10).apply(np.ceil)
    top = (pd.Series(sigma_epi).groupby(tenth).rank(method="first", pct=True) > 0.8).to_numpy()

    def ratio(square):
        return np.sqrt(square[top].mean() / square[~top].mean())

    squared_error = (y - mu) ** 2
    sums, n = daily_sums(np.column_stack([squared_error * top, top, squared_error * ~top, ~top]).astype(float), origins)
    draws = resampled_means(sums, n, rng)
    lower, upper = np.quantile(np.sqrt(draws[:, 0] / draws[:, 1] / (draws[:, 2] / draws[:, 3])), [0.025, 0.975])
    return dict(crps_day_aleatoric=float(band_crps(y, mu, sigma_a).mean()),
                coverage_day_aleatoric_90=float((np.abs(y - mu) <= Z["90"] * sigma_a).mean()),
                rmse_ratio_top_epistemic=float(ratio(squared_error)), rmse_ratio_lower=float(lower), rmse_ratio_upper=float(upper),
                rmse_ratio_announced=float(ratio(sigma_epi ** 2 + sigma_a ** 2)))


def paired_tests(crps: dict, days: dict) -> dict[str, list[dict]]:
    """crps[site, hours][network, band] and days[site, hours]: CRPS and origin of each daytime sample."""
    rng, families = np.random.default_rng(20261228), {}
    for (site, hours), of in crps.items():
        def add(family, network, a, b, site=site, hours=hours, of=of):
            families.setdefault(family, []).append(dict(
                model=network, site=site, hours_ahead=hours, **compare(of[a], of[b], days[site, hours], rng)))
        for arch, band in of:
            if band == "deep_ensemble":
                add("deep_ensemble_vs_dressed_cliper", arch, (arch, band), ("dressed_cliper", "reference"))
                if arch in FUSIONS and ("surface_only", band) in of:
                    add("fusion_vs_surface", arch, (arch, band), ("surface_only", band))
            elif band != "reference" and band.rpartition("_s")[2] not in map(str, REPORT_SEEDS):
                add(f"{band}_vs_deep_ensemble", arch, (arch, band), (arch, "deep_ensemble"))
    for tests in families.values():
        holm(tests)
    return families


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    rows, crps, days, rng = [], {}, {}, np.random.default_rng(20270102)
    for site in SITES:
        for hours in HOURS:
            ref = reference_forecasts(site, hours)
            y, day = ref["y"].to_numpy(), (ref["y"] >= DAY_GHI).to_numpy()
            base = {n: dict(crps=float(ref[f"{n}_crps"][day].mean()), interval=interval_score(
                y[day], ref[f"{n}_lo90"].to_numpy()[day], ref[f"{n}_hi90"].to_numpy()[day], 0.1)) for n in REFERENCES}
            crps[site, hours], days[site, hours] = {}, ref.index[day]
            for n in REFERENCES:
                crps[site, hours][n, "reference"] = ref[f"{n}_crps"].to_numpy()[day]
                inside = (y >= ref[f"{n}_lo90"]) & (y <= ref[f"{n}_hi90"])
                rows.append(dict(arch=n, site=site, hours_ahead=hours, band="reference", crps_day_combined=base[n]["crps"],
                                 coverage_day_combined_90=float(inside[day].mean()), interval_score_90=base[n]["interval"],
                                 interval_width_90=float((ref[f"{n}_hi90"] - ref[f"{n}_lo90"])[day].mean())))
            for arch in ARCHS:
                runs = derived_runs(f"{arch}_combined_uq", site, hours)
                if not runs:
                    continue
                sigma_a = np.load(runs[-1]["run_dir"] / "test_pred.npz")["sigma_a"].astype(np.float64)
                for name, (b, facts) in bands_of(arch, site, hours, runs[-1]).items():
                    if len(b["y"]) != len(y) or not np.allclose(b["y"], y, atol=0.01):
                        raise SystemExit(f"{arch} {site} h{hours}: {name} was scored on other test samples than runs/reference")
                    s = band_scores(y, b["mu"], b["sigma_epi"], sigma_a, day, DAY_GHI)
                    for part in ("epistemic", "combined"):
                        for level, c in s.pop(f"coverage_day_{part}").items():
                            s[f"coverage_day_{part}_{level}"] = c
                    sigma = np.hypot(b["sigma_epi"], sigma_a)[day]
                    crps[site, hours][arch, name] = band_crps(y[day], b["mu"][day], sigma)
                    lower, upper = interval(b["mu"][day], Z["90"] * sigma)
                    s.update(epistemic_value(y[day], b["mu"][day], b["sigma_epi"][day], sigma_a[day], days[site, hours], rng))
                    s["interval_score_90"] = interval_score(y[day], lower, upper, 0.1)
                    s["interval_width_90"] = float((upper - lower).mean())
                    for n in REFERENCES:
                        s[f"crps_skill_vs_{n}"] = 1 - s["crps_day_combined"] / base[n]["crps"]
                        s[f"interval_skill_vs_{n}"] = 1 - s["interval_score_90"] / base[n]["interval"]
                    rows.append(dict(arch=arch, site=site, hours_ahead=hours, band=name, **s, **facts))
    table, tests = pd.DataFrame(rows), paired_tests(crps, days)
    out = paths.RUNS / "predictive_bands"
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "summary.json", dict(
        provenance=provenance(), bands=json.loads(table.to_json(orient="records")), block_days=BLOCK,
        resamples=RESAMPLES, tests=tests))
    paths.RESULTS.mkdir(exist_ok=True)
    table.to_csv(paths.RESULTS / "bands.csv", index=False, float_format="%.6f")
    show = ["arch", "site", "hours_ahead", "band", "rmse_day", "sigma_epi_day_mean", "sigma_a_day_mean",
            "coverage_day_epistemic_90", "coverage_day_combined_90", "crps_day_combined", "crps_skill_vs_dressed_cliper"]
    print(table.reindex(columns=show).to_string(index=False, float_format="%.3f"))
    for family, group in tests.items():
        better, worse = (sum(t["p_holm"] < 0.05 and s * t["difference"] > 0 for t in group) for s in (1, -1))
        print(f"{family}: {len(group)} tests, {better} better and {worse} worse after Holm")


if __name__ == "__main__":
    main()
