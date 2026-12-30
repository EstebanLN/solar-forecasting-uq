#!/usr/bin/env python
"""Does the difference between two forecasts survive other weather? Paired block bootstrap over days.

Four families of comparisons, fixed before knowing how any of them turns out; Holm's correction inside each:

  fusion_vs_surface   each fusion network against the surface-only network (12 comparisons): what the
                      satellite adds
  surface_vs_images   the MLP on the surface record against the same MLP on the images (6 comparisons)
  encoder             between networks that read only images (18 comparisons): the pixel graph against the
                      convolution, the tuned graph against the fixed one, and the neighbouring tiles
                      against the central patch alone
  model_vs_cliper     every network against climatology-persistence (one per architecture and cell)

The statistic is the difference in daytime skill, averaged over the seeds both have. Days are resampled in
circular blocks of 5 consecutive local days, 10000 times, the same days for both forecasts, and the
two-sided p-value comes from the bootstrap distribution centred at zero. The trained networks are taken as
fixed: the test says whether the difference survives other days, not other training seeds.

    python scripts/analysis/paired_comparison.py       # -> runs/paired_comparison/summary.json
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from solar_uq import paths
from solar_uq.metrics import DAY_GHI
from solar_uq.paired import BLOCK, RESAMPLES, daily_sums, holm, interval_and_p, resampled_means
from solar_uq.provenance import provenance, save_json
from solar_uq.run_select import HOURS, SITES, model_forecasts, reference_forecasts
from solar_uq.zoo import ARCHS, FUSIONS

PAIRS = {
    "fusion_vs_surface": [(fusion, "surface_only") for fusion in FUSIONS],
    "surface_vs_images": [("surface_mlp", "mlp")],
    "encoder": [("graphsage", "resnet"), ("graphsage", "graphsage_fixed"), ("convgraph", "resnet")],
}


def compare(site: str, hours: int, a: pd.DataFrame, b: pd.DataFrame, rng) -> dict:
    """a and b hold one column per seed; a reference repeats its only column for every seed of the other."""
    ref = reference_forecasts(site, hours)
    seeds = [s for s in a if s in b]
    day = (ref["y"] >= DAY_GHI).to_numpy()
    error = np.column_stack([a[seeds], b[seeds], ref["persistence"]]) - ref["y"].to_numpy()[:, None]
    (sse, n), k = daily_sums(error[day] ** 2, ref.index[day]), len(seeds)

    def skill_difference(rmse):
        return (rmse[..., k:2 * k] - rmse[..., :k]) / rmse[..., -1:]

    per_seed = skill_difference(np.sqrt(sse.sum(0) / n.sum()))
    draws = skill_difference(np.sqrt(resampled_means(sse, n, rng))).mean(-1)
    return dict(site=site, hours_ahead=hours, seeds=seeds, n_days=len(n), per_seed=per_seed.tolist(),
                **interval_and_p(float(per_seed.mean()), draws))


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    rng = np.random.default_rng(20261130)
    families = {name: [] for name in (*PAIRS, "model_vs_cliper")}
    for site in SITES:
        for hours in HOURS:
            models = {arch: model_forecasts(arch, site, hours) for arch in ARCHS}
            cliper = reference_forecasts(site, hours)["cliper"]
            for name, pairs in PAIRS.items():
                families[name] += [dict(model=a, against=b, **compare(site, hours, models[a], models[b], rng))
                                   for a, b in pairs if not (models[a].empty or models[b].empty)]
            families["model_vs_cliper"] += [
                dict(model=arch, against="cliper", **compare(site, hours, f, pd.DataFrame({s: cliper for s in f}), rng))
                for arch, f in models.items() if not f.empty]
    for name, tests in families.items():
        holm(tests)
        print(f"\n{name} ({len(tests)} comparisons)")
        for t in tests:
            print(f"  {t['model']:17s}{t['against']:16s}{t['site']:9s}h{t['hours_ahead']} seeds={len(t['seeds'])} days={t['n_days']} "
                  f"diff={t['difference']:+.3f} CI95=[{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] p={t['p']:.4f} Holm={t['p_holm']:.4f}")
    out = paths.RUNS / "paired_comparison"
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "summary.json", dict(
        provenance=provenance(), block_days=BLOCK, resamples=RESAMPLES, **families))


if __name__ == "__main__":
    main()
