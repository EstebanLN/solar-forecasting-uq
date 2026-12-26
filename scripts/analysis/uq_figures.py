#!/usr/bin/env python
"""Figures of the uncertainty article, from the saved per-sample bands (no model is loaded).

  fig_uq_reliability  empirical against nominal daytime coverage, per site and horizon: the ensemble's
                      epistemic band alone, its combined band, and the combined MultiSWAG band
  fig_uq_sigma_error  daytime RMS error against the predicted sigma_tot, in deciles of sigma_tot;
                      a calibrated Gaussian band lies on the diagonal

Inputs: runs/<arch>_combined_uq/<site>_H<H>_*_M3/per_sample.npz and, for MultiSWAG, the test_pred.npz of
the members named in runs/<arch>_swag/multi_<site>_h<h>_M3_lr<selected>/summary.json. Palette and
format: solar_uq.plot_style.

    python scripts/analysis/uq_figures.py --arch resnet
"""
from __future__ import annotations

import argparse
import json
from statistics import NormalDist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solar_uq import paths, plot_style
from solar_uq.plot_style import METHOD, style_axes

C_ENS, C_SWAG, C_REF = METHOD["Deep ensemble"], METHOD["MultiSWAG"], METHOD["Reference"]
SITES = plot_style.SITE_LABEL
HOURS = (1, 3, 6)
LEVELS = np.linspace(0.05, 0.99, 48)

plot_style.apply()


def ensemble_band(arch, site, h):
    f = next(iter(sorted((paths.RUNS / f"{arch}_combined_uq").glob(f"{site}_H{h * 6}_*_{arch}_v2_M3/per_sample.npz"))))
    e = np.load(f)
    return {k: e[k].astype(np.float64) for k in ("y", "mu", "sigma_a", "sigma_epi")} | {"day": e["day"].astype(bool)}


def multiswag_band(arch, site, h, y):
    root = paths.RUNS / f"{arch}_swag"
    sel = root / f"selected_lr_h{h}.json"
    if not sel.is_file():
        return None
    lr = json.loads(sel.read_text())["selected"]
    md = next(iter(root.glob(f"multi_{site}_h{h}_M3_lr{float(lr):g}")), None)
    if md is None:
        return None
    P = [np.load(root / m / "test_pred.npz") for m in json.loads((md / "summary.json").read_text())["members"]]
    if any(not np.allclose(p["y"], y, atol=1e-2) for p in P):
        raise SystemExit(f"{md}: members and the ensemble do not hold the same test samples")
    mus = np.stack([p["mu"] for p in P]).astype(np.float64)
    sig = np.stack([p["sigma"] for p in P]).astype(np.float64)
    return mus.mean(0), np.sqrt((sig ** 2).mean(0) + mus.var(0))


def coverage_curve(y, mu, sigma):
    z = np.array([NormalDist().inv_cdf((1 + p) / 2) for p in LEVELS])
    return (np.abs(y - mu)[None, :] <= z[:, None] * sigma[None, :]).mean(1)


def grid():
    fig, axes = plt.subplots(2, 3, figsize=(plot_style.FULL_WIDTH_IN, 4.6), sharex=True, sharey=True)
    for i, site in enumerate(SITES):
        for j, h in enumerate(HOURS):
            if i == 0:
                axes[i, j].set_title(f"{h} h")
        axes[i, 0].annotate(SITES[site], xy=(-0.42, 0.5), xycoords="axes fraction", rotation=90,
                            va="center", ha="center", fontsize=10)
    return fig, axes


def fig_reliability(arch):
    fig, axes = grid()
    for i, site in enumerate(SITES):
        for j, h in enumerate(HOURS):
            ax, b = axes[i, j], ensemble_band(arch, site, h)
            d = b["day"]
            y, mu, se, sa = b["y"][d], b["mu"][d], b["sigma_epi"][d], b["sigma_a"][d]
            ax.plot([0, 1], [0, 1], color=C_REF, lw=0.8, ls=":")
            ax.plot(LEVELS, coverage_curve(y, mu, se), color=C_ENS, lw=1.2, ls="--",
                    label="Ensemble, epistemic only")
            ax.plot(LEVELS, coverage_curve(y, mu, np.sqrt(se ** 2 + sa ** 2)), color=C_ENS, lw=1.4,
                    label="Ensemble, combined")
            ms = multiswag_band(arch, site, h, b["y"])
            if ms is not None:
                mmu, msig = ms[0][d], ms[1][d]
                ax.plot(LEVELS, coverage_curve(y, mmu, np.sqrt(msig ** 2 + sa ** 2)), color=C_SWAG,
                        lw=1.4, label="MultiSWAG, combined")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
            style_axes(ax)
            if i == 1:
                ax.set_xlabel("Nominal coverage")
            if j == 0:
                ax.set_ylabel("Empirical coverage")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.subplots_adjust(bottom=0.16, wspace=0.08, hspace=0.12)
    return fig


def fig_sigma_error(arch):
    fig, axes = grid()
    for i, site in enumerate(SITES):
        for j, h in enumerate(HOURS):
            ax, b = axes[i, j], ensemble_band(arch, site, h)
            d = b["day"]
            err = (b["y"] - b["mu"])[d]
            st = np.sqrt(b["sigma_epi"] ** 2 + b["sigma_a"] ** 2)[d]
            edges = np.quantile(st, np.linspace(0, 1, 11))
            k = np.clip(np.digitize(st, edges[1:-1]), 0, 9)
            xs = np.array([st[k == q].mean() for q in range(10)])
            ys = np.array([np.sqrt((err[k == q] ** 2).mean()) for q in range(10)])
            ax.plot([0, 500], [0, 500], color=C_REF, lw=0.8, ls=":")
            ax.plot(xs, ys, color=C_ENS, lw=1.2, marker="o", ms=3.2, label="Ensemble, combined band")
            ax.set_xlim(0, 500); ax.set_ylim(0, 500); ax.set_aspect("equal")
            style_axes(ax)
            if i == 1:
                ax.set_xlabel(r"Predicted $\sigma_\mathrm{tot}$ (W/m$^2$)")
            if j == 0:
                ax.set_ylabel(r"RMS error (W/m$^2$)")
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--arch", default="resnet")
    args = p.parse_args()
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    for name, make in (("fig_uq_reliability", fig_reliability), ("fig_uq_sigma_error", fig_sigma_error)):
        fig = make(args.arch)
        for ext in ("pdf", "png"):
            fig.savefig(paths.FIGURES / f"{name}_{args.arch}.{ext}")
        plt.close(fig)
        print(f"Saved -> {paths.rel(paths.FIGURES / f'{name}_{args.arch}.pdf')}")


if __name__ == "__main__":
    main()
