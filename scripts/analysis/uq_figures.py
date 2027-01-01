#!/usr/bin/env python
"""Figures of the uncertainty article on the deep-ensemble band of every network, from the saved bands.

  fig_uq_reliability  empirical against nominal daytime coverage, per site and horizon, of the epistemic term
                      alone (dashed) and of the combined band (solid)
  fig_uq_sigma_error  daytime RMS error against the predicted sigma_tot, in deciles of sigma_tot; a band whose
                      width follows the error lies on the diagonal

    python scripts/analysis/uq_figures.py

Reads the test_pred.npz of the current runs of <arch>_combined_uq; no model is loaded. A network enters once it
has its band in the six cells.
Output: results/figures/<name>.pdf and .png.
"""
from __future__ import annotations

import argparse
from statistics import NormalDist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from solar_uq import plot_style
from solar_uq.metrics import DAY_GHI
from solar_uq.plot_style import INK, METHOD, MODEL, SITE_LABEL, style_axes
from solar_uq.run_select import HOURS, derived_runs
from solar_uq.zoo import ARCHS

LEVELS = np.linspace(0.05, 0.99, 48)
SIGMA_MAX = 400                     # W/m2, both axes of the second figure


def daytime_band(arch, site, h):
    """Daytime samples of the newest combined band of a cell, or None if it has none."""
    run = next(reversed(derived_runs(f"{arch}_combined_uq", site, h)), None)
    if run is None:
        return None
    z = np.load(run["run_dir"] / "test_pred.npz")
    day = z["y"] >= DAY_GHI
    return {k: z[k][day].astype(np.float64) for k in ("y", "mu", "sigma_epi", "sigma_a")}


def all_bands():
    """{arch: {(site, hours): band}} of the networks that have the six cells."""
    bands = {arch: {(s, h): daytime_band(arch, s, h) for s in SITE_LABEL for h in HOURS} for arch in ARCHS}
    return {arch: cells for arch, cells in bands.items() if all(b is not None for b in cells.values())}


def coverage_curve(y, mu, sigma):
    z = np.array([NormalDist().inv_cdf((1 + p) / 2) for p in LEVELS])
    return (np.abs(y - mu)[None, :] <= z[:, None] * sigma[None, :]).mean(1)


def error_by_width(band):
    """Mean sigma_tot and RMS error in each decile of sigma_tot."""
    err, sigma = band["y"] - band["mu"], np.hypot(band["sigma_epi"], band["sigma_a"])
    decile = np.digitize(sigma, np.quantile(sigma, np.linspace(0, 1, 11))[1:-1])
    groups = [decile == q for q in range(10)]
    return [sigma[g].mean() for g in groups], [np.sqrt((err[g] ** 2).mean()) for g in groups]


def figure(bands, draw, limit, ticks, xlabel, ylabel, extra=()):
    """One panel per site and horizon with the diagonal, one colour per network and a common legend."""
    fig, axes = plt.subplots(2, 3, figsize=(plot_style.FULL_WIDTH_IN, 4.9), sharex=True, sharey=True)
    for row, site in zip(axes, SITE_LABEL):
        for ax, h in zip(row, HOURS):
            ax.plot([0, limit], [0, limit], color=METHOD["Reference"], lw=0.8, ls=":")
            for arch, cells in bands.items():
                draw(ax, cells[site, h], MODEL[ARCHS[arch]])
            ax.set_xlim(0, limit)
            ax.set_ylim(0, limit)
            ax.set_aspect("equal")
            ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
            ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
            style_axes(ax)
        row[0].set_ylabel(f"{SITE_LABEL[site]}\n{ylabel}")
    for ax, h in zip(axes[0], HOURS):
        ax.set_title(f"{h} h")
    for ax in axes[1]:
        ax.set_xlabel(xlabel)
    handles = [Line2D([], [], color=MODEL[ARCHS[a]], lw=1.4, label=ARCHS[a]) for a in bands] + list(extra)
    fig.subplots_adjust(bottom=0.18, wspace=0.08, hspace=0.1)
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.08))
    return fig


def fig_reliability(bands):
    def draw(ax, b, color):
        ax.plot(LEVELS, coverage_curve(b["y"], b["mu"], b["sigma_epi"]), color=color, lw=1, ls="--")
        ax.plot(LEVELS, coverage_curve(b["y"], b["mu"], np.hypot(b["sigma_epi"], b["sigma_a"])), color=color, lw=1.4)

    return figure(bands, draw, 1, [0, 0.25, 0.5, 0.75, 1], "Nominal coverage", "empirical coverage",
                  extra=[Line2D([], [], color=INK, lw=1.4, label="Both terms"),
                         Line2D([], [], color=INK, lw=1, ls="--", label="Epistemic term alone")])


def fig_sigma_error(bands):
    def draw(ax, b, color):
        ax.plot(*error_by_width(b), color=color, lw=1.2, marker="o", ms=2.8, mec=INK, mew=0.3)

    return figure(bands, draw, SIGMA_MAX, [0, 100, 200, 300], r"Predicted $\sigma_\mathrm{tot}$ (W/m$^2$)", r"RMS error (W/m$^2$)")


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    bands = all_bands()
    if not bands:
        raise SystemExit("no network has its band in the six cells")
    plot_style.apply()
    plot_style.save(fig_reliability(bands), "fig_uq_reliability")
    plot_style.save(fig_sigma_error(bands), "fig_uq_sigma_error")


if __name__ == "__main__":
    main()
