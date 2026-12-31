#!/usr/bin/env python
"""Figures of the uncertainty article, from the saved per-sample bands (no model is loaded).

  fig_uq_reliability  empirical against nominal daytime coverage, per site and horizon: the ensemble's
                      epistemic band alone, its combined band, and the combined MultiSWAG band
  fig_uq_sigma_error  daytime RMS error against the predicted sigma_tot, in deciles of sigma_tot;
                      a calibrated Gaussian band lies on the diagonal

    python scripts/analysis/uq_figures.py --arch resnet

Reads the test_pred.npz of the current runs of <arch>_combined_uq and of the MultiSWAG mixture.
Output: results/figures/<name>_<arch>.pdf and .png.
"""
from __future__ import annotations

import argparse
from statistics import NormalDist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solar_uq import plot_style
from solar_uq.metrics import DAY_GHI
from solar_uq.plot_style import METHOD, SITE_LABEL, style_axes
from solar_uq.run_select import HOURS, derived_runs, multiswag_run
from solar_uq.zoo import ARCHS

C_ENS, C_SWAG, C_REF = METHOD["Deep ensemble"], METHOD["MultiSWAG"], METHOD["Reference"]
LEVELS = np.linspace(0.05, 0.99, 48)


def daytime_band(run):
    """Daytime samples of the band of a run, or None if there is no run."""
    if run is None:
        return None
    z = np.load(run["run_dir"] / "test_pred.npz")
    day = z["y"] >= DAY_GHI
    return {k: z[k][day].astype(np.float64) for k in ("y", "mu", "sigma_epi", "sigma_a") if k in z}


def ensemble_run(arch, site, h):
    return next(reversed(derived_runs(f"{arch}_combined_uq", site, h)), None)


def coverage_curve(y, mu, sigma):
    z = np.array([NormalDist().inv_cdf((1 + p) / 2) for p in LEVELS])
    return (np.abs(y - mu)[None, :] <= z[:, None] * sigma[None, :]).mean(1)


def grid():
    fig, axes = plt.subplots(2, 3, figsize=(plot_style.FULL_WIDTH_IN, 4.6), sharex=True, sharey=True)
    for i, site in enumerate(SITE_LABEL):
        for j, h in enumerate(HOURS):
            if i == 0:
                axes[i, j].set_title(f"{h} h")
        axes[i, 0].annotate(SITE_LABEL[site], xy=(-0.42, 0.5), xycoords="axes fraction", rotation=90,
                            va="center", ha="center", fontsize=10)
    return fig, axes


def fig_reliability(arch):
    fig, axes = grid()
    for i, site in enumerate(SITE_LABEL):
        for j, h in enumerate(HOURS):
            ax, b = axes[i, j], daytime_band(ensemble_run(arch, site, h))
            ax.plot([0, 1], [0, 1], color=C_REF, lw=0.8, ls=":")
            if b is not None:
                ax.plot(LEVELS, coverage_curve(b["y"], b["mu"], b["sigma_epi"]), color=C_ENS, lw=1.2, ls="--",
                        label="Ensemble, epistemic only")
                ax.plot(LEVELS, coverage_curve(b["y"], b["mu"], np.hypot(b["sigma_epi"], b["sigma_a"])), color=C_ENS, lw=1.4,
                        label="Ensemble, combined")
                m = daytime_band(multiswag_run(arch, site, h))
                if m is not None:
                    ax.plot(LEVELS, coverage_curve(m["y"], m["mu"], np.hypot(m["sigma_epi"], b["sigma_a"])), color=C_SWAG,
                            lw=1.4, label="MultiSWAG, combined")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
            style_axes(ax)
            if i == 1:
                ax.set_xlabel("Nominal coverage")
            if j == 0:
                ax.set_ylabel("Empirical coverage")
    handles = {l: h for ax in axes.flat for h, l in zip(*ax.get_legend_handles_labels())}
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.subplots_adjust(bottom=0.16, wspace=0.08, hspace=0.12)
    return fig


def fig_sigma_error(arch):
    fig, axes = grid()
    for i, site in enumerate(SITE_LABEL):
        for j, h in enumerate(HOURS):
            ax, b = axes[i, j], daytime_band(ensemble_run(arch, site, h))
            ax.plot([0, 500], [0, 500], color=C_REF, lw=0.8, ls=":")
            if b is not None:
                err, sigma = b["y"] - b["mu"], np.hypot(b["sigma_epi"], b["sigma_a"])
                decile = np.clip(np.digitize(sigma, np.quantile(sigma, np.linspace(0, 1, 11))[1:-1]), 0, 9)
                ax.plot([sigma[decile == q].mean() for q in range(10)],
                        [np.sqrt((err[decile == q] ** 2).mean()) for q in range(10)], color=C_ENS, lw=1.2, marker="o", ms=3.2)
            ax.set_xlim(0, 500); ax.set_ylim(0, 500); ax.set_aspect("equal")
            style_axes(ax)
            if i == 1:
                ax.set_xlabel(r"Predicted $\sigma_\mathrm{tot}$ (W/m$^2$)")
            if j == 0:
                ax.set_ylabel(r"RMS error (W/m$^2$)")
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", default="resnet", choices=list(ARCHS))
    arch = p.parse_args().arch
    plot_style.apply()
    plot_style.save(fig_reliability(arch), f"fig_uq_reliability_{arch}")
    plot_style.save(fig_sigma_error(arch), f"fig_uq_sigma_error_{arch}")


if __name__ == "__main__":
    main()
