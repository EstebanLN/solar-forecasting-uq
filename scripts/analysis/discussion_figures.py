#!/usr/bin/env python
"""
scripts/analysis/discussion_figures.py — Supplementary figures backing Discussion-section
claims with simple analyses of the same dataset (no new model training).

GHI that was not measured (solar_uq.clearsky.not_measured) is left out of figures 4 to 6.

Figures produced (results/figures/):
  fig4_diurnal_profile.pdf/.png — mean +/- std GHI by local hour of day, both sites
  fig5_acf_csi.pdf/.png         — autocorrelation of the clear-sky index up to lag 6 h
  fig6_delta_hist.pdf/.png      — histogram of 1-hour daytime GHI changes, both sites
  fig7_patch_snapshot.pdf/.png  — example 16x16 satellite patch (single ABI channel) at both sites

Usage (from project root):
    .venv/bin/python scripts/analysis/discussion_figures.py
"""
from __future__ import annotations


import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from solar_uq import paths, plot_style
from solar_uq.baselines.reference import CLEAR_MIN, K_MAX
from solar_uq.clearsky import clear_sky_ghi, not_measured

FIGURES_DIR = paths.FIGURES
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

GROUND_FILES = {
    "elpaso": paths.ground_parquet("elpaso"),
    "uniandes": paths.ground_parquet("uniandes"),
}
SITE_LABELS = {"elpaso": "El Paso (César)", "uniandes": "Uniandes (Bogotá)"}
SITE_COLORS = plot_style.SITE
TZ = "America/Bogota"  # both sites share UTC-5 year-round (no DST in Colombia)

plot_style.apply()


def _load_ground(site: str) -> pd.DataFrame:
    """Measured GHI and clear-sky GHI on the regular 10-minute grid, NaN where not measured."""
    ghi = pd.read_parquet(GROUND_FILES[site])["ghi"]
    clear = clear_sky_ghi(site, ghi.index)
    df = pd.DataFrame({"ghi": ghi.mask(not_measured(ghi, clear)), "clear": clear})
    return df.tz_convert(TZ)


# ── Figure 4: diurnal profile ────────────────────────────────────────────────

def fig_diurnal_profile() -> None:
    fig, ax = plt.subplots(figsize=(plot_style.FULL_WIDTH_IN, 3.3))
    for site in ("elpaso", "uniandes"):
        df = _load_ground(site)
        hourly = df.groupby(df.index.hour)["ghi"]
        mean, std = hourly.mean(), hourly.std()
        hours = mean.index.values
        ax.plot(hours, mean.values, color=SITE_COLORS[site], linewidth=1.4,
                label=SITE_LABELS[site])
        ax.fill_between(hours, mean.values - std.values, mean.values + std.values,
                         color=SITE_COLORS[site], alpha=0.18, linewidth=0)
    ax.set_xlabel("Local hour of day (America/Bogotá)")
    ax.set_ylabel("GHI (W/m²)")
    ax.set_xlim(0, 23)
    ax.set_xticks(range(0, 24, 3))
    ax.legend(loc="upper left", framealpha=0.9)
    ax.grid(axis="both", linestyle=":", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"fig4_diurnal_profile.{ext}")
    plt.close(fig)
    print(f"[fig4] saved -> {FIGURES_DIR}/fig4_diurnal_profile.{{pdf,png}}")


# ── Figure 5: autocorrelation ────────────────────────────────────────────────

def fig_acf() -> None:
    lags = np.arange(37)  # 6 h at 10-min cadence
    fig, ax = plt.subplots(figsize=(plot_style.FULL_WIDTH_IN, 3.3))
    for site in ("elpaso", "uniandes"):
        df = _load_ground(site)
        k = (df["ghi"] / df["clear"].where(df["clear"] >= CLEAR_MIN)).clip(0.0, K_MAX)
        ax.plot(lags / 6.0, [k.corr(k.shift(lag)) for lag in lags], color=SITE_COLORS[site], linewidth=1.4,
                label=SITE_LABELS[site])
    for h, ls in zip((1, 3, 6), (":", "--", "-.")):
        ax.axvline(h, color="black", linewidth=0.7, linestyle=ls, alpha=0.5)
        ax.text(h, 1.02, f"{h}h", ha="center", va="bottom", fontsize=7,
                transform=ax.get_xaxis_transform())
    ax.set_xlabel("Lag (hours)")
    ax.set_ylabel("Autocorrelation of the clear-sky index")
    ax.set_xlim(0, 6)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(axis="both", linestyle=":", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"fig5_acf_csi.{ext}")
    plt.close(fig)
    print(f"[fig5] saved -> {FIGURES_DIR}/fig5_acf_csi.{{pdf,png}}")


# ── Figure 6: 1-hour delta histogram ─────────────────────────────────────────

def fig_delta_hist() -> None:
    fig, ax = plt.subplots(figsize=(plot_style.FULL_WIDTH_IN, 3.3))
    for site in ("elpaso", "uniandes"):
        df = _load_ground(site)
        ghi = df["ghi"]
        delta_1h = ghi.diff(6)[(ghi >= 20.0) & (ghi.shift(6) >= 20.0)].dropna()  # 6 steps of 10 min = 1 h
        ax.hist(delta_1h, bins=80, range=(-600, 600), histtype="step",
                density=True, color=SITE_COLORS[site], linewidth=1.4,
                label=SITE_LABELS[site])
    ax.set_xlabel("1-hour daytime GHI change,  GHI(t) - GHI(t-1h)  (W/m²)")
    ax.set_ylabel("Density")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(axis="both", linestyle=":", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"fig6_delta_hist.{ext}")
    plt.close(fig)
    print(f"[fig6] saved -> {FIGURES_DIR}/fig6_delta_hist.{{pdf,png}}")


# ── Figure 7: example satellite patch snapshot ───────────────────────────────

def fig_patch_snapshot(channel: int = 1) -> None:
    """One illustrative (C,P,P) frame per site, same ABI channel index,
    to visualise the 16x16-pixel field of view relative to cloud scale.
    Channel index is arbitrary (for spatial-extent illustration only, not a
    quantitative comparison of reflectance/brightness-temperature values)."""
    # Hour must be daytime (UTC) at both sites, or the visible/near-IR
    # reflectance channels used here are near-zero noise-floor everywhere --
    # the original timestamps (03 UTC elpaso, 07 UTC uniandes) were both
    # local nighttime and produced a degenerate, non-illustrative image.
    examples = {
        "elpaso": paths.PATCHES / "elpaso/P16/2024/02/20240202_16_patch.npz",
        "uniandes": paths.PATCHES / "uniandes/P16/2025/02/20250227_16_patch.npz",
    }
    fig, axes = plt.subplots(1, 2, figsize=(plot_style.FULL_WIDTH_IN, 3.2))
    for ax, site in zip(axes, ("elpaso", "uniandes")):
        path = examples[site]
        if not path.exists():
            ax.set_visible(False)
            continue
        data = np.load(path)["patch"]  # (6, 16, P, P)
        frame = data[0, channel].astype(np.float32)  # first 10-min slot
        im = ax.imshow(frame, cmap="viridis")
        ax.set_title(SITE_LABELS[site], fontweight="bold")
        ax.set_xlabel("pixel (E-W)")
        ax.set_ylabel("pixel (N-S)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"fig7_patch_snapshot.{ext}")
    plt.close(fig)
    print(f"[fig7] saved -> {FIGURES_DIR}/fig7_patch_snapshot.{{pdf,png}}")


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    print("Generating Fig 4: diurnal GHI profile ...")
    fig_diurnal_profile()
    print("Generating Fig 5: autocorrelation of the clear-sky index ...")
    fig_acf()
    print("Generating Fig 6: 1-hour GHI delta histogram ...")
    fig_delta_hist()
    print("Generating Fig 7: example satellite patch snapshot ...")
    fig_patch_snapshot()
    print("\nDone. Figures saved to:", FIGURES_DIR)
