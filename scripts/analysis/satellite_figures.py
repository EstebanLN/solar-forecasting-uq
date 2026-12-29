#!/usr/bin/env python
"""Satellite figures of the two articles: which part of the images is used, and at what resolution.

  fig_sat_region    the stored region in the visible and infrared, with both stations and the area that
                    the ConvGraph tiles cover around each (forecasting)
  fig_sat_windows   around each station, the grid of tiles and the 16 x 16 native pixels every other
                    network reads (forecasting)
  fig_sat_history   the four hours of images before one forecast, with the measured GHI (uncertainty)

    python scripts/analysis/satellite_figures.py [--day 2023-09-27] [--hour 17]

The images come from data/goes16_region at their native pixels. The default is a day in the record of both
stations with broken cloud over the two of them; the hour is UTC. outlines.json holds the coastline and the
borders of Natural Earth (1:50 million, public domain). Output: results/figures/<name>.pdf and .png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from solar_uq import goes, paths, plot_style
from solar_uq.clearsky import STATIONS
from solar_uq.ground import ground_record
from solar_uq.plot_style import FULL_WIDTH_IN, SITE, SITE_LABEL

VISIBLE, INFRARED = 1, 12                     # index of bands 2 (0.64 um) and 13 (10.3 um)
SHOW = {VISIBLE: dict(cmap="gray", vmin=0, vmax=0.8), INFRARED: dict(cmap="gray_r", vmin=200, vmax=305)}
LABEL = {VISIBLE: r"Reflectance factor, 0.64 $\mu$m", INFRARED: r"Brightness temperature (K), 10.3 $\mu$m"}
PATCH, TILES = 16, 7                          # pixels of a window; tiles per side of the ConvGraph grid
OUTLINES = Path(__file__).with_name("outlines.json")


def region_image(t: pd.Timestamp, band: int) -> np.ndarray:
    """One band of the stored region in physical units; NaN without data."""
    slot, name = t.hour * 6 + t.minute // 10, f"{t:%Y}/{t:%Y%m%d}"
    index = np.load(paths.GOES_INDEX / f"{name}.npz")
    with h5py.File(paths.GOES_REGION / f"{name}.h5", "r") as f:
        counts = f["cmi"][slot, band]
    if index["status"][slot] != 1:
        raise SystemExit(f"no image at {t}")
    return np.where(counts == goes.FILL, np.nan, counts * index["scale"][slot, band] + index["offset"][slot, band])


def pixel(lat, lon) -> tuple:
    """(x, y) of a point on an image of the region drawn with imshow."""
    r, c = goes.latlon_to_pixel(np.asarray(lat, float), np.asarray(lon, float))
    return c - goes.COL0, r - goes.ROW0


def pixel_km(site: str) -> tuple[float, float]:
    """Ground size of a pixel at the station: north to south, and west to east."""
    lat, lon, d = STATIONS[site]["latitude"], STATIONS[site]["longitude"], 0.01
    (x0, y0), (x1, y1), (x2, y2) = pixel(lat, lon), pixel(lat + d, lon), pixel(lat, lon + d)
    north, east = 110.6 * d, 111.32 * np.cos(np.radians(lat)) * d
    return north / np.hypot(x1 - x0, y1 - y0), east / np.hypot(x2 - x0, y2 - y0)


def box(ax, site: str, size: int, **style) -> None:
    rows, cols = goes.site_window(site, size)
    ax.add_patch(plt.Rectangle((cols.start - 0.5, rows.start - 0.5), size, size, fill=False, **style))


def scale_bar(ax, km: float, per_pixel: float, size: float) -> None:
    """In the lower left corner of an axis ``size`` pixels wide."""
    x0, y0 = ax.get_xlim()[0], ax.get_ylim()[0]
    x, y, n = x0 + 0.05 * size, y0 - 0.06 * size, km / per_pixel
    for color, lw in ((plot_style.INK, 4.5), ("white", 2.5)):
        ax.plot([x, x + n], [y, y], color=color, lw=lw, solid_capstyle="butt")
    halo(ax.text(x + n / 2, y - 0.025 * size, f"{km:g} km", color="white", ha="center", va="bottom", fontsize=8))


def halo(text):
    from matplotlib.patheffects import withStroke
    text.set_path_effects([withStroke(linewidth=1.8, foreground=plot_style.INK)])
    return text


def fig_sat_region(t: pd.Timestamp):
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH_IN, 4.75), layout="constrained", sharey=True)
    lines = json.loads(OUTLINES.read_text())
    height, width = goes.SHAPE
    for ax, band in zip(axes, (VISIBLE, INFRARED)):
        shown = ax.imshow(region_image(t, band), interpolation="nearest", rasterized=True, **SHOW[band])
        for lat in range(0, 20, 4):
            ax.plot(*pixel(np.full(60, lat), np.linspace(-82, -64, 60)), color="white", lw=0.4, ls=":")
        for lon in range(-80, -64, 4):
            ax.plot(*pixel(np.linspace(-2, 19, 60), np.full(60, lon)), color="white", lw=0.4, ls=":")
        for name, lw in (("coast", 0.9), ("borders", 0.6)):
            for seg in lines[name]:
                lon, lat = np.array(seg).T
                ax.plot(*pixel(lat, lon), color=plot_style.OKABE_ITO["yellow"], lw=lw)
        for site, s in STATIONS.items():
            x, y = pixel(s["latitude"], s["longitude"])
            box(ax, site, PATCH * TILES, ec=SITE[site], lw=1.6)
            ax.plot(x, y, "o", ms=3.5, mfc=SITE[site], mec="white", mew=0.6)
            halo(ax.text(x, y + PATCH * TILES / 2 + 8, SITE_LABEL[site], color="white", ha="center", va="top", fontsize=9))
        # ticks where the parallels meet the left edge and the meridians the lower one
        lats, lons = np.linspace(-2, 19, 2101), np.linspace(-82, -64, 1801)
        left = [pixel(lat, lons) for lat in range(0, 20, 4)]
        low = [pixel(lats, lon) for lon in range(-80, -64, 4)]
        yt = {f"{lat}°N": np.interp(0, x, y) for lat, (x, y) in zip(range(0, 20, 4), left)}
        xt = {f"{-lon}°W": x[np.abs(y - height).argmin()]
              for lon, (x, y) in zip(range(-80, -64, 4), low)}
        ax.set_yticks(*zip(*[(v, k) for k, v in yt.items() if 0 <= v <= height]))
        ax.set_xticks(*zip(*[(v, k) for k, v in xt.items() if 0 <= v <= width]))
        ax.set(xlim=(-0.5, width - 0.5), ylim=(height - 0.5, -0.5))
        scale_bar(ax, 300, pixel_km("elpaso")[1], width)
        fig.colorbar(shown, ax=ax, location="bottom", shrink=0.85, pad=0.02, label=LABEL[band])
    return fig


def fig_sat_windows(t: pd.Timestamp):
    show = {**SHOW, INFRARED: dict(cmap="gray_r", vmin=250, vmax=305)}      # finer than for the region, whose storms are colder
    fig, axes = plt.subplots(2, 3, figsize=(FULL_WIDTH_IN, 4.9), layout="constrained")
    images, side = {b: region_image(t, b) for b in (VISIBLE, INFRARED)}, PATCH * TILES
    for row, site in zip(axes, SITE_LABEL):
        x, y = pixel(STATIONS[site]["latitude"], STATIONS[site]["longitude"])
        for ax, size, band in zip(row, (side, PATCH, PATCH), (VISIBLE, VISIBLE, INFRARED)):
            rows, cols = goes.site_window(site, size)
            shown = ax.imshow(images[band], interpolation="nearest", rasterized=True, **show[band])
            ax.set(xlim=(cols.start - 0.5, cols.stop - 0.5), ylim=(rows.stop - 0.5, rows.start - 0.5), xticks=[], yticks=[])
            if size == side:
                for k in range(1, TILES):
                    ax.axvline(cols.start - 0.5 + k * PATCH, color="white", lw=0.5)
                    ax.axhline(rows.start - 0.5 + k * PATCH, color="white", lw=0.5)
                box(ax, site, PATCH, ec=SITE[site], lw=2)
            else:
                ax.plot(x, y, "+", ms=10, mew=1.8, color=SITE[site])
                plt.setp(ax.spines.values(), color=SITE[site], lw=2)
            scale_bar(ax, 50 if size == side else 10, pixel_km(site)[1], size)
            if site == "uniandes" and size == PATCH:
                fig.colorbar(shown, ax=axes[:, 1 if band == VISIBLE else 2], location="bottom", shrink=0.95,
                             pad=0.02, label=LABEL[band])
        row[0].set_ylabel(SITE_LABEL[site], fontsize=10)
    for ax, title in zip(axes[0], (f"{side}×{side} pixels, tiles", f"{PATCH}×{PATCH} pixels, visible",
                                  f"{PATCH}×{PATCH} pixels, infrared")):
        ax.set_title(title, fontsize=9)
    return fig


def fig_sat_history(t: pd.Timestamp):
    """One image per hour of the 24 a network reads, 64 x 64 pixels around each station, and the GHI of its ten minutes."""
    size, hours = 64, range(3, -1, -1)
    fig, axes = plt.subplots(2, 4, figsize=(FULL_WIDTH_IN, 3.6), layout="constrained")
    for j, h in enumerate(hours):
        when = t - pd.Timedelta(hours=h)
        image = region_image(when, VISIBLE)
        for ax, site in zip(axes[:, j], SITE_LABEL):
            rows, cols = goes.site_window(site, size)
            shown = ax.imshow(image, interpolation="nearest", rasterized=True, **SHOW[VISIBLE])
            ax.set(xlim=(cols.start - 0.5, cols.stop - 0.5), ylim=(rows.stop - 0.5, rows.start - 0.5), xticks=[], yticks=[])
            box(ax, site, PATCH, ec=SITE[site], lw=1.6)
            record = ground_record(site).loc[when]
            ax.set_xlabel(f"{record['ghi']:.0f} W/m$^2$" if record["measured"] else "not measured", fontsize=8)
            if j == 0:
                ax.set_ylabel(SITE_LABEL[site], fontsize=10)
                scale_bar(ax, 50, pixel_km(site)[1], size)
        axes[0, j].set_title(f"$t-{h}$ h" if h else "$t$", fontsize=9)
    fig.colorbar(shown, ax=axes, location="right", shrink=0.8, pad=0.01, label=LABEL[VISIBLE])
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--day", default="2023-09-27")
    p.add_argument("--hour", type=int, default=17)
    a = p.parse_args()
    t = pd.Timestamp(a.day, tz="UTC") + pd.Timedelta(hours=a.hour)
    for site in STATIONS:
        print(f"{site}: a pixel covers %.2f km (north to south) x %.2f km" % pixel_km(site))
    plot_style.apply()
    for make in (fig_sat_region, fig_sat_windows, fig_sat_history):
        plot_style.save(make(t), make.__name__)


if __name__ == "__main__":
    main()
