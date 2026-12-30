#!/usr/bin/env python
"""How far from the station do the images still say something about its sky 1, 3 and 6 hours later?

A linear analysis on the training days, with no network. The image is the 10.3 um brightness temperature, which
is seen day and night, averaged in blocks of 8 x 8 pixels every 30 minutes. The target is the clear-sky index of
the station H hours later, where it was measured with the sun well up. Both are taken as departures from their mean
at that time of day in that month, so neither the clock nor the season counts as information. For each site and H:

  maps    correlation of every block with the target, with a standard error that draws whole days
  reach   variance of the target explained by a ridge regression on the blocks of a square centred on the station,
          by the size of the square, in five-fold cross-validation over whole weeks. The penalty is the best of a
          grid for each size. The gain over the 32 km window that the networks read is paired by day.

    python scripts/analysis/cloud_reach.py --workers 8
    python scripts/analysis/cloud_reach.py --draw        # only the figure, from the saved maps

Input:  data/goes16_region, data/goes16_index, the ground records and the training manifests
Output: results/cloud_reach.csv, results/cloud_reach.npz, results/figures/fig_cloud_reach.pdf and .png
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from solar_uq import goes, paths, plot_style
from solar_uq.clearsky import SUN_UP
from solar_uq.ground import ground_record
from solar_uq.plot_style import FULL_WIDTH_IN, OKABE_ITO, SITE, SITE_LABEL
from solar_uq.run_select import HOURS, SITES

BAND, BLOCK, PIXEL_KM = 12, 8, 2.0            # band 13 (10.3 um)
SLOTS = np.arange(0, 144, 3)
SHAPE = (goes.SHAPE[0] // BLOCK, goes.SHAPE[1] // BLOCK)
WIDTHS_KM = (32, 96, 224, 448, 896)           # side of the square: the window of the networks, ..., the ConvGraph tiles (224), ...
PENALTIES = 10.0 ** np.arange(0, 7)
FOLDS, RESAMPLES = 5, 500


def read_day(day: str) -> np.ndarray:
    """(slots, *SHAPE) brightness temperature in K; NaN without data."""
    index = np.load(paths.GOES_INDEX / day[:4] / f"{day}.npz")
    with h5py.File(paths.GOES_REGION / day[:4] / f"{day}.h5", "r") as f:
        counts = f["cmi"][SLOTS[0]:SLOTS[-1] + 1:3, BAND, :SHAPE[0] * BLOCK, :SHAPE[1] * BLOCK]
    x = np.where(counts == goes.FILL, np.nan, counts).astype(np.float32)
    x[index["status"][SLOTS] != 1] = np.nan
    x = x.reshape(len(SLOTS), SHAPE[0], BLOCK, SHAPE[1], BLOCK).mean((2, 4))
    return x * index["scale"][SLOTS, BAND][:, None, None] + index["offset"][SLOTS, BAND][:, None, None]


def training_images(site: str, workers: int) -> tuple[pd.DatetimeIndex, np.ndarray]:
    t = pd.to_datetime(pd.read_parquet(paths.manifest_dir(site, 1) / "manifest_train.parquet")["t_label"], utc=True)
    days = pd.date_range(t.min().normalize(), t.max().normalize())
    with ProcessPoolExecutor(workers) as ex:
        x = np.concatenate(list(ex.map(read_day, days.strftime("%Y%m%d"), chunksize=4)))
    when = pd.DatetimeIndex(np.repeat(days.to_numpy(), len(SLOTS))) + pd.to_timedelta(np.tile(SLOTS * 10, len(days)), unit="min")
    use = np.isfinite(x).all((1, 2)) & (when >= t.min()) & (when <= t.max())
    return when[use], x[use].reshape(use.sum(), -1)


def departures(a: np.ndarray, when: pd.DatetimeIndex) -> np.ndarray:
    """a minus its mean at the same time of day in the same month."""
    groups = [when.hour * 60 + when.minute, when.year * 12 + when.month]
    f = pd.DataFrame(a.reshape(len(a), -1))
    return (f - f.groupby(groups).transform("mean")).to_numpy(np.float32)


def offsets_km(site: str) -> tuple[np.ndarray, np.ndarray]:
    """Distance of the block centres to the station: northwards by row, eastwards by column."""
    row, col = goes.site_pixel(site)
    centre = lambda n: np.arange(n) * BLOCK + BLOCK / 2 - 0.5
    return -(centre(SHAPE[0]) - (row - goes.ROW0)) * PIXEL_KM, (centre(SHAPE[1]) - (col - goes.COL0)) * PIXEL_KM


def ridge_errors(x: np.ndarray, y: np.ndarray, fold: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Squared errors out of fold of the mean and of the ridge regression with the best penalty."""
    mean, fitted = np.empty(len(y)), np.empty((len(PENALTIES), len(y)))
    for v in range(FOLDS):
        train, test = fold != v, fold == v
        x0, y0 = x[train].mean(0), y[train].mean()
        z = (x[train] - x0).astype(np.float64)
        values, vectors = np.linalg.eigh(z.T @ z)
        b, scores = vectors.T @ (z.T @ (y[train] - y0)), (x[test] - x0) @ vectors
        mean[test] = y0
        for i, penalty in enumerate(PENALTIES):
            fitted[i, test] = y0 + scores @ (b / (np.maximum(values, 0) + penalty))
    errors = (y - fitted) ** 2
    return (y - mean) ** 2, errors[errors.sum(1).argmin()]


def analyse(site: str, when: pd.DatetimeIndex, x: np.ndarray) -> tuple[list[dict], dict]:
    g = ground_record(site)
    index = g["clear_sky_index"].where(g["measured"] & (g["clear_sky"] > SUN_UP))
    north, east = offsets_km(site)
    reach_km = np.maximum(*np.abs(np.meshgrid(north, east, indexing="ij"))).ravel()
    x, rng, rows, maps = departures(x, when), np.random.default_rng(0), [], {}
    for hours in HOURS:
        target = index.reindex(when + pd.Timedelta(hours=hours)).to_numpy()
        use = np.isfinite(target)
        y, z = departures(target[use], when[use])[:, 0], x[use]
        y, z = (y - y.mean()) / y.std(), (z - z.mean(0)) / z.std(0)
        local = when[use].tz_convert("America/Bogota").normalize()
        day = np.unique(local, return_inverse=True)[1]
        week = (local - local.min()).days.to_numpy() // 7
        n = np.bincount(day)
        draws = rng.multinomial(len(n), np.full(len(n), 1 / len(n)), RESAMPLES)
        by_day = np.zeros((len(n), z.shape[1]), np.float32)
        np.add.at(by_day, day, z * y[:, None])
        maps[f"{site}_h{hours}_r"] = (by_day.sum(0) / n.sum()).reshape(SHAPE)
        maps[f"{site}_h{hours}_se"] = ((draws @ by_day) / (draws @ n)[:, None]).std(0).reshape(SHAPE)
        first = None
        for width in WIDTHS_KM:
            e0, e = ridge_errors(z[:, reach_km <= width / 2], y, week % FOLDS)
            first = e if first is None else first
            total, explained, gain = (np.bincount(day, v) for v in (e0, e0 - e, first - e))
            rows.append(dict(site=site, hours_ahead=hours, width_km=width, samples=len(y), days=len(n),
                             r2=explained.sum() / total.sum(), r2_se=((draws @ explained) / (draws @ total)).std(),
                             gain=gain.sum() / total.sum(), gain_se=((draws @ gain) / (draws @ total)).std()))
            print("{site} {hours_ahead} h, {width_km} km: R2 {r2:.3f} ({r2_se:.3f}), gain {gain:+.3f} ({gain_se:.3f})".format(**rows[-1]), flush=True)
    return rows, maps


def fig_cloud_reach(reach: pd.DataFrame, maps):
    show = 300
    cmap = LinearSegmentedColormap.from_list("warm", ["white", OKABE_ITO["yellow"], OKABE_ITO["orange"], OKABE_ITO["vermillion"], plot_style.INK])
    fig, axes = plt.subplots(2, 4, figsize=(FULL_WIDTH_IN, 3.7), layout="constrained", width_ratios=(1, 1, 1, 1.2))
    for row, site in zip(axes, SITES):
        north, east = offsets_km(site)
        half = BLOCK * PIXEL_KM / 2
        for ax, hours in zip(row, HOURS):
            shown = ax.imshow(maps[f"{site}_h{hours}_r"], extent=(east[0] - half, east[-1] + half, north[-1] - half, north[0] + half), cmap=cmap,
                              vmin=0, vmax=0.6, interpolation="nearest", rasterized=True)
            for width, color, lw in ((32, plot_style.INK, 2.6), (32, "white", 1.2), (224, plot_style.INK, 1.0)):
                ax.add_patch(plt.Rectangle((-width / 2, -width / 2), width, width, fill=False, ec=color, lw=lw))
            ax.set(xlim=(-show, show), ylim=(-show, show), xticks=(-200, 0, 200), yticks=(-200, 0, 200))
            ax.tick_params(labelbottom=site == SITES[-1], labelleft=hours == HOURS[0])
            if site == SITES[0]:
                ax.set_title(f"{hours} h", fontsize=9)
        row[0].set_ylabel(f"{SITE_LABEL[site]}\nkm to the north")
        ax = row[3]
        for hours, marker, ls in zip(HOURS, "os^", ("-", "--", ":")):
            d = reach[(reach["site"] == site) & (reach["hours_ahead"] == hours)]
            ax.errorbar(d["width_km"], d["r2"], yerr=1.96 * d["r2_se"], color=SITE[site], marker=marker, ms=4, lw=1.2, ls=ls,
                        elinewidth=0.7, label=f"{hours} h")
        ax.set_xscale("log")
        ax.set_xticks(WIDTHS_KM, WIDTHS_KM, rotation=45)
        ax.minorticks_off()
        ax.set(ylim=(0, 0.56), yticks=(0, 0.2, 0.4))
        ax.tick_params(labelbottom=site == SITES[-1])
        ax.yaxis.tick_right()
        plot_style.style_axes(ax)
        ax.legend(frameon=False, loc="upper right", ncols=3, handlelength=1.6, columnspacing=0.7, handletextpad=0.3, fontsize=7)
    axes[0, 3].set_title("Variance explained", fontsize=9)
    axes[1, 1].set_xlabel("km to the east")
    axes[1, 3].set_xlabel("side of the square (km)")
    fig.colorbar(shown, ax=axes, location="bottom", shrink=0.5, aspect=40, pad=0.02, label="Correlation")
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--draw", action="store_true")
    a = p.parse_args()
    table, arrays = paths.RESULTS / "cloud_reach.csv", paths.RESULTS / "cloud_reach.npz"
    if not a.draw:
        rows, maps = [], {}
        for site in SITES:
            r, m = analyse(site, *training_images(site, a.workers))
            rows += r
            maps |= m
        paths.RESULTS.mkdir(exist_ok=True)
        pd.DataFrame(rows).round(4).to_csv(table, index=False)
        np.savez_compressed(arrays, **maps)
    plot_style.apply()
    plot_style.save(fig_cloud_reach(pd.read_csv(table), np.load(arrays)), "fig_cloud_reach")


if __name__ == "__main__":
    main()
