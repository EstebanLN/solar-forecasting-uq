#!/usr/bin/env python
"""Figures of the forecasting article, from the saved forecasts and the station records.

  fig1_skill_day        daytime skill of every network by site and horizon, with CLIPER as a line
  fig2_rmse_day         the same for RMSE_day, with persistence and CLIPER as lines
  fig3_timeseries       forecast, persistence and observation over the first complete week of the test split
  fig4_diurnal_profile  mean and standard deviation of GHI by local hour, both sites
  fig5_acf_csi          autocorrelation of the clear-sky index up to 6 h
  fig6_delta_hist       distribution of the 1-hour daytime changes of GHI

    python scripts/analysis/paper_figures.py [--only fig4 fig5]

Figures 1 and 2 read results/summary.csv (results_table.py) and 3 the forecasts under runs/; 4 to 6 the ground
records. GHI that was not measured is left out. The satellite images have their own script, satellite_figures.py.
Output: results/figures/<name>.pdf and .png.
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from solar_uq import paths, plot_style
from solar_uq.baselines.reference import CLEAR_MIN, K_MAX
from solar_uq.ground import ground_record
from solar_uq.metrics import DAY_GHI
from solar_uq.plot_style import MODEL, SITE, SITE_LABEL, style_axes
from solar_uq.run_select import HOURS, model_forecasts, reference_forecasts
from solar_uq.zoo import ARCHS

BARS = [a for a in ARCHS if a != "graphsage_fixed"]     # the ablation has its own table


def bars(value: str, label: str, lines: dict[str, str]):
    table = pd.read_csv(paths.RESULTS / "summary.csv").query("sample == 'all'").set_index(["site", "model", "hours_ahead"]).sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(plot_style.FULL_WIDTH_IN, 3.0), sharey=True)
    archs = [a for a in BARS if a in table.index.get_level_values("model")]
    width = 0.8 / len(archs)
    for ax, site in zip(axes, SITE_LABEL):
        for i, arch in enumerate(archs):
            part = table.loc[site, arch].reindex(HOURS)
            ax.bar(np.arange(3) + (i - (len(archs) - 1) / 2) * width, part[f"{value}_mean"], width * 0.92, yerr=part[f"{value}_std"],
                   color=MODEL[ARCHS[arch]], edgecolor=plot_style.INK, lw=0.3, error_kw=dict(lw=0.8, capsize=1.5), label=ARCHS[arch])
        for name, style in lines.items():
            for j, h in enumerate(HOURS):
                v = table.loc[(site, name, h), f"{value}_mean"]
                ax.plot([j - 0.45, j + 0.45], [v, v], color="white", lw=2.5)        # so that it is seen on the dark bars
                ax.plot([j - 0.45, j + 0.45], [v, v], color=plot_style.INK, lw=1, ls=style,
                        label={"cliper": "CLIPER", "persistence": "Persistence"}[name] if j == 0 else None)
        ax.set_title(SITE_LABEL[site])
        ax.set_xticks(range(3), [f"{h} h" for h in HOURS])
        ax.set_xlabel("Forecast horizon")
        style_axes(ax)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(label)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    return fig


def fig1_skill_day(_):
    return bars("skill_day", r"Skill$_\mathrm{day}$", {"cliper": "--"})


def fig2_rmse_day(_):
    return bars("rmse_day", r"RMSE$_\mathrm{day}$ (W/m$^2$)", {"cliper": "--", "persistence": ":"})


def fig3_timeseries(a):
    """The week is the first one of the test split with at least 95 % of its daytime samples (else the fullest): nobody chose it."""
    ref = reference_forecasts(a.site, a.hours_ahead)
    data = pd.DataFrame({"y": ref["y"], "persistence": ref["persistence"],
                         "model": model_forecasts(a.arch, a.site, a.hours_ahead)[a.seed]})
    data.index = (data.index + pd.Timedelta(hours=a.hours_ahead)).tz_convert("America/Bogota").tz_localize(None)
    data = data.sort_index()
    clear = ground_record(a.site)["clear_sky"].tz_convert("America/Bogota").tz_localize(None)
    daylight = clear[clear > CLEAR_MIN].groupby(lambda t: t.normalize()).size()
    seen = data[data.index.isin(clear.index[clear > CLEAR_MIN])].groupby(lambda t: t.normalize()).size()
    share = (seen / daylight).reindex(pd.date_range(seen.index.min(), seen.index.max())).fillna(0).rolling(7)
    complete = share.min() >= 0.95
    end = complete.idxmax() if complete.any() else share.mean().idxmax()
    data = data[end - pd.Timedelta(days=6):end + pd.Timedelta(days=1)].asfreq("10min")
    fig, ax = plt.subplots(figsize=(plot_style.FULL_WIDTH_IN, 2.6))
    ax.plot(data["y"], color=plot_style.INK, lw=1.0, label="Measured GHI")
    ax.plot(data["persistence"], color=MODEL["Persistence"], lw=0.9, ls="--", label="Persistence")
    ax.plot(data["model"], color=MODEL[ARCHS[a.arch]], lw=1.2, label=ARCHS[a.arch])
    ax.set_ylim(0)
    ax.set_ylabel(r"GHI (W/m$^2$)")
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Y" if len(data) < 300 else "%d %b"))
    style_axes(ax)
    fig.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.02))
    return fig


def measured(site: str) -> pd.DataFrame:
    g = ground_record(site)
    return pd.DataFrame({"ghi": g["ghi"].where(g["measured"]), "clear": g["clear_sky"]}).tz_convert("America/Bogota")


def by_site(draw, xlabel: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(plot_style.FULL_WIDTH_IN, 3.0))
    for site, label in SITE_LABEL.items():
        draw(ax, measured(site), dict(color=SITE[site], lw=1.4, label=label))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
    style_axes(ax)
    return fig, ax


def fig4_diurnal_profile(_):
    def draw(ax, g, style):
        hour = g["ghi"].groupby(g.index.hour)
        mean, std = hour.mean(), hour.std()
        ax.plot(mean, **style)
        ax.fill_between(mean.index, mean - std, mean + std, color=style["color"], alpha=0.18, lw=0)

    fig, ax = by_site(draw, "Local hour", r"GHI (W/m$^2$)")
    ax.set_xlim(0, 23)
    ax.set_xticks(range(0, 24, 3))
    return fig


def fig5_acf_csi(_):
    lags = np.arange(37)

    def draw(ax, g, style):
        k = (g["ghi"] / g["clear"].where(g["clear"] >= CLEAR_MIN)).clip(0.0, K_MAX)
        ax.plot(lags / 6, [k.corr(k.shift(lag)) for lag in lags], **style)

    fig, ax = by_site(draw, "Lag (h)", "Autocorrelation of the clear-sky index")
    ax.set_xlim(0, 6)
    return fig


def fig6_delta_hist(_):
    def draw(ax, g, style):
        ghi = g["ghi"]
        change = ghi.diff(6)[(ghi >= DAY_GHI) & (ghi.shift(6) >= DAY_GHI)].dropna()
        ax.hist(change, bins=80, range=(-600, 600), histtype="step", density=True, **style)

    return by_site(draw, r"Change of GHI in one hour (W/m$^2$)", "Density")[0]


ALL = (fig1_skill_day, fig2_rmse_day, fig3_timeseries, fig4_diurnal_profile, fig5_acf_csi, fig6_delta_hist)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", default=[], help="fig1 ... fig6")
    p.add_argument("--arch", default="fusion_resnet", choices=list(ARCHS), help="network of figure 3")
    p.add_argument("--site", default="uniandes", choices=list(SITE_LABEL), help="site of figure 3")
    p.add_argument("--hours_ahead", type=int, default=3, choices=HOURS, help="horizon of figure 3")
    p.add_argument("--seed", type=int, default=42, help="seed of figure 3")
    a = p.parse_args()
    plot_style.apply()
    for make in ALL:
        name = make.__name__
        if a.only and name.split("_")[0] not in a.only:
            continue
        plot_style.save(make(a), name)


if __name__ == "__main__":
    main()
