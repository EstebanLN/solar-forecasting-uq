#!/usr/bin/env python
"""How hard each month is to forecast: are the test months like the rest of the record?

    python scripts/baselines/reference_by_month.py

RMSE_day of persistence and CLIPER in each calendar month of the training, validation and test samples, and in each whole
split. CLIPER keeps the two parameters learnt in training, so its training months are hardly in-sample. With them, the
mean clear-sky index of the split and the share of the variance of daytime GHI that the mean of each time of day in
training explains.

Output: results/reference_by_month.csv (month = all for a whole split), results/figures/fig_months.pdf and .png
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from solar_uq import paths, plot_style
from solar_uq.baselines.reference import ReferenceForecaster
from solar_uq.clearsky import SUN_UP
from solar_uq.ground import ground_record
from solar_uq.metrics import metrics_from_arrays
from solar_uq.plot_style import SITE, SITE_LABEL, style_axes
from solar_uq.run_select import HOURS, SITES

SPLITS = ("train", "val", "test")
MIN_DAYTIME = 300       # daytime samples: a month with fewer, as those cut by the end of a split, is left out


def local(t: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return t.tz_convert("America/Bogota").tz_localize(None)


def cell_rows(site: str, hours: int) -> list[dict]:
    g, ahead = ground_record(site), pd.Timedelta(hours=hours)
    origins = {s: pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(paths.manifest_dir(site, hours) / f"manifest_{s}.parquet",
                                                                  columns=["t_label"])["t_label"], utc=True)) for s in SPLITS}
    model = ReferenceForecaster(g["ghi"], g["clear_sky"], ~g["measured"], hours).fit(origins["train"])
    of_train = g["ghi"].reindex(origins["train"] + ahead)
    by_clock = of_train.groupby(of_train.index.time).mean()
    rows = []
    for split, t in origins.items():
        target, forecast = t + ahead, model.point(t)
        y, sky = (g[c].reindex(target).to_numpy() for c in ("ghi", "clear_sky"))
        clock, month = by_clock.reindex(target.time).to_numpy(), local(target).strftime("%Y-%m")
        for name in ("all", *month.unique()):
            use = np.ones(len(t), bool) if name == "all" else np.asarray(month == name)
            scores = {m: metrics_from_arrays(y[use], f[use]) for m, f in (*forecast.items(), ("clock", clock))}
            if name != "all" and scores["cliper"]["n_day"] < MIN_DAYTIME:
                continue
            day, high = use & (y >= scores["clock"]["day_threshold"]), use & (sky > SUN_UP)
            rows.append(dict(site=site, hours_ahead=hours, split=split, month=name, n_day=scores["cliper"]["n_day"],
                             **{f"rmse_day_{m}": scores[m]["rmse_day"] for m in ("persistence", "climatology", "cliper", "clock")},
                             clear_sky_index=(y[high] / sky[high]).mean(),
                             variance_explained_by_clock=1 - scores["clock"]["rmse_day"] ** 2 / y[day].var()))
    return rows


def fig_months(table: pd.DataFrame):
    months = table[table["month"] != "all"]
    fig, axes = plt.subplots(1, 2, figsize=(plot_style.FULL_WIDTH_IN, 2.6), sharey=True)
    for ax, site in zip(axes, SITES):
        here = months[months["site"] == site]
        axis = pd.period_range(here["month"].min(), here["month"].max(), freq="M").strftime("%Y-%m")
        for hours, marker, ls in zip(HOURS, "os^", ("-", "--", ":")):
            line = here[here["hours_ahead"] == hours].set_index("month")["rmse_day_cliper"].reindex(axis)
            ax.plot(range(len(axis)), line, color=SITE[site], lw=1.2, ls=ls, marker=marker, ms=3.5, label=f"{hours} h")
        test = [i for i, m in enumerate(axis) if m in set(here.loc[here["split"] == "test", "month"])]
        ax.axvspan(test[0] - 0.5, test[-1] + 0.5, color="0.9", lw=0, zorder=0, label="Test period")
        ticks = range(0, len(axis), 4)
        ax.set_xticks(ticks, [pd.Period(axis[i]).strftime("%b %Y") for i in ticks], rotation=30, ha="right")
        ax.set_title(SITE_LABEL[site])
        ax.set_ylim(0, 280)
        style_axes(ax)
        ax.legend(frameon=False, loc="lower center", ncols=4, handlelength=1.8, columnspacing=1.0, handletextpad=0.4, fontsize=7)
    axes[0].set_ylabel(r"RMSE$_\mathrm{day}$ of CLIPER (W/m$^2$)")
    return fig


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    table = pd.DataFrame([row for site in SITES for hours in HOURS for row in cell_rows(site, hours)])
    paths.RESULTS.mkdir(exist_ok=True)
    table.to_csv(paths.RESULTS / "reference_by_month.csv", index=False, float_format="%.6f")
    print(table[table["month"] == "all"].drop(columns="month").round(2).to_string(index=False))
    plot_style.apply()
    plot_style.save(fig_months(table), "fig_months")


if __name__ == "__main__":
    main()
