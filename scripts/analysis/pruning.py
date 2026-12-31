#!/usr/bin/env python
"""Test error of each network as iterative magnitude pruning removes its weights.

    python scripts/analysis/pruning.py

Reads the rounds of the current runs of <arch>_lottery. The change is taken within each seed, against the dense
round of the same run, which starts from the same initial weights; the table keeps its mean and range over the seeds.
A cell enters once its three seeds have run every round.

Output: results/pruning.csv, one row per network, cell and round, and results/figures/fig_pruning.pdf and .png.
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from solar_uq import paths, plot_style
from solar_uq.plot_style import MODEL, SITE_LABEL, style_axes
from solar_uq.run_select import HOURS, REPORT_SEEDS, derived_runs
from solar_uq.zoo import ARCHS

SHARES = [1, 0.5, 0.25, 0.1]


def finished(arch: str, site: str, hours: int, seed: int) -> dict | None:
    """The newest run of a cell that went through every round."""
    return next((r for r in reversed(derived_runs(f"{arch}_lottery", site, hours, seed)) if len(r["rounds"]) > r["rounds_planned"]), None)


def cell_rows(arch: str, site: str, hours: int) -> list[dict]:
    runs = [finished(arch, site, hours, s) for s in REPORT_SEEDS]
    if None in runs:
        return []
    rounds = pd.DataFrame([dict(seed=run["seed"], change_pct=100 * (r["test_rmse_day"] / run["rounds"][0]["test_rmse_day"] - 1),
                                **{k: r[k] for k in ("round", "remaining_frac", "remaining_weights", "test_rmse_day", "test_skill_day")},
                                collapsed=r["collapsed"], trainings=len(r["attempts"])) for run in runs for r in run["rounds"]])
    return [dict(arch=arch, site=site, hours_ahead=hours, round=k, remaining_frac=g["remaining_frac"].mean(),
                 weights_min=g["remaining_weights"].min(), weights_max=g["remaining_weights"].max(),
                 rmse_day=g["test_rmse_day"].mean(), skill_day=g["test_skill_day"].mean(), change_pct=g["change_pct"].mean(),
                 change_pct_min=g["change_pct"].min(), change_pct_max=g["change_pct"].max(),
                 n_collapsed=g["collapsed"].sum(), n_trained_again=(g["trainings"] > 1).sum()) for k, g in rounds.groupby("round")]


def figure(table: pd.DataFrame):
    fig, axes = plt.subplots(2, 3, figsize=(plot_style.FULL_WIDTH_IN, 3.9), sharex=True, sharey=True)
    for row, site in zip(axes, SITE_LABEL):
        for ax, h in zip(row, HOURS):
            ax.axhline(0, color=plot_style.INK, lw=0.6)
            for arch, g in table[(table["site"] == site) & (table["hours_ahead"] == h)].groupby("arch", sort=False):
                ax.plot(g["remaining_frac"], g["change_pct"], color=MODEL[ARCHS[arch]], lw=1.2, marker="o", ms=2.8, mew=0.3,
                        mec=plot_style.INK, label=ARCHS[arch])
            ax.set_xscale("log")
            ax.set_xlim(1.12, 0.095)
            ax.set_xticks(SHARES, [f"{100 * s:.0f}" for s in SHARES])
            ax.minorticks_off()
            style_axes(ax)
        row[0].set_ylabel(f"{SITE_LABEL[site]}\nchange in RMSE (%)")
    for ax, h in zip(axes[0], HOURS):
        ax.set_title(f"{h} h")
    for ax in axes[1]:
        ax.set_xlabel("Weights kept (%)")
    handles = {l: h for ax in axes.flat for h, l in zip(*ax.get_legend_handles_labels())}
    fig.subplots_adjust(bottom=0.2, wspace=0.08, hspace=0.12)
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.09))
    return fig


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    table = pd.DataFrame([row for arch in ARCHS for site in SITE_LABEL for h in HOURS for row in cell_rows(arch, site, h)])
    if table.empty:
        raise SystemExit("no cell has its three seeds pruned to the last round")
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(paths.RESULTS / "pruning.csv", index=False, float_format="%.6f")
    print(table[table["round"] == table["round"].max()].drop(columns="round").round(3).to_string(index=False))
    print(f"rounds that ended collapsed: {table['n_collapsed'].sum()} | trained more than once: {table['n_trained_again'].sum()}")
    plot_style.apply()
    plot_style.save(figure(table), "fig_pruning")


if __name__ == "__main__":
    main()
