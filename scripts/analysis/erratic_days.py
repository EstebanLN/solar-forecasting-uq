#!/usr/bin/env python
"""What the rule for erratic days changes in the test scores of the references and the networks.

    python scripts/analysis/erratic_days.py --archs mlp surface_only

The rule (solar_uq.clearsky) leaves out of the test the days on which the sensor jumps between readings and
near-zero values. Here those samples are forecast too, by the models as they are: nothing is trained again.
Test RMSE_day of persistence, CLIPER and each tuned network on the reported samples and on all of them.

Output: results/erratic_days.csv, one row per model, cell and seed. The rows of the architectures that are not
asked for stay as they are, so each machine can add the networks whose weights it holds.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from solar_uq import paths, zoo
from solar_uq.baselines.reference import ReferenceForecaster
from solar_uq.data import make_loader
from solar_uq.ground import ground_record
from solar_uq.metrics import metrics_from_arrays
from solar_uq.run_select import HOURS, REPORT_SEEDS, SITES, canonical_runs, model_forecasts, reference_forecasts
from solar_uq.samples import erratic_test_samples
from solar_uq.train import collect_predictions

REFERENCES = ("persistence", "cliper")


def reference_extra(site: str, hours: int, extra: pd.DataFrame) -> dict[str, np.ndarray]:
    g = ground_record(site)
    train = pd.read_parquet(paths.manifest_dir(site, hours) / "manifest_train.parquet", columns=["t_label"])["t_label"]
    model = ReferenceForecaster(g["ghi"], g["clear_sky"], ~g["measured"], hours)
    model.fit(pd.DatetimeIndex(pd.to_datetime(train, utc=True)))
    return model.point(pd.DatetimeIndex(extra["t_label"]))


def network_extra(arch: str, site: str, hours: int, seeds, extra: pd.DataFrame) -> dict[int, np.ndarray]:
    """Forecasts of the tuned networks on the samples left out, by seed, on the device that made the reported ones:
    a GPU rounds convolutions and LSTMs more than a CPU."""
    D, out = zoo.build_data(arch, site, hours, seed=0, extra=extra), {}
    for s in seeds:
        run = zoo.canonical_run(arch, site, hours, s)
        device = run["summary"]["device"]
        loader = make_loader(D["extra"], 64, shuffle=False, num_workers=0, seed=0, device=device)
        out[s] = collect_predictions(zoo.load_canonical(arch, run, D, device=device), loader, D["normalizer"], device)[1]
    return out


def cell_rows(site: str, hours: int, archs: list[str]) -> list[dict]:
    extra = erratic_test_samples(site, hours)
    if extra.empty:
        print(f"{site} h{hours}: the rule leaves out no test sample")
        return []
    ref, y_extra = reference_forecasts(site, hours), extra["y"].to_numpy()
    y, more = ref["y"].to_numpy(), reference_extra(site, hours, extra)
    forecasts = [(m, None, ref[m].to_numpy(), more[m]) for m in REFERENCES]
    for arch in archs:
        seeds = [s for s in REPORT_SEEDS if (site, hours, s) in canonical_runs(arch)]
        if seeds:
            reported, more = model_forecasts(arch, site, hours), network_extra(arch, site, hours, seeds, extra)
            forecasts += [(arch, s, reported[s].to_numpy(), more[s]) for s in seeds]
    rows = []
    for model, seed, yhat, yhat_extra in forecasts:
        here = metrics_from_arrays(y, yhat)
        whole = metrics_from_arrays(np.append(y, y_extra), np.append(yhat, yhat_extra))
        rows.append(dict(site=site, hours_ahead=hours, model=model, seed=seed,
                         n_day=here["n_day"], n_day_added=whole["n_day"] - here["n_day"],
                         rmse_day=here["rmse_day"], rmse_day_added=metrics_from_arrays(y_extra, yhat_extra)["rmse_day"],
                         rmse_day_whole=whole["rmse_day"], change_pct=100 * (whole["rmse_day"] / here["rmse_day"] - 1)))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archs", nargs="*", default=list(zoo.ARCHS), choices=list(zoo.ARCHS))
    args = ap.parse_args()
    table = pd.DataFrame([row for site in SITES for hours in HOURS for row in cell_rows(site, hours, args.archs)])
    out = paths.RESULTS / "erratic_days.csv"
    if out.exists():
        before = pd.read_csv(out)
        table = pd.concat([before[~before["model"].isin(table["model"])], table])
    paths.RESULTS.mkdir(exist_ok=True)
    table["seed"] = table["seed"].astype("Int64")
    table.to_csv(out, index=False, float_format="%.6f")
    columns = ["n_day", "n_day_added", "rmse_day", "rmse_day_added", "rmse_day_whole", "change_pct"]
    print(table.groupby(["model", "site", "hours_ahead"], sort=False)[columns].mean().round(1).to_string())


if __name__ == "__main__":
    main()
