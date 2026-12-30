"""Which forecast origins are samples: the one rule behind the manifests, and the test samples it leaves out."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from solar_uq import paths
from solar_uq.clearsky import unmeasured_reasons
from solar_uq.data import FrameStore
from solar_uq.ground import STEP, STEP_MINUTES, ground_record

HISTORY_HOURS = 4
L = HISTORY_HOURS * 60 // STEP_MINUTES


def origins(measured: pd.Series, imaged: pd.Series) -> pd.Series:
    """True at t if the L steps ending at t are measured and have an image. Regular 10-min index."""
    return (measured & imaged).astype(int).rolling(L).sum() == L


def build_manifest(site: str, ghi: pd.Series, measured: pd.Series, imaged: pd.Series, H: int) -> pd.DataFrame:
    """Samples of one split, for targets H steps ahead; history and target both lie in the split."""
    target_ok = measured.shift(-H, fill_value=False)
    t = ghi.index[origins(measured, imaged) & target_ok]
    iso = np.array([ts.isoformat() for ts in ghi.index])
    last = ghi.index.get_indexer(t)
    return pd.DataFrame({
        "site": site,
        "t_label": t,
        "t_target": t + H * STEP,
        "y": ghi.to_numpy(float)[last + H],
        "history_ts": [iso[i - L + 1:i + 1].tolist() for i in last],
    })


def erratic_test_samples(site: str, hours: int) -> pd.DataFrame:
    """The test samples left out only because of the rule for erratic days, as rows of a manifest."""
    cell = paths.manifest_dir(site, hours)
    meta = json.loads((cell / "dataset_meta.json").read_text())
    record = ground_record(site)
    reasons = unmeasured_reasons(record["ghi"], record["clear_sky"])       # over the whole record: the rule reads whole days
    start, end = (pd.Timestamp(d, tz="UTC") for d in meta["splits"]["test"])
    part = (record.index >= start) & (record.index < end)
    ghi, reasons = record["ghi"][part], reasons[part]
    imaged = pd.Series(ghi.index.isin(FrameStore(paths.patch_dir(site)).timestamps()), ghi.index)
    reported, wider = (build_manifest(site, ghi, ~flags.any(axis=1), imaged, meta["horizon_steps"])
                       for flags in (reasons, reasons.drop(columns="erratic")))
    stored = pd.to_datetime(pd.read_parquet(cell / "manifest_test.parquet", columns=["t_label"])["t_label"], utc=True)
    if not np.array_equal(reported["t_label"], stored.astype(reported["t_label"].dtype)):
        raise SystemExit(f"{site} h{hours}: the samples built here are not those of the manifest")
    return wider[~wider["t_label"].isin(reported["t_label"])].reset_index(drop=True)
