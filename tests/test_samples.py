"""The test samples that the rule for erratic days leaves out, and nothing else."""
import json

import numpy as np
import pandas as pd
import pytest

from solar_uq import paths, samples
from solar_uq.clearsky import not_measured

BROKEN_DAY, BROKEN_READING, NO_IMAGE = 5, 144 * 8 + 80, 144 * 3 + 60


@pytest.fixture
def cell(tmp_path, monkeypatch):
    """Ten days in which the sensor fails for a whole day, misses one reading of another, and one image is lost."""
    idx = pd.date_range("2023-01-01 05:00", periods=1440, freq="10min", tz="UTC")
    minute = np.asarray(idx.tz_convert("America/Bogota").hour * 60 + idx.minute)
    sky = pd.Series(np.clip(1000 * np.sin(np.pi * (minute - 360) / 720), 0, None), idx)
    ghi = sky * (0.7 + np.random.default_rng(0).normal(0, 0.03, 1440))
    day = slice(144 * BROKEN_DAY, 144 * (BROKEN_DAY + 1))
    ghi.iloc[day] = ghi.iloc[day] * np.where(np.arange(144) % 2, 1.0, 0.1)
    ghi.iloc[BROKEN_READING] = np.nan
    record = pd.DataFrame({"ghi": ghi, "clear_sky": sky, "measured": ~not_measured(ghi, sky)})

    class Store:
        def __init__(self, _): pass
        def timestamps(self): return idx.delete(NO_IMAGE)

    monkeypatch.setattr(samples, "ground_record", lambda site: record)
    monkeypatch.setattr(samples, "FrameStore", Store)
    monkeypatch.setattr(paths, "manifest_dir", lambda site, hours: tmp_path)
    imaged = pd.Series(idx.isin(idx.delete(NO_IMAGE)), idx)
    samples.build_manifest("s", ghi, record["measured"], imaged, 6).to_parquet(tmp_path / "manifest_test.parquet")
    (tmp_path / "dataset_meta.json").write_text(json.dumps(
        {"horizon_steps": 6, "splits": {"test": [str(idx[0].tz_localize(None)), "2024-01-01"]}}))
    return idx, tmp_path


def test_only_the_samples_that_touch_the_broken_day_are_added(cell):
    idx, _ = cell
    at = idx.get_indexer(samples.erratic_test_samples("s", 1)["t_label"])
    # history (24 steps) or target (6 steps ahead) inside the broken day
    assert list(at) == list(range(144 * BROKEN_DAY - 6, 144 * (BROKEN_DAY + 1) + 23))


def test_a_manifest_that_does_not_follow_from_the_record_is_refused(cell):
    _, folder = cell
    f = folder / "manifest_test.parquet"
    pd.read_parquet(f).iloc[1:].to_parquet(f)
    with pytest.raises(SystemExit, match="not those of the manifest"):
        samples.erratic_test_samples("s", 1)
