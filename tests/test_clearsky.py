"""Which GHI values count as measurements."""
import numpy as np
import pandas as pd
import pytest

from solar_uq.clearsky import not_measured, unmeasured_reasons


@pytest.fixture
def world():
    """Ten days of a plausible record: a slowly varying clear-sky index under a 12-hour sun (UTC-5)."""
    idx = pd.date_range("2023-01-01 05:00", periods=1440, freq="10min", tz="UTC")
    minute = np.asarray(idx.tz_convert("America/Bogota").hour * 60 + idx.minute)
    cs = pd.Series(np.clip(1000 * np.sin(np.pi * (minute - 360) / 720), 0, None), idx)
    rng = np.random.default_rng(0)
    k = 0.7 + 0.2 * np.sin(np.arange(1440) / 9) + rng.normal(0, 0.03, 1440)
    return (cs * k).clip(lower=0), cs


def test_a_measured_record_is_kept_whole(world):
    assert not not_measured(*world).any()


def test_each_defect_is_flagged_for_its_own_reason_and_nothing_else(world):
    ghi, cs = world
    noon = 144 * 2 + 72
    ghi.iloc[noon] = np.nan
    ghi.iloc[noon + 144:noon + 154] = np.linspace(300, 500, 10)
    ghi.iloc[144 * 5 + 6] = 90.0                    # one in the morning
    ghi.iloc[noon + 4 * 144] = 0.0
    r = unmeasured_reasons(ghi, cs)
    assert list(np.flatnonzero(r["missing"])) == [noon]
    assert set(range(noon + 145, noon + 153)) <= set(np.flatnonzero(r["interpolated"])) <= set(range(noon + 143, noon + 155))
    assert list(np.flatnonzero(r["night"])) == [144 * 5 + 6]
    assert list(np.flatnonzero(r["dead"])) == [noon + 4 * 144]
    assert not r["erratic"].any()


def test_light_at_dusk_is_a_measurement(world):
    ghi, cs = world
    dusk = int(np.flatnonzero((cs.to_numpy()[:-1] > 0) & (cs.to_numpy()[1:] == 0))[0]) + 1
    ghi.iloc[dusk] = 25.0
    assert not not_measured(ghi, cs).any()


def test_a_failing_sensor_takes_its_whole_day_and_the_milder_days_inside(world):
    ghi, cs = world
    rng = np.random.default_rng(1)
    for day in (4, 6):
        s = slice(144 * day, 144 * (day + 1))
        ghi.iloc[s] = cs.iloc[s] * rng.uniform(0.02, 1.5, 144)
    bad = unmeasured_reasons(ghi, cs)["erratic"]
    assert set(np.flatnonzero(bad) // 144) == {4, 5, 6}
    assert bad.iloc[144 * 4:144 * 7].all()
