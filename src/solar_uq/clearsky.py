"""Clear-sky GHI at each station, and which ground samples are real measurements.

Both stations use the Ineichen model with the climatological turbidity shipped with pvlib,
so the clear-sky value at any future time is known at the forecast origin.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STATIONS = {                 # the only definition of the coordinates; solar_uq.goes takes them from here
    "elpaso": dict(latitude=9.7835, longitude=-73.7227, altitude=50),
    "uniandes": dict(latitude=4.602, longitude=-74.066, altitude=2600),
}
LINEAR_TOL = 2e-3      # W/m2: second difference below this lies on an exact straight line
LINEAR_MIN_RUN = 4     # interior points in a row (one hour with the two ends)
NIGHT_GHI = 20.0       # W/m2: the daytime threshold of the metrics
SUN_UP = 150.0         # W/m2 of clear-sky GHI: the sun is well above the horizon
DEAD_GHI = 1.0         # W/m2: no cloud brings a 10-minute mean this low with the sun up
ERRATIC_STEP = 0.265   # mean |change| of the clear-sky index between samples of a day: above the
                       # largest of any day at Uniandes (0.263), the cloudier site


def clear_sky_ghi(site: str, index: pd.DatetimeIndex) -> pd.Series:
    import pvlib

    return pvlib.location.Location(**STATIONS[site]).get_clearsky(index, model="ineichen")["ghi"]


def interpolated(ghi: pd.Series) -> pd.Series:
    """Interior points of straight segments of non-zero GHI: gaps filled by linear interpolation.

    The series must be on a regular grid. Measured irradiance does not stay within
    ``LINEAR_TOL`` of a straight line for ``LINEAR_MIN_RUN`` consecutive 10-minute steps.
    """
    v = ghi.to_numpy(float)
    d2 = np.full(len(v), np.nan)
    d2[1:-1] = v[2:] - 2 * v[1:-1] + v[:-2]
    line = pd.Series((np.abs(d2) < LINEAR_TOL) & (v > 1.0), ghi.index)
    run = (line != line.shift()).cumsum()
    return line & (line.groupby(run).transform("size") >= LINEAR_MIN_RUN)


def night_readings(ghi: pd.Series, clear_sky: pd.Series) -> pd.Series:
    """Daytime levels with the sun down for at least one step on each side, which leaves dusk out."""
    dark = clear_sky <= 0
    return dark & dark.shift(1, fill_value=True) & dark.shift(-1, fill_value=True) & (ghi >= NIGHT_GHI)


def erratic_days(ghi: pd.Series, clear_sky: pd.Series) -> pd.Series:
    """Every sample of the local days on which GHI jumps as no real sky does: a failing sensor.

    A day counts when its mean step, or the median of the three days around it, exceeds
    ``ERRATIC_STEP``; the median keeps the milder days inside a longer failure.
    """
    k = (ghi / clear_sky).where(clear_sky > SUN_UP)
    day = pd.Series(ghi.index.tz_convert("America/Bogota").normalize(), ghi.index)
    step = k.diff().abs().groupby(day).mean().where(k.groupby(day).count() >= 30)
    bad = (step > ERRATIC_STEP) | (step.rolling(3, center=True, min_periods=2).median() > ERRATIC_STEP)
    return day.map(bad).astype(bool)


def unmeasured_reasons(ghi: pd.Series, clear_sky: pd.Series) -> pd.DataFrame:
    """One flag per reason why a 10-minute GHI value is not a measurement."""
    out = pd.DataFrame({
        "missing": ghi.isna(),
        "interpolated": interpolated(ghi),
        "night": night_readings(ghi, clear_sky),
        "dead": (ghi <= DEAD_GHI) & (clear_sky > SUN_UP),
    })
    out["erratic"] = erratic_days(ghi.mask(out.any(axis=1)), clear_sky)
    return out


def not_measured(ghi: pd.Series, clear_sky: pd.Series) -> pd.Series:
    return unmeasured_reasons(ghi, clear_sky).any(axis=1)
