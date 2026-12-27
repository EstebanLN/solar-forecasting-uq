"""Clear-sky GHI at each station, and which ground samples are real measurements.

Both stations use the Ineichen model with the climatological turbidity shipped with pvlib,
so the clear-sky value at any future time is known at the forecast origin.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STATIONS = {
    "elpaso": dict(latitude=9.737, longitude=-73.695, altitude=50),
    "uniandes": dict(latitude=4.602, longitude=-74.066, altitude=2600),
}
LINEAR_TOL = 2e-3      # W/m2: second difference below this lies on an exact straight line
LINEAR_MIN_RUN = 4     # interior points in a row (one hour with the two ends)
NIGHT_GHI = 20.0       # W/m2: the daytime threshold of the metrics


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


def not_measured(ghi: pd.Series, clear_sky: pd.Series) -> pd.Series:
    """True where GHI is interpolated, or reads as daytime while the sun is below the horizon."""
    return interpolated(ghi) | ((clear_sky <= 0) & (ghi >= NIGHT_GHI))
