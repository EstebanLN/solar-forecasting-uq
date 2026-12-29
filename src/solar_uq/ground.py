"""The record of each station, as every script reads it: one time label, one clear-sky model, one quality rule.

A row labelled t holds the 10-minute mean of [t, t + 10 min), the same label the satellite images carry
(the start of their scan), so row and image of one label describe the same ten minutes. El Paso is
recorded that way; Uniandes labels the end of the interval, and its record is moved one step back here.
scripts/data/check_goes.py verifies the result: at both stations the reflectance over the station must
follow the measured irradiance best at equal labels.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from solar_uq import paths
from solar_uq.clearsky import clear_sky_ghi, not_measured

STEP_MINUTES = 10
STEP = pd.Timedelta(minutes=STEP_MINUTES)
LABEL_SHIFT = {"elpaso": pd.Timedelta(0), "uniandes": -STEP}
CLEARSKY_MIN = 10.0     # W/m2: below this the clear-sky index is meaningless (night, twilight) and set to 0
CSI_MAX = 2.0


@lru_cache(maxsize=None)
def ground_record(site: str) -> pd.DataFrame:
    """Regular 10-minute UTC table; callers share it, so it must not be modified.

    ghi, clear_sky (W/m2, at the middle of the interval), measured (the GHI is a real measurement),
    clear_sky_index, air_temperature_c, wind_x and wind_y (m/s, eastward and northward).
    """
    raw = pd.read_parquet(paths.ground_parquet(site))
    if str(raw.index.tz) != "UTC":
        raise ValueError(f"{site}: the ground record must be indexed in UTC")
    raw.index = raw.index + LABEL_SHIFT[site]
    raw = raw.asfreq(STEP)
    clear = pd.Series(clear_sky_ghi(site, raw.index + STEP / 2).to_numpy(), raw.index)
    if "wind_direction_deg" in raw:            # direction the wind blows FROM -> components of where it blows TO
        rad = np.deg2rad(raw["wind_direction_deg"])
        wind_x, wind_y = -raw["wind_speed_ms"] * np.sin(rad), -raw["wind_speed_ms"] * np.cos(rad)
    else:
        wind_x, wind_y = raw["wind_x"], raw["wind_y"]
    return pd.DataFrame({
        "ghi": raw["ghi"],
        "clear_sky": clear,
        "measured": ~not_measured(raw["ghi"], clear),
        "clear_sky_index": (raw["ghi"] / clear).where(clear > CLEARSKY_MIN, 0.0).clip(0.0, CSI_MAX),
        "air_temperature_c": raw["air_temperature_c"],
        "wind_x": wind_x,
        "wind_y": wind_y,
    })
