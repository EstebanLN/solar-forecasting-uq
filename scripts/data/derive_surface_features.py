"""Add the derived surface features the fusion models read to the Uniandes ground series.

The El Paso CSV already ships these columns (renamed in notebooks/01_ground_eda.ipynb).
The Uniandes CSV does not, so they are derived here from its raw columns:

  hour_of_day      integer UTC hour
  doy_sin/doy_cos  sin/cos(2*pi*dayofyear/365.25), UTC
  wind_x/wind_y    -speed*sin(dir), -speed*cos(dir)  (meteorological direction the
                   wind blows FROM -> components of the vector it blows TO); NaN -> 0
  clear_sky_index  GHI / clear-sky GHI (pvlib Ineichen, lat 4.602, lon -74.066,
                   altitude 2600 m), 0 where clear-sky GHI <= 10 W/m2, clipped to
                   [0, 2], NaN -> 0

These were first added on 2026-08-19 by code that never reached the repository; the
formulas above were recovered on 2026-12-08 by matching the stored parquet, and this
script reproduces it exactly (every column, value and dtype).

Pipeline position: notebooks/01_ground_eda.ipynb (raw CSV -> ground_aligned)
                   -> this script -> scripts/data/build_manifests.py

Usage (from repo root):
    .venv/bin/python scripts/data/derive_surface_features.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GROUND = PROJECT_ROOT / "data" / "ground_aligned" / "ground_10min_utc_uniandes.parquet"

UNIANDES = dict(latitude=4.602, longitude=-74.066, altitude=2600)
CLEARSKY_MIN = 10.0     # W/m2: below this the ratio is numerically meaningless (night, twilight)
CSI_MAX = 2.0
RAW_COLS = ["relative_humidity_pct", "air_pressure_hpa", "wind_direction_deg",
            "ghi", "air_temperature_c", "wind_speed_ms"]


def derive(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw[RAW_COLS].copy()
    idx = df.index
    assert str(idx.tz) == "UTC", "ground series must be indexed in UTC"
    df["hour_of_day"] = idx.hour.astype("int64")
    doy = 2 * np.pi * idx.dayofyear / 365.25
    df["doy_sin"], df["doy_cos"] = np.sin(doy), np.cos(doy)
    rad = np.deg2rad(df["wind_direction_deg"])
    df["wind_x"] = (-df["wind_speed_ms"] * np.sin(rad)).fillna(0.0)
    df["wind_y"] = (-df["wind_speed_ms"] * np.cos(rad)).fillna(0.0)
    cs = pvlib.location.Location(**UNIANDES).get_clearsky(idx, model="ineichen")["ghi"]
    df["clear_sky_index"] = (df["ghi"] / cs).where(cs > CLEARSKY_MIN, 0.0).clip(0.0, CSI_MAX).fillna(0.0)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--path", default=str(GROUND), help="Uniandes ground parquet, rewritten in place")
    args = ap.parse_args()
    path = Path(args.path)
    out = derive(pd.read_parquet(path))
    out.to_parquet(path)
    print(f"[uniandes] {len(out)} rows, columns: {list(out.columns)} -> {path}")


if __name__ == "__main__":
    main()
