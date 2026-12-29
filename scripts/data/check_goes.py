"""Check the downloaded GOES-16 images against the stations; exits with an error if they do not match.

For every station, over the daytime samples with a high sun:
  1. completeness: slots with no file at NOAA, unreadable files, pixels without data, repeated images;
  2. place: the correlation between each pixel's visible reflectance (C02, over the clear-sky
     irradiance) and the station's clear-sky index must be strong and negative at the station's pixel,
     and its best pixel must lie next to it;
  3. time: that correlation must peak when image and ground carry the same time label
     (solar_uq.ground), which detects shifted hours or slots and a wrong label convention.
scripts/data/build_manifests.py requires this verdict, over all the days of the station's record.

Usage (from repo root):
    .venv/bin/python scripts/data/check_goes.py       # writes data/goes16_index/check.json and the maps
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from solar_uq import goes, paths
from solar_uq.ground import ground_record

C02, C13 = 1, 12
MIN_CLEAR_SKY = 600.0        # W/m2
MIN_CORR = 0.45              # |correlation| required at the station's pixel
MAX_DISTANCE = 4             # pixels (8 km) between the station and the best pixel
MIN_IMAGES = 300
LAGS = range(-6, 7)          # 10-minute steps


def read_day(site: str, index_file: Path):
    day = index_file.stem
    ix = np.load(index_file)
    ok = ix["status"] == 1
    z = np.load(paths.GOES_SITES / day[:4] / f"{day}.npz")
    cmi, dqf = z[site], z[site + "_dqf"]
    scale, offset = ix["scale"][:, :, None, None], ix["offset"][:, :, None, None]
    value = np.where(cmi == goes.FILL, np.nan, cmi * scale + offset)[:, [C02, C13]].astype("f4")
    value[~ok] = np.nan
    crc = [ix["crc"][k].tobytes() for k in np.flatnonzero(ok)]
    start = ix["times"][:, 0]
    label = np.datetime64(f"{day[:4]}-{day[4:6]}-{day[6:]}") + np.arange(goes.SLOTS) * np.timedelta64(10, "m")
    centre = np.s_[:, :, cmi.shape[2] // 2 - 8:cmi.shape[2] // 2 + 8, cmi.shape[3] // 2 - 8:cmi.shape[3] // 2 + 8]
    return label, value, {
        "slots": goes.SLOTS, "no_file": int((ix["status"] == 0).sum()), "unreadable": int((ix["status"] == 2).sum()),
        "several_files": int((ix["files"] > 1).sum()), "repeated": len(crc) - len(set(crc)),
        "with_missing_pixels_P16": int((cmi[centre][ok] == goes.FILL).any((1, 2, 3)).sum()),
        "with_flagged_pixels_P16": int((dqf[centre][ok] != 0).any((1, 2, 3)).sum()),
        "starts_over_2min_from_label": int((np.abs((start - label)[ok]) > np.timedelta64(120, "s")).sum())}


def corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Correlation of every column of a with b."""
    a, b = a - a.mean(0), b - b.mean()
    return (a * b[:, None]).sum(0) / np.sqrt((a**2).sum(0) * (b**2).sum())


def check_site(site: str, index_files: list[Path], workers: int) -> dict:
    ground = ground_record(site)
    k = (ground["ghi"] / ground["clear_sky"]).where(ground["measured"] & (ground["clear_sky"] > 0))
    first, last = f"{ground.index[0]:%Y%m%d}", f"{ground.index[-1]:%Y%m%d}"
    files = [f for f in index_files if first <= f.stem <= last]
    with ProcessPoolExecutor(workers) as ex:
        days = list(ex.map(partial(read_day, site), files))
    counts = {q: sum(d[2][q] for d in days) for q in days[0][2]}

    label = pd.DatetimeIndex(np.concatenate([d[0] for d in days])).tz_localize("UTC")
    value = np.concatenate([d[1] for d in days])
    size = value.shape[-1]
    sky = ground["clear_sky"].reindex(label).to_numpy()
    high = (sky > MIN_CLEAR_SKY) & np.isfinite(value).all((1, 2, 3))
    label, value, sky = label[high], value[high].reshape(high.sum(), 2, -1), sky[high]

    def against_ground(x: np.ndarray, lag: int = 0) -> np.ndarray:
        index = k.reindex(label + pd.Timedelta(minutes=10 * lag)).to_numpy()
        m = np.isfinite(index)
        return corr(x[m], np.clip(index[m], 0, 1.3))

    reflectance = value[:, 0] / (sky[:, None] / 1000)
    c = size // 2 * size + size // 2
    vis, ir = against_ground(reflectance), against_ground(value[:, 1])
    best = int(np.argmin(vis))
    by_lag = {lag: round(float(against_ground(reflectance[:, [c]], lag)[0]), 3) for lag in LAGS}
    n = int(np.isfinite(k.reindex(label)).sum())
    distance = float(np.hypot(best // size - size // 2, best % size - size // 2))
    best_lag = min(by_lag, key=by_lag.get)
    out = {"days": len(files), "days_expected": len(pd.date_range(first, last)), **counts,
           "daytime_pairs": n, "pixel": goes.site_pixel(site),
           "corr_visible_at_station": round(float(vis[c]), 3), "corr_infrared_at_station": round(float(ir[c]), 3),
           "corr_visible_best_pixel": round(float(vis[best]), 3), "best_pixel_distance": round(distance, 1),
           "corr_visible_at_window_corners": [round(float(vis[i]), 3) for i in (0, size - 1, -size, -1)],
           "corr_visible_by_lag": by_lag}
    out["pass"] = bool(n >= MIN_IMAGES and vis[c] <= -MIN_CORR and distance <= MAX_DISTANCE and best_lag == 0)
    np.save(paths.GOES_CHECK.with_name(f"check_corr_map_{site}.npy"), np.stack([vis, ir]).reshape(2, size, size))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    files = sorted(f for f in paths.GOES_INDEX.glob("*/*.npz") if (paths.GOES_SITES / f.stem[:4] / f.name).exists())
    result = {s: check_site(s, files, args.workers) for s in goes.COORDINATES}
    paths.GOES_CHECK.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))
    sys.exit(0 if all(r["pass"] for r in result.values()) else 1)


if __name__ == "__main__":
    main()
