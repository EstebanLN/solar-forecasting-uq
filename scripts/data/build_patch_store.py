"""Build the satellite store every model reads: P x P windows centred on each station.

Turns the counts of data/goes16_sites into physical units (reflectance factor for bands 1-6,
brightness temperature in K for 7-16) and packs every image between the station's first and last
ground record.

Input:  data/goes16_sites and data/goes16_index (scripts/data/download_goes.py --keep sites)
Output: data/patches_v2/<site>/P<patch>/
        frames.npy         float32 (hours, 6, 16, P, P), the station at index P // 2
        frames_valid.npy   bool (hours, 6): the image exists and has data in every pixel and band of
                           the SITE_SIZE window, so the same images are valid for every patch size
        frames_index.json  the hour (YYYYMMDD_HH, UTC) of each row

Usage (from repo root):
    .venv/bin/python scripts/data/build_patch_store.py              # both sites, 16 x 16
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from solar_uq import goes, paths
from solar_uq.clearsky import STATIONS
from solar_uq.ground import ground_record


def site_days(site: str) -> pd.DatetimeIndex:
    """UTC days with ground data at the station; a rehearsal takes the ones already downloaded."""
    index = ground_record(site).index
    days = pd.date_range(index[0].floor("D"), index[-1].floor("D"))
    return days[[(paths.GOES_SITES / f"{d:%Y/%Y%m%d}.npz").is_file() for d in days]] if paths.REHEARSAL else days


def read_day(site: str, patch: int, day: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
    """(144, 16, P, P) physical values and (144,) validity of one day."""
    name = f"{day:%Y}/{day:%Y%m%d}.npz"
    index = np.load(paths.GOES_INDEX / name)
    counts = np.load(paths.GOES_SITES / name)[site]
    valid = (index["status"] == 1) & (counts != goes.FILL).all((1, 2, 3))
    a = counts.shape[-1] // 2 - patch // 2
    x = goes.to_physical(counts[:, :, a:a + patch, a:a + patch], index["scale"], index["offset"])
    x[~valid] = 0.0
    return x, valid


def build(site: str, patch: int, workers: int) -> None:
    days = site_days(site)
    root = paths.patch_dir(site, patch)
    root.mkdir(parents=True, exist_ok=True)
    index = root / "frames_index.json"
    index.unlink(missing_ok=True)                         # written last: its presence means "complete"
    frames = np.lib.format.open_memmap(root / "frames.npy", mode="w+", dtype=np.float32,
                                       shape=(24 * len(days), 6, len(goes.BANDS), patch, patch))
    valid = np.zeros(frames.shape[:2], bool)
    with ProcessPoolExecutor(workers) as ex:
        for i, (x, ok) in enumerate(ex.map(partial(read_day, site, patch), days, chunksize=4)):
            frames[24 * i:24 * (i + 1)] = x.reshape(24, 6, *x.shape[1:])
            valid[24 * i:24 * (i + 1)] = ok.reshape(24, 6)
    frames.flush()
    np.save(root / "frames_valid.npy", valid)
    index.write_text(json.dumps([f"{d:%Y%m%d}_{h:02d}" for d in days for h in range(24)]))
    print(f"[{site}] P{patch}: {valid.sum():,} valid images of {valid.size:,} -> {paths.rel(root)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sites", nargs="+", default=list(STATIONS), choices=list(STATIONS))
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    for site in args.sites:
        build(site, args.patch, args.workers)


if __name__ == "__main__":
    main()
