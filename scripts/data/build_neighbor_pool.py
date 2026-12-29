"""Build the pool of neighbouring tiles that ConvGraph draws its graph nodes from.

Cuts P x P tiles on a grid around each station, side by side and without overlap, from the regional
archive. The central tile is left out: it is the patch the convolutional branch reads. The regional
archive and the station windows were downloaded by different machines, so that tile is compared, pixel by
pixel and in every image, with the patch store, and any difference stops the script.

Input:  data/goes16_region and data/goes16_index (scripts/data/download_goes.py --keep region)
        data/patches_v2/<site>/P16 (which hours to cover)
Output: data/neighbor_pool_v2/<site>/
        pool.npy         int16 counts (hours, 6, tiles, 16, P, P), -1 = no data
        calibration.npy  float32 (hours, 6, 2, 16): scale and offset of each band
        tiles_valid.npy  bool (hours, 6, tiles): the tile has data in every pixel and band
        pool.json        hours, and the (row, column) offset in pixels of each tile from the station

Usage (from repo root):
    .venv/bin/python scripts/data/build_neighbor_pool.py --workers 24
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import h5py
import numpy as np
from solar_uq import goes, paths
from solar_uq.clearsky import STATIONS
from solar_uq.data import FrameStore

PATCH = 16


def grid_offsets(ring: int) -> list[tuple[int, int]]:
    """Tiles up to ``ring`` steps from the station; negative offsets are north and west."""
    steps = range(-ring, ring + 1)
    return [(r * PATCH, c * PATCH) for r in steps for c in steps if (r, c) != (0, 0)]


def read_day(site: str, tiles: list[tuple[int, int]], job: tuple[int, str]) -> tuple[np.ndarray, np.ndarray]:
    """(144, tiles, 16, P, P) counts and (144, 2, 16) calibration of the i-th day of the store (YYYYMMDD)."""
    i, day = job
    rows, cols = goes.site_window(site, PATCH)
    r0, c0 = min(t[0] for t in tiles), min(t[1] for t in tiles)
    r1, c1 = max(t[0] for t in tiles) + PATCH, max(t[1] for t in tiles) + PATCH
    if min(rows.start + r0, cols.start + c0) < 0 or rows.start + r1 > goes.SHAPE[0] or cols.start + c1 > goes.SHAPE[1]:
        raise ValueError(f"the tiles around {site} leave the stored region")
    with h5py.File(paths.GOES_REGION / day[:4] / f"{day}.h5", "r") as f:
        box = f["cmi"][:, :, rows.start + r0:rows.start + r1, cols.start + c0:cols.start + c1]
    out = np.stack([box[:, :, r - r0:r - r0 + PATCH, c - c0:c - c0 + PATCH] for r, c in tiles], axis=1)
    index = np.load(paths.GOES_INDEX / day[:4] / f"{day}.npz")
    store = FrameStore(paths.patch_dir(site, PATCH))
    ok = store.valid[144 * i:144 * (i + 1)]
    centre = goes.to_physical(box[ok, :, -r0:PATCH - r0, -c0:PATCH - c0], index["scale"][ok], index["offset"][ok])
    if not np.array_equal(centre, store.array[24 * i:24 * (i + 1)].reshape(144, 16, PATCH, PATCH)[ok]):
        raise ValueError(f"{site} {day}: the regional archive and the patch store hold different images")
    return out, np.stack([index["scale"], index["offset"]], axis=1)


def build(site: str, ring: int, workers: int) -> None:
    hours = json.loads((paths.patch_dir(site, PATCH) / "frames_index.json").read_text())
    days = [h[:8] for h in hours[::24]]
    tiles = grid_offsets(ring)
    root = paths.neighbor_pool_dir(site)
    root.mkdir(parents=True, exist_ok=True)
    meta = root / "pool.json"
    meta.unlink(missing_ok=True)                          # written last: its presence means "complete"
    pool = np.lib.format.open_memmap(root / "pool.npy", mode="w+", dtype=np.int16,
                                     shape=(len(hours), 6, len(tiles), len(goes.BANDS), PATCH, PATCH))
    calibration = np.zeros((len(hours), 6, 2, len(goes.BANDS)), np.float32)
    valid = np.zeros(pool.shape[:3], bool)
    with ProcessPoolExecutor(workers) as ex:
        for i, (x, cal) in enumerate(ex.map(partial(read_day, site, tiles), enumerate(days))):
            pool[24 * i:24 * (i + 1)] = x.reshape(24, 6, *x.shape[1:])
            valid[24 * i:24 * (i + 1)] = (x != goes.FILL).all((2, 3, 4)).reshape(24, 6, -1)
            calibration[24 * i:24 * (i + 1)] = cal.reshape(24, 6, *cal.shape[1:])
    pool.flush()
    np.save(root / "calibration.npy", calibration)
    np.save(root / "tiles_valid.npy", valid)
    meta.write_text(json.dumps({"hours": hours, "tiles": tiles}))
    print(f"[{site}] {len(hours):,} hours, {len(tiles)} tiles -> {paths.rel(root)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sites", nargs="+", default=list(STATIONS), choices=list(STATIONS))
    ap.add_argument("--ring", type=int, default=3, help="grid of (2 * ring + 1)^2 tiles around the station")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    for site in args.sites:
        build(site, args.ring, args.workers)


if __name__ == "__main__":
    main()
