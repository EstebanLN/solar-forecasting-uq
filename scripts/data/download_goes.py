"""Download GOES-16 MCMIPF (16 bands, 2 km, every 10 minutes) around both stations.

Reads only the chunks of NOAA's public files that cover solar_uq.goes.CHUNKS and never resamples.
One file per UTC day, written under a temporary name and renamed when complete, so the script can be
stopped and run again. Pixels are NOAA's int16 counts: value = count * scale + offset, count -1 = no data.

Output, for each day:
    data/goes16_index/<YYYY>/<YYYYMMDD>.npz   per 10-minute slot: status (0 no file at NOAA, 1 read,
        2 unreadable at NOAA), key, files (found for that slot), times (scan start, scan end, creation),
        scale, offset, shuffle, span (chunk offsets and bytes), crc (CRC-32 of the compressed chunks)
    --keep region: data/goes16_region/<YYYY>/<YYYYMMDD>.h5, datasets cmi and dqf (slot, band, row, col),
        holding NOAA's compressed chunks byte for byte
    --keep sites:  data/goes16_sites/<YYYY>/<YYYYMMDD>.npz, <site> and <site>_dqf (slot, band, row, col),
        SITE_SIZE pixels per side with the station at index SITE_SIZE // 2

Usage (from repo root):
    .venv/bin/python scripts/data/download_goes.py --keep sites --workers 120 --order random
    .venv/bin/python scripts/data/download_goes.py --keep region --workers 64 --order newest
"""
from __future__ import annotations

import argparse
import os
import shutil
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from solar_uq import goes, paths

SITE_SIZE = 64
NB, NC = len(goes.BANDS), len(goes.CHUNKS)


def day_path(root: Path, day: pd.Timestamp, ext: str) -> Path:
    return root / f"{day:%Y}" / f"{day:%Y%m%d}.{ext}"


def save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def read_slot(key: str, size: int, known: dict | None, check_grid: bool):
    """Index and chunks of one image, or None if NOAA's file itself cannot be read."""
    for last in (False, True):
        try:
            ix = known or goes.read_index(key, size, check_grid)
            return ix, goes.read_chunks(key, ix["span"], bool(ix["shuffle"]))
        except (OSError, KeyError, ValueError, RuntimeError, zlib.error) as e:
            goes.fetch("/" + key, 0, 8)                   # raises when the network is the problem
            if last:
                print(f"unreadable {key}: {e!r}", flush=True)


def download_day(job: tuple[pd.Timestamp, str]) -> tuple[str, int, float, str]:
    day, keep = job
    t0 = time.time()
    try:
        return f"{day:%Y%m%d}", _download_day(day, keep), time.time() - t0, ""
    except Exception as e:                                # the day is retried in the next pass
        return f"{day:%Y%m%d}", 0, time.time() - t0, repr(e)[:200]


def _download_day(day: pd.Timestamp, keep: str) -> int:
    n = goes.SLOTS
    index_file = day_path(paths.GOES_INDEX, day, "npz")
    old = dict(np.load(index_file)) if index_file.exists() else None
    if old is None:
        files = goes.list_day(day)
    else:
        files = {k: (str(old["key"][k]), 0, int(old["files"][k])) for k in np.flatnonzero(old["status"] == 1)}
    ix = {"status": np.zeros(n, "i1"), "key": np.full(n, "", "U160"), "files": np.zeros(n, "i2"),
          "times": np.full((n, 3), np.datetime64("NaT"), "datetime64[ms]"),
          "shuffle": np.zeros(n, "?"), "scale": np.zeros((n, NB), "f4"), "offset": np.zeros((n, NB), "f4"),
          "span": np.zeros((n, 2, NB, NC, 2), "i8"), "crc": np.zeros((n, 2, NB, NC), "u4")}

    if keep == "sites":
        win = {s: goes.site_window(s, SITE_SIZE) for s in goes.COORDINATES}
        crops = {s + q: np.full((n, NB, SITE_SIZE, SITE_SIZE), goes.FILL, t)
                 for s in win for q, t in (("", "i2"), ("_dqf", "i1"))}
    else:
        out = day_path(paths.GOES_REGION, day, "h5")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".part")
        h5 = h5py.File(tmp, "w")
        sets = [h5.create_dataset(name, (n, NB, *goes.SHAPE), t, chunks=(1, 1, goes.CHUNK, goes.CHUNK),
                                  shuffle=True, compression="gzip", fillvalue=goes.FILL)
                for name, t in (("cmi", "<i2"), ("dqf", "i1"))]
        h5.attrs.update(row0=goes.ROW0, col0=goes.COL0, product=goes.PRODUCT, satellite="GOES-16")

    first = True
    for k, (key, size, found) in files.items():
        known = None if old is None else {q: old[q][k] for q in ("span", "scale", "offset", "shuffle")}
        got = read_slot(key, size, known, check_grid=first)
        ix["key"][k], ix["files"][k], ix["times"][k] = key, found, goes.key_times(key)
        if got is None:
            ix["status"][k] = 2
            continue
        first = False
        ix["status"][k] = 1
        for q in ("span", "scale", "offset", "shuffle"):
            ix[q][k] = got[0][q]
        for (q, b, c), raw, px in got[1]:
            ix["crc"][k, q, b, c] = zlib.crc32(raw)
            r, s = (goes.CHUNKS[c][0] * goes.CHUNK - goes.ROW0, goes.CHUNKS[c][1] * goes.CHUNK - goes.COL0)
            if keep == "sites":
                for name, (rows, cols) in win.items():
                    r0, r1 = max(rows.start, r), min(rows.stop, r + goes.CHUNK)
                    c0, c1 = max(cols.start, s), min(cols.stop, s + goes.CHUNK)
                    if r0 < r1 and c0 < c1:
                        crops[name + ("", "_dqf")[q]][k, b, r0 - rows.start:r1 - rows.start,
                                                      c0 - cols.start:c1 - cols.start] = px[r0 - r:r1 - r, c0 - s:c1 - s]
            else:
                sets[q].id.write_direct_chunk((k, b, r, s), raw, filter_mask=0 if got[0]["shuffle"] else 1)

    if old is not None:
        done = ix["status"] == 1
        if not np.array_equal(ix["crc"][done], old["crc"][done]):
            raise ValueError("checksums differ from the existing index")
    if keep == "sites":
        save_npz(day_path(paths.GOES_SITES, day, "npz"), **crops)
    else:
        h5.close()
        with h5py.File(tmp, "r") as f:                    # what is on disk equals what NOAA sent
            for k, q, b, c in np.argwhere(ix["span"][..., 1] > 0):
                r, s = (goes.CHUNKS[c][0] * goes.CHUNK - goes.ROW0, goes.CHUNKS[c][1] * goes.CHUNK - goes.COL0)
                raw = f[("cmi", "dqf")[q]].id.read_direct_chunk((k, b, r, s))[1]
                if zlib.crc32(raw) != ix["crc"][k, q, b, c]:
                    raise ValueError(f"slot {k}: the file on disk differs from the download")
        os.replace(tmp, out)
    if old is None:
        save_npz(index_file, **ix)
    return int((ix["status"] == 1).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--keep", required=True, choices=["region", "sites"])
    ap.add_argument("--start", default="2022-02-21", help="first UTC day (default: first ground record)")
    ap.add_argument("--end", default="2025-03-28", help="last UTC day, included")
    ap.add_argument("--days", nargs="*", help="only these days")
    ap.add_argument("--order", choices=["oldest", "newest", "random"], default="oldest",
                    help="random gives an early sample of the whole period")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--min_free_gb", type=float, default=30, help="stop when the disk has less than this free")
    args = ap.parse_args()

    days = [pd.Timestamp(d) for d in args.days] if args.days else list(pd.date_range(args.start, args.end))
    if args.order == "newest":
        days = days[::-1]
    elif args.order == "random":
        np.random.default_rng(0).shuffle(days)
    root, ext = (paths.GOES_REGION, "h5") if args.keep == "region" else (paths.GOES_SITES, "npz")
    root.mkdir(parents=True, exist_ok=True)
    while todo := [d for d in days if not (day_path(root, d, ext).exists() and day_path(paths.GOES_INDEX, d, "npz").exists())]:
        print(f"{len(todo)} of {len(days)} days to download", flush=True)
        with Pool(min(args.workers, len(todo)), maxtasksperchild=4) as pool:
            for i, (d, n, sec, err) in enumerate(pool.imap_unordered(download_day, [(d, args.keep) for d in todo]), 1):
                free = shutil.disk_usage(root).free / 1e9
                print(f"[{i}/{len(todo)}] {d} images={n} {sec:.0f}s free={free:.0f}GB {err and 'FAILED ' + err}", flush=True)
                if free < args.min_free_gb:
                    pool.terminate()
                    raise SystemExit(f"less than {args.min_free_gb} GB free: stopped")
        time.sleep(5)
    print("all days complete", flush=True)


if __name__ == "__main__":
    main()
