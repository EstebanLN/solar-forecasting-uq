"""Pack the per-hour patch files of each site into one memory-mappable array for fast loading.

Reads data/patches_v1/<site>/P<patch>/<YYYY>/<MM>/*_patch.npz and writes, next to the year folders,
frames.npy (float32, n_hours x 6 x 16 x P x P, non-finite pixels set to 0) and frames_index.json (the
hour of each row). The .npz files stay the source; delete the two files to go back to them. After
writing, every hour is read back and compared with its .npz before the index is published, so a
store that exists has been checked in full. P16 takes 1.6 GB per site.

    python scripts/data/pack_patch_frames.py [--sites elpaso uniandes] [--patch 16]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from solar_uq import paths


def clean(path) -> np.ndarray:
    """What the datasets do to a patch before stacking it."""
    with np.load(path) as d:
        return np.nan_to_num(d["patch"], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def pack(root) -> None:
    files = sorted(root.rglob("*_patch.npz"))
    tmp, index = root / "frames.tmp.npy", root / "frames_index.json"
    index.unlink(missing_ok=True)
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(len(files), *clean(files[0]).shape))
    for i, f in enumerate(files):
        out[i] = clean(f)
    out.flush()
    del out
    back = np.load(tmp, mmap_mode="r")
    for i, f in enumerate(files):
        if not np.array_equal(back[i], clean(f)):
            raise RuntimeError(f"{f}: the packed copy differs")
    del back
    tmp.replace(root / "frames.npy")
    index.write_text(json.dumps([f.name.removesuffix("_patch.npz") for f in files]))
    print(f"{root}: {len(files)} hours packed and checked")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", nargs="+", default=["elpaso", "uniandes"])
    ap.add_argument("--patch", type=int, default=16)
    a = ap.parse_args()
    for site in a.sites:
        pack(paths.patch_dir(site, a.patch))


if __name__ == "__main__":
    main()
