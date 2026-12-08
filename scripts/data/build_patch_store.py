"""Build the per-site patch store: crop the full GOES-16 MCMIPF hourly frames
(6 slots x 16 channels x 256 x 256) to a P x P window centred on each site.

Every model reads these crops instead of the full frames, which cuts the I/O of
training by orders of magnitude. Only the hours some manifest actually uses (the
history timestamps of train/val/test, over every horizon) are cropped.

Input:  data/goes16_mcmipf/<YYYY>/<MM>/<YYYYMMDD>_<HH>_MCMIPF.npz   key "mcmipf"
        data/datasets/manifest_v1/<site>/h<hours>/manifest_{train,val,test}.parquet
        data/datasets/manifest_v1/<site>/h<hours>/dataset_meta.json (site centre pixel)
Output: data/patches_v1/<site>/P<patch>/<YYYY>/<MM>/<YYYYMMDD>_<HH>_patch.npz
        key "patch", shape (6, 16, P, P), float16, NaN/inf set to 0

Resume-safe: existing outputs are skipped. See EXCLUDED_HOURS below. Replaces the earlier notebook
Support_build_patch_store.ipynb (same cropping), which expected one manifest per
site rather than one per site and horizon.

Usage (from repo root):
    .venv/bin/python scripts/data/build_patch_store.py                 # both sites
    .venv/bin/python scripts/data/build_patch_store.py --site elpaso
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MCMIPF_ROOT  = PROJECT_ROOT / "data" / "goes16_mcmipf"
MANIFESTS    = PROJECT_ROOT / "data" / "datasets" / "manifest_v1"
OUT_ROOT     = PROJECT_ROOT / "data" / "patches_v1"

# Hours the store every published run trained on does NOT contain, although their
# source files exist and read fine. Whatever skipped them when the store was built
# (2026-03) is not known; the training loaders drop manifest rows whose patches are
# absent (solar_uq.data.filter_missing_patches), so every run saw the manifests minus
# these rows: Uniandes 54/30/30 (train/val/test) samples at 1 h and 31/18/18 at 3 h,
# none at 6 h, as the training logs report. Excluding them here makes a rebuild give
# the same data the results came from. --include_excluded builds them too.
EXCLUDED_HOURS = {
    "uniandes": {("20231128", hh) for hh in ("00", "01", "02", "03")}
              | {(d, hh) for d in ("20240929", "20241230", "20250327") for hh in ("18", "19", "20", "21", "22")},
    "elpaso": set(),
}


def extract_patch(frame_chw: np.ndarray, center_rc: tuple[int, int], patch: int) -> np.ndarray:
    r0, c0 = center_rc
    half = patch // 2
    return frame_chw[:, r0 - half:r0 + half, c0 - half:c0 + half]          # (C, P, P)


def hour_src_path(t: pd.Timestamp, mcmipf_root: Path = MCMIPF_ROOT) -> Path:
    return mcmipf_root / t.strftime("%Y") / t.strftime("%m") / f"{t.strftime('%Y%m%d')}_{t.strftime('%H')}_MCMIPF.npz"


def crop_hour(src: Path, center_rc: tuple[int, int], patch: int, dtype: str = "float16") -> np.ndarray:
    """(6, 16, P, P) crop of one hourly MCMIPF file, NaN/inf -> 0."""
    with np.load(src) as d:
        arr = d["mcmipf"].astype(np.float32)                                # (6, 16, 256, 256)
    out = np.stack([np.nan_to_num(extract_patch(arr[s], center_rc, patch), nan=0.0, posinf=0.0, neginf=0.0)
                    for s in range(arr.shape[0])], axis=0)
    return out.astype(np.float16 if dtype == "float16" else np.float32)


def needed_hours(site: str) -> tuple[set[tuple[str, str]], tuple[int, int], int]:
    """Hour keys (YYYYMMDD, HH) used by any manifest of the site, plus its centre pixel."""
    keys: set[tuple[str, str]] = set()
    center = grid = None
    for hdir in sorted((MANIFESTS / site).glob("h*")):
        meta = json.loads((hdir / "dataset_meta.json").read_text(encoding="utf-8"))
        c = (int(meta["site_center_pix"]["row"]), int(meta["site_center_pix"]["col"]))
        assert center is None or c == center, f"{site}: centre pixel differs between horizons"
        center, grid = c, int(meta["grid_size"])
        for split in ("train", "val", "test"):
            for x in pd.read_parquet(hdir / f"manifest_{split}.parquet")["history_ts"]:
                for ts in (json.loads(x) if isinstance(x, str) else x):
                    t = pd.to_datetime(ts, utc=True)
                    keys.add((t.strftime("%Y%m%d"), t.strftime("%H")))
    if center is None:
        raise SystemExit(f"no manifests under {MANIFESTS / site}: run scripts/data/build_manifests.py first")
    return keys, center, grid


def build_site(site: str, patch: int, dtype: str, include_excluded: bool = False) -> None:
    keys, center, grid = needed_hours(site)
    if not include_excluded:
        keys -= EXCLUDED_HOURS[site]
    half = patch // 2
    assert patch % 2 == 0 and half <= center[0] <= grid - half and half <= center[1] <= grid - half
    print(f"[{site}] centre={center} | hour files needed: {len(keys)}", flush=True)
    done = skip = miss = 0
    for ymd, hh in sorted(keys):
        t = pd.Timestamp(f"{ymd} {hh}:00:00", tz="UTC")
        out = OUT_ROOT / site / f"P{patch}" / t.strftime("%Y") / t.strftime("%m") / f"{ymd}_{hh}_patch.npz"
        if out.exists():
            skip += 1
            continue
        src = hour_src_path(t)
        if not src.exists():                       # manifests already filter coverage; be safe
            miss += 1
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, patch=crop_hour(src, center, patch, dtype))
        done += 1
    print(f"[{site}] done={done} skipped={skip} missing_source={miss} -> {OUT_ROOT / site / f'P{patch}'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--site", choices=["uniandes", "elpaso"], default=None, help="default: both")
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    ap.add_argument("--include_excluded", action="store_true",
                    help="also crop EXCLUDED_HOURS (changes the data relative to the published runs)")
    args = ap.parse_args()
    for site in ([args.site] if args.site else ["uniandes", "elpaso"]):
        build_site(site, args.patch, args.dtype, args.include_excluded)


if __name__ == "__main__":
    main()
