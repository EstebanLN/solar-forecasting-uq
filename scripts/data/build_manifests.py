"""Build the supervised samples of each site and horizon: which forecast origins every model sees.

A sample is kept only if, over its whole history, every image exists and is complete
(data/patches_v2, frames_valid.npy) and every GHI value was measured (solar_uq.clearsky), and the
GHI of its target was measured too. The rule is the same at both sites and in the three splits, and
no other place drops samples.

It refuses to run unless scripts/data/check_goes.py has confirmed, on all the days, that the images
contain the stations and carry the right time.

Output: data/datasets/manifest_v3/<site>/h<hours>/
        manifest_<split>.parquet   site, t_label (origin), t_target, y, history_ts (ISO, UTC)
        dataset_meta.json          includes the mean and std of each band over the training images

Usage (from repo root):
    .venv/bin/python scripts/data/build_manifests.py
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from solar_uq import goes, paths
from solar_uq.clearsky import STATIONS, unmeasured_reasons
from solar_uq.data import FrameStore, parse_history
from solar_uq.ground import STEP, STEP_MINUTES, ground_record
from solar_uq.metrics import DAY_GHI

HISTORY_HOURS = 4
L = HISTORY_HOURS * 60 // STEP_MINUTES

SPLITS = {                   # UTC dates; the end date is not included
    "uniandes": {
        "train": ("2023-09-01", "2024-09-30"),
        "val":   ("2024-10-01", "2024-12-31"),
        "test":  ("2025-01-01", "2025-03-28"),
    },
    "elpaso": {
        "train": ("2022-03-01", "2023-06-30"),
        "val":   ("2023-07-01", "2023-10-31"),
        "test":  ("2023-11-01", "2024-03-07"),
    },
}


def require_checked_images(site: str) -> None:
    """Stop unless the images of the site passed check_goes.py with no day left out."""
    if not paths.GOES_CHECK.exists():
        raise SystemExit("the images have not been checked: run scripts/data/check_goes.py")
    verdict = json.loads(paths.GOES_CHECK.read_text())[site]
    if not verdict["pass"] or (verdict["days"] != verdict["days_expected"] and not paths.REHEARSAL):
        raise SystemExit(f"{site}: check_goes.py did not pass on all days: {verdict}")


def origins(measured: pd.Series, imaged: pd.Series) -> pd.Series:
    """True at t if the L steps ending at t are measured and have an image. Regular 10-min index."""
    return (measured & imaged).astype(int).rolling(L).sum() == L


def build_manifest(site: str, ghi: pd.Series, measured: pd.Series, imaged: pd.Series, H: int) -> pd.DataFrame:
    """Samples of one split, for targets H steps ahead; history and target both lie in the split."""
    target_ok = measured.shift(-H, fill_value=False)
    t = ghi.index[origins(measured, imaged) & target_ok]
    iso = np.array([ts.isoformat() for ts in ghi.index])
    last = ghi.index.get_indexer(t)
    return pd.DataFrame({
        "site": site,
        "t_label": t,
        "t_target": t + H * STEP,
        "y": ghi.to_numpy(float)[last + H],
        "history_ts": [iso[i - L + 1:i + 1].tolist() for i in last],
    })


def build(site: str, horizons: list[int], patch: int) -> None:
    require_checked_images(site)
    record = ground_record(site)
    ghi, measured = record["ghi"], record["measured"]
    store = FrameStore(paths.patch_dir(site, patch))
    imaged = pd.Series(ghi.index.isin(store.timestamps()), ghi.index)
    row, col = goes.site_pixel(site)
    print(f"[{site}] {len(ghi):,} steps, {int((~imaged).sum()):,} without a complete image, "
          f"{int((~measured).sum()):,} without a measured GHI "
          f"({unmeasured_reasons(ghi, record['clear_sky']).sum().to_dict()})")

    bands = {}

    for split, (start, end) in SPLITS[site].items():
        part = (ghi.index >= pd.Timestamp(start, tz="UTC")) & (ghi.index < pd.Timestamp(end, tz="UTC"))
        for hours in horizons:
            H = hours * 60 // STEP_MINUTES
            man = build_manifest(site, ghi[part], measured[part], imaged[part], H)
            out = paths.manifest_dir(site, hours)
            out.mkdir(parents=True, exist_ok=True)
            if split == "train":           # every image the training histories use, counted once
                used = pd.to_datetime(sorted({ts for h in man["history_ts"] for ts in parse_history(h)}), utc=True)
                bands[hours] = store.band_stats(np.array([store.frame_of(t) for t in used]))
            man.to_parquet(out / f"manifest_{split}.parquet", index=False)
            (out / "dataset_meta.json").write_text(json.dumps({
                "site": site,
                "freq_min": STEP_MINUTES,
                "horizon_steps": H,
                "horizon_hours": hours,
                "history_steps": L,
                "history_hours": HISTORY_HOURS,
                "satellite": "GOES-16 ABI-L2-MCMIPF, 2 km, full-disk fixed grid",
                "site_pixel": {"row": row, "col": col},
                "splits": SPLITS[site],
                "bands": bands[hours],
            }, indent=2) + "\n")
            print(f"  {split:5s} h{hours}: {len(man):,} samples ({int((man.y >= DAY_GHI).sum()):,} daytime)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sites", nargs="+", default=list(STATIONS), choices=list(STATIONS))
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 3, 6], help="hours")
    ap.add_argument("--patch", type=int, default=16, help="patch store whose valid images are used")
    args = ap.parse_args()
    for site in args.sites:
        build(site, args.horizons, args.patch)


if __name__ == "__main__":
    main()
