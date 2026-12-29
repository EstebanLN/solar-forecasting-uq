"""On-disk layout of the project: the one place that knows where data, runs and results live.

Paths resolve from the repository root, so the package must be installed in editable mode
(``pip install -e .``) from a checkout that holds ``data/``.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA = PROJECT_ROOT / "data"
RAW_GROUND = DATA / "raw" / "ground"
GOES_REGION = DATA / "goes16_region"      # NOAA's own chunks around both stations, one HDF5 per day
GOES_SITES = DATA / "goes16_sites"        # windows centred on each station, one npz per day
GOES_INDEX = DATA / "goes16_index"        # source files, times, calibration and checksums, one npz per day
GOES_CHECK = GOES_INDEX / "check.json"     # verdict of scripts/data/check_goes.py
GROUND_ALIGNED = DATA / "ground_aligned"
# Version 3 of the manifests and version 2 of the satellite stores start from images that contain the
# stations. Everything built before 2026-12-28 did not (solar_uq.known_defects, SAT_PLACE).
MANIFESTS = DATA / "datasets" / "manifest_v3"
PATCHES = DATA / "patches_v2"
NEIGHBOR_POOL = DATA / "neighbor_pool_v2"

# A rehearsal (SOLAR_UQ_REHEARSAL=1, scripts/run_grid.py --rehearse) runs any script on a few samples
# and in its own tree, so what it writes can never be taken for a result.
REHEARSAL = os.environ.get("SOLAR_UQ_REHEARSAL") == "1"
RUNS = PROJECT_ROOT / "runs" / ("_rehearsal" if REHEARSAL else "")
RESULTS = PROJECT_ROOT / "results"
FIGURES = RESULTS / "figures"


def manifest_dir(site: str, hours: int) -> Path:
    return MANIFESTS / site / f"h{hours}"


def rehearsal_draw(split: str, manifest):
    """The few samples of a manifest a rehearsal keeps: the same ones for every network and reference."""
    n = 3000 if split == "train" else 1000
    return manifest.sample(min(len(manifest), n), random_state=0).reset_index(drop=True)


def patch_dir(site: str, patch: int = 16) -> Path:
    return PATCHES / site / f"P{patch}"


def ground_parquet(site: str) -> Path:
    return GROUND_ALIGNED / f"ground_10min_utc_{site}.parquet"


def neighbor_pool_dir(site: str) -> Path:
    return NEIGHBOR_POOL / site


def rel(path) -> str:
    """How a summary records a path: relative to the repository root when it lies inside it,
    so a run stays valid on any machine that holds the same tree."""
    p = Path(os.path.abspath(path))
    try:
        return p.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def resolve(recorded) -> Path:
    """A path read back from a summary: relative paths are taken from the repository root."""
    p = Path(recorded)
    return p if p.is_absolute() else PROJECT_ROOT / p
