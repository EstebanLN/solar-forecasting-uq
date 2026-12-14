"""On-disk layout of the project: the one place that knows where data, runs and results live.

Paths resolve from the repository root, so the package must be installed in editable mode
(``pip install -e .``) from a checkout that holds ``data/``.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA = PROJECT_ROOT / "data"
RAW_GROUND = DATA / "raw" / "ground"
GOES_MCMIPF = DATA / "goes16_mcmipf"
GROUND_ALIGNED = DATA / "ground_aligned"
SITE_CENTER_PIX = DATA / "metadata" / "site_center_pix_256.json"
MANIFESTS = DATA / "datasets" / "manifest_v1"
PATCHES = DATA / "patches_v1"
NEIGHBOR_POOL = DATA / "neighbor_pool_v1"

RUNS = PROJECT_ROOT / "runs"
OPTUNA_STORAGE = RUNS / "optuna_storage"
RESULTS = PROJECT_ROOT / "results"
FIGURES = RESULTS / "figures"


def manifest_dir(site: str, hours: int) -> Path:
    return MANIFESTS / site / f"h{hours}"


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
