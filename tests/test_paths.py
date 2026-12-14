"""Recorded paths must round-trip: rel() writes them relative to the repository root and
resolve() reads them back on whichever machine holds the tree."""
from pathlib import Path

from solar_uq import paths


def test_paths_inside_the_repository_are_recorded_relative():
    p = paths.manifest_dir("elpaso", 6)
    recorded = paths.rel(p)
    assert recorded == "data/datasets/manifest_v1/elpaso/h6"
    assert paths.resolve(recorded) == p


def test_paths_outside_the_repository_are_kept_as_given():
    outside = Path(paths.PROJECT_ROOT).parent / "elsewhere" / "best_model.pt"
    assert paths.rel(outside) == str(outside)
    assert paths.resolve(str(outside)) == outside
