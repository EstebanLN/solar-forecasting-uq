"""One rule chooses the run that stands for a cell. Every test builds its own runs/ tree."""
import json

import pytest

from solar_uq import paths
from solar_uq.run_select import canonical_run, canonical_runs


@pytest.fixture(autouse=True)
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS", tmp_path)
    return tmp_path


def add(root, stamp, val, *, seed=42, site="elpaso", hours=6, ckpt=True, family="resnet"):
    d = root / family / f"{site}_H{hours * 6}_L24_P16_seed{seed}_{stamp}"
    d.mkdir(parents=True)
    if ckpt:
        (d / "best_model.pt").write_bytes(b"x")
    (d / "summary.json").write_text(json.dumps({
        "site": site, "seed": seed, "hours_ahead": hours,
        "optuna": {"best_params": {}}, "best_model": {"final_val": {"rmse_day": val}}}))
    return d


@pytest.mark.parametrize("vals, kept", [((260.2, 250.3), 1), ((250.3, 260.2), 0), ((111.0, 111.0), 1)])
def test_lowest_validation_error_wins_and_the_newest_breaks_a_tie(runs, vals, kept):
    d = [add(runs, "20270101_000000", vals[0]), add(runs, "20270202_000000", vals[1])]
    assert canonical_run("resnet", "elpaso", 6, 42)["run_dir"] == d[kept]


def test_a_missing_checkpoint_stops_instead_of_using_another_model(runs):
    add(runs, "20270101_000000", 99.0)
    best = add(runs, "20270202_000000", 10.0, ckpt=False)
    with pytest.raises(SystemExit, match="NO_CKPT"):
        canonical_run("resnet", "elpaso", 6, 42)
    assert canonical_run("resnet", "elpaso", 6, 42, need_ckpt=False)["run_dir"] == best


def test_cells_are_not_mixed_and_archived_runs_do_not_count(runs):
    cells = [("elpaso", 6, 42), ("elpaso", 1, 42), ("uniandes", 6, 42), ("elpaso", 6, 1)]
    for i, (site, hours, seed) in enumerate(cells):
        add(runs, f"2027010{i + 1}_000000", 100.0 + i, site=site, hours=hours, seed=seed)
    add(runs, "20270109_000000", 1.0).rename(runs / "resnet" / "_archived")
    found = canonical_runs("resnet")
    assert set(found) == set(cells) and [found[c]["val"] for c in cells] == [100.0, 101.0, 102.0, 103.0]


def test_a_cell_without_runs_stops(runs):
    assert canonical_runs("mlp") == {}
    with pytest.raises(SystemExit, match="NO_RUN"):
        canonical_run("mlp", "elpaso", 6, 42)
