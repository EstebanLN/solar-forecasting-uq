"""The scheduler launches each stage only on what it needs, and never fills the card."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from solar_uq import paths
from solar_uq.provenance import packages_off_the_lock
from solar_uq.run_select import canonical_run, multiswag_run, sgld_dir, swag_step_file

spec = importlib.util.spec_from_file_location("run_grid", Path(__file__).resolve().parents[1] / "scripts" / "run_grid.py")
grid = sys.modules["run_grid"] = importlib.util.module_from_spec(spec)      # dataclasses look the module up
spec.loader.exec_module(grid)

SEEDS = (1, 7, 42)
STAMP = iter(range(10 ** 6))


@pytest.fixture(autouse=True)
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS", tmp_path)
    return tmp_path


def write(family, name, **summary):
    d = paths.RUNS / family / name
    d.mkdir(parents=True, exist_ok=True)
    stamp = f"2027-01-01T00:00:00+{next(STAMP):06d}"
    (d / "summary.json").write_text(json.dumps(dict(provenance=dict(written_utc=stamp, peak_gpu_mb=1000), **summary)))
    return d


def tune(seed, val=100.0, stamp="20270101_000000", site="uniandes", dropout=0.1):
    d = write("mlp", f"{site}_H36_L24_P16_seed{seed}_{stamp}", arch="mlp", site=site, hours_ahead=6, seed=seed,
              best_model=dict(final_val=dict(rmse_day=val)), optuna=dict(best_params=dict(dropout=dropout)))
    (d / "best_model.pt").touch()
    return d.name


def derived(family, seed, source, name=None, site="uniandes", **extra):
    cell = dict(arch="mlp", site=site, hours_ahead=6, source_runs=source, **extra)
    return write(family, name or f"{site}_{seed}_{next(STAMP)}", **(cell if seed is None else dict(cell, seed=seed))).name


def pending(stage, arms=()):
    jobs = grid.build_jobs(["mlp"], [stage], ["uniandes"], [6], SEEDS, list(arms))
    return [j.name for j in jobs if not j.done() and j.ready()], jobs


def test_a_stage_waits_for_the_one_before():
    assert len(pending("tune")[0]) == 3 and pending("variance")[0] == [] and pending("ensemble")[0] == []
    names = {s: tune(s) for s in SEEDS}
    assert pending("tune")[0] == [] and len(pending("variance")[0]) == 3 and len(pending("ensemble")[0]) == 1
    assert pending("combined")[0] == []
    heads = {str(s): derived("mlp_variance", s, {s: names[s]}) for s in SEEDS}
    assert pending("variance")[0] == [] and len(pending("combined")[0]) == 1
    derived("mlp_combined_uq", None, names, variance_runs=heads)
    assert pending("combined")[0] == []


def test_a_better_model_brings_its_derived_runs_back():
    names = {s: tune(s) for s in SEEDS}
    for s in SEEDS:
        derived("mlp_variance", s, {s: names[s]})
    derived("mlp_deep_ensemble", None, names)
    assert pending("variance")[0] == [] and pending("ensemble")[0] == []
    tune(7, val=90.0, stamp="20270102_000000")
    assert pending("variance")[0] == ["variance_mlp_uniandes_h6_s7"] and len(pending("ensemble")[0]) == 1


def test_no_dropout_no_band():
    tune(1, dropout=0.0), tune(7)
    assert pending("dropout")[0] == ["dropout_mlp_uniandes_h6_s7"]


def test_swag_goes_from_the_search_to_the_mixture():
    names = {(site, s): tune(s, site=site) for s in SEEDS for site in ("uniandes", "elpaso")}

    def fit(site, seed, lr):
        return derived("mlp_swag", seed, {seed: names[site, seed]}, site=site, protocol=dict(swa_lr=lr))

    search = pending("swag")[0]
    assert len(search) == 2 * len(grid.LRS) and all("_s42_lr" in n for n in search)
    kept = {(site, lr): fit(site, 42, lr) for site in ("uniandes", "elpaso") for lr in grid.LRS}
    assert pending("swag")[0] == []                          # the choice adds sigma_a, so it waits for the variance networks
    heads = {site: derived("mlp_variance", 42, {42: names[site, 42]}, site=site) for site in ("uniandes", "elpaso")}
    assert pending("swag")[0] == ["swag_mlp_h6_select"]
    swag_step_file("mlp", 6).write_text(json.dumps(dict(swa_lr=1e-3)))
    assert pending("swag")[0] == ["swag_mlp_h6_select"]      # chosen before sigma_a took part: chosen again
    swag_step_file("mlp", 6).write_text(json.dumps(dict(swa_lr=1e-3, seed=42, variance_runs=heads)))
    assert pending("swag")[0] == ["swag_mlp_uniandes_h6_s1", "swag_mlp_uniandes_h6_s7"]
    members = {"42": kept["uniandes", 1e-3], **{str(s): fit("uniandes", s, 1e-3) for s in (1, 7)}}
    assert pending("swag")[0] == ["swag_mlp_uniandes_h6_multi"]
    derived("mlp_swag", None, {s: names["uniandes", s] for s in SEEDS}, name="multi_uniandes_h6_M3", swag_runs=members,
            protocol=dict(swa_lr=1e-3))
    assert pending("swag")[0] == []
    assert multiswag_run("mlp", "uniandes", 6) is not None
    derived("mlp_variance", 42, {42: names["elpaso", 42]}, site="elpaso")                  # another sigma_a, another choice
    assert pending("swag")[0] == ["swag_mlp_h6_select"] and multiswag_run("mlp", "uniandes", 6) is None


def test_sgld_chains_then_diagnosis():
    names = {s: tune(s) for s in SEEDS}
    ready, _ = pending("sgld", ["lora_r8", "ticket_r10"])
    assert len(ready) == 3 * grid.N_CHAINS and all("lora_r8_c" in n for n in ready)      # no ticket yet
    d = sgld_dir(canonical_run("mlp", "uniandes", 6, 1), "mlp", "lora_r8")
    d.mkdir(parents=True)
    for i in range(grid.N_CHAINS):
        np.savez(d / f"chain_{i}.npz", complete=np.array([i < 3]))
    ready, _ = pending("sgld", ["lora_r8"])
    assert "sgld_mlp_uniandes_h6_s1_lora_r8_c3" in ready and "sgld_mlp_uniandes_h6_s1_lora_r8_c0" not in ready
    assert not any("combine" in n for n in ready)
    np.savez(d / "chain_3.npz", complete=np.array([True]))
    assert "sgld_mlp_uniandes_h6_s1_lora_r8_combine" in pending("sgld", ["lora_r8"])[0]
    write("mlp_sgld", d.name, arch="mlp", site="uniandes", hours_ahead=6, seed=1, arm="lora_r8", source_runs={1: names[1]})
    assert not any("_s1_" in n for n in pending("sgld", ["lora_r8"])[0])


def _admit(monkeypatch, card, ram=60.0, active=(), **options):
    started = []

    def launch(job, on_cpu):
        started.append((job.name, on_cpu))
        job.process, job.started = SimpleNamespace(pid=1000 + len(started)), 0.0

    monkeypatch.setattr(grid, "card", lambda: card)
    monkeypatch.setattr(grid, "available_ram_gb", lambda: ram)
    monkeypatch.setattr(grid, "launch", launch)
    jobs = grid.build_jobs(["resnet"], ["tune"], ["uniandes"], [6], SEEDS, [])
    active = list(active)
    a = argparse.Namespace(**dict(dict(gpu_jobs=4, cpu_jobs=0), **options))
    grid.admit(jobs, active, a)
    return started, jobs, active


def test_reservations_fit_the_card_and_the_memory(monkeypatch):
    assert len(_admit(monkeypatch, (12000, 200, {}))[0]) == 2            # 5000 MB each until one is measured
    assert len(_admit(monkeypatch, (12000, 7000, {}))[0]) == 0           # somebody else holds the card
    assert len(_admit(monkeypatch, (24000, 200, {}), gpu_jobs=1)[0]) == 1
    assert len(_admit(monkeypatch, (24000, 200, {}), ram=10.0)[0]) == 1  # 3 GB stay free
    started, jobs, active = _admit(monkeypatch, (12000, 200, {}))
    grid.admit(jobs[2:], active, argparse.Namespace(gpu_jobs=4, cpu_jobs=0))
    assert len(active) == 2                                              # the running ones keep their reservation


def test_a_measured_peak_replaces_the_default(monkeypatch):
    write("resnet", "elpaso_H36_L24_P16_seed1_20270101_000000", arch="resnet", site="elpaso", hours_ahead=6, seed=1,
          best_model=dict(final_val=dict(rmse_day=1.0)), optuna=dict(best_params={}))
    assert grid.peak_mb("resnet", 5000) == 1100 + grid.CUDA_CONTEXT_MB
    assert len(_admit(monkeypatch, (12000, 200, {}))[0]) == 3


def test_models_in_memory_can_run_on_the_cpu(monkeypatch):
    monkeypatch.setattr(grid, "launch", lambda job, on_cpu: setattr(job, "process", SimpleNamespace(pid=1)))
    monkeypatch.setattr(grid, "card", lambda: (12000, 200, {}))
    monkeypatch.setattr(grid, "available_ram_gb", lambda: 100.0)
    jobs, active = grid.build_jobs(["mlp"], ["tune"], ["uniandes"], [1, 6], SEEDS, []), []
    grid.admit(jobs, active, argparse.Namespace(gpu_jobs=4, cpu_jobs=2))
    assert len(active) == 2 and not any(j.reserve_mb for j in active)


def test_a_quiet_process_is_killed(tmp_path, monkeypatch):
    import os
    import subprocess
    import time
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    job = grid.Job("tune", "hung", "mlp", "mlp", [], lambda: False)
    log = grid.log_file(job)
    log.parent.mkdir(parents=True)
    log.touch()
    job.process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    job.started = time.time() - 10 * 3600
    grid.kill_if_stalled(job)
    assert job.process.poll() is None                                  # it wrote a moment ago
    os.utime(log, (job.started, job.started))
    grid.kill_if_stalled(job)
    assert job.process.poll() is not None


def test_only_committed_code_makes_results(monkeypatch):
    monkeypatch.setattr(paths, "REHEARSAL", False)
    monkeypatch.setattr(grid, "code_version", lambda: ("abc", " M scripts/run_grid.py"))
    with pytest.raises(SystemExit, match="uncommitted"):
        grid.run([], argparse.Namespace())


def test_the_grid_only_runs_in_the_frozen_environment(tmp_path):
    lock = tmp_path / "lock.txt"
    lock.write_text(f"# comment\nnumpy=={np.__version__}\npandas==0.0.1\nnot-a-package==1.0\n")
    off = packages_off_the_lock(lock)
    assert len(off) == 2 and off[0].startswith("pandas") and "missing" in off[1]


def test_the_contrasts_are_only_tuned():
    jobs = grid.build_jobs(["graphsage_fixed", "surface_mlp", "graphsage"], ["tune", "variance", "swag"], ["elpaso"], [1], SEEDS, [])
    assert {j.stage for j in jobs if j.arch in ("graphsage_fixed", "surface_mlp")} == {"tune"}
