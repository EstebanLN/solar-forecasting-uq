#!/usr/bin/env python
"""Run the experiment grid on one machine: what is missing, in the right order, without filling the card.

    python scripts/run_grid.py --archs mlp fusion_resnet --stages tune variance combined
    python scripts/run_grid.py --archs mlp --stages sgld --arms lora_r8 --seeds 42
    python scripts/run_grid.py --status            # what is done and what is left, then exit
    python scripts/run_grid.py --rehearse          # every stage on a few samples, in runs/_rehearsal/

There is no queue file. What is done is read from runs/ before every launch, and a job starts only when
what it needs exists on this machine and comes from the canonical tuned runs (solar_uq.run_select). So a
stopped grid continues by running the same command, and a model tuned again brings its derived runs back.

Stages, in the order in which they are launched:
    tune       search and retraining of every cell (architecture, site, horizon, seed)
    variance   variance network of every cell
    ensemble   deep ensemble of the three seeds
    combined   ensemble and variance networks in one band
    dropout    Monte Carlo dropout of the cells tuned to a non-zero rate
    swag       step search at one seed, choice of the step, the other seeds, MultiSWAG
    lottery    iterative magnitude pruning of every cell
    sgld       four chains per arm of SGLD_ARMS, then their diagnosis; only the arms given with --arms

A job reserves the memory that finished jobs of its kind needed, and a job that fails is tried again with
a larger reservation, three times at most. A job whose log stays quiet for hours is hung: it is killed and
counts as failed. The grid only runs committed code and stops launching if the code changes under it, so
no two runs of a grid come from different versions. Models that read their data from memory run on the CPU with
--cpu_jobs. `touch logs/STOP_QUEUES` ends the grid once the running jobs finish. Run one grid per
machine, each with its own architectures: every stage of an architecture needs the checkpoints of the
first one. The fixed-graph GraphSAGE and the surface-only MLP are contrasts of the point forecasts and are
only tuned. The installed packages must be those of docker/requirements.lock.txt, so that two machines run
the same software.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Callable

if "--rehearse" in sys.argv:              # before solar_uq.paths is imported, and for every job
    os.environ["SOLAR_UQ_REHEARSAL"] = "1"

import numpy as np  # noqa: E402

from solar_uq import paths, zoo  # noqa: E402
from solar_uq.provenance import code_version  # noqa: E402
from solar_uq.run_select import (  # noqa: E402
    HOURS, REPORT_SEEDS, SITES, canonical_runs, derived_runs, read_summary, sgld_dir, swag_runs, swag_step_file,
    variance_run,
)
from solar_uq.swag import LRS, SEARCH_SEED  # noqa: E402

STAGES = ("tune", "variance", "ensemble", "combined", "dropout", "swag", "lottery", "sgld")
POINT_ARCHS = ("graphsage_fixed", "surface_mlp")     # each is the contrast of another network: point forecasts only
LOTTERY_ROUNDS = 10
N_CHAINS = 4
SGLD_ARMS = {
    "dense": [],
    f"ticket_r{LOTTERY_ROUNDS}": ["--ticket_round", str(LOTTERY_ROUNDS)],
    "lora_r8": ["--lora_rank", "8"],
    "lora_r8_psgld": ["--lora_rank", "8", "--precond", "--sgld_lr", "1e-3", "--sgld_lr_final", "2e-4",
                      "--map_start_epochs", "300", "--hold_lr_after_burn_in", "--epochs", "10000"],
}
REHEARSAL_OPTIONS = {
    "tune": ["--n_trials", "2", "--refit_draws", "1"], "variance": ["--epochs", "2"], "dropout": ["--n_passes", "2"],
    "swag": ["--swa_epochs", "3", "--rank", "3", "--n_samples", "2"], "lottery": ["--epochs", "1", "--collapse_loss", "10"],
    "sgld": ["--epochs", "12", "--burn_in", "4", "--val_every", "2", "--n_monitor", "16", "--save_predictions", "2",
             "--ckpt_every", "5"],
}
OUT_OF_MEMORY = 75                        # exit code of tune.py when other jobs held the memory
MAX_ATTEMPTS = 3
STALLED_HOURS = 3                         # every job writes to its log far more often; one that does not is hung
CUDA_CONTEXT_MB = 500                     # held by a process outside of what PyTorch reserves
RAM_GB = {True: 3.0, False: 6.0}          # a job at its largest: data in memory, or read by loader workers


@dataclass(eq=False)
class Job:
    stage: str
    name: str
    arch: str
    family: str
    cmd: list[str]
    done: Callable[[], bool]
    ready: Callable[[], bool] = lambda: True
    light: bool = False                   # reads files only: no card, little memory
    attempts: int = 0
    needs_mb: int = 0                     # learned from a failed attempt
    reserve_mb: int = 0                   # while it runs on the card
    process: subprocess.Popen | None = None
    started: float = 0.0


# ---------------------------------------------------------------------------
# The grid
# ---------------------------------------------------------------------------

def chain_complete(f: Path) -> bool:
    return f.is_file() and bool(np.load(f)["complete"][0])


def build_jobs(archs, stages, sites, hours, seeds, arms) -> list[Job]:
    jobs = []

    def job(stage, name, arch, family, script, cell, done, ready=lambda: True, light=False):
        extra = REHEARSAL_OPTIONS.get(stage, []) if paths.REHEARSAL and not light else []
        jobs.append(Job(stage, name, arch, family, [sys.executable, "-u", f"scripts/{script}", "--arch", arch, *cell, *extra],
                        done, ready, light))

    for stage in (s for s in STAGES if s in stages):
        for arch in (a for a in archs if stage == "tune" or a not in POINT_ARCHS):
            for h in hours:
                if stage == "swag":
                    _swag_jobs(job, arch, h, sites, seeds)
                    continue
                for site in sites:
                    cell = ["--site", site, "--hours_ahead", str(h)]
                    tag = f"{arch}_{site}_h{h}"
                    if stage in ("ensemble", "combined"):
                        _cell_band_job(job, stage, arch, site, h, cell, tag)
                        continue
                    for seed in (SEARCH_SEED,) if stage == "sgld" and paths.REHEARSAL else seeds:
                        _seed_jobs(job, stage, arch, site, h, seed, [*cell, "--seed", str(seed)], f"{tag}_s{seed}", arms)
    return jobs


def _tuned(arch, site, h, seed) -> dict | None:
    """The canonical run of a cell when its checkpoint is on this machine."""
    run = canonical_runs(arch).get((site, h, seed))
    return run if run is not None and run["ckpt"] is not None else None


def _seed_jobs(job, stage, arch, site, h, seed, cell, tag, arms) -> None:
    def tuned():
        return _tuned(arch, site, h, seed)

    if stage == "tune":
        job(stage, f"tune_{tag}", arch, arch, "tuning/tune.py", cell,
            done=lambda: (site, h, seed) in canonical_runs(arch))
    elif stage == "variance":
        job(stage, f"variance_{tag}", arch, f"{arch}_variance", "uq/variance_net.py", cell,
            done=lambda: variance_run(arch, site, h, seed) is not None, ready=lambda: tuned() is not None)
    elif stage == "dropout":
        family = f"{arch}_mc_dropout"
        job(stage, f"dropout_{tag}", arch, family, "uq/mc_dropout.py", cell,
            done=lambda: bool(derived_runs(family, site, h, seed))
            or (tuned() is not None and zoo.tuned_dropout(tuned()["best_params"]) == 0),
            ready=lambda: tuned() is not None)
    elif stage == "lottery":
        job(stage, f"lottery_{tag}", arch, f"{arch}_lottery", "uq/lottery_ticket.py", [*cell, "--resume"],
            done=lambda: _ticket(arch, site, h, seed), ready=lambda: tuned() is not None)
    elif stage == "sgld":
        for arm in arms:
            options = [*cell, "--arm", arm, *SGLD_ARMS[arm]]
            if paths.REHEARSAL and "--map_start_epochs" in options:
                options += ["--map_start_epochs", "2"]

            def chain_file(i, arm=arm):
                return sgld_dir(tuned(), arch, arm) / f"chain_{i}.npz"

            for i in range(N_CHAINS):
                job(stage, f"sgld_{tag}_{arm}_c{i}", arch, f"{arch}_sgld", "uq/sgld_multichain.py",
                    [*options, "--chain", str(i)],
                    done=lambda i=i, f=chain_file: tuned() is not None and chain_complete(f(i)),
                    ready=lambda arm=arm: tuned() is not None and ("ticket" not in arm or _ticket(arch, site, h, seed)))
            job(stage, f"sgld_{tag}_{arm}_combine", arch, f"{arch}_sgld", "uq/sgld_multichain.py",
                [*options, "--combine"], light=True,
                done=lambda arm=arm: any(r["arm"] == arm for r in derived_runs(f"{arch}_sgld", site, h, seed)),
                ready=lambda f=chain_file: tuned() is not None and all(chain_complete(f(i)) for i in range(N_CHAINS)))


def _ticket(arch, site, h, seed) -> bool:
    return any(len(r["rounds"]) > LOTTERY_ROUNDS for r in derived_runs(f"{arch}_lottery", site, h, seed))


def _cell_band_job(job, stage, arch, site, h, cell, tag) -> None:
    family = f"{arch}_deep_ensemble" if stage == "ensemble" else f"{arch}_combined_uq"

    def variance_names():
        runs = {str(s): variance_run(arch, site, h, s) for s in REPORT_SEEDS}
        return None if None in runs.values() else {s: r["run_dir"].name for s, r in runs.items()}

    if stage == "ensemble":
        job(stage, f"ensemble_{tag}", arch, family, "uq/deep_ensemble.py", cell,
            done=lambda: bool(derived_runs(family, site, h)),
            ready=lambda: all(_tuned(arch, site, h, s) for s in REPORT_SEEDS))
    else:
        job(stage, f"combined_{tag}", arch, family, "uq/combined_uq.py", cell,
            done=lambda: any(r["variance_runs"] == variance_names() for r in derived_runs(family, site, h)),
            ready=lambda: all(_tuned(arch, site, h, s) for s in REPORT_SEEDS) and variance_names() is not None)


def _swag_jobs(job, arch, h, sites, seeds) -> None:
    family, script = f"{arch}_swag", "uq/swag.py"

    def step():
        f = swag_step_file(arch, h)
        return read_summary(f)["swa_lr"] if f.is_file() else None

    for lr in LRS:
        for site in SITES:                # the choice averages both sites, whichever are asked for
            job("swag", f"swag_{arch}_{site}_h{h}_s{SEARCH_SEED}_lr{lr:g}", arch, family, script,
                ["--site", site, "--hours_ahead", str(h), "--seed", str(SEARCH_SEED), "--swa_lr", f"{lr:g}"],
                done=lambda site=site, lr=lr: bool(swag_runs(arch, site, h, SEARCH_SEED, lr)),
                ready=lambda site=site: _tuned(arch, site, h, SEARCH_SEED) is not None)
    job("swag", f"swag_{arch}_h{h}_select", arch, family, script, ["--hours_ahead", str(h), "--select"], light=True,
        done=lambda: step() is not None,
        ready=lambda: all(swag_runs(arch, site, h, SEARCH_SEED, lr) for site in SITES for lr in LRS))
    for site in sites:
        cell = ["--site", site, "--hours_ahead", str(h)]
        for seed in (s for s in seeds if s != SEARCH_SEED):
            job("swag", f"swag_{arch}_{site}_h{h}_s{seed}", arch, family, script, [*cell, "--seed", str(seed)],
                done=lambda site=site, seed=seed: step() is not None and bool(swag_runs(arch, site, h, seed, step())),
                ready=lambda site=site, seed=seed: step() is not None and _tuned(arch, site, h, seed) is not None)

        def members(site=site):
            runs = {str(s): swag_runs(arch, site, h, s, step()) for s in REPORT_SEEDS} if step() is not None else {}
            return {s: r[-1]["run_dir"].name for s, r in runs.items()} if runs and all(runs.values()) else None

        job("swag", f"swag_{arch}_{site}_h{h}_multi", arch, family, script, [*cell, "--multi"], light=True,
            done=lambda site=site, m=members: any(r["swag_runs"] == m() for r in derived_runs(family, site, h)),
            ready=lambda m=members: m() is not None)


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

def peak_mb(family: str, default: int) -> int:
    """Largest peak that finished jobs of this kind recorded, plus slack and the CUDA context."""
    peaks = [read_summary(f)["provenance"].get("peak_gpu_mb") or 0 for f in (paths.RUNS / family).glob("[!_]*/summary.json")]
    return int(max(peaks) * 1.1) + CUDA_CONTEXT_MB if any(peaks) else default


def _smi(query: str) -> list[list[int]]:
    out = subprocess.run(["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"], capture_output=True,
                         text=True, check=True)
    return [[int(v) for v in line.split(",")] for line in out.stdout.splitlines() if line.strip()]


def card() -> tuple[int, int, dict[int, int]]:
    """Total memory, memory in use and what each process holds (MB)."""
    return *_smi("gpu=memory.total,memory.used")[0], dict(_smi("compute-apps=pid,used_memory"))


def available_ram_gb() -> float:
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable")) / 2 ** 20


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------

def say(text: str) -> None:
    print(f"{datetime.now():%F %T}  {text}", flush=True)


def log_file(job: Job) -> Path:
    return paths.PROJECT_ROOT / "logs" / ("rehearsal" if paths.REHEARSAL else "grid") / f"{job.name}.log"


def kill_if_stalled(job: Job) -> None:
    """A hung PyTorch process never fails: it stays alive with the card idle, once for 30 hours."""
    quiet = time.time() - max(job.started, log_file(job).stat().st_mtime)
    if quiet > STALLED_HOURS * 3600:
        say(f"STALL {job.name}: nothing in its log for {quiet / 3600:.1f} h, killed")
        job.process.kill()                # its loader workers leave when they lose their parent
        job.process.wait()


def launch(job: Job, on_cpu: bool) -> None:
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    if on_cpu:
        env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    log = log_file(job)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        job.process = subprocess.Popen(job.cmd, cwd=paths.PROJECT_ROOT, env=env, stdout=f, stderr=subprocess.STDOUT,
                                       close_fds=False)
    job.started = time.time()
    say(f"start {job.name}" + (" (cpu)" if on_cpu else f" ({job.reserve_mb} MB)" if job.reserve_mb else ""))


def collect(job: Job) -> None:
    """Account for a finished process."""
    rc, took = job.process.returncode, (time.time() - job.started) / 60
    if job.done():
        say(f"done  {job.name} in {took:.0f} min")
        return
    job.needs_mb, job.reserve_mb = int(job.reserve_mb * 1.5), 0
    if rc != OUT_OF_MEMORY:
        job.attempts += 1
    say(f"FAIL  {job.name} rc={rc} after {took:.0f} min, attempt {job.attempts} of {MAX_ATTEMPTS}: see its log")


def packages_off_the_lock(lock: Path) -> list[str]:
    """Packages installed here in another version than the lock file, or not installed."""
    off = []
    for name, want in (line.split("==") for line in lock.read_text().splitlines() if "==" in line):
        try:
            have = version(name)
        except PackageNotFoundError:
            have = "missing"
        if have != want:
            off.append(f"{name} {have}, not {want}")
    return off


def run(jobs: list[Job], a) -> None:
    import fcntl
    commit, changed = code_version()
    if changed and not paths.REHEARSAL:
        raise SystemExit(f"there is uncommitted code: results must name the commit that made them\n{changed}")
    if off := packages_off_the_lock(paths.PROJECT_ROOT / "docker" / "requirements.lock.txt"):
        raise SystemExit("this is not the environment of docker/requirements.lock.txt:\n" + "\n".join(off))
    logs = paths.PROJECT_ROOT / "logs"
    logs.mkdir(exist_ok=True)
    lock = open(logs / "grid.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("another grid is running on this machine, or jobs that one left behind when it was killed")
    os.set_inheritable(lock.fileno(), True)     # the jobs hold the lock too: if the grid is killed, no copy of them starts
    stop, t0, active, frozen = logs / "STOP_QUEUES", time.time(), [], True
    try:
        while True:
            for job in [j for j in active if j.process.poll() is not None]:
                active.remove(job)
                collect(job)
            for job in active:
                kill_if_stalled(job)
            if frozen and not paths.REHEARSAL and code_version() != (commit, changed):
                frozen = False
                say("the code changed: no new jobs; run the same command again when the running ones finish")
            stopping = not frozen or (stop.is_file() and stop.stat().st_mtime >= t0)
            left = [j for j in jobs if j not in active and j.attempts < MAX_ATTEMPTS and not j.done()]
            if not active and (stopping or not any(j.ready() for j in left)):
                break
            if not stopping:
                admit([j for j in left if j.ready()], active, a)
            time.sleep(5 if paths.REHEARSAL else 30)
    finally:
        for job in active:
            job.process.terminate()
    failed = [j.name for j in jobs if j.attempts >= MAX_ATTEMPTS]
    blocked = [j.name for j in jobs if j.attempts < MAX_ATTEMPTS and not j.done()]
    say("stopped before the end" if stopping else "nothing left to launch")
    say(f"failed: {', '.join(failed) or 'none'} | waiting for something missing: {len(blocked)}")
    raise SystemExit(1 if failed else 0)


def admit(ready: list[Job], active: list[Job], a) -> None:
    """Start what fits, in order. A GPU job that does not fit stops the ones behind it from overtaking it."""
    total, used, holds = card()
    ours = {j: max(j.reserve_mb, holds.get(j.process.pid, 0)) for j in active if j.reserve_mb}
    others = max(0, used - sum(holds.get(j.process.pid, 0) for j in active))
    free = total - 300 - others - sum(ours.values())
    # A young process has not taken its memory yet.
    ram = available_ram_gb() - sum(RAM_GB[j.arch in zoo.IN_MEMORY] for j in active if time.time() - j.started < 300) - 3
    on_gpu, on_cpu = len(ours), sum(not j.reserve_mb and not j.light for j in active)
    card_open = True
    for job in ready:
        small = job.arch in zoo.IN_MEMORY
        if job.light:
            launch(job, on_cpu=True)
        elif ram < RAM_GB[small]:
            return
        elif small and a.cpu_jobs:
            if on_cpu >= a.cpu_jobs:
                continue
            launch(job, on_cpu=True)
            on_cpu += 1
        elif card_open:
            need = min(max(job.needs_mb, peak_mb(job.family, 1500 if small else 5000)), total - 300)
            if on_gpu >= a.gpu_jobs or need > free:
                card_open = False
                continue
            job.reserve_mb = need
            launch(job, on_cpu=False)
            free -= job.reserve_mb
            on_gpu += 1
        else:
            continue
        ram -= 0 if job.light else RAM_GB[small]
        active.append(job)


def show_status(jobs: list[Job]) -> None:
    done, total = Counter(), Counter()
    for j in jobs:
        total[j.stage, j.arch] += 1
        done[j.stage, j.arch] += j.done()
    archs = list(dict.fromkeys(j.arch for j in jobs))
    stages = list(dict.fromkeys(j.stage for j in jobs))
    print(" " * 18 + "".join(f"{s:>11s}" for s in stages))
    for arch in archs:
        print(f"{arch:18s}" + "".join(f"{done[s, arch]:>7d}/{total[s, arch]:<3d}" for s in stages))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--archs", nargs="+", choices=list(zoo.ARCHS), default=list(zoo.ARCHS))
    p.add_argument("--stages", nargs="+", choices=STAGES, default=None, help="default: all but sgld")
    p.add_argument("--sites", nargs="+", choices=SITES, default=list(SITES))
    p.add_argument("--hours", nargs="+", type=int, choices=HOURS, default=list(HOURS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(REPORT_SEEDS))
    p.add_argument("--arms", nargs="+", choices=list(SGLD_ARMS), default=[])
    p.add_argument("--gpu_jobs", type=int, default=4, help="most jobs on the card at once")
    p.add_argument("--cpu_jobs", type=int, default=0,
                   help="run the models whose data are held in memory on the CPU, this many at once (0 = on the card)")
    p.add_argument("--status", action="store_true")
    p.add_argument("--rehearse", action="store_true",
                   help="every stage and arm at 6 h, on a few samples, in runs/_rehearsal/")
    a = p.parse_args()
    if a.rehearse:
        a.arms, a.hours = list(SGLD_ARMS), [6]
    a.stages = a.stages or [s for s in STAGES if s != "sgld" or a.rehearse]
    if "sgld" in a.stages and not a.arms:
        p.error("the sgld stage needs --arms")
    jobs = build_jobs(a.archs, a.stages, a.sites, a.hours, a.seeds, a.arms)
    if a.status:
        return show_status(jobs)
    say(f"{sum(not j.done() for j in jobs)} of {len(jobs)} jobs left | {' '.join(a.archs)} | {' '.join(a.stages)}")
    run(jobs, a)


if __name__ == "__main__":
    main()
