"""Which code produced a run: every summary.json stores the block returned by ``provenance()``.

The commit is read when this module is imported, i.e. when the process loads its code. A run
that takes days must not record the commit a later ``git pull`` left in the working tree.
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from solar_uq import paths

LOCK = paths.PROJECT_ROOT / "docker" / "requirements.lock.txt"


def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=paths.PROJECT_ROOT, capture_output=True, text=True)
    except FileNotFoundError:      # the Docker image has no git
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def code_version() -> tuple[str | None, str | None]:
    """(commit, files of src/ and scripts/ that differ from it) in the working tree right now."""
    return _git("rev-parse", "HEAD"), _git("status", "--porcelain", "--", "src", "scripts")


_COMMIT, _CHANGED = code_version()


_STARTED = datetime.now(timezone.utc)


def packages_off_the_lock(lock: Path = LOCK) -> list[str]:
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


def _peak_gpu_mb() -> int | None:
    """Largest amount of GPU memory this process has held: what the scheduler reserves for the next job like it."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return None
    return torch.cuda.max_memory_reserved() // 2 ** 20


def save_json(f: Path, content: dict) -> None:
    """Write a summary in one step. Its presence means that the run is finished, and the scheduler and other
    jobs read it at any moment, so it must never exist half written; scripts save it after everything else."""
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(json.dumps(content, indent=2), encoding="utf-8")
    tmp.replace(f)


def provenance() -> dict:
    torch = sys.modules.get("torch")
    return {
        "git_commit": _COMMIT,
        "uncommitted_code": None if _CHANGED is None else bool(_CHANGED),
        "rehearsal": paths.REHEARSAL,
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_s": round((datetime.now(timezone.utc) - _STARTED).total_seconds()),
        "peak_gpu_mb": _peak_gpu_mb(),
        "torch": torch and str(torch.__version__),
        "command": [paths.rel(a) if a.startswith(str(paths.PROJECT_ROOT)) else a for a in sys.argv],
    }
