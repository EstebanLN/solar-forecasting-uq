"""Which code produced a run: every summary.json stores the block returned by ``provenance()``.

The commit is read when this module is imported, i.e. when the process loads its code. A run
that takes days must not record the commit a later ``git pull`` left in the working tree.
"""
from __future__ import annotations

import subprocess
import sys

from . import paths


def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=paths.PROJECT_ROOT, capture_output=True, text=True)
    except FileNotFoundError:      # the Docker image has no git
        return None
    return r.stdout.strip() if r.returncode == 0 else None


_COMMIT = _git("rev-parse", "HEAD")
_CHANGED = _git("status", "--porcelain", "--untracked-files=no", "--", "src", "scripts")


def provenance() -> dict:
    return {
        "git_commit": _COMMIT,
        "uncommitted_code": None if _CHANGED is None else bool(_CHANGED),
        "command": [paths.rel(a) if a.startswith(str(paths.PROJECT_ROOT)) else a for a in sys.argv],
    }
