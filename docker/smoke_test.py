"""Quick check that an environment can run the experiments.

Checks the frozen package versions, that CUDA works, and which data directories are
present. It uses a few hundred MB of GPU memory at most, so it is safe to run next to
training jobs.

    python docker/smoke_test.py
"""
from __future__ import annotations

import sys

import torch

from solar_uq import paths
from solar_uq.provenance import packages_off_the_lock


def main() -> int:
    print(f"python {sys.version.split()[0]}")

    off = packages_off_the_lock()
    print("\n".join(f"[MISMATCH] {package}" for package in off) or "[ok] every package as in requirements.lock.txt")
    ok = not off

    if torch.cuda.is_available():
        dev = torch.device("cuda")
        x = torch.randn(1024, 1024, device=dev)
        y = (x @ x.T).sum().item()
        print(f"[ok] cuda {torch.version.cuda} on {torch.cuda.get_device_name(0)} "
              f"(matmul {y:.1f})")
        del x
        torch.cuda.empty_cache()
    else:
        print("[FAIL] CUDA not available (missing --gpus all or driver < 580?)")
        ok = False

    print(f"[ok] solar_uq in {paths.PROJECT_ROOT}")
    for p in (paths.MANIFESTS, paths.PATCHES, paths.GROUND_ALIGNED, paths.NEIGHBOR_POOL, paths.RUNS, paths.RESULTS):
        sub = paths.rel(p)
        print(f"[{'ok' if p.exists() else '--'}] {sub}" + ("" if p.exists() else " (not mounted)"))

    print("SMOKE TEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
