"""The options that name a cell, the same in every script that works on one."""
from __future__ import annotations

import argparse

from solar_uq import zoo
from solar_uq.metrics import DAY_GHI
from solar_uq.run_select import HOURS, REPORT_SEEDS, SITES


def add_cell(p: argparse.ArgumentParser, archs=tuple(zoo.ARCHS), ensemble: bool = False, required: bool = True) -> None:
    """--arch, --site, --hours_ahead and --seed (--seeds for an ensemble), and how its data are read.

    None of the four has a default: a forgotten option must stop the script, not run another cell.
    """
    p.add_argument("--arch", required=True, choices=archs)
    p.add_argument("--site", required=required, choices=SITES)
    p.add_argument("--hours_ahead", type=int, required=True, choices=HOURS)
    if ensemble:
        p.add_argument("--seeds", type=int, nargs="+", default=list(REPORT_SEEDS), help="members of the ensemble")
    else:
        p.add_argument("--seed", type=int, required=required, help="seed of the tuned run")
    p.add_argument("--patch", type=int, default=16, help="side of the central patch, in pixels")
    p.add_argument("--k_neighbors", type=int, default=8, help="convgraph: neighbour tiles per frame")
    p.add_argument("--day_threshold", type=float, default=DAY_GHI, help="W/m2 from which a sample is daytime")
