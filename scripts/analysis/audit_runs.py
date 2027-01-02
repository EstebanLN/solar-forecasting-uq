#!/usr/bin/env python
"""Consistency audit of runs/ before trusting any number. Every check is a defect this project once had.

Errors, which stop the results table:
  UNREADABLE  a summary.json that does not parse or does not say which code wrote it
  DATA        a tuned run trained on other manifests or patches than the current ones
  PROTOCOL    runs of one family made with different settings (trials, epochs, SWAG step search, ...)
  SAMPLES     a canonical run or a band scored on other test samples than runs/reference
  KNOWN       a run dated before the fix of a bug that affects it (solar_uq.known_defects)
  FOREIGN     a summary that records an absolute path, which another machine cannot follow
  REHEARSAL   a rehearsal run outside runs/_rehearsal/
  NESTED      a run directory inside another one
  SEED        a run of a seed that is not reported
  TORCH       runs made with different versions of PyTorch

Warnings, which selection already resolves or that need a look:
  DUPLICATE   several tuned runs for a cell; the one with the lowest validation RMSE_day is used
  STALE       a derived run built on a model that is no longer the canonical one, or a SWAG step or mixture out of date; it is ignored
  CODE        runs of one family made with different commits, or with code that was not committed
  UNFINISHED  a run directory without summary.json: still running, or interrupted
  EDGE        a SWAG step chosen at the edge of its search
  SGLD_LEFT   an SGLD chain that ended far from the solution it started from

    python scripts/analysis/audit_runs.py            # exit code 1 if there are errors
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict

import numpy as np

from solar_uq import paths
from solar_uq.known_defects import known_defect
from solar_uq.run_select import (
    REPORT_SEEDS, canonical_runs, is_current, model_forecasts, read_summary, reference_forecasts, swag_step,
    tuned_runs,
)
from solar_uq.zoo import ARCHS

ERRORS = ("UNREADABLE", "DATA", "PROTOCOL", "SAMPLES", "KNOWN", "FOREIGN", "REHEARSAL", "NESTED", "SEED", "TORCH")


def protocol_of(s: dict) -> dict | None:
    """The settings every run of the family must share."""
    if "optuna" in s:
        return dict({k: s["optuna"][k] for k in ("n_trials", "epochs", "patience")},
                    refit=[len(s["refit"]["all_draws"]), s["refit"]["epochs"], s["refit"]["patience"]], patch=s["spatial"]["patch"],
                    history=s["temporal"]["history_steps_L"])
    if s.get("method") in ("swag", "multiswag"):
        return {k: v for k, v in s["protocol"].items() if k != "swa_lr"}
    if s.get("method") == "variance_net":
        return {k: v for k, v in s["protocol"].items() if k != "batch_size"}
    if s.get("method") == "lottery_ticket":
        return {k: s[k] for k in ("prune_frac", "max_attempts", "collapse_loss", "rounds_planned")}
    if s.get("method") == "mc_dropout":
        return dict(n_passes=s["mc_dropout"]["n_passes"])
    if s.get("method") == "sgld":
        return dict(s["protocol"], arm=s["arm"])
    return None


def audit() -> list[tuple[str, str]]:
    found = []
    protocols, commits, torch = defaultdict(lambda: defaultdict(list)), defaultdict(set), Counter()
    summaries = [f for f in sorted(paths.RUNS.rglob("summary.json"))
                 if not any(part.startswith("_") for part in f.relative_to(paths.RUNS).parts)]
    for f in summaries:
        name, family = paths.rel(f.parent), f.relative_to(paths.RUNS).parts[0]
        try:
            text = f.read_text(encoding="utf-8")
            s = json.loads(text)
            code, rehearsal, written = s["provenance"], s["provenance"]["rehearsal"], s["provenance"]["written_utc"]
        except (ValueError, KeyError) as e:
            found.append(("UNREADABLE", f"{name}: {type(e).__name__} {e}"))
            s, written = None, ""
        if not paths.REHEARSAL and (d := known_defect(family, f.parent.name, written)):
            found.append(("KNOWN", f"{name}: {d.tag}, {d.reason}"))
        if s is None:
            continue
        if any((p / "summary.json").is_file() for p in f.parent.parents if p != paths.RUNS and paths.RUNS in p.parents):
            found.append(("NESTED", name))
        if re.search(r'"(/(home|srv|root|mnt)/|[A-Z]:\\\\)', text):
            found.append(("FOREIGN", f"{name}: holds an absolute path"))
        if rehearsal != paths.REHEARSAL:
            found.append(("REHEARSAL", name))
        if s.get("seed", REPORT_SEEDS[0]) not in REPORT_SEEDS:
            found.append(("SEED", f"{name}: seed {s['seed']}"))
        if (p := protocol_of(s)) is not None:
            protocols[family, s.get("arm")][json.dumps(p, sort_keys=True)].append(name)
        commits[family].add((code["git_commit"] or "unknown")[:7] + ("+uncommitted" if code["uncommitted_code"] else ""))
        if code.get("torch"):
            torch[code["torch"]] += 1
        if "source_runs" in s and not is_current(s):
            found.append(("STALE", name))
        elif s.get("method") == "multiswag" and s["protocol"]["swa_lr"] != swag_step(s["arch"], s["hours_ahead"]):
            found.append(("STALE", name))
        for i, left in enumerate(s.get("diagnostics", {}).get("chain_left_solution", [])):
            if left:
                found.append(("SGLD_LEFT", f"{name}: chain {i}"))

    if any(tag == "UNREADABLE" for tag, _ in found):          # the checks below need summaries of the current format
        return sorted(set(found), key=lambda x: (x[0] not in ERRORS, x))

    for (family, _), kinds in protocols.items():
        if len(kinds) > 1:
            found.append(("PROTOCOL", f"{family}: " + " | ".join(f"{len(v)} runs with {k}" for k, v in kinds.items())))
    if len(torch) > 1:
        found.append(("TORCH", " | ".join(f"{n} runs with {v}" for v, n in torch.items())))
    for family, seen in commits.items():
        if len(seen) > 1 or any("+" in c for c in seen):
            found.append(("CODE", f"{family}: {', '.join(sorted(seen))}"))
    for f in sorted(paths.RUNS.glob("*_swag/selected_lr_h*.json")):
        s = json.loads(f.read_text())
        if swag_step(s["arch"], s["hours_ahead"]) is None:
            found.append(("STALE", paths.rel(f)))
        if s["at_edge"]:
            found.append(("EDGE", paths.rel(f)))
    for d in sorted(paths.RUNS.glob("[!_]*/*_seed*")):
        if d.is_dir() and not d.name.startswith("_") and not (d / "summary.json").is_file():
            found.append(("UNFINISHED", paths.rel(d)))

    for arch in ARCHS:
        cells = defaultdict(list)
        for r in tuned_runs(arch):
            cells[r["site"], r["hours"], r["seed"]].append(r["run_dir"].name)
            current = dict(manifests=paths.rel(paths.manifest_dir(r["site"], r["hours"])),
                           patches=paths.rel(paths.patch_dir(r["site"], r["summary"]["spatial"]["patch"])))
            if {k: r["summary"]["data_paths"][k] for k in current} != current:
                found.append(("DATA", paths.rel(r["run_dir"])))
        found += [("DUPLICATE", f"{arch} {cell}: {', '.join(names)}") for cell, names in cells.items() if len(names) > 1]
        for site, hours in sorted({c[:2] for c in canonical_runs(arch)}):
            if not (paths.RUNS / "reference" / f"{site}_h{hours}" / "test_pred.npz").is_file():
                found.append(("SAMPLES", f"runs/reference/{site}_h{hours} is missing: run scripts/baselines/reference.py"))
                continue
            try:
                model_forecasts(arch, site, hours)
            except SystemExit as e:
                found.append(("SAMPLES", str(e)))
            y = reference_forecasts(site, hours)["y"].to_numpy()
            for f in paths.RUNS.glob(f"{arch}_*/[!_]*/test_pred.npz"):
                s = read_summary(f.parent / "summary.json") if (f.parent / "summary.json").is_file() else {}
                # The runs of graphsage_fixed also match "graphsage_*", and they are not derived from anything.
                if "source_runs" not in s or (s["arch"], s["site"], s["hours_ahead"]) != (arch, site, hours) or not is_current(s):
                    continue
                band = np.load(f)["y"]
                if len(band) != len(y) or not np.allclose(band, y, atol=0.01):
                    found.append(("SAMPLES", paths.rel(f.parent)))
    return sorted(set(found), key=lambda x: (x[0] not in ERRORS, x))


def main() -> int:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    found = audit()
    for tag, text in found:
        print(f"{'ERROR' if tag in ERRORS else 'warn ':5s} {tag:10s} {text}")
    errors = sum(tag in ERRORS for tag, _ in found)
    print(f"{errors} errors, {len(found) - errors} warnings")
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
