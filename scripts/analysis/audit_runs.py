#!/usr/bin/env python
"""scripts/analysis/audit_runs.py - consistency audit of runs/ before trusting any number.

Written after a day of finding these one crash at a time. Every check here
corresponds to a defect that actually occurred in this project:

  DUP       two tuned runs for one (site, horizon, seed); consumers used
            opposite tie-break rules and silently disagreed on the model
  VNET_SRC  a variance net fitted on a mean model that is not the canonical
            one, so its swapped head cannot load into the member
  VNET_OLD  variance nets from before 2026-10-21 fit the squared residual in
            PHYSICAL units; mixing one in scales sigma_a wrong
  FOREIGN   a summary that records an absolute path from the other machine
  DANGLING  a recorded checkpoint that is not on this disk
  STALE     a live ensemble of another size next to the reported one (M3)
  THIN      a derived result built on fewer report seeds than are now on disk, which
            is how the deep ensembles ended up at M=2 for one cell and M=4 for
            the rest after the missing checkpoints were synced
  NESTED    a run directory inside another run directory, which rsync --relative
            produces when the source path carries a ./ marker, and which makes a
            run appear twice in any inventory
  V2GAP     a family not yet complete in the v2 protocol for all report seeds at
            both sites, which is the condition scripts/analysis/paper_figures.py's site-aware
            v1/v2 selection waits on before it can be removed
  FIGORPHAN a figure cited by a .tex that no script in scripts/ mentions, so the
            repo cannot rebuild it. Dropping sgld_markov_diagnostics/sgld_markov_figure as "superseded" left the SGLD
            methodology note citing two such figures
  FIGMISS   a figure cited by a .tex that is not on disk at all
  KNOWN     a run made by code later found wrong (solar_uq.known_defects): record
            only, never evidence. The dense GraphSAGE SGLD run of October reached
            the article as its main negative result this way
  SGLD_LEFT chains that end far above the solution they started from, or above
            persistence. R-hat cannot tell a wrong target from slow mixing, so a
            person must rule out the first before reporting the second
  NOPROV    runs that do not record the commit that produced them, so the next bug
            could not be traced to the runs it touched
  RAW_SEL   a script that picks a run by sort order instead of run_select

Exit code is 1 if anything was found, so it can gate a results build:
    .venv/bin/python scripts/analysis/audit_runs.py
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

from solar_uq import paths
from solar_uq.known_defects import known_defect, run_date
from solar_uq.run_select import REPORT_SEEDS, pick_best, scan_cell_runs  # noqa: E402

# Variance nets written before this date fit the residual in physical units.
VNET_UNIT_CUTOFF = 20261021
H_FROM_STEPS = {6: 1.0, 18: 3.0, 36: 6.0}
# ERROR means a number built now would be wrong or irreproducible; WARN means a
# human should know but the canonical rule already resolves it deterministically.
SEVERITY = {
    "VNET_SRC": "ERROR", "VNET_OLD": "ERROR", "DANGLING": "ERROR",
    "FOREIGN": "ERROR", "RAW_SEL": "ERROR", "BADJSON": "ERROR",
    "STALE": "WARN", "DUP": "WARN", "THIN": "WARN", "NESTED": "ERROR", "V2GAP": "WARN",
    "FIGORPHAN": "ERROR", "FIGMISS": "ERROR",
    "KNOWN": "WARN", "SGLD_LEFT": "WARN", "NOPROV": "WARN", "NOCKPT": "WARN",
}
PROVENANCE_SINCE = 20261220      # first UTC date on which every writer records its commit
findings: list[tuple[str, str]] = []


def add(tag: str, msg: str) -> None:
    findings.append((tag, msg))


def load(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        add("BADJSON", f"{p}: {e}")
        return None


def cells_of(optuna_root: Path):
    """{(site, horizon): [run meta...]} over every completed run."""
    out = defaultdict(list)
    if not optuna_root.exists():
        return out
    for d in sorted(optuna_root.iterdir()):
        m = load(d / "summary.json") if (d / "summary.json").exists() else None
        if not m:
            continue
        site, h = m.get("site"), m.get("temporal", {}).get("horizon_hours")
        if site and h is not None:
            out[(site, float(h))].append((d, m))
    return out


def audit_optuna(optuna_root: Path) -> dict:
    """Report duplicate seeds; return {(site,h,seed): canonical ckpt}."""
    canon = {}
    for (site, h), runs in sorted(cells_of(optuna_root).items(), key=str):
        by_seed = defaultdict(list)
        for d, m in runs:
            by_seed[int(m["seed"])].append((d, m))
        for seed, rs in sorted(by_seed.items()):
            if len(rs) > 1:
                detail = ", ".join(
                    f"{d.name} (hidden_t={m['optuna']['best_params'].get('hidden_t')}, "
                    f"val={(m.get('best_model') or {}).get('final_val', {}).get('rmse_day')})"
                    for d, m in rs)
                add("DUP", f"{optuna_root.name} {site} h{h:g} seed {seed}: {len(rs)} runs -> {detail}")
            for d, m in rs:
                ck = (m.get("best_model") or {}).get("best_ckpt_path")
                if ck and not paths.resolve(ck).exists():
                    add("DANGLING", f"{d.name}: best_ckpt_path missing on disk ({ck})")
        best = {r["seed"]: r for r in
                [pick_best(scan_cell_runs(optuna_root, site, h, seed=s)) or {} for s in by_seed]
                if r}
        for seed, r in best.items():
            canon[(site, h, seed)] = Path(r["ckpt"])
    return canon


def audit_variance(canon: dict) -> None:
    root = paths.RUNS / "resnet_lstm_variance"
    if not root.exists():
        return
    # Only the net combined_uq would actually SELECT matters, and find_variance_run takes
    # the newest per (site, horizon, seed). An earlier version checked every net on
    # disk, so a retrained cell kept reporting the superseded net as an active
    # error long after the defect was fixed.
    newest_per_cell: dict[tuple, tuple[int, Path, dict]] = {}
    for d in sorted(root.iterdir()):
        m = load(d / "summary.json") if (d / "summary.json").exists() else None
        if not m:
            continue
        key = (m.get("site"), float(m.get("horizon_hours", 0)), int(m.get("seed", -1)))
        dt = run_date(d.name) or 0
        prev = newest_per_cell.get(key)
        if prev is None or dt > prev[0]:
            newest_per_cell[key] = (dt, d, m)
    for key, (dt, d, m) in sorted(newest_per_cell.items(), key=str):
        if dt < VNET_UNIT_CUTOFF:
            add("VNET_OLD", f"{key[0]} h{key[1]:g} seed {key[2]}: newest variance net is {d.name} "
                            f"(pre-{VNET_UNIT_CUTOFF} physical-unit convention); combined_uq will refuse it")
            continue
        src, want = m.get("source_mean_ckpt"), canon.get(key)
        if src and want and (Path(src).name != want.name
                             or Path(src).parent.name != want.parent.name):
            add("VNET_SRC", f"{d.name}: fitted on {Path(src).parent.name}, canonical member is "
                           f"{want.parent.name} -> retrain: scripts/uq/variance_net.py --arch resnet "
                           f"--site {key[0]} --hours_ahead {int(key[1])} --seed {key[2]} "
                           f"--optuna_version v2")


def audit_foreign_and_members(canon: dict) -> None:
    here = str(PROJECT_ROOT)
    for fam in ("resnet_lstm_sgld", "resnet_sgld_multichain", "resnet_deep_ensemble",
                "resnet_combined_uq", "resnet_mc_dropout", "resnet_lstm_variance"):
        root = paths.RUNS / fam
        if not root.exists():
            continue
        for d in sorted(root.iterdir()):
            m = load(d / "summary.json") if (d / "summary.json").exists() else None
            if not m:
                continue
            blob = json.dumps(m)
            foreign = {a for a in re.findall(r'"(/[^"]*?/runs/[^"]*?)"', blob)
                       if not a.startswith(here)}
            if foreign:
                roots = sorted({a.split("/runs/")[0] for a in foreign})
                add("FOREIGN", f"{fam}/{d.name}: {len(foreign)} path(s) recorded from another "
                               f"machine ({', '.join(roots)}); the run is not reproducible here "
                               f"until its artefacts are synced and the paths made relative")
            for ck in (m.get("ensemble") or {}).get("member_ckpts", []) or []:
                if not paths.resolve(ck).exists():
                    add("DANGLING", f"{fam}/{d.name}: member checkpoint missing ({ck})")


def audit_stale_derived() -> None:
    """A cell that keeps a live ensemble of another size next to the reported one.

    The reported ensemble has one member per report seed (M3). Any other live
    _M<n> of the same cell, e.g. an M4 that also used seed 13, can be picked up
    by mistake; archive it under a leading underscore, never delete it.
    """
    want = len(REPORT_SEEDS)
    for fam in ("resnet_deep_ensemble", "resnet_combined_uq"):
        root = paths.RUNS / fam
        if not root.exists():
            continue
        groups = defaultdict(list)
        for d in sorted(root.iterdir()):
            mm = re.match(r"(.+)_M(\d+)$", d.name)
            if mm and not d.name.startswith("_"):
                groups[mm.group(1)].append((int(mm.group(2)), d))
        for stem, members in sorted(groups.items()):
            sizes = {n for n, _ in members}
            if want in sizes and len(sizes) > 1:
                for n, d in sorted(members):
                    if n != want:
                        add("STALE", f"{fam}/{d.name}: M{n} next to the reported M{want}; archive it "
                                     f"with a leading _ so no table picks it up")


def audit_thin_derived(canon: dict) -> None:
    """A derived result using fewer seeds than the cell now has members for."""
    avail = defaultdict(set)
    for (site, h, seed) in canon:
        avail[(site, h)].add(seed)
    H_OF = {"H6": 1.0, "H18": 3.0, "H36": 6.0}
    for fam, key in (("resnet_deep_ensemble", "ensemble"), ("resnet_combined_uq", "ensemble_seeds")):
        root = paths.RUNS / fam
        if not root.exists():
            continue
        for d in sorted(root.iterdir()):
            if d.name.startswith("_"):
                continue
            m = load(d / "summary.json") if (d / "summary.json").exists() else None
            if not m:
                continue
            used = m.get(key)
            if isinstance(used, dict):
                used = used.get("seeds")
            if not used:
                continue
            site = m.get("site")
            hs = next((v for k, v in H_OF.items() if f"_{k}_" in d.name), None)
            if site is None or hs is None:
                continue
            have = avail.get((site, hs), set()) & set(REPORT_SEEDS)
            missing = sorted(have - set(used))
            if missing:
                add("THIN", f"{fam}/{d.name}: built on {len(used)} member(s) {sorted(used)} but "
                            f"seeds {missing} are now on disk too; rebuild for a symmetric grid")


V2_FAMILIES = ("resnet_lstm_optuna_v2", "graphsage_lstm_optuna_v2",
               "fusion_resnet_lstm", "fusion_graphsage_lstm")
SEEDS = REPORT_SEEDS


def audit_v2_coverage() -> None:
    """Which cells are still missing from the v2 protocol.

    scripts/analysis/paper_figures.py still selects Uniandes from the v1 study and El Paso from
    v2 (its src_by_site map). That asymmetry can only be removed once a family is
    complete in v2 for both sites, all three horizons and all report seeds, so make
    the remaining gap explicit instead of relying on memory.
    """
    for fam in V2_FAMILIES:
        root = paths.RUNS / fam
        if not root.exists():
            continue
        have = defaultdict(set)
        for d in sorted(root.iterdir()):
            if d.name.startswith("_"):
                continue
            m = load(d / "summary.json") if (d / "summary.json").exists() else None
            if not m:
                continue
            site, h = m.get("site"), m.get("temporal", {}).get("horizon_hours")
            if site and h is not None:
                have[(site, float(h))].add(int(m["seed"]))
        gaps = []
        for site in ("uniandes", "elpaso"):
            for h in (1.0, 3.0, 6.0):
                miss = [s for s in SEEDS if s not in have.get((site, h), set())]
                if miss:
                    gaps.append(f"{site} h{h:g} missing {miss}")
        if gaps:
            add("V2GAP", f"{fam}: {len(gaps)} incomplete cell(s) -> " + "; ".join(gaps))


def audit_nested_runs() -> None:
    """runs/<family>/<run>/summary.json is depth 3; anything deeper is a copy of a
    run inside a run, unless it sits under a retired, underscore-prefixed group.
    Families grouped one level further, runs/sgld_protocol/<model>/<run>/, are depth 4."""
    root = paths.RUNS
    if not root.exists():
        return
    grouped = {"sgld_protocol"}
    for sj in sorted(root.rglob("summary.json")):
        rel = sj.relative_to(root)
        if len(rel.parts) <= (4 if rel.parts[0] in grouped else 3):
            continue
        if any(part.startswith("_") for part in rel.parts[:-1]):
            continue       # retired group, e.g. sarima/_superseded_static_forecast/<run>
        add("NESTED", f"runs/{rel.parent}: a run directory nested inside another; "
                      f"delete the inner copy so inventories do not double-count it")


def live_runs():
    """(family, run directory, summary) of every run that is not archived under an underscore."""
    for sj in sorted(paths.RUNS.rglob("summary.json")):
        rel = sj.parent.relative_to(paths.RUNS)
        if any(part.startswith("_") for part in rel.parts):
            continue
        m = load(sj)
        if m is not None:
            yield rel.parent.as_posix(), sj.parent, m


def audit_code_versions() -> None:
    no_prov, known = [], defaultdict(list)
    for fam, d, m in live_runs():
        defect = known_defect(fam, d.name, m.get("site"))
        if defect:
            known[(fam, defect)].append(d.name)
        if (run_date(d.name) or 0) >= PROVENANCE_SINCE and not (m.get("provenance") or {}).get("git_commit"):
            no_prov.append(f"{fam}/{d.name}")
    for (fam, defect), names in sorted(known.items()):
        add("KNOWN", f"{fam}: {len(names)} run(s) before {defect.fixed_on}, {defect.tag}: {defect.reason}")
    if no_prov:
        add("NOPROV", f"{len(no_prov)} run(s) since {PROVENANCE_SINCE}: " + ", ".join(no_prov))


def audit_sgld_chains() -> None:
    import numpy as np
    for fam, d, m in live_runs():
        pers = (m.get("diagnostics") or {}).get("persistence_val_rmse_day")
        chains = sorted(d.glob("chain_[0-9].npz"))
        if pers is None or not chains or known_defect(fam, d.name, m.get("site")):
            continue
        ends = []
        for f in chains:
            v = np.load(f)["val_vals"]
            if v[-1] > 1.2 * v[0] or v[-1] > pers:
                ends.append(f"{v[0]:.0f}->{v[-1]:.0f}")
        if ends:
            add("SGLD_LEFT", f"{fam}/{d.name}: {len(ends)} of {len(chains)} chains, validation RMSE_day "
                             f"{', '.join(ends)} (persistence {pers:.0f})")


def audit_figures() -> None:
    """Every figure our own .tex files cite must exist and be rebuildable.

    A public repo for reproducing results cannot cite a figure whose generator was
    deleted; that is how the SGLD methodology note ended up pointing at two PNGs
    nothing in scripts/ could produce.

    Scope is what this repo regenerates: the article and the methodology notes.
    docs/background/ archives earlier theses and docs/presentations/ holds slide
    assets carried over from them; neither is rebuilt here, and including them
    buried the two real findings under 151 false ones. Paths resolve by basename
    anywhere under docs/, which covers \\graphicspath{{figures/}} without parsing
    LaTeX.
    """
    docs = PROJECT_ROOT / "docs"
    if not docs.exists():
        return
    on_disk = {}
    for f in docs.rglob("*"):
        if f.is_file() and f.suffix.lower() in (".png", ".pdf", ".jpg", ".jpeg", ".eps"):
            on_disk.setdefault(f.stem, f)
    scripts_text = [sp.read_text(encoding="utf-8", errors="replace")
                    for sp in sorted((PROJECT_ROOT / "scripts").rglob("*.py"))]
    for tex in sorted(docs.rglob("*.tex")):
        parts = tex.relative_to(docs).parts
        if "background" in parts or "presentations" in parts:
            continue
        try:
            body = tex.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        where = tex.relative_to(PROJECT_ROOT)
        for ref in sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body))):
            stem = Path(ref).stem
            if stem not in on_disk:
                add("FIGMISS", f"{where} cites {ref}, which is not under docs/")
                continue
            if not any(stem in t for t in scripts_text):
                add("FIGORPHAN", f"{where} cites {stem} ({on_disk[stem].relative_to(PROJECT_ROOT)}), "
                                 f"which no script in scripts/ mentions: the repo cannot rebuild it")


def audit_raw_selection() -> None:
    bad = []
    for f in sorted((PROJECT_ROOT / "scripts").rglob("*.py")):
        if f.resolve() == Path(__file__).resolve():
            continue
        t = f.read_text(encoding="utf-8", errors="replace")
        if "best_ckpt_path" not in t:
            continue
        if "run_select" in t:
            continue
        if re.search(r"sorted\(\s*\w*runs_root\.iterdir\(\)", t) or "match[-1]" in t:
            bad.append(f.name)
    for n in bad:
        add("RAW_SEL", f"{n}: selects a run by sort order and does not use solar_uq.run_select")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Consistency audit of runs/. Exits 1 if any ERROR-level finding is "
                    "present, so it can gate a results build.")
    ap.add_argument("--optuna_root", default="resnet_lstm_optuna_v2",
                    help="Optuna family under runs/ whose cells define the canonical models")
    ap.add_argument("--quiet", action="store_true", help="Print only the summary counts")
    args = ap.parse_args()

    canon = audit_optuna(paths.RUNS / args.optuna_root)
    audit_variance(canon)
    audit_foreign_and_members(canon)
    audit_stale_derived()
    audit_thin_derived(canon)
    audit_nested_runs()
    audit_v2_coverage()
    audit_figures()
    audit_raw_selection()
    audit_code_versions()
    audit_sgld_chains()

    if next(paths.RUNS.rglob("*.pt"), None) is None:
        # Checkpoints are never copied to the laptop: one note instead of one error per run.
        n = sum(t == "DANGLING" for t, _ in findings)
        findings[:] = [x for x in findings if x[0] != "DANGLING"]
        add("NOCKPT", f"this machine holds no checkpoints; {n} recorded path(s) not checked, run the audit on AIA")

    if not findings:
        print("\nAUDIT CLEAN - no inconsistencies found.\n")
        return 0
    by_tag = defaultdict(list)
    for tag, msg in findings:
        by_tag[tag].append(msg)
    n_err = sum(len(v) for t, v in by_tag.items() if SEVERITY.get(t) == "ERROR")
    n_warn = len(findings) - n_err
    print(f"\nAUDIT: {n_err} error(s), {n_warn} warning(s)\n")
    if args.quiet:
        return 1 if n_err else 0
    for tag in sorted(by_tag, key=lambda t: (SEVERITY.get(t, "ERROR") != "ERROR", t)):
        print(f"[{SEVERITY.get(tag, 'ERROR')}] {tag}  ({len(by_tag[tag])})")
        for msg in by_tag[tag]:
            print(f"   {msg}")
        print()
    if n_err == 0:
        print("No errors: warnings are resolved deterministically by solar_uq.run_select.\n")
    return 1 if n_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
