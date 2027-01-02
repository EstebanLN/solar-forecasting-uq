"""Runs produced by code that was later found to be wrong.

They stay on disk as a record, in ``runs/_data_v1/``, which nothing reads; ``audit_runs.py`` stops the
results if one of them shows up among the current runs. When a bug that changed results is fixed, add
one line here in the same commit.

A run is matched by its family (path under ``runs/``), its site and the UTC date in its directory name,
or the one its summary was written on if the name has none: every run dated before ``fixed_on`` is affected.
"""
from __future__ import annotations

import re
from typing import NamedTuple


class Defect(NamedTuple):
    tag: str
    family: str            # regular expression, matched from the start of the family path
    site: str | None       # None = both sites
    fixed_on: int          # YYYYMMDD
    reason: str


DEFECTS = (
    Defect("SGLD_SCALE", r".*sgld", None, 20261027,
           "the likelihood was a mean-reduced MSE, under-weighted by n/(2 sigma^2) (~3e4), so the "
           "chain sampled close to the prior (fixed in b604192)"),
    Defect("ELPASO_UTC", r".*", "elpaso", 20260717,
           "the El Paso ground data were shifted by 5 h"),
    Defect("FUSION_ZEROED", r"(fusion_|surface_only)", "uniandes", 20260820,
           "surface features were zeroed at Uniandes"),
    Defect("SARIMA_LEAK", r"sarima", None, 20261202,
           "hourly means were labelled at the start of the hour, which leaked the future"),
    Defect("VNET_UNITS", r".*variance", None, 20261021,
           "the variance net was fitted to squared residuals in physical units"),
    Defect("SAT_PLACE", r"(?!surface_only|sarima|ground_baselines)", None, 20261229,
           "the satellite patches were cut about 550 km east of the stations; to run the code as it was "
           "then, check out df75694"),
    Defect("OLD_SAMPLES", r".*", None, 20261229,
           "the samples came before manifest_v3: some GHI values were not measured"),
    Defect("MC_DROPOUT_LSTM", r"(?!mlp).*_mc_dropout", None, 20270102,
           "the dropout between the two layers of an LSTM stayed off, so the passes differed less than they should"),
)


def run_date(run_name: str) -> int | None:
    m = re.search(r"_(\d{8})_\d{6}$", run_name)
    return int(m.group(1)) if m else None


def known_defect(family: str, run_name: str, written_utc: str = "") -> Defect | None:
    date, site = run_date(run_name) or int(written_utc[:10].replace("-", "") or 0) or None, run_name.split("_")[0]
    if date is None:
        return None
    for d in DEFECTS:
        if date < d.fixed_on and d.site in (None, site) and re.match(d.family, family):
            return d
    return None
