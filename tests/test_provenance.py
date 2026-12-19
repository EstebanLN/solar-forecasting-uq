"""Every script that writes a summary.json must record the code version that produced it."""
from solar_uq import paths
from solar_uq.known_defects import known_defect
from solar_uq.provenance import provenance

READ_ONLY = {"audit_runs.py", "results_table.py"}      # they mention summary.json but write other files


def test_every_summary_writer_records_its_provenance():
    writers, missing = [], []
    for f in sorted((paths.PROJECT_ROOT / "scripts").rglob("*.py")):
        text = f.read_text(encoding="utf-8")
        if f.name not in READ_ONLY and "summary.json" in text and ("json.dump(" in text or "write_text(" in text):
            writers.append(f.name)
            if "provenance()" not in text:
                missing.append(f.name)
    assert len(writers) >= 15
    assert not missing


def test_provenance_fields():
    assert set(provenance()) == {"git_commit", "uncommitted_code", "command"}


def test_known_defects_match_by_family_site_and_date():
    def tag(*a):
        return getattr(known_defect(*a), "tag", None)
    assert tag("graphsage_sgld_multichain", "uniandes_H36_L24_P16_seed42_20261006_194058", "uniandes") == "SGLD_SCALE"
    assert tag("resnet_sgld_multichain", "uniandes_H36_L24_P16_seed42_20261029_212248", "uniandes") is None
    assert tag("sgld_protocol/mlp_lora_r8", "uniandes_H36_seed42_20261125_235635", "uniandes") is None
    assert tag("mlp_optuna", "elpaso_H6_L24_P16_seed1_20260716_000000", "elpaso") == "ELPASO_UTC"
    assert tag("mlp_optuna", "uniandes_H6_L24_P16_seed1_20260716_000000", "uniandes") is None
