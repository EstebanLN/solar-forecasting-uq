"""Every script that writes a summary.json must record the code version that produced it."""
from solar_uq import paths
from solar_uq.known_defects import known_defect
from solar_uq.provenance import provenance, save_json

READ_ONLY = {"audit_runs.py", "results_table.py"}      # they mention summary.json but write other files


def test_every_summary_writer_records_its_provenance():
    writers, missing = [], []
    for f in sorted((paths.PROJECT_ROOT / "scripts").rglob("*.py")):
        text = f.read_text(encoding="utf-8")
        if f.name not in READ_ONLY and "summary.json" in text and "save_json(" in text:
            writers.append(f.name)
            if "provenance()" not in text:
                missing.append(f.name)
    assert len(writers) >= 12
    assert not missing


def test_summaries_appear_complete(tmp_path):
    """The scheduler reads them while they are written: only save_json may write one."""
    save_json(tmp_path / "summary.json", {"a": 1})
    assert [f.name for f in tmp_path.iterdir()] == ["summary.json"]
    for f in (paths.PROJECT_ROOT / "scripts").rglob("*.py"):
        text = f.read_text(encoding="utf-8")
        assert 'summary.json").write_text(' not in text and '"summary.json", "w"' not in text, f.name


def test_provenance_fields():
    assert set(provenance()) == {"git_commit", "uncommitted_code", "rehearsal", "written_utc", "elapsed_s", "peak_gpu_mb",
                                 "torch", "command"}


def test_known_defects_match_by_family_site_and_date():
    def tag(*a):
        return getattr(known_defect(*a), "tag", None)
    assert tag("graphsage_sgld_multichain", "uniandes_H36_L24_P16_seed42_20261006_194058") == "SGLD_SCALE"
    assert tag("resnet_sgld_multichain", "uniandes_H36_L24_P16_seed42_20261029_212248") == "SAT_PLACE"
    assert tag("mlp_sgld", "uniandes_H36_seed42_dense_20270105_120000") is None
    assert tag("mlp_optuna", "elpaso_H6_L24_P16_seed1_20260716_000000") == "ELPASO_UTC"
    assert tag("mlp_optuna", "uniandes_H6_L24_P16_seed1_20261201_000000") == "SAT_PLACE"
    assert tag("surface_only", "uniandes_H6_L24_P16_seed1_20261201_000000") == "OLD_SAMPLES"
    assert tag("surface_only", "uniandes_H6_L24_P16_seed1_20261229_130000") is None
