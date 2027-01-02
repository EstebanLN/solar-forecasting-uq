"""Tables, tests and bands on a synthetic grid whose answers are known."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from solar_uq import paths
from solar_uq.paired import epistemic_value
from solar_uq.provenance import provenance
from solar_uq.run_select import HOURS, REPORT_SEEDS, SITES, swag_step_file

ROOT = Path(__file__).resolve().parents[1]
N_DAYS, SIGMA_EPI, SIGMA_A = 60, 30.0, 40.0
ERRORS = {"surface_only": 80.0, "surface_mlp": 60.0, "mlp": 70.0, "fusion_resnet": 50.0,      # daytime RMSE of each
          "resnet": 65.0, "graphsage": 55.0, "graphsage_fixed": 75.0, "convgraph": 65.0}


def load(relative):
    spec = importlib.util.spec_from_file_location(Path(relative).stem, ROOT / "scripts" / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(folder, summary, **arrays):
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps(dict(provenance=provenance(), **summary)))
    if arrays:
        np.savez(folder / "test_pred.npz", **arrays)


@pytest.fixture
def grid(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    monkeypatch.setattr(paths, "RUNS", runs)
    monkeypatch.setattr(paths, "RESULTS", tmp_path / "results")
    monkeypatch.setattr("sys.argv", ["x"])
    rng = np.random.default_rng(0)
    t = pd.date_range("2025-01-01", periods=144 * N_DAYS, freq="10min")
    y = np.clip(900 * np.sin(2 * np.pi * (t.hour * 60 + t.minute - 660) / 1440), 0, None)
    off = np.where(np.arange(len(y)) % 2, 1.0, -1.0)            # an error of constant size: RMSE = MAE = its size
    for site in SITES:
        write(runs / "sarima" / site, dict(method="sarima", site=site))
        hour = t.minute == 0
        pd.DataFrame({str(h): (y + 70 * off)[hour] for h in HOURS}, index=t[hour].tz_localize("UTC")).to_parquet(
            runs / "sarima" / site / "forecasts.parquet")
        for h in HOURS:
            cell = dict(site=site, hours_ahead=h)
            band = {f"{n}_{k}": v for n in ("ch_peen", "dressed_cliper") for k, v in
                    (("lo90", y - 200), ("hi90", y + 200), ("crps", np.full(len(y), 60.0)))}
            write(runs / "reference" / f"{site}_h{h}", dict(method="reference", **cell), t=t.to_numpy(), y=y,
                  persistence=y + 100 * off, smart_persistence=y + 95 * off, climatology=y + 90 * off, cliper=y + 80 * off, **band)
            for arch, size in ERRORS.items():
                names = {}
                for seed in REPORT_SEEDS:
                    names[seed] = f"{site}_H{6 * h}_L24_P16_seed{seed}_20270101_00000{seed % 10}"
                    write(runs / arch / names[seed], dict(
                        arch=arch, **cell, seed=seed, best_model=dict(final_val=dict(rmse_day=1.0), final_test=dict(rmse_day=size)),
                        optuna=dict(best_params={}, n_trials=75, epochs=20, patience=6),
                        refit=dict(all_draws=[1, 2, 3], epochs=30, patience=8),
                        spatial=dict(patch=16), temporal=dict(history_steps_L=24),
                        data_paths=dict(manifests=paths.rel(paths.manifest_dir(site, h)), patches=paths.rel(paths.patch_dir(site)))),
                        t=t.to_numpy(), y=y, yhat=y + size * off)
                if arch == "fusion_resnet":
                    mu = y + np.hypot(SIGMA_EPI, SIGMA_A) * rng.standard_normal(len(y))
                    flat = dict(y=y, mu=mu, sigma_epi=np.full(len(y), SIGMA_EPI))
                    source = dict(method="combined_uq", arch=arch, **cell, source_runs=names)
                    write(runs / f"{arch}_combined_uq" / f"{site}_H{6 * h}", source, **flat, sigma_a=np.full(len(y), SIGMA_A))
                    write(runs / f"{arch}_swag" / f"multi_{site}_h{h}_M3",
                          dict(source, method="multiswag", protocol=dict(swa_lr=1e-3)), **flat)
                    swag_step_file(arch, h).write_text(json.dumps(dict(
                        arch=arch, hours_ahead=h, seed=42, swa_lr=1e-3, at_edge=False, variance_runs={})))
                    for seed in REPORT_SEEDS:            # three members at mu -10, mu, mu + 10
                        write(runs / f"{arch}_mc_dropout" / f"{site}_H{6 * h}_seed{seed}", dict(
                            source, method="mc_dropout", seed=seed, source_runs={seed: names[seed]}, mc_dropout=dict(n_passes=50)),
                            **dict(flat, mu=mu + {1: -10, 7: 0, 42: 10}[seed]))
                        write(runs / f"{arch}_sgld" / f"{site}_H{6 * h}_seed{seed}_lora_r8", dict(       # a useless band
                            source, method="sgld", arm="lora_r8", protocol={}, seed=seed, source_runs={seed: names[seed]}, final_test={},
                            diagnostics=dict(pred_rhat_max=1.0 + seed / 100, pred_ess_min=400, all_rhat_below_1p1=seed < 42)),
                            **dict(flat, sigma_epi=np.full(len(y), 400.0)))
    return tmp_path


def test_a_clean_grid_passes_the_audit(grid):
    errors = [f for f in load("analysis/audit_runs.py").audit() if f[0] in load("analysis/audit_runs.py").ERRORS]
    assert errors == []


@pytest.mark.parametrize("tag, change", [
    ("DATA", lambda s: s["data_paths"].update(patches="data/patches_v1/uniandes/P16")),
    ("PROTOCOL", lambda s: s["optuna"].update(n_trials=50)),
    ("FOREIGN", lambda s: s.update(ckpt="/home/someone/runs/x.pt")),
    ("SEED", lambda s: s.update(seed=13)),
    ("TORCH", lambda s: s["provenance"].update(torch="2.11.0.dev20260206+cu130")),
])
def test_the_audit_sees_each_defect(grid, tag, change):
    f = next(iter(sorted((paths.RUNS / "surface_only").glob("uniandes*/summary.json"))))
    s = json.loads(f.read_text())
    change(s)
    f.write_text(json.dumps(s))
    assert tag in {t for t, _ in load("analysis/audit_runs.py").audit()}


def test_the_audit_sees_other_samples_and_old_runs(grid):
    f = next(iter(sorted((paths.RUNS / "surface_only").glob("uniandes_H6_*/test_pred.npz"))))
    z = dict(np.load(f))
    np.savez(f, **dict(z, y=z["y"] + 1))
    old = next(iter(sorted((paths.RUNS / "fusion_resnet").glob("uniandes_H6_*"))))
    old.rename(old.with_name(old.name[:-15] + "20261201_000000"))
    assert {"SAMPLES", "KNOWN"} <= {t for t, _ in load("analysis/audit_runs.py").audit()}


@pytest.mark.parametrize("run", ["fusion_resnet_combined_uq/uniandes_H6", "fusion_resnet_mc_dropout/elpaso_H36_seed7",
                                 "fusion_resnet_swag/multi_elpaso_h3_M3"])
def test_the_audit_sees_a_band_scored_on_other_samples(grid, run):
    f = paths.RUNS / run / "test_pred.npz"
    z = dict(np.load(f))
    np.savez(f, **dict(z, y=z["y"] + 1))
    assert ("SAMPLES", run) in {(t, text.split("runs/")[-1]) for t, text in load("analysis/audit_runs.py").audit()}


def test_the_audit_dates_a_run_without_a_date_in_its_name(grid):
    f = paths.RUNS / "fusion_resnet_mc_dropout" / "elpaso_H36_seed7" / "summary.json"
    s = json.loads(f.read_text())
    s["provenance"]["written_utc"] = "2026-12-31T13:56:03+00:00"
    f.write_text(json.dumps(s))
    found = [text for t, text in load("analysis/audit_runs.py").audit() if t == "KNOWN"]
    assert len(found) == 1 and "MC_DROPOUT_LSTM" in found[0]


def test_the_audit_lists_runs_of_the_old_format(grid):
    for family, name in (("surface_only", "uniandes_H6_L24_P1_seed42_20260820_000000"), ("resnet_lstm", "elpaso_H6_seed1_20261228_235959")):
        (paths.RUNS / family / name).mkdir(parents=True)
        (paths.RUNS / family / name / "summary.json").write_text(json.dumps({"site": name.split("_")[0], "provenance": {}}))
    found = load("analysis/audit_runs.py").audit()
    for name in ("surface_only/uniandes_H6_L24_P1_seed42", "resnet_lstm/elpaso_H6_seed1"):
        assert {"KNOWN", "UNREADABLE"} <= {tag for tag, text in found if name in text}


def test_results_table(grid, monkeypatch):
    monkeypatch.setattr("sys.argv", ["x", "--skip_audit"])
    load("analysis/results_table.py").main()
    table = pd.read_csv(paths.RESULTS / "summary.csv").set_index(["sample", "site", "hours_ahead", "model"])
    row = table.loc["all", "elpaso", 3, "fusion_resnet"]
    assert row["rmse_day_mean"] == pytest.approx(50, abs=1e-3) and row["n_seeds"] == 3
    assert row["skill_day_mean"] == pytest.approx(0.5) and row["skill_day_vs_cliper_mean"] == pytest.approx(1 - 50 / 80)
    assert table.loc["on_the_hour", "elpaso", 3, "sarima"]["skill_day_mean"] == pytest.approx(0.3)
    assert ("all", "elpaso", 3, "sarima") not in table.index
    day, night = (table.loc[s, "uniandes", 6, "mlp"] for s in ("day_origin", "night_origin"))
    assert night["n_day"] > 0 and day["n_day"] + night["n_day"] == table.loc["all", "uniandes", 6, "mlp"]["n_day"]
    assert night["skill_day_vs_cliper_mean"] == pytest.approx(1 - 70 / 80)


def test_origins_are_split_by_the_sun():
    origins = pd.DatetimeIndex([f"2024-03-20 {t}" for t in ("05:00", "10:30", "11:30", "17:00", "22:30", "23:30")], tz="UTC")
    for site in SITES:                    # midnight, before and after sunrise, noon, before and after sunset
        masks = load("analysis/results_table.py").sample_masks(site, origins)
        assert masks["day_origin"].tolist() == [False, False, True, True, True, False]
        assert (masks["night_origin"] == ~masks["day_origin"]).all()


def test_clock_scores():
    """A forecast of 150 W/m2 in the dark and 60 W/m2 too much every noon, with noise that averages to zero elsewhere."""
    target = pd.date_range("2024-03-01", periods=144 * 20, freq="10min", tz="UTC")
    noon, hour = (target.hour == 17) & (target.minute == 0), target.hour
    y = np.where((hour >= 12) & (hour < 22), 500.0, 0.0)
    sign = np.where(target.dayofyear % 2 == 0, 1.0, -1.0)
    yhat = np.where(y > 0, y + np.where(noon, 60.0, 30.0 * sign), np.where(hour == 9, 150.0, 0.0))
    got = load("analysis/results_table.py").clock_scores("elpaso", target, y, yhat)
    assert 17 * 20 <= got["n_before_sunrise"] <= 19 * 20 and got["before_sunrise_over_100_pct"] == pytest.approx(100 / 3, abs=2)
    assert got["before_sunrise_mean"] == pytest.approx(1.5 * got["before_sunrise_over_100_pct"])
    assert got["repeated_error_pct"] == pytest.approx(100 * 60**2 / (60**2 + 59 * 30**2))
    assert got["rmse_day_without_it"] == pytest.approx(30 * np.sqrt(59 / 60))


def test_paired_comparison(grid):
    load("analysis/paired_comparison.py").main()
    out = json.loads((paths.RUNS / "paired_comparison" / "summary.json").read_text())
    fusion = out["fusion_vs_surface"]
    assert len(fusion) == 6 and all(t["difference"] == pytest.approx(0.3) and t["p_holm"] < 0.01 for t in fusion)
    inputs = out["surface_vs_images"]
    assert len(inputs) == 6 and all(t["difference"] == pytest.approx(0.1) for t in inputs)
    encoder = {(t["model"], t["against"]): t["difference"] for t in out["encoder"]}
    assert len(out["encoder"]) == 18 and encoder == {("graphsage", "resnet"): pytest.approx(0.1),
                                                     ("graphsage", "graphsage_fixed"): pytest.approx(0.2),
                                                     ("convgraph", "resnet"): pytest.approx(0)}
    ties = [t for t in out["model_vs_cliper"] if t["model"] == "surface_only"]            # both at 80 W/m2
    assert len(ties) == 6 and all(abs(t["difference"]) < 1e-9 for t in ties)


def test_epistemic_value():
    """The disagreement marks the larger errors when they come from it, and nothing when it is unrelated to them."""
    rng, n = np.random.default_rng(0), 144 * 60
    origins = pd.date_range("2024-01-01", periods=n, freq="10min", tz="UTC")
    sigma_a, sigma_epi, mu = rng.uniform(50, 150, n), rng.uniform(0, 200, n), np.full(n, 2000.0)
    honest = epistemic_value(mu + np.hypot(sigma_a, sigma_epi) * rng.standard_normal(n), mu, sigma_epi, sigma_a, origins, rng)
    assert honest["rmse_ratio_announced"] > 1.4
    assert honest["rmse_ratio_top_epistemic"] == pytest.approx(honest["rmse_ratio_announced"], rel=0.05)
    empty = epistemic_value(mu + sigma_a * rng.standard_normal(n), mu, sigma_epi, sigma_a, origins, rng)
    assert empty["rmse_ratio_lower"] < 1 < empty["rmse_ratio_upper"] < 1.2
    assert empty["coverage_day_aleatoric_90"] == pytest.approx(0.90, abs=0.015)


def test_ensemble_size_keeps_the_best_of_each_three_draws():
    script = load("analysis/ensemble_size.py")
    runs = {(s, d): dict(val_rmse_day=100 + (d * 7) % 5) for s in REPORT_SEEDS for d in script.NEW_DRAWS}
    assert script.chosen(runs)[:3] == [(1, 5), (1, 8), (1, 10)] and len(script.chosen(runs)) == 9


def test_predictive_bands(grid):
    load("analysis/predictive_bands.py").main()
    bands = pd.read_csv(paths.RESULTS / "bands.csv").set_index(["arch", "site", "hours_ahead", "band"])
    row = bands.loc["fusion_resnet", "uniandes", 6, "deep_ensemble"]
    assert row["coverage_day_combined_90"] == pytest.approx(0.90, abs=0.015)              # sigma_tot is the true one
    assert row["crps_day_combined"] == pytest.approx(50 * 0.5642 * 1.0, rel=0.04)         # sigma / sqrt(pi)
    assert row["crps_skill_vs_ch_peen"] == pytest.approx(1 - row["crps_day_combined"] / 60, abs=1e-3)
    same = bands.loc["fusion_resnet", "uniandes", 6, "multiswag"]
    assert same["crps_day_combined"] == row["crps_day_combined"]
    mixed = bands.loc["fusion_resnet", "uniandes", 6, "mc_dropout"]
    assert mixed["sigma_epi_day_mean"] == pytest.approx(np.sqrt(30**2 + 200 / 3), abs=1e-3)
    pooled = bands.loc["fusion_resnet", "uniandes", 6, "sgld_lora_r8"]                    # its worst seed speaks for it
    assert pooled["rhat_max"] == pytest.approx(1.42) and not pooled["converged"]
    tests = json.loads((paths.RUNS / "predictive_bands" / "summary.json").read_text())["tests"]
    assert all(t["difference"] == 0 and t["p_holm"] == 1 for t in tests["multiswag_vs_deep_ensemble"])
    assert all(t["difference"] < 0 and t["p_holm"] < 0.01 for t in tests["sgld_lora_r8_vs_deep_ensemble"])
    assert {k: len(v) for k, v in tests.items()} == dict.fromkeys(tests, 6) and "sgld_lora_r8_s1_vs_deep_ensemble" not in tests


def test_uq_figures_keep_the_networks_with_six_bands(grid, monkeypatch):
    monkeypatch.setattr(paths, "FIGURES", paths.RESULTS / "figures")
    figures = load("analysis/uq_figures.py")
    bands = figures.all_bands()
    assert list(bands) == ["fusion_resnet"]
    b = bands["fusion_resnet"]["elpaso", 1]
    np.testing.assert_allclose(figures.coverage_curve(b["y"], b["mu"], np.hypot(b["sigma_epi"], b["sigma_a"])), figures.LEVELS, atol=0.03)
    b["sigma_a"] = np.linspace(1, 100, len(b["y"]))                                       # errors now as wide as sigma_tot
    b["mu"] = b["y"] + np.hypot(b["sigma_epi"], b["sigma_a"])
    np.testing.assert_allclose(*figures.error_by_width(b), rtol=0.01)
    figures.main()
    assert {f.name for f in paths.FIGURES.glob("*.pdf")} == {"fig_uq_reliability.pdf", "fig_uq_sigma_error.pdf"}


def test_pruning_compares_each_seed_with_its_own_dense_round(grid, monkeypatch):
    monkeypatch.setattr(paths, "FIGURES", paths.RESULTS / "figures")
    size = {1: 100.0, 7: 200.0, 42: 400.0}
    for site, h, last in (("elpaso", 1, 10), ("uniandes", 6, 9)):                         # the second stops a round early
        for seed in REPORT_SEEDS:
            tuned = f"{site}_H{6 * h}_L24_P16_seed{seed}_20270101_00000{seed % 10}"
            write(paths.RUNS / "mlp_lottery" / f"{site}_h{h}_s{seed}", dict(
                method="lottery_ticket", arch="mlp", site=site, hours_ahead=h, seed=seed, source_runs={seed: tuned}, rounds_planned=10,
                rounds=[dict(round=r, remaining_frac=0.8 ** r, remaining_weights=int(1000 * 0.8 ** r), test_skill_day=0.5, collapsed=False,
                             test_rmse_day=size[seed] * (1 + 0.01 * r * (seed == 1)), attempts=[{}]) for r in range(last + 1)]))
    load("analysis/pruning.py").main()
    table = pd.read_csv(paths.RESULTS / "pruning.csv").set_index(["arch", "site", "hours_ahead", "round"])
    assert len(table) == 11 and ("mlp", "uniandes", 6, 9) not in table.index
    row = table.loc["mlp", "elpaso", 1, 10]
    assert row["change_pct"] == pytest.approx(10 / 3) and (row["change_pct_min"], row["change_pct_max"]) == pytest.approx((0, 10))
    assert (paths.FIGURES / "fig_pruning.pdf").is_file()


def test_sgld_band_pools_the_chains(tmp_path):
    mc = load("uq/sgld_multichain.py")
    y, mu = np.linspace(20, 900, 50, dtype=np.float32), np.linspace(30, 880, 50, dtype=np.float32)
    np.savez(tmp_path / "targets.npz", y_val=y, y_test=y)
    chains = [{f"{s}_draws": np.stack([mu + 30 * k, mu - 30 * k]) for s in ("val", "test")} for k in (1, 1)]
    out = mc._predictive_band(chains, tmp_path, dict(persistence_val_rmse_day=100.0, persistence_test_rmse_day=100.0), 20.0)
    z = np.load(tmp_path / "test_pred.npz")
    np.testing.assert_allclose(z["mu"], mu, rtol=1e-5)
    np.testing.assert_allclose(z["sigma_epi"], 30, rtol=1e-4)
    assert out["final_test"]["skill_day_vs_persistence"] == pytest.approx(1 - np.sqrt(np.mean((y - mu) ** 2)) / 100, abs=1e-4)


def test_the_negative_control_borrows_the_images_of_another_day():
    control = load("analysis/image_control.py")
    origins = pd.date_range("2024-01-01", periods=144 * 30, freq="10min", tz="UTC")[::3].delete(range(5, 60, 7))
    donor = control.other_day(origins, np.random.default_rng(0))
    assert sorted(donor) == list(range(len(origins)))
    assert (origins[donor].floor("D") != origins.floor("D")).all()
    assert (control.clock(origins[donor]) == control.clock(origins)).all()


def test_the_negative_control_tells_a_better_forecast_from_an_equal_one():
    control = load("analysis/image_control.py")
    origins, rng = pd.date_range("2024-01-01", periods=144 * 60, freq="10min", tz="UTC"), np.random.default_rng(0)
    y = rng.uniform(100, 900, len(origins))
    noise = rng.normal(size=(3, len(y)))
    good, bad, same = y + 50 * noise[0], y + 60 * noise[1], y + 60 * noise[2]
    better, equal = control.compare(y, good, bad, origins, 20.0), control.compare(y, bad, same, origins, 20.0)
    assert better["ci95"][1] < 0 and better["relative_difference"] == pytest.approx(-1 / 6, abs=0.02)
    assert equal["ci95"][0] < 0 < equal["ci95"][1]
