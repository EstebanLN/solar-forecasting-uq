"""From downloaded days to training tensors, on a small synthetic archive.

Every stored count encodes its own band, time and position on the full disk, so a tensor read at the
end of the chain tells where and when each of its pixels came from.
"""
import importlib.util
import json
import pickle
import sys

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

from solar_uq import data as D
from solar_uq import goes, ground, paths
from solar_uq.input_std import InputStd
from solar_uq.loaders import FusionGraphSeqDataset, FusionPatchSeqDataset, SurfaceSeqDataset, compute_tab_stats

SITE = "elpaso"
DAYS = ["20230101", "20230102"]
P = 16


def script(name):
    spec = importlib.util.spec_from_file_location(name, paths.PROJECT_ROOT / f"scripts/data/{name}.py")
    mod = sys.modules[name] = importlib.util.module_from_spec(spec)     # worker processes import it by name
    spec.loader.exec_module(mod)
    return mod


def counts(day, slots, rows, cols):
    """(slots, 16, rows, cols) counts at positions of the stored region."""
    s, b, r, c = np.ix_(np.asarray(slots) + 144 * day, np.arange(16), np.asarray(rows), np.asarray(cols))
    return ((s * 7 + b * 1009 + r * 31 + c * 3) % 4000).astype(np.int16)


SCALE = np.linspace(0.01, 0.1, 16, dtype=np.float32)
OFFSET = np.linspace(-1, 170, 16, dtype=np.float32)
NO_FILE, NO_PIXEL, NO_TILE = 30, 200, 205          # slots of the record with a defect


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    mp = pytest.MonkeyPatch()
    for name in ("GOES_SITES", "GOES_REGION", "GOES_INDEX", "GROUND_ALIGNED", "MANIFESTS", "PATCHES", "NEIGHBOR_POOL"):
        mp.setattr(paths, name, root / name.lower())
    mp.setattr(paths, "GOES_CHECK", root / "goes_index" / "check.json")
    idx = pd.date_range("2023-01-01", periods=288, freq="10min", tz="UTC")
    rng = np.random.default_rng(0)
    surf = pd.DataFrame({c: rng.normal(size=288) for c in ("air_temperature_c", "wind_y", "wind_x")}, idx)
    surf["ghi"] = rng.uniform(5, 15, 288)          # never "night" nor "dead": every value counts as measured
    mp.setattr(ground, "clear_sky_ghi", lambda site, index: pd.Series(100.0, index))
    ground.ground_record.cache_clear()
    surf.iloc[100, surf.columns.get_loc("wind_x")] = np.nan
    paths.GROUND_ALIGNED.mkdir()
    surf.to_parquet(paths.ground_parquet(SITE))

    rows, cols = goes.site_window(SITE, 64)
    box_r, box_c = goes.site_window(SITE, 7 * P)
    for d, day in enumerate(DAYS):
        status = np.ones(144, np.int8)
        window = counts(d, range(144), range(rows.start, rows.stop), range(cols.start, cols.stop))
        box = counts(d, range(144), range(box_r.start, box_r.stop), range(box_c.start, box_c.stop))
        for slot in (NO_FILE, NO_PIXEL, NO_TILE):
            if slot // 144 != d:
                continue
            s = slot % 144
            if slot == NO_FILE:
                status[s], window[s], box[s] = 0, goes.FILL, goes.FILL
            elif slot == NO_PIXEL:
                window[s, 3, 0, 0] = goes.FILL      # a corner of the 64 x 64 window
            else:
                box[s, 5, 0, 0] = goes.FILL         # the north-west tile of the pool
        for folder in (paths.GOES_SITES, paths.GOES_INDEX, paths.GOES_REGION):
            (folder / "2023").mkdir(parents=True, exist_ok=True)
        np.savez(paths.GOES_SITES / f"2023/{day}.npz", **{SITE: window})
        np.savez(paths.GOES_INDEX / f"2023/{day}.npz", status=status,
                 scale=np.tile(SCALE, (144, 1)), offset=np.tile(OFFSET, (144, 1)))
        with h5py.File(paths.GOES_REGION / f"2023/{day}.h5", "w") as f:
            ds = f.create_dataset("cmi", (144, 16, *goes.SHAPE), "i2", chunks=(1, 1, goes.CHUNK, goes.CHUNK),
                                  fillvalue=goes.FILL)
            ds[:, :, box_r, box_c] = box
    script("build_patch_store").build(SITE, P, workers=2)
    script("build_neighbor_pool").build(SITE, ring=3, workers=2)
    yield idx
    mp.undo()
    ground.ground_record.cache_clear()


@pytest.fixture(scope="module")
def manifest(archive):
    bm = script("build_manifests")
    bm.SPLITS = {SITE: {"train": ("2023-01-01", "2023-01-03")}}
    with pytest.raises(SystemExit):                 # no verdict on the images yet
        bm.build(SITE, [1], P)
    paths.GOES_CHECK.write_text(json.dumps({SITE: {"pass": True, "days": 1, "days_expected": 2}}))
    with pytest.raises(SystemExit):                 # a verdict on part of the days is not enough
        bm.build(SITE, [1], P)
    paths.GOES_CHECK.write_text(json.dumps({SITE: {"pass": True, "days": 2, "days_expected": 2}}))
    bm.build(SITE, [1], P)
    return pd.read_parquet(paths.manifest_dir(SITE, 1) / "manifest_train.parquet")


def expected(t, row0, col0, size=P):
    """Physical values that the image of time t must hold from (row0, col0) of the stored region."""
    k = int((t - pd.Timestamp("2023-01-01", tz="UTC")) / pd.Timedelta(minutes=10))
    c = counts(k // 144, [k % 144], range(row0, row0 + size), range(col0, col0 + size))[0]
    return c * SCALE[:, None, None] + OFFSET[:, None, None]


def test_every_pixel_reaches_the_model_from_its_own_place_time_and_band(manifest):
    ds = D.PatchSeqDataset(manifest, paths.patch_dir(SITE, P), D.TargetNormalizer(0.0, 1.0))
    rows, cols = goes.site_window(SITE, P)
    station = goes.site_pixel(SITE)
    assert (rows.start + goes.ROW0 + P // 2, cols.start + goes.COL0 + P // 2) == station
    graph = D.GraphSeqDataset(manifest, paths.patch_dir(SITE, P), D.TargetNormalizer(0.0, 1.0))
    for i in (0, len(ds) // 2, len(ds) - 1):
        x, y = ds[i]
        assert x.dtype == torch.float32 and x.shape == (24, 16, P, P)
        assert float(y) == pytest.approx(manifest["y"][i])
        for step, ts in enumerate(manifest["history_ts"][i]):
            np.testing.assert_allclose(x[step].numpy(), expected(pd.Timestamp(ts), rows.start, cols.start), rtol=1e-5)
        nodes = graph[i][0]
        assert nodes.shape == (24, P * P, 16)
        assert torch.equal(nodes[5, 3 * P + 7], x[5, :, 3, 7])


def test_samples_are_exactly_those_with_whole_history_and_measured_target(archive, manifest):
    bad = {NO_FILE, NO_PIXEL}
    want = [i for i in range(23, 288 - 6) if not bad & set(range(i - 23, i + 1))]
    assert list(archive.get_indexer(pd.to_datetime(manifest["t_label"], utc=True))) == want
    assert (manifest["t_target"] - manifest["t_label"] == pd.Timedelta(hours=1)).all()


def test_a_regional_archive_that_differs_from_the_patches_is_refused(manifest):
    pool, tiles = script("build_neighbor_pool"), [(-P, 0), (P, 0)]
    pool.read_day(SITE, tiles, (1, DAYS[1]))
    with pytest.raises(ValueError, match="different images"):          # the first day against the images of the second
        pool.read_day(SITE, tiles, (1, DAYS[0]))


def test_origin_history_and_target_must_all_be_measured():
    bm = script("build_manifests")
    idx = pd.date_range("2023-01-01", periods=200, freq="10min", tz="UTC")
    ghi, yes = pd.Series(np.arange(200.0), idx), pd.Series(True, idx)
    measured = yes.copy()
    measured.iloc[100] = False
    man = bm.build_manifest(SITE, ghi, measured, yes, 6)
    kept = set(idx.get_indexer(man["t_label"]))
    assert set(range(23, 194)) - kept == {94} | set(range(100, 124))
    assert (man["y"].to_numpy() == idx.get_indexer(man["t_target"])).all()
    assert man["history_ts"][0] == [t.isoformat() for t in idx[:24]]


def test_a_sample_without_an_image_is_an_error_and_not_a_silent_drop(archive):
    t = archive[NO_FILE]
    man = pd.DataFrame({"y": [1.0], "history_ts": [[t.isoformat()]]})
    with pytest.raises(ValueError, match="no valid image"):
        D.PatchSeqDataset(man, paths.patch_dir(SITE, P), D.TargetNormalizer(0.0, 1.0))


def test_neighbour_tiles_come_from_their_offset_and_never_from_missing_data(archive):
    pool = D.NeighborPool(paths.neighbor_pool_dir(SITE))
    rows, cols = goes.site_window(SITE, P)
    assert len(pool.tiles) == 48 and (0, 0) not in pool.tiles
    np.random.seed(0)
    for frame, tiles in ((50, 48), (NO_TILE, 47)):
        counts, (scale, offset), position = (x[0] for x in pool.draw(np.array([frame]), tiles))
        values = goes.to_physical(counts, scale, offset)
        got = {x.tobytes() for x in values}
        want = {expected(archive[frame], rows.start + r, cols.start + c).astype(np.float32).tobytes(): (r, c)
                for r, c in pool.tiles}
        assert len(got) == tiles
        assert [want[x.tobytes()] for x in values] == [tuple(p) for p in (position * 48).round().astype(int)]
        assert {want.get(g) for g in got} == set(pool.tiles) - ({(-48, -48)} if frame == NO_TILE else set())


class Echo(torch.nn.Module):
    def forward(self, *xs):
        return xs


def test_convgraph_reads_the_centre_of_the_other_models_and_the_physical_value_of_its_tiles(manifest):
    norm = D.TargetNormalizer(0.0, 1.0)
    ds = D.NeighborPoolDataset(manifest, paths.patch_dir(SITE, P), paths.neighbor_pool_dir(SITE), norm)
    centre, tiles, calibration, position, _ = ds[3]
    assert torch.equal(centre, D.PatchSeqDataset(manifest, paths.patch_dir(SITE, P), norm)[3][0])
    assert tiles.shape == (24, 8, 16, P, P) and tiles.dtype == torch.int16 and position.dtype == torch.float32
    model = InputStd(Echo(), dict(mean=[0.5] * 16, std=[2.0] * 16))
    values = goes.to_physical(tiles.numpy(), *(c[:, None] for c in calibration.numpy().swapaxes(0, 1)))
    seen = model(centre[None], tiles[None], calibration[None], position[None])
    assert len(seen) == 3 and torch.equal(seen[1][0], (torch.from_numpy(values) - 0.5) / 2.0)
    assert not torch.equal(ds[3][1], tiles)         # training draws again
    ds = D.NeighborPoolDataset(manifest, paths.patch_dir(SITE, P), paths.neighbor_pool_dir(SITE), norm, fixed_draw=True)
    assert torch.equal(ds[3][1], ds[3][1]) and torch.equal(ds[3][3][1], ds[4][3][0])    # one draw per frame
    alone, workers = (list(D.make_loader(ds, 16, shuffle=False, num_workers=n)) for n in (0, 2))
    assert all(torch.equal(u, v) for a, b in zip(alone, workers, strict=True) for u, v in zip(a, b))


def test_flat_mlp_reads_the_mean_of_the_same_patch(manifest):
    norm, patches = D.TargetNormalizer(1.0, 2.0), paths.patch_dir(SITE, P)
    mean, whole = D.PatchMeanDataset(manifest, patches, norm), D.PatchSeqDataset(manifest, patches, norm)
    for i in (0, 77):
        torch.testing.assert_close(mean[i][0], whole[i][0].mean((2, 3), keepdim=True))
        torch.testing.assert_close(mean[i][1], whole[i][1])


def test_band_statistics_are_those_of_the_training_images(manifest):
    meta = json.loads((paths.manifest_dir(SITE, 1) / "dataset_meta.json").read_text())["bands"]
    store = D.FrameStore(paths.patch_dir(SITE, P))
    x = store.sequence(np.unique(store.locate(manifest))).astype(np.float64)
    np.testing.assert_allclose(meta["mean"], x.mean((0, 2, 3)))
    np.testing.assert_allclose(meta["std"], x.std((0, 2, 3)))


def test_ground_record_uses_one_label_convention(tmp_path, monkeypatch):
    """The Uniandes logger labels the end of each interval; the table labels its start at both sites."""
    monkeypatch.setattr(paths, "GROUND_ALIGNED", tmp_path)
    idx = pd.date_range("2024-01-01", periods=6, freq="10min", tz="UTC")
    raw = pd.DataFrame({"ghi": np.arange(6.0), "air_temperature_c": 20.0, "wind_speed_ms": 2.0,
                        "wind_direction_deg": 90.0}, idx)
    raw.to_parquet(paths.ground_parquet("uniandes"))
    ground.ground_record.cache_clear()
    rec = ground.ground_record("uniandes")
    ground.ground_record.cache_clear()
    assert rec.index[0] == idx[0] - pd.Timedelta("10min") and rec["ghi"].tolist() == list(range(6))
    assert np.allclose(rec["wind_x"], -2.0) and np.allclose(rec["wind_y"], 0.0)         # an easterly blows west


def test_fusion_and_surface_models_see_the_same_samples_and_features(manifest):
    norm = D.TargetNormalizer.from_train(manifest["y"].to_numpy())
    patches = paths.patch_dir(SITE, P)
    stats = compute_tab_stats(manifest, norm, SITE)
    fr = FusionPatchSeqDataset(manifest, patches, norm, SITE, stats)
    fg = FusionGraphSeqDataset(manifest, patches, norm, SITE, stats)
    so = SurfaceSeqDataset(manifest, norm, SITE, stats)
    record = pd.read_parquet(paths.ground_parquet(SITE))
    ts = manifest["history_ts"][40][-1]
    x, tab, y = fr[40]
    assert torch.equal(x, D.PatchSeqDataset(manifest, patches, norm)[40][0])
    assert torch.equal(tab, fg[40][1]) and torch.equal(tab, so[40][0]) and torch.equal(y, so[40][1])
    t = pd.Timestamp(ts)
    raw = tab[-1].numpy() * stats["std"] + stats["mean"]
    assert raw[1] == pytest.approx(record.loc[t, "ghi"] / 100, abs=1e-4)
    assert raw[0] == pytest.approx(norm.normalize(record.loc[t, "ghi"]), abs=1e-4)
    assert raw[4] == pytest.approx(record.loc[t, "wind_x"], abs=1e-4)
    assert raw[7] == pytest.approx(np.sin(2 * np.pi * (t.hour + t.minute / 60) / 24), abs=1e-4)
    full = torch.cat([so[i][0] for i in range(len(so))])
    assert torch.isfinite(full).all()               # the missing wind was replaced


def test_loader_workers_read_the_same_tensors(manifest):
    ds = D.PatchSeqDataset(manifest, paths.patch_dir(SITE, P), D.TargetNormalizer(0.0, 1.0))
    ds[0]                                           # opens the map, which must not be pickled
    assert len(pickle.dumps(ds)) < 5_000_000
    alone = [b for b in D.make_loader(ds, 16, shuffle=True, num_workers=0, seed=3)]
    workers = [b for b in D.make_loader(ds, 16, shuffle=True, num_workers=2, seed=3)]
    for a, b in zip(alone, workers, strict=True):
        assert all(torch.equal(u, v) for u, v in zip(a, b))


def test_the_negative_control_moves_the_images_and_not_the_target(manifest):
    from tests.test_analysis import load
    control, norm, patches = load("analysis/image_control.py"), D.TargetNormalizer(1.0, 2.0), paths.patch_dir(SITE, P)
    donor = np.roll(np.arange(len(manifest)), 5)
    for kind in (D.PatchSeqDataset, D.GraphSeqDataset, D.PatchMeanDataset):
        own, lent = kind(manifest, patches, norm), kind(manifest, patches, norm)
        control.lend_images(lent, donor)
        torch.testing.assert_close(lent[3][0], own[int(donor[3])][0])
        assert not torch.equal(lent[3][0], own[3][0]) and lent[3][1] == own[3][1]
