"""Training from the packed frame store gives the same tensors as reading the per-hour files."""
import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import solar_uq.data as D
from solar_uq.loaders.fusion_dataset import FusionGraphSeqDataset, FusionPatchSeqDataset

_spec = importlib.util.spec_from_file_location(
    "pack_patch_frames", Path(__file__).resolve().parents[1] / "scripts/data/pack_patch_frames.py")
PK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PK)
L, P = 4, 4


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "_PATCH_CACHE", {})
    monkeypatch.setattr(D, "_PRELOADED_ROOTS", set())
    rng = np.random.default_rng(0)
    hours = pd.date_range("2024-12-31 20:00", periods=10, freq="h", tz="UTC").delete(6)   # one hour absent
    root = tmp_path / "P4"
    for t in hours:
        x = rng.normal(size=(6, 16, P, P)).astype(np.float16)
        x[rng.random(x.shape) < 0.05] = np.nan
        x[0, 0, 0, 0] = np.inf
        f = D.patch_path_for_timestamp(t, root)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, patch=x)
    ts = pd.date_range(hours[0], hours[-1] + pd.Timedelta("50min"), freq="10min")
    man = pd.DataFrame([dict(y=float(rng.uniform(0, 900)), t_label=ts[i],
                             history_ts=[t.isoformat() for t in ts[i - L:i]]) for i in range(L, len(ts))])
    surf = pd.DataFrame(rng.normal(size=(len(ts), 2)), index=ts, columns=["ghi", "wind_x"])
    surf.to_parquet(tmp_path / "surf.parquet")
    return man, root, D.TargetNormalizer.from_train(man["y"].to_numpy()), tmp_path / "surf.parquet"


def _datasets(world):
    man, root, norm, surf = world
    stats = FusionPatchSeqDataset.compute_tab_stats(man, root, norm, surf, seed=0)
    return [D.PatchSeqDataset(man, root, norm), D.GraphSeqDataset(man, root, norm),
            FusionPatchSeqDataset(man, root, norm, surf, tab_stats=stats),
            FusionGraphSeqDataset(man, root, norm, surf, tab_stats=stats)]


def _items(ds):
    return [ds[i] for i in range(len(ds))]


def test_packed_store_gives_the_same_tensors(world):
    before = [_items(ds) for ds in _datasets(world)]
    PK.pack(world[1])
    packed = _datasets(world)
    for ds, ref in zip(packed, before):
        assert ds._store is not None
        assert len(ds) == len(ref) < len(world[0])       # the rows over the absent hour are dropped
        for got in (_items(ds), _items(pickle.loads(pickle.dumps(ds)))):
            for a, b in zip(got, ref):
                for u, v in zip(a, b):
                    assert u.dtype == v.dtype and torch.equal(u, v)


def test_loader_batches_do_not_change(world):
    def batches():
        torch.manual_seed(0)
        loader = D.make_loader(_datasets(world)[1], 4, shuffle=True, num_workers=2, seed=7)
        return [b for _ in range(2) for b in loader] + [[torch.rand(3)]]
    ref = batches()
    PK.pack(world[1])
    for a, b in zip(batches(), ref, strict=True):
        assert all(torch.equal(u, v) for u, v in zip(a, b, strict=True))


def test_preload_reads_the_packed_store(world):
    PK.pack(world[1])
    D.preload_patch_cache(world[1])
    f = next(world[1].rglob("*_patch.npz"))
    assert np.array_equal(D.load_patch_npz(str(f)), PK.clean(f))


def test_neighbour_pool_keeps_tensors_and_random_draws(world, tmp_path):
    man, root, norm, _ = world
    rng = np.random.default_rng(1)
    for j, f in enumerate(sorted(root.rglob("*_patch.npz"))):
        x = rng.normal(size=(5 + j % 2, 6, 16, P, P)).astype(np.float16)
        x[rng.random(x.shape) < 0.05] = np.nan
        x[0, 0, 0, 0, 0] = -np.inf
        g = tmp_path / "pool" / f.parent.relative_to(root) / f.name.replace("_patch.npz", "_neighpool.npy")
        g.parent.mkdir(parents=True, exist_ok=True)
        np.save(g, x)

    def items():
        ds = D.NeighborPoolDataset(man, root, tmp_path / "pool", norm, k_neighbors=3)
        np.random.seed(5)
        return _items(ds)
    ref = items()
    PK.pack(root)
    for a, b in zip(items(), ref, strict=True):
        for u, v in zip(a, b, strict=True):
            assert u.dtype == v.dtype and torch.equal(u, v)
