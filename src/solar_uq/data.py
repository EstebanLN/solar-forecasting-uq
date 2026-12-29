"""Datasets of satellite sequences, and the packed stores they read.

Every architecture takes its images from one FrameStore per site, so they all see the same pixels.
A manifest that asks for an image the store does not hold is an error: samples are never dropped
here, the manifests (scripts/data/build_manifests.py) are the only place where they are chosen.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


@dataclass
class TargetNormalizer:
    """Normalizes GHI targets computed from training data."""
    mean: float
    std: float

    @classmethod
    def from_train(cls, y_train: np.ndarray) -> "TargetNormalizer":
        return cls(
            mean=float(np.mean(y_train)),
            std=float(np.std(y_train) + 1e-6),
        )

    def normalize(self, y: float) -> float:
        return (y - self.mean) / self.std

    def denormalize(self, arr: np.ndarray) -> np.ndarray:
        return arr * self.std + self.mean


# ---------------------------------------------------------------------------
# Packed stores
# ---------------------------------------------------------------------------

def parse_history(raw) -> List[str]:
    """Timestamps of a `history_ts` cell, which a manifest stores as an array, a list or JSON."""
    if isinstance(raw, str):
        return json.loads(raw)
    return raw.tolist() if isinstance(raw, np.ndarray) else list(raw)


class FrameStore:
    """The satellite windows of one site, written by scripts/data/build_patch_store.py.

    A frame number is 6 * hour row + slot, one per 10-minute image. The array is memory-mapped:
    loader workers open their own map and share the page cache.
    """

    def __init__(self, root: Path):
        self.root = Path(root)
        self.hours = json.loads((self.root / "frames_index.json").read_text())
        self.valid = np.load(self.root / "frames_valid.npy").reshape(-1)
        if len(self.valid) != 6 * len(self.hours):
            raise ValueError(f"{self.root}: frames_valid.npy and frames_index.json do not match")
        self._row = {h: i for i, h in enumerate(self.hours)}
        self._array = None

    def __getstate__(self):            # a spawned worker opens its own mapping
        return {**self.__dict__, "_array": None}

    @property
    def array(self) -> np.ndarray:
        if self._array is None:
            self._array = np.load(self.root / "frames.npy", mmap_mode="r")
        return self._array

    def frame_of(self, t: pd.Timestamp) -> int:
        """Frame number of a UTC timestamp; -1 if there is no valid image."""
        h = self._row.get(f"{t:%Y%m%d_%H}")
        k = -1 if h is None else 6 * h + t.minute // 10
        return k if k >= 0 and self.valid[k] else -1

    def timestamps(self) -> pd.DatetimeIndex:
        """UTC time of every valid image."""
        k = np.flatnonzero(self.valid)
        hour = pd.to_datetime(self.hours, format="%Y%m%d_%H", utc=True)
        return hour[k // 6] + pd.to_timedelta(10 * (k % 6), unit="min")

    def locate(self, manifest: pd.DataFrame) -> np.ndarray:
        """(samples, L) frame numbers of the manifest's history; raises if any image is missing."""
        memo: dict[str, int] = {}
        rows = []
        for raw in manifest["history_ts"]:
            row = []
            for ts in parse_history(raw):
                if ts not in memo:
                    memo[ts] = self.frame_of(pd.to_datetime(ts, utc=True))
                row.append(memo[ts])
            rows.append(row)
        out = np.array(rows, dtype=np.int64)
        if (out < 0).any():
            missing = [ts for ts, k in memo.items() if k < 0]
            raise ValueError(f"{self.root}: no valid image for {len(missing)} timestamps of the manifest, "
                             f"such as {missing[0]}; rebuild the manifests from this store")
        return out

    def frame_means(self, frames: np.ndarray) -> np.ndarray:
        """(len(frames), 16) mean of each band over the window."""
        return np.stack([self.array[k // 6, k % 6].mean((1, 2)) for k in frames])

    def band_stats(self, frames: np.ndarray) -> dict[str, list[float]]:
        """Mean and standard deviation of each band over all the pixels of the given frames."""
        total, square = np.zeros(16), np.zeros(16)
        for k in frames:
            x = self.array[k // 6, k % 6].astype(np.float64)
            total += x.mean((1, 2))
            square += (x**2).mean((1, 2))
        mean = total / len(frames)
        return {"mean": mean.tolist(), "std": np.sqrt(square / len(frames) - mean**2).tolist()}

    def sequence(self, frames: np.ndarray) -> np.ndarray:
        """(L, 16, P, P) float32 copy of the given frames."""
        return self.array[frames // 6, frames % 6]


class NeighborPool:
    """Tiles around the station, written by scripts/data/build_neighbor_pool.py; same frame numbers."""

    def __init__(self, root: Path):
        self.root = Path(root)
        meta = json.loads((self.root / "pool.json").read_text())
        self.hours, self.tiles = meta["hours"], [tuple(t) for t in meta["tiles"]]
        self.calibration = np.load(self.root / "calibration.npy")
        self.valid = np.load(self.root / "tiles_valid.npy")
        self.position = np.array(self.tiles, np.float32) / np.float32(np.abs(self.tiles).max())
        self._array = None

    def __getstate__(self):
        return {**self.__dict__, "_array": None}

    def draw(self, frames: np.ndarray, k: int, fixed: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """k tiles per frame, at random among those with data: (L, k, 16, P, P) int16 counts, the (L, 2, 16)
        scale and offset that turn them into physical values, and (L, k, 2) positions.

        With fixed, the tiles of a frame depend on its number alone.
        """
        if self._array is None:
            self._array = np.load(self.root / "pool.npy", mmap_mode="r")
        hour, slot = np.divmod(frames, 6)
        picks = []
        for f, valid in zip(frames, self.valid[hour, slot]):
            have, rng = np.flatnonzero(valid), np.random.default_rng(f) if fixed else np.random
            picks.append(rng.choice(have, size=k, replace=len(have) < k))
        picks = np.stack(picks)
        return self._array[hour[:, None], slot[:, None], picks], self.calibration[hour, slot], self.position[picks]


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

def as_nodes(x: np.ndarray) -> np.ndarray:
    """(L, 16, P, P) images as (L, P*P, 16) node features, one node per pixel in row order."""
    return x.reshape(*x.shape[:2], -1).transpose(0, 2, 1).copy()


class PatchSeqDataset(Dataset):
    """
    Returns:
        x_seq : FloatTensor (L, C=16, P, P)
        y     : FloatTensor scalar, normalized
    """
    def __init__(self, manifest: pd.DataFrame, patches_root: Path, normalizer: TargetNormalizer):
        self.man = manifest.reset_index(drop=True)
        self.normalizer = normalizer
        self.store = FrameStore(patches_root)
        self.frames = self.store.locate(self.man)
        self.y = [normalizer.normalize(float(v)) for v in self.man["y"]]

    def __len__(self) -> int:
        return len(self.man)

    def images(self, i: int) -> np.ndarray:
        return self.store.sequence(self.frames[i])

    def __getitem__(self, i: int):
        return torch.from_numpy(self.images(i)), torch.tensor(self.y[i], dtype=torch.float32)


class GraphSeqDataset(PatchSeqDataset):
    """
    Returns:
        x_seq : FloatTensor (L, N=P*P, C=16)  — node features for graph models
        y     : FloatTensor scalar, normalized
    """
    def images(self, i: int) -> np.ndarray:
        return as_nodes(super().images(i))


class NeighborPoolDataset(PatchSeqDataset):
    """
    For the conv+graph hybrid (satellite-only).

    Returns:
        center_seq : FloatTensor (L, C=16, P, P)    — the station's window, per frame
        neigh_seq  : ShortTensor (L, K, C=16, P, P) — counts of K tiles drawn at random per frame
        calibration: FloatTensor (L, 2, C=16)       — scale and offset of each frame
        pos_seq    : FloatTensor (L, K, 2)          — (south, east) position of each tile, in [-1, 1]
        y          : FloatTensor scalar, normalized

    In training the draw is new every time a sample is seen (stochastic graph). With fixed_draw, for
    validation and test, each frame always gets the same tiles, so a forecast can be repeated.
    The tiles travel as the stored counts, half the size of their values, and solar_uq.input_std converts
    them on the device of the model: moving them is what limits the speed of the training.
    """
    def __init__(self, manifest: pd.DataFrame, patches_root: Path, pool_root: Path,
                 normalizer: TargetNormalizer, k_neighbors: int = 8, fixed_draw: bool = False):
        super().__init__(manifest, patches_root, normalizer)
        self.k, self.fixed_draw = k_neighbors, fixed_draw
        self.pool = NeighborPool(pool_root)
        if self.pool.hours != self.store.hours:
            raise ValueError(f"{pool_root} and {patches_root} do not cover the same hours")

    def __getitem__(self, i: int):
        x, y = super().__getitem__(i)
        return x, *map(torch.from_numpy, self.pool.draw(self.frames[i], self.k, self.fixed_draw)), y


class PatchMeanDataset(Dataset):
    """The per-band mean of each window, held in RAM.

    FlatMLP begins by averaging each window over its pixels, so an (L, C) array per sample is all it
    ever consumes. The means keep trailing 1x1 spatial dims, which makes its own averaging a no-op.
    """
    def __init__(self, manifest: pd.DataFrame, patches_root: Path, normalizer: TargetNormalizer):
        store = FrameStore(patches_root)
        frames, row = np.unique(store.locate(manifest), return_inverse=True)
        self.means = torch.from_numpy(store.frame_means(frames))[..., None, None]
        self.row = torch.from_numpy(row.reshape(len(manifest), -1))
        self.y = torch.tensor(normalizer.normalize(manifest["y"].to_numpy(float)), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return self.means[self.row[i]], self.y[i]


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def _seed_worker(worker_id: int, base_seed: int) -> None:
    """Per-worker RNG seeding. Module-level (not a closure) so it pickles
    under the 'spawn' start method."""
    worker_seed = (base_seed + worker_id) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loader(
    ds: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 4,
    seed: int = 42,
    device: str = "cpu",
) -> DataLoader:
    """Creates a reproducible DataLoader with worker seeding."""
    g = torch.Generator()
    g.manual_seed(seed)

    kwargs: dict = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        # module-level partial (not a closure) so it is picklable under the
        # 'spawn' start method used for workers below
        worker_init_fn=partial(_seed_worker, base_seed=seed),
        generator=g,
        persistent_workers=(num_workers > 0),
    )
    if num_workers > 0:
        kwargs["prefetch_factor"] = 2
        # Use the 'spawn' start method for workers instead of the default
        # 'fork'. Forking a DataLoader worker after the main process has
        # initialised CUDA inherits a live CUDA context and intermittently
        # crashes with "CUDA error: initialization error"
        # (c10::cuda::ExchangeDevice) -- the hazard that previously forced
        # num_workers=0. Spawned workers start as fresh processes with no
        # inherited CUDA context. Each opens its own map of the frame store and
        # shares the OS page cache with the others.
        kwargs["multiprocessing_context"] = torch.multiprocessing.get_context("spawn")
    return DataLoader(ds, **kwargs)


def read_history_steps_from_manifest(manifest: pd.DataFrame) -> int:
    """Infer L from the mode of history_ts list lengths (authoritative source)."""
    def _hist_len(x):
        if isinstance(x, str):
            x = json.loads(x)
        elif isinstance(x, np.ndarray):
            x = x.tolist()
        return len(x)
    return int(manifest["history_ts"].map(_hist_len).mode().iloc[0])
