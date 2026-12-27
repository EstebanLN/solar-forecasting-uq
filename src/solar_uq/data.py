"""Dataset classes and data-loading utilities for satellite patch sequences."""
from __future__ import annotations

import json
import mmap
import random
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, get_worker_info

# ---------------------------------------------------------------------------
# Target normalizer
# ---------------------------------------------------------------------------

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
# Patch file helpers
# ---------------------------------------------------------------------------

def patch_path_for_timestamp(t: pd.Timestamp, patches_root: Path) -> Path:
    """`patches_root / YYYY / MM / YYYYMMDD_HH_patch.npz`"""
    fname = f"{t.strftime('%Y%m%d')}_{t.strftime('%H')}_patch.npz"
    return patches_root / t.strftime("%Y") / t.strftime("%m") / fname


def slot_for_timestamp(t: pd.Timestamp) -> int:
    """10-min slot index within the hour (0-5)."""
    return int(t.strftime("%M")) // 10


def _load_patch_npz_nocache(path_str: str) -> np.ndarray:
    """Load patch file from disk.  Returns float16 array (6, 16, P, P)."""
    with np.load(Path(path_str)) as d:
        return d["patch"]


@lru_cache(maxsize=16)
def _load_patch_npz_maincache(path_str: str) -> np.ndarray:
    return _load_patch_npz_nocache(path_str)


# Process-wide cache populated by preload_patch_cache().  Left empty unless a
# caller opts in, so scripts that never call preload_patch_cache() keep the
# exact old per-process/main-only lru_cache behavior below.
_PATCH_CACHE: dict[str, np.ndarray] = {}
# Roots whose whole store is in _PATCH_CACHE. A miss in the cache only proves a
# file is absent for these roots; any other root must be checked on disk.
_PRELOADED_ROOTS: set[str] = set()


class FrameStore:
    """Every frame of a patch store in one memory-mapped array, `<patches_root>/frames.npy`.

    float32 (n_hours, 6, 16, P, P), non-finite pixels already set to 0, hours in the order of
    `frames_index.json`. Written by scripts/data/pack_patch_frames.py from the per-hour .npz
    files, which stay the source. The datasets read it when it exists: opening L .npz files and
    parsing L timestamps per sample, in every epoch, left the GPU idle most of the time. The
    tensors are identical either way (tests/test_frame_store.py).
    """

    def __init__(self, patches_root: Path):
        self.root = Path(patches_root)
        self.hours = json.loads((self.root / "frames_index.json").read_text())
        self._row = {h: i for i, h in enumerate(self.hours)}
        self._frames = None

    @classmethod
    def open(cls, patches_root: Path) -> "FrameStore | None":
        root = Path(patches_root)
        return cls(root) if (root / "frames_index.json").exists() else None

    def __getstate__(self):            # a spawned worker opens its own mapping
        return {**self.__dict__, "_frames": None}

    @property
    def array(self) -> np.ndarray:
        if self._frames is None:
            self._frames = np.load(self.root / "frames.npy", mmap_mode="r")
            if len(self._frames) != len(self.hours):
                raise ValueError(f"{self.root}: frames.npy and frames_index.json do not match")
        return self._frames

    def locate(self, history) -> np.ndarray:
        """(n_samples, L) frame numbers (6 * hour + slot) of the `history_ts` column; -1 = absent."""
        memo: dict[str, int] = {}
        out = []
        for raw in history:
            row = []
            for ts_str in _parse_history_ts(raw):
                k = memo.get(ts_str)
                if k is None:
                    t = pd.to_datetime(ts_str, utc=True)
                    h = self._row.get(t.strftime("%Y%m%d_%H"))
                    k = memo[ts_str] = -1 if h is None else 6 * h + slot_for_timestamp(t)
                row.append(k)
            out.append(row)
        return np.array(out, dtype=np.int64)

    def sequence(self, frames: np.ndarray) -> np.ndarray:
        """(L, 16, P, P) float32 copy of the given frame numbers."""
        return self.array[frames // 6, frames % 6]


def preload_patch_cache(patches_root: Path) -> None:
    """Eagerly load every patch .npz file under *patches_root* into RAM.

    With a packed store (FrameStore) the cache holds views of the memory map instead, which all
    processes share.

    A full patch store is <1GB per site (P16), so it fits comfortably next to
    model/optimizer state. Call this once in the main process, before training
    starts, so every load_patch_npz() call becomes a dict lookup instead of a
    disk read + npz decompression on every access, every epoch.

    Note: train_loader deliberately uses num_workers=0 (see the training
    scripts), so this cache is read directly by the main process rather than
    inherited by forked workers via copy-on-write — forking a DataLoader
    worker after the process has touched CUDA can crash with "CUDA error:
    initialization error", so workers are avoided rather than relied upon.
    """
    patches_root = Path(patches_root)
    store = FrameStore.open(patches_root)
    if store is not None:
        for i, h in enumerate(store.hours):
            _PATCH_CACHE[str(patches_root / h[:4] / h[4:6] / f"{h}_patch.npz")] = store.array[i]
        _PRELOADED_ROOTS.add(str(patches_root))
        print(f"[data] Mapped {len(store.hours)} packed patch hours from {patches_root}.")
        return
    n_loaded = 0
    for p in sorted(patches_root.rglob("*_patch.npz")):
        key = str(p)
        if key not in _PATCH_CACHE:
            with np.load(p) as d:
                _PATCH_CACHE[key] = d["patch"]
            n_loaded += 1
    _PRELOADED_ROOTS.add(str(patches_root))
    print(f"[data] Preloaded {n_loaded} patch files from {patches_root} "
          f"({len(_PATCH_CACHE)} total cached).")


def load_patch_npz(path_str: str) -> np.ndarray:
    """Worker-safe loader.

    Uses the process-wide cache from preload_patch_cache() when populated;
    otherwise falls back to the legacy behavior (cached only in the main
    process, to avoid RAM blowup from uncoordinated per-worker caches).
    """
    if path_str in _PATCH_CACHE:
        return _PATCH_CACHE[path_str]
    if get_worker_info() is None:
        return _load_patch_npz_maincache(path_str)
    return _load_patch_npz_nocache(path_str)


def _parse_history_ts(raw) -> List[str]:
    if isinstance(raw, str):
        return json.loads(raw)
    if isinstance(raw, np.ndarray):
        return raw.tolist()
    return list(raw)


def drop_unmeasured(manifest: pd.DataFrame, bad: pd.Series) -> pd.DataFrame:
    """Drop the rows whose target, origin or any history step is flagged in ``bad``
    (solar_uq.clearsky.not_measured, one flag per ground timestamp)."""
    steps = manifest["history_ts"].map(_parse_history_ts).tolist()
    flat = pd.to_datetime(np.concatenate(steps), utc=True)
    flags = bad.reindex(flat).to_numpy(bool).reshape(len(manifest), -1).any(axis=1)
    for col in ("t_label", "t_target"):
        flags |= bad.reindex(pd.to_datetime(manifest[col], utc=True)).to_numpy(bool)
    return manifest[~flags].reset_index(drop=True)


def filter_missing_patches(manifest: pd.DataFrame, patches_root: Path) -> pd.DataFrame:
    """Drop manifest rows where any history_ts patch file is absent.

    Checks the in-memory cache (if preload_patch_cache() was called for this
    root) instead of hitting the filesystem per row/timestamp. A cache filled
    from a different root must not be consulted: every row would look missing
    and be dropped.
    """
    patches_root = Path(patches_root)
    use_cache = str(patches_root) in _PRELOADED_ROOTS
    store = FrameStore.open(patches_root)

    def _all_present(row) -> bool:
        for ts_str in _parse_history_ts(row["history_ts"]):
            t = pd.to_datetime(ts_str, utc=True)
            path = patch_path_for_timestamp(t, patches_root)
            if use_cache:
                if str(path) not in _PATCH_CACHE:
                    return False
            elif not path.exists():
                return False
        return True

    if store is not None:
        mask = pd.Series((store.locate(manifest["history_ts"]) >= 0).all(axis=1), index=manifest.index)
    else:
        mask = manifest.apply(_all_present, axis=1)
    n_dropped = (~mask).sum()
    if n_dropped:
        print(f"[data] Dropped {n_dropped}/{len(manifest)} samples with missing patches.")
    return manifest[mask].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

def _index_frames(ds) -> None:
    """Frame numbers and normalised targets of every sample, once, when the store is packed."""
    ds._store = FrameStore.open(ds.patches_root)
    if ds._store is not None:
        ds._frames = ds._store.locate(ds.man["history_ts"])
        ds._y = [ds.normalizer.normalize(float(v)) for v in ds.man["y"]]


class PatchSeqDataset(Dataset):
    """
    Returns:
        x_seq : FloatTensor (L, C=16, P, P)
        y     : FloatTensor scalar, normalized
    """
    def __init__(
        self,
        manifest: pd.DataFrame,
        patches_root: Path,
        normalizer: TargetNormalizer,
    ):
        self.patches_root = Path(patches_root)
        self.man = filter_missing_patches(manifest, self.patches_root)
        self.normalizer = normalizer
        _index_frames(self)

    def __len__(self) -> int:
        return len(self.man)

    def __getitem__(self, i: int):
        if self._store is not None:
            return torch.from_numpy(self._store.sequence(self._frames[i])), torch.tensor(self._y[i], dtype=torch.float32)
        row = self.man.iloc[i]
        y = self.normalizer.normalize(float(row["y"]))
        history_ts = _parse_history_ts(row["history_ts"])

        frames = []
        for ts_str in history_ts:
            t = pd.to_datetime(ts_str, utc=True)
            p = patch_path_for_timestamp(t, self.patches_root)
            slot = slot_for_timestamp(t)

            if not p.exists():
                raise FileNotFoundError(f"Missing patch file: {p}")

            arr = load_patch_npz(str(p))   # (6, 16, P, P) float16
            frame = arr[slot]              # (16, P, P)
            frame = np.nan_to_num(frame, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
            frames.append(frame)

        x_seq = np.stack(frames, axis=0)  # (L, 16, P, P)
        return torch.from_numpy(x_seq), torch.tensor(y, dtype=torch.float32)


class GraphSeqDataset(Dataset):
    """
    Returns:
        x_seq : FloatTensor (L, N=P*P, C=16)  — node features for graph models
        y     : FloatTensor scalar, normalized
    """
    def __init__(
        self,
        manifest: pd.DataFrame,
        patches_root: Path,
        normalizer: TargetNormalizer,
    ):
        self.patches_root = Path(patches_root)
        self.man = filter_missing_patches(manifest, self.patches_root)
        self.normalizer = normalizer
        _index_frames(self)

    def __len__(self) -> int:
        return len(self.man)

    def __getitem__(self, i: int):
        if self._store is not None:
            x = self._store.sequence(self._frames[i])             # (L, 16, P, P)
            x = x.reshape(*x.shape[:2], -1).transpose(0, 2, 1)     # (L, P*P, 16)
            return torch.from_numpy(x.copy()), torch.tensor(self._y[i], dtype=torch.float32)
        row = self.man.iloc[i]
        y = self.normalizer.normalize(float(row["y"]))
        history_ts = _parse_history_ts(row["history_ts"])

        frames = []
        for ts_str in history_ts:
            t = pd.to_datetime(ts_str, utc=True)
            p = patch_path_for_timestamp(t, self.patches_root)
            slot = slot_for_timestamp(t)

            if not p.exists():
                raise FileNotFoundError(f"Missing patch file: {p}")

            arr = load_patch_npz(str(p))   # (6, 16, P, P) float16
            frame = arr[slot]              # (16, P, P)
            frame = np.nan_to_num(frame, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

            # (16, P, P) -> (P*P, 16)  node-feature layout
            C, P1, P2 = frame.shape
            node_feats = np.transpose(frame, (1, 2, 0)).reshape(P1 * P2, C)
            frames.append(node_feats)

        x_seq = np.stack(frames, axis=0)  # (L, N, 16)
        return torch.from_numpy(x_seq), torch.tensor(y, dtype=torch.float32)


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
        # inherited CUDA context, so the race disappears and parallel data
        # loading is safe. Spawn workers do not share the main process's
        # in-RAM patch cache (they read patches from disk, warmed by the OS
        # page cache), yet still roughly halve per-batch loading time by
        # parallelising across cores -- verified on this data.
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


# ---------------------------------------------------------------------------
# Neighbour-pool dataset (conv centre + GraphSAGE over K random neighbour tiles)
# ---------------------------------------------------------------------------

def neighpool_path_for_timestamp(t: pd.Timestamp, pool_root: Path) -> Path:
    """`pool_root / YYYY / MM / YYYYMMDD_HH_neighpool.npy` (array (M,6,16,P,P)).

    Stored as a raw .npy (not .npz) so it can be memory-mapped: spawned
    DataLoader workers each open the mmap and share the OS page cache, with no
    per-access zip parse and no 60 GB RAM copy — this is what makes parallel
    (num_workers>0) dataloading feed the GPU for the conv+graph model.
    """
    fname = f"{t.strftime('%Y%m%d')}_{t.strftime('%H')}_neighpool.npy"
    return Path(pool_root) / t.strftime("%Y") / t.strftime("%m") / fname


def _load_pool_mmap(path_str: str) -> np.ndarray:
    """Memory-map a neighbour-pool .npy (lazy; only touched pages are read, and
    the OS page cache serves them fast across workers). NOT cached: each memmap
    holds an open file descriptor, so caching thousands across several workers
    hit the OS open-file limit (OSError: Too many open files). Opening is cheap;
    the returned memmap is dereferenced at the end of __getitem__ so its fd is
    released. Callers copy the needed slice (fancy index + nan_to_num)."""
    return np.load(path_str, mmap_mode="r")


_POOL_HEADERS: dict[int, tuple] = {}


def _map_pool(path_str: str) -> np.ndarray:
    """_load_pool_mmap without parsing the .npy header again for files of a size already seen
    (float16, (M, 6, 16, P, P) with one P per store: the size fixes M and so the header)."""
    with open(path_str, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    head = _POOL_HEADERS.get(len(mm))
    if head is None:
        a = _load_pool_mmap(path_str)
        head = _POOL_HEADERS[len(mm)] = (a.shape, a.dtype, a.offset)
    shape, dtype, offset = head
    return np.ndarray(shape, dtype, buffer=mm, offset=offset)


@lru_cache(maxsize=2048)
def _load_pool_cached(path_str: str) -> np.ndarray:
    """Parse a neighbour-pool .npz once and reuse it (fallback path). Works for
    sequential access (val/test); under shuffled training the access order is
    random so this LRU thrashes — use preload_pool_cache() for training instead.
    Returned array is treated read-only (callers copy via fancy-index + nan_to_num).
    """
    with np.load(path_str) as d:
        return d["pool"]


# Full-store RAM cache for neighbour pools. Unlike the LRU above this survives
# shuffled access. Populated only if preload_pool_cache() is called; the pool
# store is ~60 GB (float16), so this needs a main process with num_workers=0
# (spawned workers would each need their own copy).
_POOL_CACHE: dict = {}


def preload_pool_cache(pool_root: Path) -> None:
    """Eagerly load every neighbour-pool .npz under *pool_root* into RAM, keyed
    by absolute path string, so each __getitem__ becomes a dict lookup instead
    of a per-access npz parse (which starved the GPU under shuffled training)."""
    pool_root = Path(pool_root)
    n = 0
    for p in sorted(pool_root.rglob("*_neighpool.npz")):
        key = str(p)
        if key in _POOL_CACHE:
            continue
        with np.load(p) as d:
            _POOL_CACHE[key] = d["pool"]
        n += 1
    print(f"[data] Preloaded {n} neighbour-pool files from {pool_root} "
          f"({len(_POOL_CACHE)} total cached).")


class NeighborPoolDataset(Dataset):
    """
    For the conv+graph hybrid (satellite-only).

    Returns:
        center_seq : FloatTensor (L, C=16, P, P)   — exact site crop per frame
        neigh_seq  : FloatTensor (L, K, C=16, P, P) — K tiles drawn AT RANDOM per
                     frame from the per-hour neighbour pool (no fixed set)
        y          : FloatTensor scalar, normalized

    The random draw happens in __getitem__, so the K neighbour nodes vary every
    time a sample is seen (stochastic graph, as agreed).
    """
    def __init__(
        self,
        manifest: pd.DataFrame,
        patches_root: Path,
        pool_root: Path,
        normalizer: TargetNormalizer,
        k_neighbors: int = 8,
    ):
        self.patches_root = Path(patches_root)
        self.pool_root = Path(pool_root)
        self.k = k_neighbors
        self.normalizer = normalizer
        self.man = filter_missing_patches(manifest, self.patches_root)
        _index_frames(self)

    def __len__(self) -> int:
        return len(self.man)

    def _packed_item(self, i: int):
        """Same tensors and same random draws as below, without per-frame date parsing."""
        frames = self._frames[i]
        nframes = []
        for h, slot in zip(*divmod(frames, 6)):
            pslot = _map_pool(self._pool_file(self._store.hours[h]))[:, slot]
            M = pslot.shape[0]
            idx = np.random.choice(M, size=self.k, replace=(M < self.k))
            sel = pslot[idx].astype(np.float32)
            sel[~np.isfinite(sel)] = 0.0
            nframes.append(sel)
        return (torch.from_numpy(self._store.sequence(frames)),
                torch.from_numpy(np.stack(nframes, axis=0)),
                torch.tensor(self._y[i], dtype=torch.float32))

    def _pool_file(self, hour: str) -> str:
        return f"{self.pool_root}/{hour[:4]}/{hour[4:6]}/{hour}_neighpool.npy"

    def __getitem__(self, i: int):
        if self._store is not None:
            return self._packed_item(i)
        row = self.man.iloc[i]
        y = self.normalizer.normalize(float(row["y"]))
        history_ts = _parse_history_ts(row["history_ts"])

        cframes, nframes = [], []
        for ts_str in history_ts:
            t = pd.to_datetime(ts_str, utc=True)
            slot = slot_for_timestamp(t)

            # centre crop (reuse the cached P16 patch store)
            carr = load_patch_npz(str(patch_path_for_timestamp(t, self.patches_root)))  # (6,16,P,P)
            cframe = np.nan_to_num(carr[slot], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
            cframes.append(cframe)                                                       # (16,P,P)

            # neighbour pool → pick K at random (no replacement) for this frame
            npth = str(neighpool_path_for_timestamp(t, self.pool_root))
            pslot = _load_pool_mmap(npth)[:, slot]            # (M, 16, P, P) via mmap
            M = pslot.shape[0]
            idx = np.random.choice(M, size=self.k, replace=(M < self.k))
            sel = np.nan_to_num(pslot[idx], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
            nframes.append(sel)                                                          # (K,16,P,P)

        center_seq = np.stack(cframes, axis=0)      # (L, 16, P, P)
        neigh_seq  = np.stack(nframes, axis=0)      # (L, K, 16, P, P)
        return (torch.from_numpy(center_seq),
                torch.from_numpy(neigh_seq),
                torch.tensor(y, dtype=torch.float32))


class MeanPatchCache(Dataset):
    """A patch dataset reduced once to its per-channel spatial mean, held in RAM.

    FlatMLP begins by averaging each patch over its pixels, so all it ever
    consumes is an (L, C) array per sample. Reading and decoding L full patches
    per sample per epoch to then average them made an MLP epoch cost as much as
    a convolutional one: about 500 s, which put a 4-chain, 2500-epoch SGLD run
    at two months. One pass builds the means; afterwards an epoch is a tensor
    lookup. The mean is returned with trailing 1x1 spatial dims so FlatMLP's own
    averaging is a no-op and the model code is untouched. Equal to the uncached
    path up to float rounding in the order of summation.
    """

    def __init__(self, base: Dataset, batch_size: int = 256, num_workers: int = 4):
        loader = DataLoader(base, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        xs, ys = [], []
        for x, y in loader:
            xs.append(x.mean(dim=(-2, -1), keepdim=True).float())
            ys.append(y.float())
        self.x = torch.cat(xs)
        self.y = torch.cat(ys)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, i: int):
        return self.x[i], self.y[i]
