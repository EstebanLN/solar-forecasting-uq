"""Datasets with the station's surface measurements: fusion (satellite + surface) and surface only.

The fusion datasets return (sat_seq, tab_seq, y) and the surface-only one (tab_seq, y). The tabular
vector of a history step has the columns of FEATURES: the GHI normalised like the target, the
clear-sky index, air temperature (deg C), the wind components (m/s), and the sine and cosine of the
day of the year and of the UTC hour. The measured ones come from solar_uq.ground, the same way at
both sites. A value missing from the record is replaced by the training median of its column.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from solar_uq.data import FrameStore, TargetNormalizer, as_nodes, parse_history
from solar_uq.ground import ground_record

MEASURED = ["ghi", "clear_sky_index", "air_temperature_c", "wind_y", "wind_x"]
FEATURES = MEASURED + ["doy_sin", "doy_cos", "hour_sin", "hour_cos"]


def feature_table(times: List[str], site: str, medians: Dict[str, float],
                  normalizer: TargetNormalizer) -> np.ndarray:
    """(len(times), len(FEATURES)) float32 features before standardisation."""
    t = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    out = ground_record(site)[MEASURED].reindex(t).fillna(medians)
    out["ghi"] = normalizer.normalize(out["ghi"])
    day, hour = 2 * np.pi * t.dayofyear / 365.25, 2 * np.pi * (t.hour + t.minute / 60) / 24
    out["doy_sin"], out["doy_cos"], out["hour_sin"], out["hour_cos"] = np.sin(day), np.cos(day), np.sin(hour), np.cos(hour)
    return out[FEATURES].to_numpy(np.float32)


def compute_tab_stats(manifest: pd.DataFrame, normalizer: TargetNormalizer, site: str) -> Dict:
    """Mean, std and imputation medians over every history step of the TRAINING manifest, each counted once."""
    times = sorted({ts for h in manifest["history_ts"] for ts in parse_history(h)})
    medians = ground_record(site)[MEASURED].reindex(pd.to_datetime(times, utc=True)).median().to_dict()
    x = feature_table(times, site, medians, normalizer).astype(np.float64)
    return {"mean": x.mean(axis=0).tolist(), "std": (x.std(axis=0) + 1e-6).tolist(), "medians": medians}


class SurfaceSeqDataset(Dataset):
    """Surface-only counterpart of the fusion datasets: returns (tab_seq, y).

    The tabular vector contains GHI at the forecast origin, which is exactly the persistence
    predictor, so the fusion gain is measured against this model, on the same samples.
    """

    def __init__(self, manifest: pd.DataFrame, normalizer: TargetNormalizer, site: str, tab_stats: Dict):
        self.man = manifest.reset_index(drop=True)
        self.normalizer = normalizer
        history = [parse_history(h) for h in self.man["history_ts"]]
        times = sorted({ts for h in history for ts in h})
        table = feature_table(times, site, tab_stats["medians"], normalizer)
        table = (table - np.float32(tab_stats["mean"])) / np.float32(tab_stats["std"])
        row = {ts: i for i, ts in enumerate(times)}
        self.tab = torch.from_numpy(table[np.array([[row[ts] for ts in h] for h in history])])
        self.y = torch.tensor([normalizer.normalize(float(v)) for v in self.man["y"]], dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.man)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.tab[i], self.y[i]


class FusionPatchSeqDataset(SurfaceSeqDataset):
    """Returns (sat_seq, tab_seq, y):

        sat_seq  : FloatTensor (L, C=16, P, P) — satellite patch sequence
        tab_seq  : FloatTensor (L, 9)          — standardised surface features
        y        : FloatTensor ()              — normalised GHI target at t+H
    """

    def __init__(self, manifest: pd.DataFrame, patches_root: Path, normalizer: TargetNormalizer,
                 site: str, tab_stats: Dict):
        super().__init__(manifest, normalizer, site, tab_stats)
        self.store = FrameStore(patches_root)
        self.frames = self.store.locate(self.man)

    def images(self, i: int) -> np.ndarray:
        return self.store.sequence(self.frames[i])

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.images(i)), self.tab[i], self.y[i]


class FusionGraphSeqDataset(FusionPatchSeqDataset):
    """Same, with the images as (L, N=P*P, C=16) node features for GraphSAGE."""

    def images(self, i: int) -> np.ndarray:
        return as_nodes(super().images(i))
