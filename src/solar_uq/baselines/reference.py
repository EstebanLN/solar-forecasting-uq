"""Reference forecasts of the solar literature, fitted on the training split only.

Deterministic, all on the clear-sky index k = GHI / clear-sky GHI:
  smart persistence   k(t+H) = k(t)
  climatology         k(t+H) = mean k
  climatology-persistence (CLIPER)
                      k(t+H) = a k(t) + (1 - a) mean k, with a the lag-H autocorrelation of k,
                      the convex combination of the other two with the lowest squared error
                      (Yang 2019; recommended as the reference of the skill score by Yang et al. 2020)

Probabilistic, as predictive quantiles:
  complete-history persistence ensemble (CH-PeEn)
                      every training k at the same time of day, times the clear-sky GHI
  dressed CLIPER      the CLIPER forecast plus its training errors at the same hour of day

k is undefined at night and unstable near the horizon, so it is used only where the clear-sky
GHI is at least ``CLEAR_MIN``; an origin below it carries no information and gets mean k.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CLEAR_MIN = 50.0       # W/m2, about 85 degrees of solar zenith angle
K_MAX = 2.0            # the clipping of the clear_sky_index input feature
LEVELS = (np.arange(199) + 0.5) / 199


@dataclass
class ReferenceForecaster:
    """``ghi``, ``clear_sky`` and ``bad`` share one regular 10-minute UTC index."""
    ghi: pd.Series
    clear_sky: pd.Series
    bad: pd.Series
    hours: int
    mean_k: float = field(init=False)
    alpha: float = field(init=False)

    def __post_init__(self):
        k = (self.ghi / self.clear_sky.where(self.clear_sky >= CLEAR_MIN)).clip(0.0, K_MAX)
        self.k_seen = k                        # what the station reported at the origin
        self.k_true = k.where(~self.bad)       # what the parameters may be fitted on

    def _shift(self, origins):
        return pd.DatetimeIndex(origins) + pd.Timedelta(hours=self.hours)

    def fit(self, origins) -> "ReferenceForecaster":
        k0 = self.k_true.reindex(origins).to_numpy()
        k1 = self.k_true.reindex(self._shift(origins)).to_numpy()
        self.mean_k = float(np.nanmean(k1))
        both = np.isfinite(k0) & np.isfinite(k1)
        self.alpha = float(np.clip(np.corrcoef(k0[both], k1[both])[0, 1], 0.0, 1.0))
        t1 = self._shift(origins)
        ok = np.isfinite(k1)
        by_slot = pd.Series(k1[ok]).groupby(t1[ok].hour * 60 + t1[ok].minute)
        self.slot_q = {s: np.quantile(v, LEVELS) for s, v in by_slot}
        err = pd.Series(k1[ok] - self._k_cliper(origins)[ok])
        self.err_q = {h: np.quantile(v, LEVELS) for h, v in err.groupby(t1[ok].hour)}
        return self

    def _k_origin(self, origins):
        return np.nan_to_num(self.k_seen.reindex(origins).to_numpy(), nan=self.mean_k)

    def _k_cliper(self, origins):
        return self.alpha * self._k_origin(origins) + (1 - self.alpha) * self.mean_k

    def point(self, origins) -> dict[str, np.ndarray]:
        cs = self.clear_sky.reindex(self._shift(origins)).to_numpy()
        return {
            "persistence": self.ghi.reindex(origins).to_numpy(float),
            "smart_persistence": self._k_origin(origins) * cs,
            "climatology": self.mean_k * cs,
            "cliper": self._k_cliper(origins) * cs,
        }

    def quantiles(self, origins) -> dict[str, np.ndarray]:
        """(n, len(LEVELS)) predictive quantiles. A time of day never seen in training with the
        sun above ``CLEAR_MIN`` borrows the nearest one that was."""
        t1 = self._shift(origins)
        cs = self.clear_sky.reindex(t1).to_numpy()[:, None]
        slot, hour = t1.hour * 60 + t1.minute, t1.hour

        def pick(table, keys, period):
            known = np.array(sorted(table))
            gap = np.abs(np.asarray(keys)[:, None] - known)
            near = known[np.minimum(gap, period - gap).argmin(1)]
            return np.stack([table[s] for s in near])

        dressed = self._k_cliper(origins)[:, None] + pick(self.err_q, hour, 24)
        return {
            "ch_peen": pick(self.slot_q, slot, 1440) * cs,
            "dressed_cliper": np.clip(dressed, 0.0, K_MAX) * cs,
        }
