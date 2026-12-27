import numpy as np
import pandas as pd

from solar_uq.baselines.reference import LEVELS, ReferenceForecaster
from solar_uq.clearsky import interpolated, not_measured
from solar_uq.intervals import gaussian_crps, interval_score, quantile_crps, sharpness


def world(days=300, phi=0.99, seed=0):
    """Clear-sky index = AR(1) around 0.6, under a synthetic 12-hour sun."""
    idx = pd.date_range("2023-01-01", periods=144 * days, freq="10min", tz="UTC")
    rng = np.random.default_rng(seed)
    e = rng.normal(0, 0.15 * np.sqrt(1 - phi ** 2), len(idx))
    k = np.empty(len(idx)); k[0] = 0.0
    for i in range(1, len(idx)):
        k[i] = phi * k[i - 1] + e[i]
    minute = idx.hour * 60 + idx.minute
    cs = pd.Series(np.clip(1000 * np.sin(np.pi * (minute - 360) / 720), 0, None), idx)
    return cs * (0.6 + k), cs


def fitted(hours=1):
    ghi, cs = world()
    bad = pd.Series(False, ghi.index)
    cut = 144 * 200
    r = ReferenceForecaster(ghi, cs, bad, hours).fit(ghi.index[:cut])
    return r, ghi, cs, ghi.index[cut:-144]


def test_cliper_recovers_the_autocorrelation_and_beats_its_two_parts():
    r, ghi, cs, origins = fitted()
    assert abs(r.alpha - 0.99 ** 6) < 0.03 and abs(r.mean_k - 0.6) < 0.02
    t1 = origins + pd.Timedelta(hours=1)
    y, day = ghi.reindex(t1).to_numpy(), cs.reindex(t1).to_numpy() > 20
    e = {n: np.sqrt(np.mean((p - y)[day] ** 2)) for n, p in r.point(origins).items()}
    assert e["cliper"] < e["smart_persistence"] < e["persistence"]
    assert e["cliper"] < e["climatology"]


def test_references_use_nothing_after_the_origin():
    r, ghi, cs, origins = fitted()
    t = origins[70]
    before = {**r.point(origins[:71]), **r.quantiles(origins[:71])}
    cut = ghi.copy(); cut[cut.index > t] = -999.0
    r2 = ReferenceForecaster(cut, cs, r.bad, 1)
    r2.mean_k, r2.alpha, r2.slot_q, r2.err_q = r.mean_k, r.alpha, r.slot_q, r.err_q
    after = {**r2.point(origins[:71]), **r2.quantiles(origins[:71])}
    for n in before:
        assert np.array_equal(before[n], after[n])


def test_reference_bands_are_calibrated_on_their_own_climate():
    r, ghi, cs, origins = fitted()
    t1 = origins + pd.Timedelta(hours=1)
    y, day = ghi.reindex(t1).to_numpy(), cs.reindex(t1).to_numpy() > 50
    crps = {}
    for n, q in r.quantiles(origins).items():
        assert (np.diff(q, axis=1) >= 0).all()
        lo, hi = q[:, np.searchsorted(LEVELS, 0.05)], q[:, np.searchsorted(LEVELS, 0.95)]
        assert abs(np.mean(((y >= lo) & (y <= hi))[day]) - 0.9) < 0.05
        crps[n] = quantile_crps(y[day], q[day])
    assert crps["dressed_cliper"] < crps["ch_peen"]


def test_quantile_crps_matches_the_gaussian_closed_form():
    from statistics import NormalDist
    rng = np.random.default_rng(1)
    y = rng.normal(size=2000)
    q = np.tile([NormalDist().inv_cdf(p) for p in LEVELS], (len(y), 1))
    assert abs(quantile_crps(y, q) - gaussian_crps(y, np.zeros_like(y), np.ones_like(y))) < 0.005


def test_no_constant_width_beats_the_one_used_as_reference():
    """So neither can a split-conformal band, whose width comes from other data."""
    rng = np.random.default_rng(2)
    y, mu = rng.standard_t(3, 5000) * 100, np.zeros(5000)
    best = sharpness(y, mu, np.full(5000, 80.0), np.ones(5000, bool))["interval_score_constant_width"]
    for w in np.linspace(50, 600, 50):
        assert interval_score(y, mu - w, mu + w, 0.1) >= best - 0.1


def test_interpolated_gap_and_night_readings_are_flagged_and_nothing_else():
    ghi, cs = world(days=10)
    ghi = (ghi + np.random.default_rng(3).normal(0, 1, len(ghi)) * (cs > 0)).clip(lower=0)
    assert not not_measured(ghi, cs).any()
    ghi.iloc[400:700] = np.linspace(300, 500, 300)
    flag = interpolated(ghi)
    assert flag.iloc[401:699].all() and flag.sum() <= 300
    ghi.iloc[144 * 7] = 90.0
    assert not_measured(ghi, cs).iloc[144 * 7] and not interpolated(ghi).iloc[144 * 7]


def test_drop_unmeasured_looks_at_target_origin_and_whole_history():
    from solar_uq.data import drop_unmeasured
    idx = pd.date_range("2023-01-01", periods=60, freq="10min", tz="UTC")
    rows = range(3, 50)
    man = pd.DataFrame({"t_label": [str(idx[i]) for i in rows], "t_target": [str(idx[i + 6]) for i in rows],
                        "y": 1.0, "history_ts": [[str(t) for t in idx[i - 3:i + 1]] for i in rows]})
    bad = pd.Series(False, idx); bad.iloc[20] = True
    kept = {idx.get_loc(pd.Timestamp(t)) for t in drop_unmeasured(man, bad)["t_label"]}
    assert set(rows) - kept == {14, 20, 21, 22, 23}
