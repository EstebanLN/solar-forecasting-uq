"""SARIMA reference: the hourly series must be causal, and forecasts must not see the future."""
import numpy as np
import pandas as pd

from solar_uq.baselines.sarima import fit_train, hourly_on_the_hour, rolling_forecasts


def _ghi_10min(days: int = 12, seed: int = 0) -> pd.Series:
    idx = pd.date_range("2025-01-01 00:10", periods=days * 144, freq="10min", tz="UTC")
    hour = idx.hour + idx.minute / 60
    clear = np.clip(900 * np.sin(np.pi * (hour - 6) / 12), 0, None)
    noise = np.random.default_rng(seed).normal(0, 30, len(idx))
    return pd.Series(np.clip(clear + noise, 0, None), index=idx, name="ghi")


def test_hourly_series_is_the_value_at_each_full_hour():
    g = _ghi_10min()
    h = hourly_on_the_hour(g)
    assert h.index[0] == g.index.min().ceil("1h")        # first full hour, not 00:10
    assert pd.infer_freq(h.index) in ("h", "H")
    on_hour = g[g.index.minute == 0]
    pd.testing.assert_series_equal(h.loc[on_hour.index], on_hour, check_freq=False,
                                   check_names=False)


def test_hourly_series_keeps_gaps_as_nan():
    g = _ghi_10min().drop(pd.Timestamp("2025-01-03 12:00", tz="UTC"))
    h = hourly_on_the_hour(g)
    assert np.isnan(h.loc[pd.Timestamp("2025-01-03 12:00", tz="UTC")])


def test_forecast_at_origin_ignores_later_observations():
    """Changing the data after an origin must not change the forecast issued at it."""
    h = hourly_on_the_hour(_ghi_10min())
    train = h.iloc[: 24 * 8]
    origins = h.index[24 * 9: 24 * 9 + 6]
    res = fit_train(train.copy(), (1, 1, 1), (0, 1, 1, 24))
    fc = rolling_forecasts(res, h, origins, max_h=3)

    tampered = h.copy()
    tampered.loc[origins[2] + pd.Timedelta(hours=1):] += 500.0
    fc_t = rolling_forecasts(res, tampered, origins, max_h=3)
    for t in origins[:3]:                                  # origins up to the change
        np.testing.assert_array_equal(fc[t].values, fc_t[t].values)
    assert not np.array_equal(fc[origins[3]].values, fc_t[origins[3]].values)
    assert all((s >= 0).all() for s in fc.values())        # clipped at zero
    again = fit_train(train.copy(), (1, 1, 1), (0, 1, 1, 24), params=res.params)     # as for the test period
    np.testing.assert_allclose(rolling_forecasts(again, h, origins, max_h=3)[origins[0]], fc[origins[0]])
