"""Markov-chain diagnostics: split-R-hat and ESS across chains, and single-chain
autocorrelation, ESS and Geweke z (used by the SGLD Markov-chain figure).

Standard implementations (Gelman et al., BDA3; Vehtari et al. 2021 for split-R-hat;
Geyer's initial monotone sequence for ESS). No external dependency beyond numpy,
so they run identically on both machines and inside the SGLD runners.

Both functions accept an array of shape (M, N) for a single scalar across M chains
of N draws, or (M, N, D) for D monitored scalars at once; they return a float or a
(D,) array respectively.
"""
from __future__ import annotations

import numpy as np


def _as_3d(chains: np.ndarray) -> tuple[np.ndarray, bool]:
    if chains.ndim == 2:
        return chains[:, :, None], True
    if chains.ndim == 3:
        return chains, False
    raise ValueError(f"chains must be (M,N) or (M,N,D), got shape {chains.shape}")


def split_rhat(chains: np.ndarray) -> np.ndarray | float:
    """Split-R-hat per monitored scalar. Each chain is split in half (→ 2M
    half-chains) before the between/within variance ratio, which makes the
    statistic sensitive to non-stationarity WITHIN a chain (a drifting chain
    gets R-hat >> 1 even if all chains drift the same way)."""
    X, squeeze = _as_3d(chains)
    M, N, D = X.shape
    n = N // 2
    if n < 2:
        out = np.full(D, np.nan)
        return float(out[0]) if squeeze else out
    halves = np.concatenate([X[:, :n, :], X[:, n:2 * n, :]], axis=0)  # (2M, n, D)
    m = halves.shape[0]
    chain_means = halves.mean(axis=1)                 # (2M, D)
    chain_vars = halves.var(axis=1, ddof=1)           # (2M, D)
    grand_mean = chain_means.mean(axis=0)             # (D,)
    B = n / (m - 1) * ((chain_means - grand_mean) ** 2).sum(axis=0)
    W = chain_vars.mean(axis=0)
    W = np.where(W <= 0, np.nan, W)
    var_plus = (n - 1) / n * W + B / n
    rhat = np.sqrt(var_plus / W)
    return float(rhat[0]) if squeeze else rhat


def ess_bulk(chains: np.ndarray) -> np.ndarray | float:
    """Effective sample size per monitored scalar, via Geyer's initial positive + monotone
    sequence estimator on the multi-chain autocorrelation of the raw draws. Despite the name
    it is NOT the rank-normalised split bulk-ESS of Vehtari et al. 2021, which is stricter:
    on this project's converged chains it gives about half the minimum. Report it as "ESS"."""
    X, squeeze = _as_3d(chains)
    M, N, D = X.shape
    ess = np.empty(D)
    for d in range(D):
        x = X[:, :, d]                                # (M, N)
        chain_means = x.mean(axis=1)
        W = x.var(axis=1, ddof=1).mean()
        B = N * chain_means.var(ddof=1) if M > 1 else 0.0
        var_plus = (N - 1) / N * W + (B / N if M > 1 else 0.0)
        if not np.isfinite(var_plus) or var_plus <= 0:      # a chain that diverged, or one that never moved
            ess[d] = np.nan
            continue
        acov = np.zeros(N)
        for mi in range(M):
            xi = x[mi] - chain_means[mi]
            f = np.fft.rfft(xi, n=2 * N)
            ac = np.fft.irfft(f * np.conjugate(f))[:N].real
            acov += ac / N
        acov /= M
        rho = 1.0 - (W - acov) / var_plus
        rho[0] = 1.0
        t, rho_sum, prev_pair = 1, 0.0, np.inf
        while t + 1 < N:
            pair = rho[t] + rho[t + 1]
            if pair < 0:
                break
            pair = min(pair, prev_pair)               # monotone
            rho_sum += pair
            prev_pair = pair
            t += 2
        tau = 1.0 + 2.0 * rho_sum
        ess[d] = float(M * N / max(tau, 1e-8))
    return float(ess[0]) if squeeze else ess


def autocorr(x: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    x = np.asarray(x, float); x = x - x.mean(); n = len(x)
    max_lag = max_lag or (n - 1)
    v = np.var(x) + 1e-12
    return np.array([1.0 if k == 0 else float((x[:n-k] * x[k:]).mean() / v)
                     for k in range(max_lag + 1)])


def ess_single_chain(x: np.ndarray) -> float:
    """Effective sample size via initial-positive-sequence autocorr sum."""
    n = len(x); rho = autocorr(x, max_lag=n - 1)
    s = 0.0
    for k in range(1, len(rho)):
        if rho[k] <= 0:  # truncate at first non-positive autocorrelation
            break
        s += rho[k]
    return float(n / (1.0 + 2.0 * s))


def geweke_z(x: np.ndarray, first: float = 0.1, last: float = 0.5) -> float:
    n = len(x); a = x[:max(2, int(first * n))]; b = x[int((1 - last) * n):]
    va, vb = np.var(a) / len(a) + 1e-12, np.var(b) / len(b) + 1e-12
    return float((a.mean() - b.mean()) / np.sqrt(va + vb))


def diagnose(chain: np.ndarray, label: str) -> dict:
    chain = np.asarray(chain, float)
    n = len(chain); e = ess_single_chain(chain); z = geweke_z(chain)
    rho1 = autocorr(chain, 1)[1] if n > 1 else float("nan")
    d = {"label": label, "n": n, "ess": round(e, 2),
         "ess_per_sample": round(e / n, 3), "lag1_autocorr": round(rho1, 3),
         "geweke_z": round(z, 2), "stationary_|z|<2": bool(abs(z) < 2.0)}
    return d
