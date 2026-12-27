"""Scores of a Gaussian predictive band N(mu, sigma^2), in W/m^2: coverage, sharpness and CRPS."""
from __future__ import annotations

import math

import numpy as np

from solar_uq.metrics import metrics_from_arrays

Z ={"80": 1.281552, "90": 1.644854, "95": 1.959964}


def coverage(y, mu, sigma, day_mask):
    cov = {}
    for lvl, z in Z.items():
        inside = (y >= mu - z * sigma) & (y <= mu + z * sigma)
        cov[lvl] = float(inside[day_mask].mean()) if day_mask.any() else float("nan")
    return cov


def interval_score(y, lo, hi, alpha):
    """Mean interval (Winkler) score of the central 1 - alpha interval [lo, hi]."""
    miss = np.where(y < lo, lo - y, 0.0) + np.where(y > hi, y - hi, 0.0)
    return float(np.mean((hi - lo) + (2.0 / alpha) * miss))


def sharpness(y, mu, sigma, day_mask, level="90"):
    """Does a band of varying width beat a flat one at the same coverage?

    Coverage alone cannot answer that. A constant width set to the right quantile
    of the global error covers its nominal share exactly and is still useless for
    telling an easy hour from a hard one, so a calibrated band is not yet an
    informative one. The comparison here is the interval (Winkler) score at one
    level, which charges for width and for every miss:

        IS = 2*z*sigma + (2/alpha) * distance outside the interval

    against the same score for the single best constant width, chosen as the
    empirical quantile of |y - mu| that attains the nominal level. A positive
    skill means sigma(x) earns its place; around zero means the model is only
    reproducing the average error.
    """
    z = Z[level]
    alpha = 1.0 - int(level) / 100.0
    y, mu, sigma = y[day_mask], mu[day_mask], sigma[day_mask]
    if y.size == 0:
        return {}

    def iscore(w):
        return interval_score(y, mu - w, mu + w, alpha)

    abs_err = np.abs(y - mu)
    w_const = float(np.quantile(abs_err, int(level) / 100.0))
    # corr(sigma, |error|) has a ceiling well below 1 even for a perfectly
    # specified model, because |error| is a noisy draw around sigma, so the
    # observed value must be read against what is achievable and not against 1.
    # Closed form, for y|x ~ N(mu, sigma(x)) and |e| = sigma*|z| with z ~ N(0,1):
    #   Cov(sigma, sigma|z|) = E|z| * Var(sigma)
    #   Var(sigma|z|)        = E[sigma^2] - (2/pi) * E[sigma]^2
    #   ceiling              = E|z| * Var(sigma) / (sd(sigma) * sqrt(Var(sigma|z|)))
    # with E|z| = sqrt(2/pi). Derived rather than simulated: an earlier version
    # drew the errors with a fixed seed, which can correlate with a sigma that
    # happens to come from the same stream and inflates the ceiling.
    e_abs_z = np.sqrt(2.0 / np.pi)
    m1, m2 = float(np.mean(sigma)), float(np.mean(sigma ** 2))
    var_sigma = m2 - m1 ** 2
    var_prod = m2 - (2.0 / np.pi) * m1 ** 2
    corr_ceiling = (float(e_abs_z * var_sigma / (np.sqrt(var_sigma) * np.sqrt(var_prod)))
                    if var_sigma > 0 and var_prod > 0 else float("nan"))
    is_model, is_const = iscore(z * sigma), iscore(np.full_like(y, w_const))
    width = z * sigma
    corr = float(np.corrcoef(sigma, abs_err)[0, 1]) if sigma.std() > 0 else float("nan")
    return {
        "level": level,
        "interval_score_model": is_model,
        "interval_score_constant_width": is_const,
        "interval_score_skill_vs_constant": float(1.0 - is_model / is_const) if is_const else float("nan"),
        "constant_width": w_const,
        "mean_width": float(width.mean()),
        "width_cv": float(width.std() / width.mean()) if width.mean() else float("nan"),
        "corr_sigma_vs_abs_error": corr,
        "r2_sigma_vs_abs_error": corr ** 2 if corr == corr else float("nan"),
        "corr_ceiling_if_perfectly_specified": corr_ceiling,
        "corr_fraction_of_ceiling": float(corr / corr_ceiling) if corr_ceiling else float("nan"),
    }


def gaussian_crps(y, mu, sigma):
    """Mean CRPS of N(mu, sigma^2) forecasts (Gneiting & Raftery 2007, closed form)."""
    s = np.maximum(sigma, 1e-6)
    z = (y - mu) / s
    phi = np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)
    Phi = 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
    return float(np.mean(s * (z * (2 * Phi - 1) + 2 * phi - 1 / math.sqrt(math.pi))))


def quantile_crps(y, q):
    """Mean CRPS of forecasts given as m equally weighted, increasing quantiles, q of shape (n, m)."""
    m = q.shape[1]
    weight = 2 * np.arange(1, m + 1) - m - 1
    return float(np.mean(np.abs(q - y[:, None]).mean(1) - (q * weight).sum(1) / m ** 2))


def band_scores(y, mu, sigma_epi, sigma_a, day, thr):
    """Daytime scores of an epistemic band alone and combined with sigma_a as sqrt(epi^2 + a^2)."""
    sigma_tot = np.sqrt(sigma_epi ** 2 + sigma_a ** 2)
    sharp = sharpness(y, mu, sigma_tot, day, "90")
    return {
        "rmse_day": metrics_from_arrays(y, mu, day_threshold=thr)["rmse_day"],
        "sigma_epi_day_mean": float(sigma_epi[day].mean()),
        "sigma_a_day_mean": float(sigma_a[day].mean()),
        "sigma_tot_day_mean": float(sigma_tot[day].mean()),
        "coverage_day_epistemic": coverage(y, mu, sigma_epi, day),
        "coverage_day_combined": coverage(y, mu, sigma_tot, day),
        "crps_day_epistemic": gaussian_crps(y[day], mu[day], sigma_epi[day]),
        "crps_day_combined": gaussian_crps(y[day], mu[day], sigma_tot[day]),
        "interval_score_skill_vs_constant": sharp["interval_score_skill_vs_constant"],
        "corr_sigma_vs_abs_error": sharp["corr_sigma_vs_abs_error"],
        "corr_fraction_of_ceiling": sharp["corr_fraction_of_ceiling"],
    }
