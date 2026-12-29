"""Past-conditioned wet / neutral / dry states (blueprint section 8.2).

mu_d and sigma_d come from training days only. A state is assigned from z_t,
z_{t-1}, z_{t-2}; the first two days of a developing spell are never back-labelled.
"""
from __future__ import annotations

import numpy as np

from .splits import day_of_year

NEUTRAL, WET, DRY, UNKNOWN = 0, 1, 2, -1
STATE_NAMES = {NEUTRAL: "neutral", WET: "wet", DRY: "dry"}


def regional_mean(rain: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """cos(latitude)-weighted regional mean per day; NaN where fewer than half the nodes report."""
    weight = np.cos(np.deg2rad(lat))
    valid = np.isfinite(rain)
    num = np.where(valid, rain, 0.0) @ weight
    den = valid @ weight
    out = np.divide(num, den, out=np.full(len(rain), np.nan), where=den > 0)
    out[valid.mean(axis=1) < 0.5] = np.nan
    return out


def window_climatology(dates, series, train_mask, half_window: int, min_samples: int):
    """Day-of-season mean and standard deviation from training days within +/- half_window."""
    doy = day_of_year(dates)
    usable = train_mask & np.isfinite(series)
    if not usable.any():
        raise ValueError("No training data for the regime climatology")
    train_doy, values = doy[usable], series[usable]
    mu = np.empty(len(dates))
    sigma = np.empty(len(dates))
    fallback = 0
    for d in np.unique(doy):
        near = values[np.abs(train_doy - d) <= half_window]
        if len(near) < min_samples:
            near = values
            fallback += 1
        mu[doy == d] = near.mean()
        sigma[doy == d] = near.std()
    return mu, sigma, fallback


def trailing_states(z: np.ndarray, threshold: float = 1.0, days: int = 3) -> np.ndarray:
    """WET (DRY) when the last `days` values of z all exceed +threshold (fall below -threshold)."""
    labels = np.full(len(z), UNKNOWN, dtype=np.int64)
    for t in range(days - 1, len(z)):
        last = z[t - days + 1:t + 1]
        if np.isfinite(last).all():
            labels[t] = WET if np.all(last > threshold) else DRY if np.all(last < -threshold) else NEUTRAL
    return labels


def transition_flags(labels: np.ndarray, lookback: int = 3) -> np.ndarray:
    """True if the issue-time state changed within the previous `lookback` completed days."""
    changed = np.zeros(len(labels), dtype=bool)
    changed[1:] = (labels[1:] != labels[:-1]) & (labels[1:] >= 0) & (labels[:-1] >= 0)
    out = np.zeros(len(labels), dtype=bool)
    for k in range(lookback):
        out[k:] |= changed[:len(labels) - k]
    return out


def compute(dates, rain, lat, train_mask, half_window=15, min_samples=30, threshold=1.0, days=3):
    rbar = regional_mean(rain, lat)
    mu, sigma, fallback = window_climatology(dates, rbar, train_mask, half_window, min_samples)
    z = (rbar - mu) / (sigma + 1e-6)
    return {"rbar": rbar, "mu": mu, "sigma": sigma, "z": z, "labels": trailing_states(z, threshold, days),
            "fallback_days": fallback}
