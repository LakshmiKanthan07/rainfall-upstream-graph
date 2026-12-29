"""Pooled logistic (Platt) calibration and decision cutoff, fitted on the calibration split only."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

CLIP = 1e-6


def _logit(p):
    p = np.clip(p, CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


def fit_platt(prob: np.ndarray, event: np.ndarray) -> tuple[float, float]:
    """Return (slope, intercept). Identity when the calibration data cannot support a fit."""
    event = event.astype(int)
    x = _logit(prob).reshape(-1, 1)
    if event.min() == event.max() or np.ptp(x) == 0:
        print("WARNING: calibration split cannot support a fit; probabilities left uncalibrated")
        return 1.0, 0.0
    model = LogisticRegression(C=1e6, max_iter=1000).fit(x, event)
    slope, intercept = float(model.coef_[0, 0]), float(model.intercept_[0])
    if slope <= 0:
        print("WARNING: non-positive calibration slope; probabilities left uncalibrated")
        return 1.0, 0.0
    return slope, intercept


def apply_platt(prob: np.ndarray, params: tuple[float, float]) -> np.ndarray:
    slope, intercept = params
    if slope == 1.0 and intercept == 0.0:
        return prob
    return 1.0 / (1.0 + np.exp(-(slope * _logit(prob) + intercept)))


def best_cutoff(prob: np.ndarray, event: np.ndarray) -> float:
    """Probability cutoff maximising CSI."""
    event = event.astype(bool)
    if not event.any():
        return 0.5
    order = np.argsort(-prob, kind="stable")
    ranked, hit = prob[order], event[order]
    tp = np.cumsum(hit)
    fp = np.cumsum(~hit)
    csi = tp / (fp + event.sum())
    ends = np.r_[np.nonzero(np.diff(ranked))[0], len(ranked) - 1]
    return float(ranked[ends[np.argmax(csi[ends])]])
