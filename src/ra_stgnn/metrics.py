"""Rare-event, amount and spatial metrics (blueprint section 14).

Arrays are [days, nodes]. Missing targets are excluded everywhere. Scores pool all
valid grid-days (micro average, no area weighting). A ratio with a zero
denominator is NaN.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

EPS = 1e-6


def _ratio(num, den):
    return float(num / den) if den > 0 else float("nan")


class RankedScores:
    """Pre-sorted scores so that weighted average precision is cheap to repeat."""

    def __init__(self, score: np.ndarray, label: np.ndarray):
        self.order = np.argsort(-score, kind="stable")
        ranked = score[self.order]
        self.label = label[self.order].astype(np.float64)
        # Last index of every block of tied scores.
        self.ends = np.r_[np.nonzero(np.diff(ranked))[0], len(ranked) - 1] if len(ranked) else np.array([], int)

    def average_precision(self, weight: np.ndarray | None = None) -> float:
        if len(self.label) == 0:
            return float("nan")
        w = np.ones(len(self.label)) if weight is None else weight[self.order]
        tp = np.cumsum(w * self.label)[self.ends]
        total = np.cumsum(w)[self.ends]
        if tp[-1] <= 0:
            return float("nan")
        precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
        return float(np.sum(np.diff(np.r_[0.0, tp]) * precision) / tp[-1])


def average_precision(score, label) -> float:
    return RankedScores(np.asarray(score), np.asarray(label)).average_precision()


def roc_auc(score, label) -> float:
    label = np.asarray(label, bool)
    pos, neg = int(label.sum()), int((~label).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(score, kind="stable")
    _, inverse, counts = np.unique(np.asarray(score)[order], return_inverse=True, return_counts=True)
    mean_rank = (np.cumsum(counts) - (counts - 1) / 2.0)[inverse]
    return float((mean_rank[label[order]].sum() - pos * (pos + 1) / 2) / (pos * neg))


def contingency(forecast: np.ndarray, observed: np.ndarray) -> dict:
    tp = int(np.sum(forecast & observed))
    fp = int(np.sum(forecast & ~observed))
    fn = int(np.sum(~forecast & observed))
    return {"tp": tp, "fp": fp, "fn": fn,
            "csi": _ratio(tp, tp + fp + fn), "pod": _ratio(tp, tp + fn),
            "far": _ratio(fp, tp + fp), "precision": _ratio(tp, tp + fp),
            "frequency_bias": _ratio(tp + fp, tp + fn)}


def event_metrics(prob, event, clim_prob, valid, cutoff) -> dict:
    p, e, c = prob[valid], event[valid].astype(bool), clim_prob[valid]
    brier = float(np.mean((p - e) ** 2)) if len(p) else float("nan")
    reference = float(np.mean((c - e) ** 2)) if len(p) else float("nan")
    out = {
        "n": int(len(p)), "n_events": int(e.sum()),
        "prevalence": float(e.mean()) if len(e) else float("nan"),
        "pr_auc": average_precision(p, e), "roc_auc": roc_auc(p, e),
        "brier": brier, "bss": 1 - brier / reference if reference > 0 else float("nan"),
        "cutoff": float(cutoff),
    }
    out.update(contingency(p >= cutoff, e))
    return out


def amount_metrics(rain_hat, rain, event, valid) -> dict:
    err = rain_hat[valid] - rain[valid]
    extreme = event[valid].astype(bool)
    out = {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
           "bias": float(np.mean(err))}
    for key, value in (("mae_extreme", np.abs(err)), ("bias_extreme", err)):
        out[key] = float(np.mean(value[extreme])) if extreme.any() else float("nan")
    out["rmse_extreme"] = float(np.sqrt(np.mean(err[extreme] ** 2))) if extreme.any() else float("nan")
    return out


def fss(forecast, observed, valid, row, col, window: int) -> float:
    """Fractions skill score; neighbourhood fractions divide by the valid area only."""
    row, col = np.asarray(row) - np.min(row), np.asarray(col) - np.min(col)
    shape = (int(row.max()) + 1, int(col.max()) + 1)
    num = den = 0.0
    for t in range(len(forecast)):
        area, f, o = np.zeros(shape), np.zeros(shape), np.zeros(shape)
        area[row, col] = valid[t]
        f[row, col] = forecast[t] & valid[t]
        o[row, col] = observed[t] & valid[t]
        smooth = lambda a: ndimage.uniform_filter(a, size=window, mode="constant", cval=0.0)
        cover = smooth(area)
        centre = area > 0
        pf = smooth(f)[centre] / cover[centre]
        po = smooth(o)[centre] / cover[centre]
        num += np.sum((pf - po) ** 2)
        den += np.sum(pf ** 2 + po ** 2)
    return float(1 - num / den) if den > EPS else float("nan")


def reliability(prob, event, bins: int = 10) -> list[dict]:
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.digitize(prob, edges[1:-1]), 0, bins - 1)
    out = []
    for b in range(bins):
        sel = index == b
        if sel.any():
            out.append({"bin_low": float(edges[b]), "bin_high": float(edges[b + 1]),
                        "count": int(sel.sum()), "mean_probability": float(prob[sel].mean()),
                        "observed_frequency": float(event[sel].mean())})
    return out


def time_blocks(dates: np.ndarray, block_days: int) -> list[np.ndarray]:
    """Consecutive-day blocks that never cross a season gap."""
    blocks, current = [], [0]
    for i in range(1, len(dates)):
        gap = int((dates[i] - dates[i - 1]).astype(int)) > 1
        if gap or len(current) >= block_days:
            blocks.append(np.array(current))
            current = []
        current.append(i)
    blocks.append(np.array(current))
    return blocks


def block_bootstrap(runs_a: list, runs_b: list, event, clim_prob, valid, dates,
                    block_days: int, n_boot: int, seed: int = 0) -> dict:
    """Paired whole-map block bootstrap of (a - b) in PR-AUC and Brier skill score.

    runs_a / runs_b are lists of probability maps, one per training seed; seeds are
    averaged inside each replicate so the interval reflects weather sampling only.
    """
    day = np.broadcast_to(np.arange(len(dates))[:, None], valid.shape)[valid]
    e = event[valid].astype(np.float64)
    ref = (clim_prob[valid] - e) ** 2
    ref_day = np.bincount(day, ref, minlength=len(dates))

    def prepare(runs):
        return [(RankedScores(p[valid], e), np.bincount(day, (p[valid] - e) ** 2, minlength=len(dates)))
                for p in runs]

    pa, pb = prepare(runs_a), prepare(runs_b)

    def score(prepared, counts):
        weight = counts[day]
        reference = float(counts @ ref_day)
        ap = np.mean([r.average_precision(weight) for r, _ in prepared])
        bss = np.mean([1 - float(counts @ sq) / reference if reference > 0 else np.nan
                       for _, sq in prepared])
        return np.array([ap, bss])

    blocks = time_blocks(dates, block_days)
    rng = np.random.default_rng(seed)
    point = score(pa, np.ones(len(dates))) - score(pb, np.ones(len(dates)))
    draws = np.empty((n_boot, 2))
    for k in range(n_boot):
        counts = np.zeros(len(dates))
        for choice in rng.integers(0, len(blocks), len(blocks)):
            counts[blocks[choice]] += 1
        draws[k] = score(pa, counts) - score(pb, counts)
    out = {"block_days": block_days, "n_blocks": len(blocks), "replicates": n_boot}
    for i, name in enumerate(("pr_auc", "bss")):
        finite = draws[:, i][np.isfinite(draws[:, i])]
        low, high = np.percentile(finite, [2.5, 97.5]) if len(finite) else (np.nan, np.nan)
        out[name] = {"difference": float(point[i]), "ci95": [float(low), float(high)]}
    return out
