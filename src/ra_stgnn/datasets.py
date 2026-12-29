"""Training-only statistics and issue-time-safe sample construction."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import regimes
from .splits import day_of_year, split_mask, split_masks


def wet_day_thresholds(rain, train_mask, wet_mm, quantile, min_wet_days):
    """Per-node quantile of training wet days; sparse nodes use the pooled quantile."""
    train = rain[train_mask]
    wet = np.where(np.isfinite(train) & (train >= wet_mm), train, np.nan)
    pooled_values = wet[np.isfinite(wet)]
    if len(pooled_values) == 0:
        raise ValueError("No wet days in the training period")
    pooled = np.quantile(pooled_values, quantile)
    counts = np.isfinite(wet).sum(axis=0)
    out = np.full(rain.shape[1], pooled, dtype=np.float32)
    enough = counts >= min_wet_days
    if enough.any():
        out[enough] = np.nanquantile(wet[:, enough], quantile, axis=0)
    return out, int((~enough).sum())


def node_climatology(dates, rain, events, train_mask, half_window, min_samples, shrinkage):
    """Smoothed day-of-season event probability and mean rainfall per node (training only)."""
    doy = day_of_year(dates)
    valid = np.isfinite(rain) & train_mask[:, None]
    amount = np.where(valid, rain, 0.0)
    hits = events * valid
    count_all = valid.sum(axis=0)
    base_p = hits.sum(axis=0) / np.maximum(count_all, 1)
    base_r = amount.sum(axis=0) / np.maximum(count_all, 1)
    prob = np.empty(rain.shape, dtype=np.float32)
    mean = np.empty(rain.shape, dtype=np.float32)
    for d in np.unique(doy):
        near = train_mask & (np.abs(doy - d) <= half_window)
        if near.sum() >= min_samples:
            n = valid[near].sum(axis=0)
            p = (hits[near].sum(axis=0) + shrinkage * base_p) / (n + shrinkage)
            r = (amount[near].sum(axis=0) + shrinkage * base_r) / (n + shrinkage)
        else:
            p, r = base_p, base_r
        prob[doy == d] = p
        mean[doy == d] = r
    return np.clip(prob, 1e-4, 1 - 1e-4), mean


@dataclass
class Prepared:
    dates: np.ndarray            # [T] day labels
    rain: np.ndarray             # [T, N] mm, NaN = missing
    events: np.ndarray           # [T, N] bool, rain > threshold
    thresholds: np.ndarray       # [N]
    extra_thresholds: dict       # name -> [N]
    clim_p: np.ndarray           # [T, N]
    clim_r: np.ndarray           # [T, N]
    x: np.ndarray                # [T, N, F] model inputs
    feature_names: list
    atm_channels: slice          # columns of x holding atmospheric predictors
    static: np.ndarray           # [N, 3] standardised lat, lon, elevation
    context: np.ndarray          # [T, C] regime-gate inputs
    context_atm: slice
    wind: np.ndarray             # [T, N, 2] raw u850, v850
    regime: np.ndarray           # [T] 0 neutral, 1 wet, 2 dry, -1 unknown
    z: np.ndarray                # [T]
    samples: dict                # split -> issue indices t
    history: int
    lead: int
    masks: dict                  # split -> [T] target-date mask
    meta: dict = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return self.rain.shape[1]


def prepare(proc: dict, cfg: dict) -> Prepared:
    dates, rain, atm = proc["dates"], proc["rain"], proc["atm"]
    variables = [str(v) for v in proc["variables"]]
    ev, cl, time_cfg = cfg["events"], cfg["climatology"], cfg["time"]
    history, lead = time_cfg["history"], time_cfg["lead"]
    masks = split_masks(dates, cfg)
    train = masks["train"]
    if not np.isfinite(rain[train]).any():
        raise ValueError("The training split contains no rainfall data")

    u, fallback_nodes = wet_day_thresholds(rain, train, ev["wet_mm"], ev["quantile"], ev["min_wet_days"])
    extra = {f"q{int(round(q * 100))}": wet_day_thresholds(rain, train, ev["wet_mm"], q,
                                                          ev["min_wet_days"])[0]
             for q in ev["secondary_quantiles"]}
    events = np.nan_to_num(rain, nan=-1.0) > u
    clim_p, clim_r = node_climatology(dates, rain, events, train, cl["half_window"],
                                      cl["min_samples"], cl["shrinkage"])

    # Standardise atmosphere with training-day statistics.
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(atm[train], axis=(0, 1))
        std = np.nanstd(atm[train], axis=(0, 1))
    if not (np.isfinite(mean).all() and np.isfinite(std).all()):
        raise ValueError("A predictor has no finite training values")
    std = np.where(std > 0, std, 1.0)
    scaled = (atm - mean) / std
    scaled0 = np.nan_to_num(scaled, nan=0.0)

    doy = day_of_year(dates)
    season = np.stack([np.sin(2 * np.pi * doy / 365.0), np.cos(2 * np.pi * doy / 365.0)], axis=1)
    T, N = rain.shape
    x = np.concatenate([
        np.log1p(np.nan_to_num(rain, nan=0.0))[..., None],
        scaled0,
        (~np.isfinite(rain))[..., None],
        proc["below_ground"][..., None],
        np.broadcast_to(season[:, None, :], (T, N, 2)),
    ], axis=2).astype(np.float32)
    names = ["log1p_rain"] + variables + ["rain_missing", "below_ground", "season_sin", "season_cos"]

    reg = regimes.compute(dates, rain, proc["lat"], train, cl["half_window"], cl["min_samples"],
                          cfg["regimes"]["z_threshold"], cfg["regimes"]["persist_days"])
    z = np.nan_to_num(reg["z"], nan=0.0)
    lagged = np.stack([z, np.r_[0.0, z[:-1]], np.r_[0.0, 0.0, z[:-2]]], axis=1)
    count = np.isfinite(scaled).sum(axis=1)
    regional_atm = np.nansum(scaled, axis=1) / np.maximum(count, 1)
    context = np.concatenate([lagged, regional_atm, season], axis=1).astype(np.float32)

    wind = np.zeros((T, N, 2), dtype=np.float32)
    for k, name in enumerate(("u850", "v850")):
        if name in variables:
            wind[..., k] = np.nan_to_num(atm[..., variables.index(name)], nan=0.0)
        else:
            print(f"WARNING: {name} not available; wind alignment is zero")

    static = np.stack([proc["lat"], proc["lon"], proc["elevation"]], axis=1).astype(np.float32)
    spread = static.std(axis=0)
    static = (static - static.mean(axis=0)) / np.where(spread > 0, spread, 1.0)

    # A sample needs every day of its history window and a target inside exactly one split.
    day_ok = np.isfinite(rain).any(axis=1) & np.isfinite(atm).any(axis=1).all(axis=1)
    run = np.zeros(T, dtype=int)
    for t in range(T):
        run[t] = (run[t - 1] + 1 if t else 1) if day_ok[t] else 0
    issue_ok = np.where((run >= history) & (np.arange(T) + lead < T))[0]
    has_target = np.isfinite(rain).any(axis=1)
    samples = {name: issue_ok[m[issue_ok + lead] & has_target[issue_ok + lead]]
               for name, m in masks.items()}
    if time_cfg["extra_train"]:
        # More training samples only: thresholds, climatology and scalers stay as defined above.
        extra_days = split_mask(dates, time_cfg["extra_train"])
        held_out = np.logical_or.reduce([m for name, m in masks.items() if name != "train"]
                                        + [np.zeros(T, bool)])
        if np.any(extra_days & held_out):
            raise ValueError("time.extra_train overlaps a validation, calibration or test split")
        added = issue_ok[extra_days[issue_ok + lead] & has_target[issue_ok + lead]]
        samples["train"] = np.union1d(samples["train"], added)
    if len(samples["train"]) == 0:
        raise ValueError("No usable training samples (check dates, history length and data gaps)")

    return Prepared(
        dates=dates, rain=rain, events=events, thresholds=u, extra_thresholds=extra,
        clim_p=clim_p, clim_r=clim_r, x=x, feature_names=names,
        atm_channels=slice(1, 1 + len(variables)), static=static, context=context,
        context_atm=slice(3, 3 + len(variables)), wind=wind, regime=reg["labels"], z=reg["z"],
        samples=samples, history=history, lead=lead, masks=masks,
        meta={
            "variables": variables, "atm_mean": mean.tolist(), "atm_std": std.tolist(),
            "threshold_fallback_nodes": fallback_nodes,
            "regime_climatology_fallback_days": reg["fallback_days"],
            "samples": {k: int(len(v)) for k, v in samples.items()},
        },
    )
