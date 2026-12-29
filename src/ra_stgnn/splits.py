"""Chronological splits, assigned by TARGET date. A date belongs to at most one split."""
from __future__ import annotations

import numpy as np

SPLITS = ("train", "val", "cal", "test")


def months_of(dates: np.ndarray) -> np.ndarray:
    return dates.astype("datetime64[M]").astype(int) % 12 + 1


def years_of(dates: np.ndarray) -> np.ndarray:
    return dates.astype("datetime64[Y]").astype(int) + 1970


def day_of_year(dates: np.ndarray) -> np.ndarray:
    """Calendar position on a non-leap reference (29 Feb shares 28 Feb)."""
    doy = (dates - dates.astype("datetime64[Y]")).astype(int) + 1
    years = years_of(dates)
    leap = ((years % 4 == 0) & (years % 100 != 0)) | (years % 400 == 0)
    return np.where(leap & (doy >= 60), doy - 1, doy)


def split_mask(dates: np.ndarray, spec) -> np.ndarray:
    """spec is {"years": [first, last]} or [[start, end], ...] (inclusive)."""
    mask = np.zeros(len(dates), dtype=bool)
    if isinstance(spec, dict):
        first, last = spec["years"]
        years = years_of(dates)
        return (years >= first) & (years <= last)
    for start, end in spec:
        mask |= (dates >= np.datetime64(str(start))) & (dates <= np.datetime64(str(end)))
    return mask


def split_masks(dates: np.ndarray, cfg: dict) -> dict[str, np.ndarray]:
    """In-season boolean mask per split. Raises if any date is claimed twice."""
    season = np.isin(months_of(dates), cfg["time"]["season_months"])
    masks = {name: split_mask(dates, cfg["splits"][name]) & season
             for name in SPLITS if name in cfg["splits"]}
    if "train" not in masks:
        raise ValueError("config.splits must define at least 'train'")
    total = np.sum(np.stack(list(masks.values())), axis=0)
    if np.any(total > 1):
        raise ValueError(f"Target dates in more than one split: {dates[total > 1][:5]}")
    return masks
