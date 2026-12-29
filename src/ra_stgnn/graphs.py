"""Sparse directed candidate graph j -> i (blueprint section 9.2).

Incoming edges per node: self, k nearest neighbours, and up to `max_extra` further
nodes within `radius_km` with the highest training-period rainfall correlation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EARTH_KM = 6371.0


@dataclass
class Graph:
    src: np.ndarray       # [E]
    dst: np.ndarray       # [E]
    attr: np.ndarray      # [E, 4] distance/radius, sin(bearing), cos(bearing), elevation diff (km)
    unit: np.ndarray      # [E, 2] (east, north) unit vector from source to destination; 0 on self
    distance: np.ndarray  # [E] km
    n_nodes: int


def distance_bearing(lat1, lon1, lat2, lon2):
    """Great-circle distance (km) and initial bearing (radians from north) from 1 to 2."""
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dlon = np.deg2rad(lon2 - lon1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    dist = 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    bearing = np.arctan2(np.sin(dlon) * np.cos(p2),
                         np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dlon))
    return dist, bearing


def build_graph(lat, lon, elevation, train_rain, knn=8, radius_km=300.0, max_extra=8) -> Graph:
    """`train_rain` [T, N] must contain training days only."""
    n = len(lat)
    series = np.log1p(np.nan_to_num(train_rain, nan=0.0))
    series = series - series.mean(axis=0)
    norm = np.sqrt((series ** 2).sum(axis=0))
    series = (series / np.where(norm > 0, norm, 1.0)).astype(np.float32)

    src, dst = [], []
    for i in range(n):
        dist, _ = distance_bearing(lat, lon, lat[i], lon[i])
        dist[i] = np.inf
        # Stable ordering makes ties on a regular grid reproducible.
        near = np.argsort(np.round(dist, 3), kind="stable")[:min(knn, n - 1)]
        pool = np.where(dist <= radius_km)[0]
        pool = pool[~np.isin(pool, near)]
        if len(pool) > max_extra:
            corr = series[:, pool].T @ series[:, i]
            pool = pool[np.argsort(-corr, kind="stable")[:max_extra]]
        for j in np.concatenate([[i], near, pool]):
            src.append(int(j))
            dst.append(i)
    src, dst = np.array(src), np.array(dst)

    distance, bearing = distance_bearing(lat[src], lon[src], lat[dst], lon[dst])
    self_edge = src == dst
    unit = np.stack([np.sin(bearing), np.cos(bearing)], axis=1)
    unit[self_edge] = 0.0
    attr = np.stack([distance / radius_km, unit[:, 0], unit[:, 1],
                     (elevation[dst] - elevation[src]) / 1000.0], axis=1)
    return Graph(src=src, dst=dst, attr=attr.astype(np.float32), unit=unit.astype(np.float32),
                 distance=distance.astype(np.float32), n_nodes=n)
