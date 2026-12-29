"""Raw NetCDF -> daily, issue-time-consistent arrays on the valid land nodes.

Date convention (blueprint section 6): day D is the 24 h window ending at 03 UTC
(08:30 IST) on D. IMD labels that total D; ERA5 snapshots with valid time in
(D-1 03 UTC, D 03 UTC] are averaged into atmospheric day D. A forecast issued on
D therefore uses only index <= D and targets index D + lead.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .ncio import NCFile, classify_files, era5_variables
from .splits import split_masks

BELOW_GROUND_FIELDS = ("u850", "v850", "q850", "vort850", "mfc850")
# Predictors computed from downloaded fields (daily means, on the target grid).
DERIVED = {"vort850": ("u850", "v850"), "mfc850": ("u850", "v850", "q850")}


class DataError(RuntimeError):
    pass


def window_dates(times: np.ndarray, boundary_hour: int) -> np.ndarray:
    """Label each instantaneous time with the end date of its (D-1 h, D h] window."""
    shifted = times - np.timedelta64(boundary_hour, "h").astype("timedelta64[s]") - np.timedelta64(1, "s")
    return shifted.astype("datetime64[D]") + np.timedelta64(1, "D")


def daily_means(times: np.ndarray, values: np.ndarray, boundary_hour: int):
    """Average snapshots into windows; windows with any missing time step become NaN."""
    order = np.argsort(times, kind="stable")
    times, values = times[order], values[order]
    keep = np.r_[True, np.diff(times).astype(np.int64) > 0]
    times, values = times[keep], values[keep]
    if len(times) < 2:
        raise DataError("Need at least two time steps to infer the sampling interval")
    step = int(np.median(np.diff(times).astype(np.int64)))
    expected = 86400 // step
    labels = window_dates(times, boundary_hour)
    dates, start, counts = np.unique(labels, return_index=True, return_counts=True)
    out = np.full((len(dates),) + values.shape[1:], np.nan, dtype=np.float32)
    for i, (s, c) in enumerate(zip(start, counts)):
        if c == expected:
            out[i] = values[s:s + c].mean(axis=0)
    complete = counts == expected
    return dates[complete], out[complete]


def _grid_index(have: np.ndarray, want: np.ndarray, what: str) -> np.ndarray:
    idx = np.array([int(np.argmin(np.abs(have - w))) for w in want])
    if np.max(np.abs(have[idx] - want)) > 1e-3:
        raise DataError(f"{what}: target {what} points are not on the source grid "
                        "(regrid the source to the IMD 0.25 degree grid first)")
    return idx


def load_imd(files: list[Path], domain: dict):
    """Return dates [T], rain [T, ny, nx] (NaN = missing), lat ascending, lon ascending."""
    series: dict[np.datetime64, np.ndarray] = {}
    lat_out = lon_out = None
    for path in files:
        with NCFile(path) as f:
            lat, lon = f.coords()
            iy = np.where((lat >= domain["lat_min"] - 1e-6) & (lat <= domain["lat_max"] + 1e-6))[0]
            ix = np.where((lon >= domain["lon_min"] - 1e-6) & (lon <= domain["lon_max"] + 1e-6))[0]
            if len(iy) == 0 or len(ix) == 0:
                raise DataError(f"{path.name} does not cover the target domain")
            name = f.find("rainfall", "rf")
            shape = f.shape(name)
            times = f.times()
            if shape != (len(times), len(lat), len(lon)):
                raise DataError(f"{path.name}: expected (time, lat, lon), found {shape}")
            data = f.read_physical(name)[:, iy][:, :, ix]
            data[(data < 0) | (data > 2000)] = np.nan
            lat_here, lon_here = lat[iy], lon[ix]
            oy, ox = np.argsort(lat_here), np.argsort(lon_here)
            data, lat_here, lon_here = data[:, oy][:, :, ox], lat_here[oy], lon_here[ox]
        if lat_out is None:
            lat_out, lon_out = lat_here, lon_here
        elif not (np.allclose(lat_out, lat_here) and np.allclose(lon_out, lon_here)):
            raise DataError(f"{path.name}: grid differs from the other IMD files")
        for t, field in zip(times.astype("datetime64[D]"), data):
            if t in series:
                raise DataError(f"Duplicate IMD date {t} (in {path.name})")
            series[t] = field
    dates = np.array(sorted(series))
    return dates, np.stack([series[d] for d in dates]), lat_out, lon_out


def load_era5(files: list[Path], lat: np.ndarray, lon: np.ndarray, boundary_hour: int,
              wanted: set[str]):
    """Daily fields per variable on the (lat, lon) target grid: {name: (dates, [T, ny, nx])}.

    "orography" is static and returned as a single [ny, nx] array.
    """
    sources: dict[str, list] = {}
    for path in files:
        with NCFile(path) as f:
            for name, var, level in era5_variables(f):
                if name in wanted:
                    sources.setdefault(name, []).append((path, var, level))
    out = {}
    # One variable at a time keeps multi-decade hourly downloads within memory.
    for name, parts in sources.items():
        times, values, steps = [], [], set()
        for path, var, level in parts:
            with NCFile(path) as f:
                flat, flon = f.coords()
                iy = _grid_index(flat, lat, "latitude")
                ix = _grid_index(flon, lon, "longitude")
                ys, xs = slice(iy.min(), iy.max() + 1), slice(ix.min(), ix.max() + 1)
                index = (slice(None), ys, xs) if level is None else (slice(None), level, ys, xs)
                values.append(f.read_physical(var, index)[:, iy - iy.min()][:, :, ix - ix.min()])
                times.append(f.times())
                if len(times[-1]) > 1:
                    steps.add(int(np.median(np.diff(times[-1]).astype(np.int64))))
        if len(steps) > 1:
            raise DataError(f"{name}: files use different sampling intervals {sorted(steps)} seconds; "
                            "re-download so that all share one interval")
        if name == "orography":  # static: one [ny, nx] field, no daily windows
            out[name] = np.nanmean(np.concatenate(values), axis=0)
            continue
        # Concatenate before averaging: a window can straddle two download chunks.
        out[name] = daily_means(np.concatenate(times), np.concatenate(values), boundary_hour)
    return out


def _metres(lat, lon):
    """Northward and eastward coordinates in metres (east spacing shrinks with latitude)."""
    north = np.deg2rad(lat) * 6.371e6
    east = np.deg2rad(lon) * 6.371e6
    return north, east, np.cos(np.deg2rad(lat))[:, None]


def vorticity(u, v, lat, lon):
    """Relative vorticity (s-1) of [T, ny, nx] winds on an ascending lat/lon grid."""
    north, east, coslat = _metres(lat, lon)
    dv_dx = np.gradient(v, east, axis=2) / coslat
    du_dy = np.gradient(u * coslat, north, axis=1) / coslat
    return dv_dx - du_dy


def moisture_convergence(u, v, q, lat, lon):
    """-div(qV) (kg/kg/s) at one level, from the product of daily means."""
    north, east, coslat = _metres(lat, lon)
    dx = np.gradient(q * u, east, axis=2) / coslat
    dy = np.gradient(q * v * coslat, north, axis=1) / coslat
    return -(dx + dy)


def hypsometric_elevation(sp: np.ndarray, msl: np.ndarray, t2m: np.ndarray) -> np.ndarray:
    """Terrain height (m) from time-mean surface and sea-level pressure."""
    return (287.05 * t2m / 9.80665) * np.log(msl / sp)


def build(cfg: dict) -> dict:
    """Assemble the processed dataset and save it to <output_dir>/processed.npz."""
    data_cfg, time_cfg = cfg["data"], cfg["time"]
    era5_files, _, era5_bad = classify_files(data_cfg["era5_dir"])
    _, imd_files, imd_bad = classify_files(data_cfg["imd_dir"])
    bad = {p: why for p, why in era5_bad + imd_bad}
    for path, why in bad.items():
        print(f"WARNING: skipped {path.name}: {why}")
    if not imd_files:
        raise DataError(
            f"No readable IMD rainfall file in {data_cfg['imd_dir']}. Rainfall is the forecast target; "
            "download it with: python scripts/download_imd.py --years <year> --out ../data")
    if not era5_files:
        raise DataError(f"No readable ERA5 file in {data_cfg['era5_dir']}")

    dates_rf, rain_grid, lat, lon = load_imd(imd_files, cfg["domain"])

    predictors = list(data_cfg["variables"])
    wanted = set(predictors) | {"sp", "msl", "t2m", "orography"}
    wanted |= {need for v in predictors for need in DERIVED.get(v, ())}
    fields = load_era5(era5_files, lat, lon, time_cfg["day_boundary_utc"], wanted)
    missing = [v for v in predictors if not all(n in fields for n in DERIVED.get(v, (v,)))]
    if missing:
        message = f"Predictors absent from the ERA5 files: {missing}"
        if data_cfg["require_all_variables"]:
            raise DataError(message + " (set data.require_all_variables: false to run without them)")
        print(f"WARNING: {message}; dropped for every model alike")
        predictors = [v for v in predictors if v not in missing]

    # Continuous daily calendar over the overlap, so gaps stay visible as NaN rows.
    era_dates = np.concatenate([fields[n][0] for v in predictors for n in DERIVED.get(v, (v,))])
    first = max(dates_rf.min(), era_dates.min())
    last = min(dates_rf.max(), era_dates.max())
    if last < first:
        raise DataError(f"IMD ({dates_rf.min()}..{dates_rf.max()}) and ERA5 "
                        f"({era_dates.min()}..{era_dates.max()}) do not overlap")
    calendar = np.arange(first, last + np.timedelta64(1, "D"))
    ny, nx = len(lat), len(lon)

    def on_calendar(dates, values):
        out = np.full((len(calendar), ny, nx), np.nan, dtype=np.float32)
        pos = (dates - first).astype(int)
        ok = (pos >= 0) & (pos < len(calendar))
        out[pos[ok]] = values[ok]
        return out

    rain = on_calendar(dates_rf, rain_grid)
    atm = {v: on_calendar(*fields[v]) for v in predictors if v not in DERIVED}
    for v in predictors:
        if v == "vort850":
            atm[v] = vorticity(on_calendar(*fields["u850"]), on_calendar(*fields["v850"]), lat, lon)
        elif v == "mfc850":
            atm[v] = moisture_convergence(*(on_calendar(*fields[n]) for n in DERIVED[v]), lat, lon)

    if data_cfg["upstream"]:
        dlat, dlon = data_cfg["upstream"]
        local = [v for v in predictors if v not in DERIVED]
        shifted = load_era5(era5_files, lat + dlat, lon + dlon, time_cfg["day_boundary_utc"], set(local))
        for v in local:
            atm[f"{v}_up"] = on_calendar(*shifted[v])
            predictors.append(f"{v}_up")

    available = np.isin(calendar, dates_rf)
    valid_fraction = np.isfinite(rain[available]).mean(axis=0)
    land = valid_fraction >= cfg["domain"]["min_valid_fraction"]
    rows, cols = np.nonzero(land)
    if len(rows) < 2:
        raise DataError("Fewer than two valid land nodes in the target domain")

    node_atm = np.stack([atm[v][:, rows, cols] for v in predictors], axis=-1)

    surface_pressure = on_calendar(*fields["sp"])[:, rows, cols] if "sp" in fields else None
    below = np.zeros(node_atm.shape[:2], dtype=bool)
    if surface_pressure is not None:
        below = surface_pressure < 85000.0
        for i, v in enumerate(predictors):
            if v in BELOW_GROUND_FIELDS:
                node_atm[..., i][below] = np.nan
    else:
        print("WARNING: no surface pressure; below-ground 850 hPa points are not masked")

    # Static elevation. Time means use training dates only, so later data cannot change it.
    train = split_masks(calendar, cfg)["train"] if cfg["splits"] else np.ones(len(calendar), bool)
    if "orography" in fields:
        elev = fields["orography"][rows, cols] / 9.80665
        elev_source = "ERA5 geopotential / 9.80665"
    elif surface_pressure is not None and "msl" in fields and "t2m" in fields:
        means = [np.nanmean(on_calendar(*fields[v])[train], axis=0)[rows, cols]
                 for v in ("sp", "msl", "t2m")]
        elev = hypsometric_elevation(*means)
        elev_source = "hypsometric estimate from training-period mean sp, msl, t2m"
    else:
        elev = np.zeros(len(rows), dtype=np.float32)
        elev_source = "unavailable (zeros)"
        print("WARNING: no orography information; elevation set to zero")

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    processed = {
        "dates": calendar,
        "rain": rain[:, rows, cols].astype(np.float32),
        "atm": node_atm.astype(np.float32),
        "variables": np.array(predictors),
        "below_ground": below,
        "lat": lat[rows], "lon": lon[cols],
        "row": rows, "col": cols,
        "grid_lat": lat, "grid_lon": lon,
        "elevation": np.asarray(elev, dtype=np.float32),
    }
    np.savez_compressed(out_dir / "processed.npz", **processed)
    summary = {
        "nodes": int(len(rows)), "grid": [ny, nx], "predictors": predictors,
        "missing_predictors": missing, "first_date": str(first), "last_date": str(last),
        "elevation_source": elev_source,
        "days_with_rain": int(np.isfinite(processed["rain"]).any(axis=1).sum()),
        "days_with_atmosphere": int(np.isfinite(processed["atm"]).any(axis=(1, 2)).sum()),
        "imd_files": [p.name for p in imd_files], "era5_files": [p.name for p in era5_files],
        "skipped_files": {p.name: why for p, why in bad.items()},
    }
    (out_dir / "preprocess_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Processed {summary['nodes']} nodes, {first}..{last}, predictors {predictors}")
    return processed


def load_processed(cfg: dict) -> dict:
    path = Path(cfg["output_dir"]) / "processed.npz"
    if not path.exists():
        raise DataError(f"{path} not found; run the preprocess step first")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def inventory(directory: str | Path) -> str:
    """Human-readable listing of what is in a raw data folder."""
    lines = []
    for path in sorted(Path(directory).rglob("*.nc")):
        try:
            with NCFile(path) as f:
                if f.find("rainfall", "rf"):
                    names = ["IMD rainfall"]
                else:
                    names = [v[0] for v in era5_variables(f)]
                times = f.times()
                lat, lon = f.coords()
                lines.append(f"{path.name}  {path.stat().st_size / 1e6:8.1f} MB  {', '.join(names)}\n"
                             f"    {times.min()} .. {times.max()} ({len(times)} steps)  "
                             f"lat {lat.min()}..{lat.max()}  lon {lon.min()}..{lon.max()}")
        except (ValueError, OSError) as err:
            lines.append(f"{path.name}  UNREADABLE: {err}")
    return "\n".join(lines) or f"No .nc files in {directory}"
