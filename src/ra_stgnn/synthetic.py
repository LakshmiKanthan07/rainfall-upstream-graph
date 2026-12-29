"""Synthetic ERA5-like and IMD-like files for tests only. Never a source of results.

Rainfall on day D+1 depends on humidity and wind on day D, so a working pipeline
has something to learn.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage
from scipy.io import netcdf_file

LAT = np.arange(19.5, 22.51, 0.25)
LON = np.arange(76.5, 79.51, 0.25)


def _smooth_noise(rng, shape):
    field = ndimage.gaussian_filter(rng.standard_normal(shape), (1.5, 1.5, 1.5))
    return (field - field.mean()) / field.std()


def make_dataset(directory: str | Path, years=(2000, 2001, 2002, 2003), step_hours: int = 6,
                 seed: int = 0) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for year in years:
        days = np.arange(np.datetime64(f"{year}-05-01"), np.datetime64(f"{year}-10-01"))
        shape = (len(days), len(LAT), len(LON))
        humid = _smooth_noise(rng, shape)
        zonal = _smooth_noise(rng, shape)
        drive = np.roll(humid, 1, axis=0) + 0.7 * np.roll(zonal, 1, axis=0) + 0.5 * _smooth_noise(rng, shape)
        rain = np.where(drive > 0, 12.0 * drive ** 2, 0.0).astype(np.float32)
        rain[:, 0, 0] = -999.0  # a permanently missing (ocean-like) node
        _write_imd(directory / f"RF25_ind{year}_rfp25.nc", year, days, rain)

        steps = 24 // step_hours
        # Snapshots in (D-1 03h, D 03h] belong to day D.
        start = days[0].astype("datetime64[h]") + np.timedelta64(step_hours - 21, "h")
        times = start + np.arange(len(days) * steps) * np.timedelta64(step_hours, "h")
        seconds = times.astype("datetime64[s]").astype(np.int64)

        def hourly(daily):
            return (np.repeat(daily, steps, axis=0)
                    + 0.05 * rng.standard_normal((len(times),) + shape[1:])).astype(np.float32)

        single = {"t2m": 300 - 2 * hourly(humid), "msl": 100500 - 300 * hourly(humid),
                  "sp": 97000 - 300 * hourly(humid), "tcwv": 50 + 8 * hourly(humid)}
        _write_era5(directory / f"era5_single_{year}.nc", seconds, single)
        pressure = {"u": 8 + 5 * hourly(zonal), "v": 2 + 2 * hourly(zonal),
                    "q": 0.012 + 0.002 * hourly(humid)}
        _write_era5(directory / f"era5_pl850_{year}.nc", seconds, pressure, level=850.0)
        _write_era5(directory / f"era5_w500_{year}.nc", seconds, {"w": -0.1 * hourly(humid)}, level=500.0)
    return directory


def _write_imd(path, year, days, rain):
    with netcdf_file(str(path), "w") as f:
        f.createDimension("TIME", len(days))
        f.createDimension("LATITUDE", len(LAT))
        f.createDimension("LONGITUDE", len(LON))
        t = f.createVariable("TIME", "d", ("TIME",))
        t.units = "days since 1900-12-31"
        t[:] = (days - np.datetime64("1900-12-31")).astype(np.float64)
        f.createVariable("LATITUDE", "d", ("LATITUDE",))[:] = LAT
        f.createVariable("LONGITUDE", "d", ("LONGITUDE",))[:] = LON
        v = f.createVariable("RAINFALL", "f", ("TIME", "LATITUDE", "LONGITUDE"))
        v.missing_value = np.float32(-999.0)
        v[:] = rain


def _write_era5(path, seconds, fields, level=None):
    with h5py.File(path, "w") as f:
        t = f.create_dataset("valid_time", data=seconds)
        t.attrs["units"] = "seconds since 1970-01-01"
        f.create_dataset("latitude", data=LAT[::-1])  # ERA5 stores north to south
        f.create_dataset("longitude", data=LON)
        if level is not None:
            f.create_dataset("pressure_level", data=np.array([level]))
        for name, values in fields.items():
            values = values[:, ::-1].astype(np.float32)
            f.create_dataset(name, data=values if level is None else values[:, None])
