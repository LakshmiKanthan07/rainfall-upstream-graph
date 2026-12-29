"""Read ERA5 (NetCDF4/HDF5, as served by the CDS) and IMD gridded rainfall (NetCDF3 or 4).

Only h5py and scipy are needed, so no netCDF4/cftime installation is required.
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import h5py
import numpy as np
from scipy.io import netcdf_file

# ERA5 short names -> project names. Pressure-level variables get the level appended.
LEVEL_VARS = {"u": "u", "v": "v", "q": "q", "w": "w", "z": "z"}
SINGLE_VARS = {"t2m": "t2m", "msl": "msl", "sp": "sp", "tcwv": "tcwv", "z": "orography"}


def _text(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, np.ndarray) and value.size == 1:
        return _text(value.reshape(-1)[0])
    return str(value)


def decode_time(values: np.ndarray, units: str) -> np.ndarray:
    """CF 'unit since epoch' -> datetime64[s] (proleptic Gregorian)."""
    match = re.match(r"\s*(\w+)\s+since\s+(\d{1,4}-\d{1,2}-\d{1,2})(?:[ T](\d{1,2}(?::\d{1,2}){0,2}))?",
                     units, re.IGNORECASE)
    if not match:
        raise ValueError(f"Unrecognised time units: {units!r}")
    unit, date_part, clock = match.groups()
    seconds = {"seconds": 1, "second": 1, "minutes": 60, "hours": 3600, "hour": 3600,
               "days": 86400, "day": 86400}.get(unit.lower())
    if seconds is None:
        raise ValueError(f"Unsupported time unit: {unit}")
    year, month, day = (int(x) for x in date_part.split("-"))
    hms = [int(x) for x in clock.split(":")] if clock else []
    hms += [0] * (3 - len(hms))
    epoch = np.datetime64(dt.datetime(year, month, day, *hms), "s")
    offsets = np.round(np.asarray(values, dtype=np.float64) * seconds).astype(np.int64)
    return epoch + offsets.astype("timedelta64[s]")


class NCFile:
    """Minimal uniform view over classic NetCDF3 and NetCDF4 files."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if self.path.stat().st_size == 0:
            raise ValueError(f"{self.path.name} is empty (0 bytes); download it again")
        with open(self.path, "rb") as fh:
            magic = fh.read(8)
        if magic.startswith(b"\x89HDF"):
            self.kind = "hdf5"
            self._h = h5py.File(self.path, "r")
            self.names = [k for k, v in self._h.items() if isinstance(v, h5py.Dataset)]
        elif magic.startswith(b"CDF"):
            self.kind = "classic"
            self._h = netcdf_file(str(self.path), "r", mmap=False, maskandscale=False)
            self.names = list(self._h.variables)
        else:
            raise ValueError(f"{self.path.name} is not a NetCDF file (header {magic!r})")
        self._lower = {n.lower(): n for n in self.names}

    def find(self, *candidates: str) -> str | None:
        for cand in candidates:
            if cand.lower() in self._lower:
                return self._lower[cand.lower()]
        return None

    def attr(self, name: str, key: str, default=None):
        if self.kind == "hdf5":
            return self._h[name].attrs.get(key, default)
        return getattr(self._h.variables[name], key, default)

    def shape(self, name: str) -> tuple:
        return (self._h[name] if self.kind == "hdf5" else self._h.variables[name]).shape

    def read(self, name: str, index=Ellipsis) -> np.ndarray:
        var = self._h[name] if self.kind == "hdf5" else self._h.variables[name]
        return np.array(var[index])

    def read_physical(self, name: str, index=Ellipsis) -> np.ndarray:
        """float32 array with fill values -> NaN and scale/offset applied."""
        raw = self.read(name, index)
        out = raw.astype(np.float32)
        for key in ("_FillValue", "missing_value"):
            fill = self.attr(name, key)
            if fill is not None:
                fill = np.asarray(fill).reshape(-1)[0]
                if not np.isnan(fill):
                    out[raw == fill] = np.nan
        scale = self.attr(name, "scale_factor")
        offset = self.attr(name, "add_offset")
        if scale is not None:
            out *= np.float32(np.asarray(scale).reshape(-1)[0])
        if offset is not None:
            out += np.float32(np.asarray(offset).reshape(-1)[0])
        return out

    def times(self) -> np.ndarray:
        name = self.find("valid_time", "time")
        if name is None:
            raise ValueError(f"{self.path.name}: no time variable")
        return decode_time(self.read(name), _text(self.attr(name, "units")))

    def coords(self) -> tuple[np.ndarray, np.ndarray]:
        lat = self.find("latitude", "lat")
        lon = self.find("longitude", "lon")
        if lat is None or lon is None:
            raise ValueError(f"{self.path.name}: latitude/longitude not found")
        return self.read(lat).astype(np.float64), self.read(lon).astype(np.float64)

    def close(self):
        self._h.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def era5_variables(f: NCFile) -> list[tuple[str, str, int | None]]:
    """(project name, file variable, level index) for every recognised variable."""
    out = []
    level_name = f.find("pressure_level", "level", "isobaricInhPa")
    levels = f.read(level_name).reshape(-1) if level_name else None
    for name in f.names:
        ndim = len(f.shape(name))
        key = name.lower()
        if ndim == 4 and key in LEVEL_VARS and levels is not None:
            for i, lev in enumerate(levels):
                out.append((f"{LEVEL_VARS[key]}{int(round(float(lev)))}", name, i))
        elif ndim == 3 and key in SINGLE_VARS:
            out.append((SINGLE_VARS[key], name, None))
    return out


def classify_files(directory: str | Path) -> tuple[list[Path], list[Path], list[tuple[Path, str]]]:
    """Split *.nc files into ERA5, IMD rainfall, and unreadable (with reason)."""
    era5, imd, bad = [], [], []
    for path in sorted(Path(directory).rglob("*.nc")):
        try:
            with NCFile(path) as f:
                if f.find("rainfall", "rf"):
                    imd.append(path)
                elif era5_variables(f):
                    era5.append(path)
                else:
                    bad.append((path, f"no recognised variables in {f.names}"))
        except (ValueError, OSError) as err:
            bad.append((path, str(err)))
    return era5, imd, bad
