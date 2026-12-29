"""Which ERA5 24 h window matches the rainfall labelled D?

    python scripts/check_date_alignment.py --data ../data

Correlates daily IMD rain with concurrent 850 hPa vorticity, moisture-flux
convergence and column water vapour, shifting the ERA5 window by whole 6 h steps.
The shift is relative to (D-1 03 UTC, D 03 UTC], the convention the pipeline uses.
June-August only. This audits the data alignment; it is not a forecast or a skill score.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ra_stgnn.ncio import NCFile, classify_files, era5_variables  # noqa: E402
from ra_stgnn.preprocess import daily_means, load_imd, moisture_convergence, vorticity  # noqa: E402

DOMAIN = {"lat_min": 18, "lat_max": 26, "lon_min": 73, "lon_max": 85}


def hourly(files, name, lat, lon):
    times, values = [], []
    for path in files:
        with NCFile(path) as f:
            for project, var, level in era5_variables(f):
                if project != name:
                    continue
                flat, flon = f.coords()
                iy = [int(np.argmin(abs(flat - v))) for v in lat]
                ix = [int(np.argmin(abs(flon - v))) for v in lon]
                data = f.read_physical(var, (slice(None),) if level is None else (slice(None), level))
                values.append(data[:, iy][:, :, ix])
                times.append(f.times())
    return np.concatenate(times), np.concatenate(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="../data")
    args = parser.parse_args()
    era5, imd, _ = classify_files(args.data)
    dates, rain, lat, lon = load_imd(imd, DOMAIN)
    fields = {n: hourly(era5, n, lat, lon) for n in ("u850", "v850", "q850", "tcwv")}
    shifts = range(-36, 37, 6)
    print("shift_h  vorticity  convergence  water_vapour")
    table = []
    for shift in shifts:
        daily = {}
        for name, (times, values) in fields.items():
            d, v = daily_means(times - np.timedelta64(shift, "h"), values, 3)
            daily[name] = dict(zip(d, v))
        row = []
        common = [d for d in dates if 6 <= d.item().month <= 8 and all(d in daily[n] for n in daily)]
        y = np.log1p(np.stack([rain[np.searchsorted(dates, d)] for d in common]))
        u, v, q, w = (np.stack([daily[n][d] for d in common]) for n in ("u850", "v850", "q850", "tcwv"))
        for x in (vorticity(u, v, lat, lon), moisture_convergence(u, v, q, lat, lon), w):
            valid = np.isfinite(y).all(axis=0)
            a, b = x[:, valid], y[:, valid]
            a, b = a - a.mean(axis=0), b - b.mean(axis=0)
            r = (a * b).sum(axis=0) / np.sqrt((a ** 2).sum(axis=0) * (b ** 2).sum(axis=0) + 1e-30)
            row.append(float(r.mean()))
        table.append(row)
        print(f"{shift:+7d}  " + "  ".join(f"{r:10.3f}" for r in row))
    best = [list(shifts)[int(np.argmax([row[k] for row in table]))] for k in range(3)]
    print("shift with the highest correlation:", dict(zip(("vorticity", "convergence", "water_vapour"), best)))


if __name__ == "__main__":
    main()
