"""Request ERA5 May-September fields from the Copernicus CDS, one season per file.

    pip install cdsapi            # then create ~/.cdsapirc with your own CDS key
    python scripts/download_era5.py --years 1981-2024 --out ../data
    python scripts/download_era5.py --years 2010 --groups w500 orography

Accept the dataset terms on the CDS website first. Existing files are skipped.
Keep --step identical across all files of one study (the supplied 2010 files are hourly).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import hashlib
import json
import time
from pathlib import Path

AREA = [28, 70, 16, 88]  # north, west, south, east: target box plus margin
GROUPS = {
    "pl850": ("reanalysis-era5-pressure-levels",
              {"variable": ["u_component_of_wind", "v_component_of_wind", "specific_humidity"],
               "pressure_level": ["850"]}),
    "w500": ("reanalysis-era5-pressure-levels",
             {"variable": ["vertical_velocity"], "pressure_level": ["500"]}),
    "single": ("reanalysis-era5-single-levels",
               {"variable": ["2m_temperature", "mean_sea_level_pressure", "surface_pressure",
                             "total_column_water_vapour"]}),
    "orography": ("reanalysis-era5-single-levels", {"variable": ["geopotential"]}),
}


def parse_years(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        out.extend(range(int(first), int(last or first) + 1))
    return out


def requests_for(years, groups, step, out):
    base = {"product_type": ["reanalysis"], "area": AREA, "data_format": "netcdf",
            "download_format": "unarchived"}
    for group in groups:
        dataset, extra = GROUPS[group]
        if group == "orography":  # static: one field is enough
            yield "era5_orography.nc", dataset, {**base, **extra, "year": [str(years[0])],
                                                 "month": ["06"], "day": ["01"], "time": ["00:00"]}
            continue
        for year in years:
            # one request per season: the CDS queue wait is per request, not per megabyte
            months = [m for m in range(5, 10) if not (out / f"era5_{group}_{year}{m:02d}.nc").exists()]
            if not months:
                continue
            request = {**base, **extra, "year": [str(year)], "month": [f"{m:02d}" for m in months],
                       "day": [f"{d:02d}" for d in range(1, 32)],
                       "time": [f"{h:02d}:00" for h in range(0, 24, step)]}
            span = f"{year}_{months[0]:02d}-{months[-1]:02d}"
            if group == "pl850":  # three variables for a season exceed the CDS cost limit
                for variable in extra["variable"]:
                    yield f"era5_{group}_{variable}_{span}.nc", dataset, {**request, "variable": [variable]}
            else:
                yield f"era5_{group}_{span}.nc", dataset, request


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", required=True)
    parser.add_argument("--groups", nargs="+", default=list(GROUPS), choices=list(GROUPS))
    parser.add_argument("--step", type=int, default=1, choices=[1, 3, 6], help="hours between snapshots")
    parser.add_argument("--out", default="../data")
    parser.add_argument("--dry-run", action="store_true", help="print the requests only")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = Path(__file__).resolve().parents[1] / "data_manifests" / "era5_downloads.jsonl"

    todo = []
    for name, dataset, request in requests_for(parse_years(args.years), args.groups, args.step, out):
        path = out / name
        if path.exists() and path.stat().st_size > 0:
            print(f"{name}: already present")
        elif args.dry_run:
            print(name, dataset, json.dumps(request))
        else:
            todo.append((path, dataset, request))
    if not todo:
        return

    import cdsapi

    # Requests submitted before a shutdown stay on the CDS server: collect those instead of
    # queueing the same request again.
    api = cdsapi.Client(progress=False).client
    waiting = {}
    for status in ("successful", "running", "accepted"):
        for job in api.get_jobs(limit=100, status=status).json["jobs"]:
            remote = api.get_remote(job["jobID"])
            waiting.setdefault(json.dumps(remote.request, sort_keys=True), remote)

    def fetch(path, dataset, request):
        partial = path.with_suffix(".part")
        remote = waiting.get(json.dumps(request, sort_keys=True))
        if remote is not None:
            try:
                remote.download(str(partial))
                partial.replace(path)
                return
            except Exception as error:  # e.g. results expired: request it again below
                print(f"{path.name}: earlier request unusable ({error}); requesting again", flush=True)
        while True:
            try:
                cdsapi.Client(progress=False).retrieve(dataset, request, str(partial))
                break
            except Exception as error:
                if "queued requests" not in str(error):
                    raise
                time.sleep(1800)  # the queue is full: wait, then resubmit
        partial.replace(path)

    failed = 0
    # strictly one request at a time (ECMWF asks for this), earliest year first
    todo.sort(key=lambda job: job[2]["year"][0])
    pool = ThreadPoolExecutor(1)
    jobs = {pool.submit(fetch, *job): job for job in todo}
    for done, job in enumerate(as_completed(jobs), 1):
        path, dataset, request = jobs[job]
        if job.exception() is not None:
            failed += 1
            print(f"{path.name}: FAILED {job.exception()}", flush=True)
            continue
        manifest.parent.mkdir(exist_ok=True)
        with open(manifest, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"file": path.name, "dataset": dataset, "request": request,
                                 "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                 "retrieved": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}) + "\n")
        print(f"{path.name}: saved ({done}/{len(todo)})", flush=True)
    if failed:
        raise SystemExit(f"{failed} request(s) failed; run the same command again")


if __name__ == "__main__":
    main()
