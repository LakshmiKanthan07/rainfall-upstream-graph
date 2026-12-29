"""Download IMD 0.25 degree yearly gridded rainfall (NetCDF).

    python scripts/download_imd.py --years 2010 --out ../data
    python scripts/download_imd.py --years 1981-2024 --out ../data

Source page: https://www.imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html
Check IMD's terms of use. Cite Pai et al. (2014), MAUSAM 65(1), 1-18.
Existing non-empty files are skipped, so the command is resumable.
"""
import argparse
import datetime as dt
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

URL = "https://www.imdpune.gov.in/cmpg/Griddata/RF25.php"


def parse_years(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        out.extend(range(int(first), int(last or first) + 1))
    return out


def fetch(year: int, path: Path) -> dict:
    # The form field must carry a year; the default "select" returns an empty file.
    body = urllib.parse.urlencode({"RF25": str(year)}).encode()
    request = urllib.request.Request(URL, data=body, headers={"User-Agent": "research-data-client"})
    with urllib.request.urlopen(request, timeout=600) as response:
        payload = response.read()
    if not (payload.startswith(b"CDF") or payload.startswith(b"\x89HDF")):
        raise RuntimeError(f"server did not return NetCDF ({len(payload)} bytes)")
    partial = path.with_suffix(".part")
    partial.write_bytes(payload)
    partial.replace(path)
    return {"file": path.name, "year": year, "url": URL, "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "retrieved": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", required=True, help="e.g. 2010 or 1981-2024 or 2010,2012")
    parser.add_argument("--out", default="../data")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    record = Path(__file__).resolve().parents[1] / "data_manifests" / "imd_downloads.jsonl"
    failed = []
    for year in parse_years(args.years):
        path = out / f"RF25_ind{year}_rfp25.nc"
        if path.exists() and path.stat().st_size > 0:
            print(f"{year}: already present")
            continue
        try:
            entry = fetch(year, path)
        except Exception as err:  # report every failure, keep going
            print(f"{year}: FAILED ({err})")
            failed.append(year)
            continue
        record.parent.mkdir(exist_ok=True)
        with open(record, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        print(f"{year}: {entry['bytes'] / 1e6:.1f} MB")
        time.sleep(2)  # be polite to the server
    if failed:
        sys.exit(f"Failed years: {failed}")


if __name__ == "__main__":
    main()
