"""Download Sentinel-1 radar for every patch in data/manifest.csv.

Each result is saved as data/radar/<patch_id>.npz holding `radar` [VV, VH] in dB, on the same
64x64 grid as the optical patch. It uses a pass within a few days of the optical image.
Patches already downloaded are skipped, and patches with no pass are left out. Needs .env.

Example:
    python fetch_radar.py --limit 5
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.crs import CRS

from fetch_sentinel import PATCH_PIXELS, PIXEL_METRES, CdseSession, cdse_read_radar, log_failure


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    parser.add_argument("--limit", type=int, default=None, help="Request at most this many patches")
    return parser.parse_args()


def main():
    args = parse_args()
    data_dir = Path(args.data)
    radar_dir = data_dir / "radar"
    radar_dir.mkdir(parents=True, exist_ok=True)
    with open(data_dir / "manifest.csv", newline="", encoding="utf-8") as manifest:
        rows = list(csv.DictReader(manifest))

    pending = [row for row in rows if not (radar_dir / f"{row['patch_id']}.npz").exists()]
    if args.limit is not None:
        pending = pending[: args.limit]
    print(f"{len(rows)} patches, {len(pending)} to request")

    session = CdseSession()
    size = PATCH_PIXELS * PIXEL_METRES
    saved = no_pass = failed = 0
    for index, row in enumerate(pending, start=1):
        x, y = int(row["x"]), int(row["y"])
        try:
            radar = cdse_read_radar(session, row["date"], (x, y, x + size, y + size), CRS.from_epsg(int(row["utm_epsg"])))
        except (rasterio.errors.RasterioIOError, requests.RequestException) as error:
            log_failure(data_dir / "failed_requests.csv", "cdse-radar", row["patch_id"], error)
            failed += 1
            continue
        if radar is None:
            no_pass += 1
        else:
            np.savez_compressed(radar_dir / f"{row['patch_id']}.npz", radar=radar)
            saved += 1
        if index % 100 == 0:
            print(f"  {index}/{len(pending)}: saved {saved}, no pass {no_pass}, failed {failed}")
    print(f"Done: saved {saved}, no pass {no_pass}, failed {failed}")


if __name__ == "__main__":
    main()
