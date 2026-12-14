"""Add terrain for every location in a manifest: elevation, slope and topographic wetness index.

Terrain doesn't change between visits, so it is stored once per location as
<data>/terrain/<x>_<y>.npz holding `terrain` [elevation m, slope degrees, wetness index] on the
patch's 64 x 64, 10 m grid, and `source`.

Two sources:
    dhm   The Danish Height Model (DHM/Terræn), a 0.4 m lidar terrain model, read through a WCS.
          Needs DHM_WCS_URL and DHM_TOKEN in .env, from a free Datafordeler account (take the URL
          from the account's service list).
          Optional: DHM_COVERAGE (default dhm_terraen) and DHM_TOKEN_PARAM (default token).
    cop   Copernicus GLO-30 (30 m) from Planetary Computer. No account; the fallback.

The wetness index ln(a / tan(slope)) needs the upslope area, so terrain is read for a window three
patches wide, flow is routed downhill (D8), and the centre 64 x 64 is kept.

Example:
    python fetch_terrain.py --data data_dk --source cop
    python fetch_terrain.py --data data_dk --source dhm --workers 8
"""

import argparse
import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path

import numpy as np
import rasterio
import requests
from dotenv import load_dotenv
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds

from fetch_bulk import GRID_CRS, PATCH_METRES, PATCH_PIXELS, PC_STAC_URL, WGS84, read_window, signed

CONTEXT = 3  # the terrain window is this many patches wide, so the wetness index sees upslope area
READ_ATTEMPTS = 4  # Planetary Computer sometimes refuses or drops reads under load; retry with backoff
DHM_PIXEL_METRES = 2.0  # DHM is read at 2 m and averaged to 10 m
MIN_SLOPE_RADIANS = np.radians(0.1)  # flat cells would give an infinite wetness index


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data_dk")
    parser.add_argument("--source", choices=("dhm", "cop"), default="cop")
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def context_bounds(x, y):
    margin = PATCH_METRES * (CONTEXT - 1) // 2
    return x - margin, y - margin, x + PATCH_METRES + margin, y + PATCH_METRES + margin


class CopDem:
    def __init__(self, area):
        """area: (west, south, east, north) in WGS84 around every location. The 1-degree tiles are
        searched once here: one catalogue search per location (57k of them) was refused under load."""
        catalog = Client.open(PC_STAC_URL)
        self.tiles = [(item.bbox, item.assets["data"].href)
                      for item in catalog.search(collections=["cop-dem-glo-30"], bbox=area).items()]
        print(f"{len(self.tiles)} Copernicus DEM tiles cover the area")

    def read(self, bounds):
        west, south, east, north = transform_bounds(GRID_CRS, WGS84, *bounds)
        items = [href for (left, bottom, right, top), href in self.tiles
                 if left < east and right > west and bottom < north and top > south]
        if not items:
            return None
        elevation = np.zeros((PATCH_PIXELS * CONTEXT,) * 2, dtype=np.float32)
        for href in items:  # a window can cross a 1-degree tile edge
            tile = read_window(signed(href, "cop-dem-glo-30"), bounds, pixels=PATCH_PIXELS * CONTEXT)
            elevation = np.where(elevation == 0, tile, elevation)
        return elevation


class Dhm:
    def __init__(self):
        load_dotenv()
        self.url = os.environ.get("DHM_WCS_URL")
        self.token = os.environ.get("DHM_TOKEN")
        if not self.url or not self.token:
            raise SystemExit("Set DHM_WCS_URL and DHM_TOKEN in .env, or use --source cop.")
        self.coverage = os.environ.get("DHM_COVERAGE", "dhm_terraen")
        self.token_param = os.environ.get("DHM_TOKEN_PARAM", "token")

    def read(self, bounds):
        """DHM at 2 m on EPSG:25832 (the same grid as UTM 32N to within a metre), averaged to 10 m."""
        size = int(round((bounds[2] - bounds[0]) / DHM_PIXEL_METRES))
        params = {
            "SERVICE": "WCS", "VERSION": "1.0.0", "REQUEST": "GetCoverage", "COVERAGE": self.coverage,
            "CRS": "EPSG:25832", "BBOX": ",".join(str(value) for value in bounds),
            "WIDTH": size, "HEIGHT": size, "FORMAT": "GTiff", self.token_param: self.token,
        }
        response = requests.get(self.url, params=params, timeout=120)
        response.raise_for_status()
        if not response.headers.get("content-type", "").startswith("image/"):
            raise RuntimeError(f"DHM WCS did not return an image: {response.text[:300]}")
        with rasterio.open(BytesIO(response.content)) as dataset:
            fine = dataset.read(1).astype(np.float32)
            nodata = dataset.nodata
        if nodata is not None:
            fine[fine == nodata] = np.nan
        factor = PATCH_METRES // PATCH_PIXELS // int(DHM_PIXEL_METRES)  # 2 m cells per 10 m cell
        cells = PATCH_PIXELS * CONTEXT
        return np.nanmean(fine[: cells * factor, : cells * factor].reshape(cells, factor, cells, factor), axis=(1, 3))


def slope_radians(elevation, cell=PATCH_METRES / PATCH_PIXELS):
    dy, dx = np.gradient(elevation, cell)
    return np.arctan(np.hypot(dx, dy))


def flow_accumulation(elevation):
    """Number of cells draining through each cell, routing each cell to its steepest lower neighbour (D8)."""
    rows, cols = elevation.shape
    accumulation = np.ones_like(elevation, dtype=np.float64)
    padded = np.pad(elevation, 1, constant_values=np.inf)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    distance = np.array([np.hypot(dr, dc) for dr, dc in offsets])
    drops = np.stack([(elevation - padded[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]) / d
                      for (dr, dc), d in zip(offsets, distance)])
    steepest = drops.argmax(axis=0)
    has_outlet = drops.max(axis=0) > 0
    for flat in np.argsort(elevation, axis=None)[::-1]:  # highest first, so upslope cells are done
        row, col = divmod(int(flat), cols)
        if has_outlet[row, col]:
            dr, dc = offsets[steepest[row, col]]
            accumulation[row + dr, col + dc] += accumulation[row, col]
    return accumulation


def terrain_channels(elevation):
    """[elevation, slope in degrees, wetness index] for the centre patch of a context window."""
    elevation = np.where(np.isfinite(elevation), elevation, np.nanmedian(elevation))
    slope = slope_radians(elevation)
    cell = PATCH_METRES / PATCH_PIXELS
    wetness = np.log(flow_accumulation(elevation) * cell / np.tan(np.maximum(slope, MIN_SLOPE_RADIANS)))
    start = PATCH_PIXELS * (CONTEXT - 1) // 2
    centre = (slice(start, start + PATCH_PIXELS),) * 2
    return np.stack([elevation[centre], np.degrees(slope[centre]), wetness[centre]]).astype(np.float32)


def main():
    args = parse_args()
    data_dir = Path(args.data)
    out_dir = data_dir / "terrain"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(data_dir / "manifest.csv", newline="", encoding="utf-8") as file:
        locations = sorted({(int(row["x"]), int(row["y"])) for row in csv.DictReader(file)})

    def wanted(x, y):
        path = out_dir / f"{x}_{y}.npz"
        if not path.exists():
            return True
        with np.load(path) as saved:  # replace Copernicus terrain once DHM is available
            return args.source == "dhm" and str(saved["source"]) != "dhm"

    todo = [location for location in locations if wanted(*location)]
    print(f"{len(locations)} locations, {len(todo)} to fetch from {args.source}")
    if not todo:
        return
    if args.source == "dhm":
        reader = Dhm()
    else:
        corners = [transform_bounds(GRID_CRS, WGS84, *context_bounds(x, y)) for x, y in todo]
        area = tuple(f(values) for f, values in zip((min, min, max, max), zip(*corners)))
        reader = CopDem(area)

    def read_with_retries(bounds):
        for attempt in range(READ_ATTEMPTS):
            try:
                return reader.read(bounds)
            except Exception:
                if attempt == READ_ATTEMPTS - 1:
                    raise
                time.sleep(5 * 2**attempt)

    def work(x, y):
        elevation = read_with_retries(context_bounds(x, y))
        if elevation is None or not np.isfinite(elevation).any() or (elevation == 0).all():
            return False
        np.savez_compressed(out_dir / f"{x}_{y}.npz", terrain=terrain_channels(elevation), source=args.source)
        return True

    done = errors = empty = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(work, x, y): (x, y) for x, y in todo}
        for number, future in enumerate(as_completed(futures), start=1):
            try:
                if future.result():
                    done += 1
                else:
                    empty += 1  # no elevation in the window: sea, or outside the tiles
            except Exception as error:
                errors += 1
                if errors <= 20:
                    print(f"  {futures[future]}: {type(error).__name__}: {str(error)[:200]}")
            if number % 500 == 0:
                print(f"  {number}/{len(todo)} (saved {done}, errors {errors}, empty {empty})")
    print(f"Saved terrain for {done} locations; {errors} failed with errors, {empty} had no elevation")


if __name__ == "__main__":
    main()
