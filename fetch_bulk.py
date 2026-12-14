"""Download many radar + optical patches over Denmark from Microsoft Planetary Computer.

It starts from Sentinel-1 radar passes, which see through cloud, so cloudy (often wet) days are
included. (fetch_sentinel.py starts from clear Sentinel-2 days.)

1. grid.csv: 640 m cells over Denmark (EPSG:32632) that are at least 80% cropland or grassland
   in ESA WorldCover 2021, since those are the fields vehicles drive on. Built once.
2. For each Sentinel-1 RTC scene (terrain-corrected radar, about every 1-3 days), pick random grid
   cells inside it and read VV and VH (in dB).
3. For each patch, look for a Sentinel-2 L2A image within --s2-window-days that is clear over the
   patch (at most 5% cloud, shadow, snow, water or missing pixels). If there is one, the patch gets
   NIR, Red, Green and Blue reflectance and has_optical=1; otherwise has_optical=0.

Elevation and terrain are per location, not per date, so fetch_terrain.py adds them separately.

Each patch is saved as <out>/patches/<id>.npz with `radar` [VV, VH] and, when available, `optical`
[NIR, Red, Green, Blue]. <out>/manifest.csv has the same columns build_labels.py needs. Finished
scenes are listed in <out>/done_scenes.txt, so the script can be stopped and restarted.

No account is needed: Planetary Computer gives free read tokens.

Example (small pilot, then the full run on UCloud):
    python fetch_bulk.py --start 2023-04-01 --end 2023-04-30 --max-scenes 10 --patches-per-scene 20
    python fetch_bulk.py --start 2017-01-01 --end 2026-10-31 --patches-per-scene 10 --workers 32
"""

import argparse
import csv
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import rasterio
import requests
from pystac_client import Client
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform as warp_transform
from rasterio.warp import transform_bounds


PC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
PC_TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/{collection}"
DENMARK_BBOX = (8.0, 54.55, 12.7, 57.76)  # Jutland, Funen, Zealand and the islands; not Bornholm
GRID_CRS = CRS.from_epsg(32632)  # UTM 32N, the same grid as the Funen data
WGS84 = CRS.from_epsg(4326)
PATCH_PIXELS = 64
PIXEL_METRES = 10
PATCH_METRES = PATCH_PIXELS * PIXEL_METRES

WORLDCOVER_FIELD_CLASSES = (30, 40)  # grassland, cropland
WORLDCOVER_SAMPLE_METRES = 40  # 16 x 16 samples per 640 m cell are enough for a land-cover share
MIN_FIELD_FRACTION = 0.8

S2_BANDS = ("B08", "B04", "B03", "B02")  # NIR, Red, Green, Blue
S2_BAD_SCL = (0, 1, 3, 6, 8, 9, 10, 11)  # no data, saturated, cloud shadow, water, clouds, cirrus, snow
S2_MAX_BAD_FRACTION = 0.05
S2_SEARCH_MAX_CLOUD = 90.0  # lenient, because each patch is checked with the scene classification
S2_DN_SCALE = 1e-4
S2_BOA_OFFSET_DN = 1000  # added to L2A pixels from processing baseline 04.00 (January 2022) on
RADAR_MIN_VALID_FRACTION = 0.95
RADAR_MIN_LINEAR = 1e-5
CANDIDATE_FACTOR = 3  # cells tried per wanted patch, since some fall outside the scene's swath
TOKEN_MARGIN_SECONDS = 300
MAX_HTTP_RETRIES = 5

MANIFEST_COLUMNS = ["patch_id", "scene", "date", "lon", "lat", "utm_epsg", "x", "y", "has_optical",
                    "s2_item", "s2_date", "s2_bad_fraction", "orbit_state", "relative_orbit"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bbox", type=float, nargs=4, default=DENMARK_BBOX, metavar=("W", "S", "E", "N"))
    parser.add_argument("--start", default="2017-01-01")
    parser.add_argument("--end", default="2026-10-31")
    parser.add_argument("--patches-per-scene", type=int, default=10)
    parser.add_argument("--max-scenes", type=int, default=None, help="Stop after this many new scenes")
    parser.add_argument("--s2-window-days", type=int, default=1, help="Use optical images this close to the radar")
    parser.add_argument("--workers", type=int, default=8, help="Scenes processed in parallel")
    parser.add_argument("--out", default="data_dk")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


# ---------------------------------------------------------------- Planetary Computer access

_tokens = {}
_token_lock = threading.Lock()


def signed(href, collection):
    """Append a read token (free, anonymous) to a Planetary Computer blob URL."""
    with _token_lock:
        token, expiry = _tokens.get(collection, (None, 0.0))
        if time.time() > expiry - TOKEN_MARGIN_SECONDS:
            for attempt in range(MAX_HTTP_RETRIES):
                response = requests.get(PC_TOKEN_URL.format(collection=collection), timeout=60)
                if response.status_code == 200:
                    break
                time.sleep(2 ** attempt)
            response.raise_for_status()
            body = response.json()
            expiry_time = datetime.fromisoformat(body["msft:expiry"].replace("Z", "+00:00")).timestamp()
            token, expiry = body["token"], expiry_time
            _tokens[collection] = (token, expiry)
    return f"{href}?{token}"


def search_items(catalog, collection, bbox, start, end, **kwargs):
    """All items in a date range, searched month by month so long ranges don't time out."""
    items = []
    month_start = date.fromisoformat(start)
    last = date.fromisoformat(end)
    while month_start <= last:
        month_end = min((month_start.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1), last)
        for attempt in range(MAX_HTTP_RETRIES):
            try:
                search = catalog.search(collections=[collection], bbox=bbox,
                                        datetime=f"{month_start}/{month_end}", **kwargs)
                items.extend(search.items())
                break
            except Exception as error:  # the API sometimes times out; retry the month
                if attempt == MAX_HTTP_RETRIES - 1:
                    raise
                print(f"  search failed ({error}), retrying")
                time.sleep(2 ** attempt)
        month_start = month_end + timedelta(days=1)
    return items


def read_window(href, bounds, resampling=Resampling.bilinear, dtype=np.float32, pixels=PATCH_PIXELS):
    """Read a pixels x pixels window (default 64 x 64 at 10 m) on the UTM 32N grid from any COG."""
    left, bottom, right, top = bounds
    patch_transform = rasterio.transform.from_origin(left, top, (right - left) / pixels, (top - bottom) / pixels)
    with rasterio.open(href) as src:
        # Warping straight onto the patch grid also fills pixels outside the image with 0.
        with WarpedVRT(src, crs=GRID_CRS, transform=patch_transform, width=pixels, height=pixels,
                       resampling=resampling, nodata=0) as vrt:
            return vrt.read(1).astype(dtype)


# ---------------------------------------------------------------- grid of field cells

def build_grid(catalog, bbox, path):
    """Write grid.csv: every 640 m cell that is mostly cropland or grassland."""
    west, south, east, north = transform_bounds(WGS84, GRID_CRS, *bbox)
    west, south = np.floor(west / PATCH_METRES) * PATCH_METRES, np.floor(south / PATCH_METRES) * PATCH_METRES
    cols = int(np.ceil((east - west) / PATCH_METRES))
    rows = int(np.ceil((north - south) / PATCH_METRES))
    per_cell = PATCH_METRES // WORLDCOVER_SAMPLE_METRES
    landcover = np.zeros((rows * per_cell, cols * per_cell), dtype=np.uint8)
    transform = rasterio.transform.from_origin(west, south + rows * PATCH_METRES,
                                               WORLDCOVER_SAMPLE_METRES, WORLDCOVER_SAMPLE_METRES)

    items = list(catalog.search(collections=["esa-worldcover"], bbox=bbox, datetime="2021-01-01/2021-12-31").items())
    print(f"Building the field grid from {len(items)} WorldCover tiles")
    for item in items:
        with rasterio.open(signed(item.assets["map"].href, "esa-worldcover")) as src:
            with WarpedVRT(src, crs=GRID_CRS, transform=transform, width=landcover.shape[1],
                           height=landcover.shape[0], resampling=Resampling.nearest, nodata=0) as vrt:
                tile = vrt.read(1)
        landcover = np.where(landcover == 0, tile, landcover)

    is_field = np.isin(landcover, WORLDCOVER_FIELD_CLASSES)
    fraction = is_field.reshape(rows, per_cell, cols, per_cell).mean(axis=(1, 3))
    keep_rows, keep_cols = np.nonzero(fraction >= MIN_FIELD_FRACTION)
    xs = west + keep_cols * PATCH_METRES
    ys = south + (rows - 1 - keep_rows) * PATCH_METRES  # array row 0 is the northern edge
    lons, lats = warp_transform(GRID_CRS, WGS84, list(xs + PATCH_METRES / 2), list(ys + PATCH_METRES / 2))
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["x", "y", "lon", "lat", "field_fraction"])
        for x, y, lon, lat, share in zip(xs, ys, lons, lats, fraction[keep_rows, keep_cols]):
            writer.writerow([int(x), int(y), f"{lon:.5f}", f"{lat:.5f}", f"{share:.3f}"])
    print(f"Wrote {len(xs)} field cells to {path}")


def load_grid(path):
    with open(path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return (np.array([int(row["x"]) for row in rows]), np.array([int(row["y"]) for row in rows]),
            np.array([float(row["lon"]) for row in rows]), np.array([float(row["lat"]) for row in rows]))


# ---------------------------------------------------------------- per-scene work

def s2_offset_dn(item):
    baseline = item.properties.get("s2:processing_baseline", "00.00")
    return S2_BOA_OFFSET_DN if float(baseline) >= 4.0 else 0


def item_covers(item, bounds):
    """Does the item's footprint box (in its own UTM zone) contain the patch?"""
    epsg = item.properties.get("proj:epsg") or int(str(item.properties.get("proj:code", "EPSG:0")).split(":")[1])
    box = item.properties.get("proj:bbox")
    if not epsg or not box:
        return True
    left, bottom, right, top = transform_bounds(GRID_CRS, CRS.from_epsg(epsg), *bounds)
    return box[0] <= left and box[1] <= bottom and box[2] >= right and box[3] >= top


def read_radar(item, bounds):
    """[VV, VH] in dB, or None if the patch isn't fully inside the swath."""
    bands = [read_window(signed(item.assets[name].href, "sentinel-1-rtc"), bounds) for name in ("vv", "vh")]
    radar = np.stack(bands)
    valid = np.isfinite(radar).all(axis=0) & (radar > 0).all(axis=0)
    if valid.mean() < RADAR_MIN_VALID_FRACTION:
        return None
    radar_db = 10.0 * np.log10(np.maximum(np.where(np.isfinite(radar), radar, 0), RADAR_MIN_LINEAR))
    for band, ok in zip(radar_db, [valid, valid]):
        band[~ok] = np.median(band[ok])
    return radar_db.astype(np.float32)


def read_optical(s2_items, bounds, radar_date):
    """Return (optical [4,H,W] or None, item id, date, bad fraction of the best checked image)."""
    candidates = sorted(
        (item for item in s2_items if item_covers(item, bounds)),
        key=lambda item: (abs((item.datetime.date() - radar_date).days), item.properties.get("eo:cloud_cover", 100)),
    )
    best_bad = 1.0
    for item in candidates:
        scl = read_window(signed(item.assets["SCL"].href, "sentinel-2-l2a"), bounds, Resampling.nearest, np.uint8)
        bad = float(np.isin(scl, S2_BAD_SCL).mean())
        best_bad = min(best_bad, bad)
        if bad > S2_MAX_BAD_FRACTION:
            continue
        offset = s2_offset_dn(item)
        bands = [(read_window(signed(item.assets[name].href, "sentinel-2-l2a"), bounds) - offset) * S2_DN_SCALE
                 for name in S2_BANDS]
        return np.stack(bands).astype(np.float32), item.id, item.datetime.date().isoformat(), bad
    return None, "", "", best_bad


def process_scene(item, catalog, grid, args, rng):
    """Return manifest rows for one Sentinel-1 scene (patches are saved as a side effect)."""
    xs, ys, lons, lats = grid
    west, south, east, north = item.bbox
    inside = np.nonzero((lons >= west) & (lons <= east) & (lats >= south) & (lats <= north))[0]
    if inside.size == 0:
        return []
    radar_date = item.datetime.date()
    window = timedelta(days=args.s2_window_days)
    s2_items = search_items(catalog, "sentinel-2-l2a", item.bbox, (radar_date - window).isoformat(),
                            (radar_date + window).isoformat(), query={"eo:cloud_cover": {"lt": S2_SEARCH_MAX_CLOUD}})

    rows = []
    tries = rng.choice(inside, size=min(inside.size, args.patches_per_scene * CANDIDATE_FACTOR), replace=False)
    for index in tries:
        if len(rows) >= args.patches_per_scene:
            break
        x, y = int(xs[index]), int(ys[index])
        bounds = (x, y, x + PATCH_METRES, y + PATCH_METRES)
        patch_id = f"S1RTC_PC_{radar_date:%Y%m%d}_{x}_{y}"
        try:
            radar = read_radar(item, bounds)
            if radar is None:
                continue
            optical, s2_id, s2_date, bad = read_optical(s2_items, bounds, radar_date)
        except (rasterio.errors.RasterioIOError, requests.RequestException) as error:
            print(f"  {patch_id}: read failed, skipped ({str(error)[:120]})")
            continue
        arrays = {"radar": radar} if optical is None else {"radar": radar, "optical": optical}
        np.savez_compressed(Path(args.out) / "patches" / f"{patch_id}.npz", **arrays)
        rows.append([patch_id, item.id, radar_date.isoformat(), f"{lons[index]:.5f}", f"{lats[index]:.5f}",
                     GRID_CRS.to_epsg(), x, y, int(optical is not None), s2_id, s2_date, f"{bad:.3f}",
                     item.properties.get("sat:orbit_state", ""), item.properties.get("sat:relative_orbit", "")])
    return rows


def main():
    args = parse_args()
    out = Path(args.out)
    (out / "patches").mkdir(parents=True, exist_ok=True)
    catalog = Client.open(PC_STAC_URL)

    grid_path = out / "grid.csv"
    if not grid_path.exists():
        build_grid(catalog, args.bbox, grid_path)
    grid = load_grid(grid_path)
    print(f"{len(grid[0])} field cells in the grid")

    done_path = out / "done_scenes.txt"
    done = set(done_path.read_text(encoding="utf-8").split()) if done_path.exists() else set()
    print(f"Searching Sentinel-1 RTC scenes {args.start} to {args.end}")
    scenes = [item for item in search_items(catalog, "sentinel-1-rtc", args.bbox, args.start, args.end)
              if item.id not in done]
    scenes.sort(key=lambda item: item.datetime)
    if args.max_scenes is not None:
        rng_pick = np.random.default_rng(args.seed)
        scenes = [scenes[i] for i in sorted(rng_pick.choice(len(scenes), min(args.max_scenes, len(scenes)), replace=False))]
    print(f"{len(scenes)} scenes to process ({len(done)} done before)")

    manifest_path = out / "manifest.csv"
    write_header = not manifest_path.exists()
    started, saved, optical_count = time.time(), 0, 0
    with open(manifest_path, "a", newline="", encoding="utf-8") as manifest, \
            open(done_path, "a", encoding="utf-8") as done_file, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        writer = csv.writer(manifest)
        if write_header:
            writer.writerow(MANIFEST_COLUMNS)
        futures = {
            pool.submit(process_scene, item, catalog, grid, args, np.random.default_rng([args.seed, number])): item
            for number, item in enumerate(scenes)
        }
        for finished, future in enumerate(as_completed(futures), start=1):
            item = futures[future]
            try:
                rows = future.result()
            except Exception as error:  # one bad scene shouldn't stop a multi-hour run
                print(f"{item.id}: failed ({str(error)[:200]}), will retry on the next run")
                continue
            writer.writerows(rows)
            manifest.flush()
            done_file.write(item.id + "\n")
            done_file.flush()
            saved += len(rows)
            optical_count += sum(row[8] for row in rows)
            if finished % 10 == 0 or finished == len(scenes):
                rate = saved / max(time.time() - started, 1e-6) * 3600
                print(f"{finished}/{len(scenes)} scenes, {saved} patches ({optical_count} with optical), "
                      f"{rate:.0f} patches/hour")
    print(f"Done: {saved} new patches, {optical_count} with a clear optical image")


if __name__ == "__main__":
    main()
