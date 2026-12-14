"""Download Sentinel-2 + elevation patches for a region and write a manifest.

Two imagery sources write the same output:
    cdse  Copernicus Data Space Sentinel Hub Process API. Needs CDSE_CLIENT_ID and
          CDSE_CLIENT_SECRET in .env, and uses the account's free monthly quota.
    aws   Public cloud-optimised GeoTIFFs on AWS. No account is needed.

Each patch is saved as data/patches/<id>.npz holding `image` [NIR, Red, Green, Blue,
elevation] in reflectance and metres. Patches with clouds, water or missing data are skipped.
Requests that fail are listed in data/failed_requests.csv, and patches already in the
manifest are not downloaded again.

Soil and moisture values for the labels are added by build_labels.py, so they stay out of
the model's inputs.

Example:
    python fetch_sentinel.py --source cdse --patches-per-scene 3 --max-scenes 1
"""

import argparse
import csv
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import rasterio
import requests
from dotenv import load_dotenv
from oauthlib.oauth2 import BackendApplicationClient, OAuth2Error, TokenExpiredError
from pystac_client import Client
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform as warp_transform
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from requests_oauthlib import OAuth2Session

STAC_URL = "https://earth-search.aws.element84.com/v1"
CDSE_TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CDSE_CATALOG_URL = "https://sh.dataspace.copernicus.eu/api/v1/catalog/1.0.0/search"
CDSE_PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"
CDSE_TIMEOUT_SECONDS = 120
CDSE_MAX_RETRIES = 6
CDSE_DN_SCALE = 1e-4

FUNEN_BBOX = (9.7, 55.0, 10.9, 55.65)
BANDS = ("nir", "red", "green", "blue")
PATCH_PIXELS = 64
PIXEL_METRES = 10
# Scene classes to reject: no data, cloud shadow, water, clouds, cirrus, snow.
BAD_SCL = (0, 3, 6, 8, 9, 10, 11)
MAX_BAD_FRACTION = 0.05
WGS84 = CRS.from_epsg(4326)

EVALSCRIPT_NIR_RGB_SCL = """
//VERSION=3
function setup() {
  return {
    input: [{ bands: ["B08", "B04", "B03", "B02", "SCL"], units: "DN" }],
    output: { bands: 5, sampleType: "UINT16" }
  };
}
function evaluatePixel(s) {
  return [s.B08, s.B04, s.B03, s.B02, s.SCL];
}
"""

RADAR_WINDOW_DAYS = 3
RADAR_MIN_VALID_FRACTION = 0.95
RADAR_MIN_LINEAR = 1e-5  # floor before converting to dB, so empty pixels stay finite

EVALSCRIPT_S1_VV_VH = """
//VERSION=3
function setup() {
  return {
    input: [{ bands: ["VV", "VH", "dataMask"] }],
    output: { bands: 3, sampleType: "FLOAT32" }
  };
}
function evaluatePixel(s) {
  return [s.VV, s.VH, s.dataMask];
}
"""

os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")  # the Sentinel and elevation buckets are public
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "3")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")


class CdseAccessError(RuntimeError):
    """CDSE refused the credentials or the quota is used up, so retrying won't help."""


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=("cdse", "aws"), default="cdse")
    parser.add_argument("--bbox", type=float, nargs=4, default=FUNEN_BBOX, metavar=("W", "S", "E", "N"))
    parser.add_argument("--start", default="2026-04-01")
    parser.add_argument("--end", default="2026-10-31")
    parser.add_argument("--max-cloud", type=float, default=15.0)
    parser.add_argument("--max-scenes", type=int, default=20)
    parser.add_argument("--patches-per-scene", type=int, default=100)
    parser.add_argument("--max-attempts-factor", type=int, default=10)
    parser.add_argument("--out", default="data")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


class CdseSession:
    """OAuth session that renews expired tokens and backs off when the service is busy."""

    def __init__(self):
        load_dotenv()
        self.client_id = os.environ.get("CDSE_CLIENT_ID")
        self.client_secret = os.environ.get("CDSE_CLIENT_SECRET")
        if not self.client_id or not self.client_secret:
            raise SystemExit("CDSE_CLIENT_ID and CDSE_CLIENT_SECRET are not set. Copy .env.example to .env and fill them in.")
        self.session = OAuth2Session(client=BackendApplicationClient(client_id=self.client_id))
        self.refresh_token()

    def refresh_token(self):
        try:
            self.session.fetch_token(
                token_url=CDSE_TOKEN_URL,
                client_secret=self.client_secret,
                include_client_id=True,
                timeout=CDSE_TIMEOUT_SECONDS,
            )
        except OAuth2Error as error:
            raise CdseAccessError(f"CDSE rejected the OAuth client: {error.error}") from error

    def post(self, url, **kwargs):
        refreshed_after_401 = False
        retries = 0
        while True:
            try:
                response = self.session.post(url, timeout=CDSE_TIMEOUT_SECONDS, **kwargs)
            except TokenExpiredError:
                self.refresh_token()
                continue

            status = response.status_code
            if status == 401 and not refreshed_after_401:
                refreshed_after_401 = True
                self.refresh_token()
                continue
            if status in (401, 403):
                raise CdseAccessError(f"CDSE returned {status}: {response.text[:300]}")
            if (status == 429 or status >= 500) and retries < CDSE_MAX_RETRIES:
                time.sleep(2**retries)
                retries += 1
                continue
            response.raise_for_status()
            return response


def cdse_clean_dates(session, bbox, start, end, max_cloud):
    """Return the sorted dates that have a Sentinel-2 L2A acquisition under the cloud limit."""
    body = {
        "bbox": list(bbox),
        "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
        "collections": ["sentinel-2-l2a"],
        "limit": 100,
        "filter": f"eo:cloud_cover < {max_cloud}",
        "filter-lang": "cql2-text",
    }
    dates = set()
    while True:
        result = session.post(CDSE_CATALOG_URL, json=body).json()
        dates.update(feature["properties"]["datetime"][:10] for feature in result["features"])
        next_token = result.get("context", {}).get("next")
        if next_token is None:
            return sorted(dates)
        body["next"] = next_token


def cdse_read_bands(session, date, bounds, utm_crs):
    """Return a [5, H, W] DN array holding NIR, Red, Green, Blue and SCL for one day."""
    payload = {
        "input": {
            "bounds": {
                "bbox": list(bounds),
                "properties": {"crs": f"http://www.opengis.net/def/crs/EPSG/0/{utm_crs.to_epsg()}"},
            },
            "data": [{
                "type": "sentinel-2-l2a",
                "dataFilter": {
                    "timeRange": {"from": f"{date}T00:00:00Z", "to": f"{date}T23:59:59Z"},
                    "mosaickingOrder": "leastCC",
                },
            }],
        },
        "output": {
            "width": PATCH_PIXELS,
            "height": PATCH_PIXELS,
            "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}],
        },
        "evalscript": EVALSCRIPT_NIR_RGB_SCL,
    }
    response = session.post(CDSE_PROCESS_URL, json=payload, headers={"Accept": "image/tiff"})
    with MemoryFile(response.content) as memory_file, memory_file.open() as dataset:
        return dataset.read()


def cdse_read_radar(session, date, bounds, utm_crs, window_days=RADAR_WINDOW_DAYS):
    """Return a [2, H, W] array of Sentinel-1 VV and VH in dB, or None if no pass covers the patch."""
    centre = datetime.fromisoformat(date)
    start = (centre - timedelta(days=window_days)).strftime("%Y-%m-%d")
    end = (centre + timedelta(days=window_days)).strftime("%Y-%m-%d")
    payload = {
        "input": {
            "bounds": {
                "bbox": list(bounds),
                "properties": {"crs": f"http://www.opengis.net/def/crs/EPSG/0/{utm_crs.to_epsg()}"},
            },
            "data": [{
                "type": "sentinel-1-grd",
                "dataFilter": {
                    "timeRange": {"from": f"{start}T00:00:00Z", "to": f"{end}T23:59:59Z"},
                    "mosaickingOrder": "mostRecent",
                    "acquisitionMode": "IW",
                    "polarization": "DV",
                    "resolution": "HIGH",
                },
                "processing": {"orthorectify": True, "backCoeff": "SIGMA0_ELLIPSOID"},
            }],
        },
        "output": {
            "width": PATCH_PIXELS,
            "height": PATCH_PIXELS,
            "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}],
        },
        "evalscript": EVALSCRIPT_S1_VV_VH,
    }
    response = session.post(CDSE_PROCESS_URL, json=payload, headers={"Accept": "image/tiff"})
    with MemoryFile(response.content) as memory_file, memory_file.open() as dataset:
        data = dataset.read()
    if data[2].mean() < RADAR_MIN_VALID_FRACTION:
        return None
    return fill_radar_gaps(10.0 * np.log10(np.maximum(data[:2], RADAR_MIN_LINEAR)))


def fill_radar_gaps(radar_db):
    """Replace invalid or empty radar pixels (up to 5% of a patch) with the band's median."""
    filled = np.array(radar_db, dtype=np.float32)
    floor_db = 10.0 * np.log10(RADAR_MIN_LINEAR)
    for band in filled:
        gaps = ~np.isfinite(band) | (band <= floor_db)
        band[gaps] = np.median(band[~gaps]) if (~gaps).any() else floor_db
    return filled


def utm_crs_for_bbox(bbox):
    """The northern-hemisphere UTM zone containing the centre of a lon/lat bbox."""
    centre_lon = (bbox[0] + bbox[2]) / 2
    return CRS.from_epsg(32600 + int((centre_lon + 180) // 6) + 1)


def scale_and_offset(item, band):
    """Return the asset's reflectance scale and offset, so processing versions are comparable."""
    fields = (item.assets[band].extra_fields.get("raster:bands") or [{}])[0]
    # Newer scenes list an offset of -0.1 even though it's already been removed from the pixels.
    # Applying it twice gives negative reflectance, so skip it when the scene says it's applied.
    if item.properties.get("earthsearch:boa_offset_applied"):
        return fields.get("scale", 1e-4), 0.0
    return fields.get("scale", 1e-4), fields.get("offset", 0.0)


def read_band(href, bounds, resampling=Resampling.bilinear):
    with rasterio.open(href) as src:
        window = from_bounds(*bounds, transform=src.transform)
        return src.read(
            1,
            window=window,
            out_shape=(PATCH_PIXELS, PATCH_PIXELS),
            resampling=resampling,
            boundless=True,
            fill_value=0,
        )


def read_elevation(catalog, bounds, utm_crs):
    """Elevation in metres, resampled from the 30 m product onto the patch grid."""
    bbox = transform_bounds(utm_crs, WGS84, *bounds)
    items = list(catalog.search(collections=["cop-dem-glo-30"], bbox=bbox, max_items=1).items())
    if not items:
        return None
    with rasterio.open(items[0].assets["data"].href) as src:
        with WarpedVRT(src, crs=utm_crs, resampling=Resampling.bilinear) as vrt:
            left, bottom, right, top = vrt.bounds
            if bounds[0] < left or bounds[1] < bottom or bounds[2] > right or bounds[3] > top:
                return None  # the patch crosses an elevation tile edge
            window = from_bounds(*bounds, transform=vrt.transform)
            return vrt.read(1, window=window, out_shape=(PATCH_PIXELS, PATCH_PIXELS))


def is_too_contaminated(scl):
    return np.isin(scl, BAD_SCL).mean() > MAX_BAD_FRACTION


def stack_with_elevation(reflectance_bands, catalog, bounds, utm_crs):
    """Return a [5, H, W] array, or None if there is no elevation for the patch."""
    elevation = read_elevation(catalog, bounds, utm_crs)
    if elevation is None:
        return None
    return np.stack(list(reflectance_bands) + [elevation.astype(np.float32)], axis=0)


def aws_patch(item, catalog, bounds, utm_crs):
    """Return a [5, H, W] array, or None if the patch fails the quality checks."""
    if is_too_contaminated(read_band(item.assets["scl"].href, bounds, Resampling.nearest)):
        return None

    bands = []
    for name in BANDS:
        scale, offset = scale_and_offset(item, name)
        bands.append(read_band(item.assets[name].href, bounds).astype(np.float32) * scale + offset)
    return stack_with_elevation(bands, catalog, bounds, utm_crs)


def cdse_patch(session, date, catalog, bounds, utm_crs):
    """Return a [5, H, W] array, or None if the patch fails the quality checks."""
    data = cdse_read_bands(session, date, bounds, utm_crs)
    if is_too_contaminated(data[4]):
        return None
    return stack_with_elevation(data[:4].astype(np.float32) * CDSE_DN_SCALE, catalog, bounds, utm_crs)


def aws_scenes(args, catalog):
    """Yield (scene_id, date, utm_crs, read_patch) for each AWS scene."""
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=args.bbox,
        datetime=f"{args.start}/{args.end}",
        query={"eo:cloud_cover": {"lt": args.max_cloud}},
        max_items=args.max_scenes,
    )
    for item in search.items():
        utm_crs = CRS.from_epsg(item.properties["proj:epsg"]) if "proj:epsg" in item.properties else None
        if utm_crs is None:
            with rasterio.open(item.assets["red"].href) as src:
                utm_crs = src.crs

        def read_patch(bounds, item=item, utm_crs=utm_crs):
            return aws_patch(item, catalog, bounds, utm_crs)

        yield item.id, item.properties["datetime"][:10], utm_crs, read_patch


def cdse_scenes(args, catalog):
    """Yield (scene_id, date, utm_crs, read_patch) for each clean CDSE acquisition date."""
    session = CdseSession()
    utm_crs = utm_crs_for_bbox(args.bbox)
    dates = cdse_clean_dates(session, args.bbox, args.start, args.end, args.max_cloud)
    print(f"CDSE: {len(dates)} clean dates found, using up to {args.max_scenes}")
    for date in dates[: args.max_scenes]:

        def read_patch(bounds, date=date):
            return cdse_patch(session, date, catalog, bounds, utm_crs)

        yield f"S2L2A_CDSE_{date.replace('-', '')}", date, utm_crs, read_patch


def known_patch_ids(manifest_path):
    if not manifest_path.exists():
        return set()
    with open(manifest_path, newline="", encoding="utf-8") as manifest:
        return {row["patch_id"] for row in csv.DictReader(manifest)}


def log_failure(path, source, patch_id, error):
    write_header = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as failures:
        writer = csv.writer(failures)
        if write_header:
            writer.writerow(["time_utc", "source", "patch_id", "error"])
        writer.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), source, patch_id, str(error)[:300]])


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out)
    patch_dir = out_dir / "patches"
    patch_dir.mkdir(parents=True, exist_ok=True)

    catalog = Client.open(STAC_URL)  # elevation always comes from here, whichever imagery source is used
    scenes = cdse_scenes(args, catalog) if args.source == "cdse" else aws_scenes(args, catalog)

    manifest_path = out_dir / "manifest.csv"
    failures_path = out_dir / "failed_requests.csv"
    existing_ids = known_patch_ids(manifest_path)
    write_header = not manifest_path.exists()
    size = PATCH_PIXELS * PIXEL_METRES

    with open(manifest_path, "a", newline="", encoding="utf-8") as manifest:
        writer = csv.writer(manifest)
        if write_header:
            writer.writerow(["patch_id", "scene", "date", "lon", "lat", "utm_epsg", "x", "y", "mean_nir", "mean_red"])

        for scene_id, date, utm_crs, read_patch in scenes:
            west, south, east, north = transform_bounds(WGS84, utm_crs, *args.bbox)
            saved = 0
            attempt = -1
            for attempt in range(args.patches_per_scene * args.max_attempts_factor):
                if saved >= args.patches_per_scene:
                    break
                # Snap to the patch grid so repeat visits land on identical pixels.
                x = west + rng.integers(0, int((east - west - size) // size)) * size
                y = south + rng.integers(0, int((north - south - size) // size)) * size
                bounds = (x, y, x + size, y + size)

                patch_id = f"{scene_id}_{int(x)}_{int(y)}"
                if patch_id in existing_ids:
                    saved += 1
                    continue

                lons, lats = warp_transform(utm_crs, WGS84, [x + size / 2], [y + size / 2])
                try:
                    image = read_patch(bounds)
                except (rasterio.errors.RasterioIOError, requests.RequestException) as error:
                    print(f"  read failed, skipped: {error}")
                    log_failure(failures_path, args.source, patch_id, error)
                    continue
                if image is None:
                    continue

                np.savez_compressed(patch_dir / f"{patch_id}.npz", image=image)
                writer.writerow([
                    patch_id, scene_id, date, f"{lons[0]:.5f}", f"{lats[0]:.5f}",
                    utm_crs.to_epsg(), int(x), int(y), f"{image[0].mean():.4f}", f"{image[1].mean():.4f}",
                ])
                manifest.flush()
                existing_ids.add(patch_id)
                saved += 1
            print(f"{scene_id}: saved {saved} patches, {attempt + 1} locations tried")


if __name__ == "__main__":
    main()
