"""Calculate a training label for every downloaded patch and write data/labels.csv.

Soil properties come from SoilGrids (250 m) and soil moisture from ERA5 (layer 3, 28-100 cm),
matched to each patch's location and date. By default ERA5 is read from Google's public
ARCO-ERA5 copy (0.25 degrees, about 25 km; 12:00 UTC of each day, interpolated from the
surrounding land grid points). The raw volumetric values are used. --moisture-scaling soil-type
instead turns them into a relative wetness within ERA5's own soil type and places that on the
SoilGrids soil's HYPRES curve; on Funen it matched the ERA5-Land labels less well (72% of
patches agreed, against 85% for the raw values), so it is off by default. ARCO-ERA5 has no rate
limit. The Open-Meteo archive (ERA5-Land, about 10 km) has a free daily quota that is too small for
all of Denmark; --moisture-source open-meteo uses it for small areas. Moisture is converted
to suction and saturation with the HYPRES pedotransfer functions and van Genuchten curve
(Wösten et al., 1999, Geoderma 90), then soil_labels.py gives strength and risk class.

These inputs are modelled, not measured, so the labels are estimates. The HYPRES coefficients
were checked against the restatements in Guber & Pachepsky's PTF Calculator manual (USDA-ARS,
Eqs. 27-29) and Matula et al. (2007, Soil & Water Research 2:113, Table 5). theta_r = 0.01 is the
HYPRES value for all but coarse soils (0.025).

Example:
    python build_labels.py --data data
"""

import argparse
import csv
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.transform import rowcol

from soil_labels import precompression_stress, risk_class

SOILGRIDS_URL = "https://maps.isric.org/mapserv"
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
SOIL_PROPERTIES = ("clay", "silt", "sand", "bdod", "soc")
SOIL_DEPTH = "30-60cm"  # contains the 0.4 m depth used for the reference stress
MOISTURE_VARIABLE = "soil_moisture_28_to_100cm"
RASTER_RESOLUTION_DEGREES = 0.0025
RASTER_MARGIN_DEGREES = 0.02
MOISTURE_GRID_DEGREES = 0.1
REQUEST_TIMEOUT_SECONDS = 180
MAX_RETRIES = 5
RATE_LIMIT_RETRIES = 60  # the hourly limit can take many waits to clear
RATE_LIMIT_WAIT_SECONDS = 65

# Google's public ARCO-ERA5: Zarr v2, one blosc-compressed global 721 x 1440 grid per hour.
ARCO_URL = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ARCO_VARIABLE = "volumetric_soil_water_layer_3"  # 28-100 cm, the same layer as Open-Meteo's variable
ARCO_HOUR_UTC = 12  # one hour per day: moisture at this depth changes over days, not hours
ARCO_EPOCH = datetime(1900, 1, 1)  # time index = hours since this
ARCO_SHAPE = (721, 1440)  # latitude 90 to -90, longitude 0 to 359.75, step 0.25
ARCO_STEP = 0.25
ARCO_MARGIN_DEGREES = 0.5
ARCO_WORKERS = 16
# ERA5's model soil (HTESSEL) has its own soil type per grid point. Volumetric soil moisture
# at saturation, field capacity (-0.10 bar) and wilting point (-15 bar) per type, from Balsamo et al.
# (2008), ECMWF Technical Memorandum 563, Table 2. ERA5 soil_type codes: 1 coarse, 2 medium,
# 3 medium-fine, 4 fine, 5 very fine, 6 organic, 7 tropical organic (no row of its own: organic is used);
# 0 is water.
HTESSEL_SOIL = {  # code: (theta_sat, theta_cap, theta_pwp)
    1: (0.403, 0.244, 0.059), 2: (0.439, 0.347, 0.151), 3: (0.430, 0.383, 0.133),
    4: (0.520, 0.448, 0.279), 5: (0.614, 0.541, 0.335), 6: (0.766, 0.663, 0.267), 7: (0.766, 0.663, 0.267),
}
FIELD_CAPACITY_HPA = 100.0  # -0.10 bar, the same definition as HTESSEL's
WILTING_POINT_HPA = 15000.0  # -15 bar

SOM_PER_SOC = 1.724
THETA_RESIDUAL = 0.01
HPA_PER_CM_WATER = 0.981
MIN_EFFECTIVE_SATURATION = 0.01
MAX_EFFECTIVE_SATURATION = 0.99

# The range soil_labels.py's regression was fitted on.
FITTED_SUCTION_HPA = (50.0, 300.0)
FITTED_CLAY = (0.02, 0.38)

SAFE_RISK_CLASS = 0  # only low risk counts as safe; medium and high are unsafe
CAPACITY_FULL_SCALE_KPA = 250.0  # strength that maps to a capacity score of 100


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    parser.add_argument("--moisture-source", choices=("era5", "open-meteo"), default="era5")
    parser.add_argument(
        "--moisture-scaling", choices=("none", "soil-type"), default="none",
        help="era5 only. soil-type moves ERA5 moisture from ERA5's soil type onto the SoilGrids soil (see "
        "era5_wetness). Tried and rejected: against ERA5-Land labels it agreed on 72%% of patches, raw ERA5 on 85%%",
    )
    parser.add_argument("--workers", type=int, default=ARCO_WORKERS, help="parallel ERA5 downloads")
    return parser.parse_args()


def get_with_retries(url, params):
    """GET with retries on server errors, timeouts and dropped connections (not on 429: see
    fetch_with_rate_limit, which waits out the rate limit)."""
    for retry in range(MAX_RETRIES + 1):
        try:
            response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
        except (requests.Timeout, requests.ConnectionError) as error:
            if retry == MAX_RETRIES:
                raise
            wait = 30 * 2**retry  # a slow or busy server: 30 s, 1 min, 2 min, ...
            print(f"  {type(error).__name__} from {url}, retrying in {wait} s")
            time.sleep(wait)
            continue
        if response.status_code != 429 and response.status_code < 500:
            break
        if retry < MAX_RETRIES:
            time.sleep(2**retry)
    response.raise_for_status()
    return response


def ensure_soil_raster(name, bounds, cache_dir):
    """Download one SoilGrids layer for bounds unless a cached copy already covers them."""
    path = cache_dir / f"{name}_{SOIL_DEPTH}.tif"
    west, south, east, north = bounds
    if path.exists():
        with rasterio.open(path) as dataset:
            cached = dataset.bounds
        if cached.left <= west and cached.bottom <= south and cached.right >= east and cached.top >= north:
            return path

    params = [
        ("map", f"/map/{name}.map"), ("SERVICE", "WCS"), ("VERSION", "2.0.1"), ("REQUEST", "GetCoverage"),
        ("COVERAGEID", f"{name}_{SOIL_DEPTH}_mean"), ("FORMAT", "GEOTIFF_INT16"),
        ("SUBSET", f"long({west},{east})"), ("SUBSET", f"lat({south},{north})"),
        ("SUBSETTINGCRS", "http://www.opengis.net/def/crs/EPSG/0/4326"),
        ("OUTPUTCRS", "http://www.opengis.net/def/crs/EPSG/0/4326"),
        ("RESX", str(RASTER_RESOLUTION_DEGREES)), ("RESY", str(RASTER_RESOLUTION_DEGREES)),
    ]
    response = get_with_retries(SOILGRIDS_URL, params)
    if not response.headers.get("content-type", "").startswith("image/tiff"):
        raise RuntimeError(f"SoilGrids did not return a raster for {name}: {response.text[:300]}")
    path.write_bytes(response.content)
    return path


def sample_raster(path, lons, lats):
    """Mean of the valid cells in a 3x3 window around each point. SoilGrids marks no data with 0."""
    with rasterio.open(path) as dataset:
        array = dataset.read(1).astype(float)
        transform = dataset.transform
    array[array <= 0] = np.nan
    rows, cols = rowcol(transform, lons, lats)
    values = []
    for row, col in zip(rows, cols):
        window = array[max(row - 1, 0) : row + 2, max(col - 1, 0) : col + 2]
        values.append(np.nanmean(window) if np.isfinite(window).any() else np.nan)
    return np.array(values)


def moisture_cell(lon, lat):
    return round(round(lat / MOISTURE_GRID_DEGREES) * MOISTURE_GRID_DEGREES, 1), round(
        round(lon / MOISTURE_GRID_DEGREES) * MOISTURE_GRID_DEGREES, 1
    )


def fetch_moisture_for_cell(lat, lon, start_date, end_date):
    """Return {date: daily mean volumetric moisture} for one grid cell."""
    response = get_with_retries(OPEN_METEO_URL, {
        "latitude": lat, "longitude": lon, "start_date": start_date, "end_date": end_date,
        "hourly": MOISTURE_VARIABLE, "timezone": "UTC",
    })
    hourly = response.json()["hourly"]
    by_date = defaultdict(list)
    for timestamp, value in zip(hourly["time"], hourly[MOISTURE_VARIABLE]):
        if value is not None:
            by_date[timestamp[:10]].append(value)
    return {date: float(np.mean(values)) for date, values in by_date.items()}


def fetch_with_rate_limit(lat, lon, start_date, end_date):
    """fetch_moisture_for_cell, waiting out Open-Meteo's per-minute and per-hour limits on 429."""
    for attempt in range(RATE_LIMIT_RETRIES):
        try:
            return fetch_moisture_for_cell(lat, lon, start_date, end_date)
        except requests.HTTPError as error:
            if error.response is None or error.response.status_code != 429 or attempt == RATE_LIMIT_RETRIES - 1:
                raise
            print(f"  Rate limited by Open-Meteo, waiting {RATE_LIMIT_WAIT_SECONDS} s")
            time.sleep(RATE_LIMIT_WAIT_SECONDS)
        except (requests.Timeout, requests.ConnectionError):
            if attempt == RATE_LIMIT_RETRIES - 1:
                raise
            # get_with_retries already retried for several minutes: the server is struggling, so pause longer.
            print(f"  Open-Meteo still not answering, waiting {RATE_LIMIT_WAIT_SECONDS * 5} s")
            time.sleep(RATE_LIMIT_WAIT_SECONDS * 5)


def load_moisture(rows, cache_path):
    """Return theta for every row, fetching each grid cell once and caching the result."""
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    dates_by_cell = defaultdict(set)
    for row in rows:
        dates_by_cell[moisture_cell(float(row["lon"]), float(row["lat"]))].add(row["date"])

    try:
        for number, ((lat, lon), dates) in enumerate(sorted(dates_by_cell.items()), start=1):
            key = f"{lat}_{lon}"
            missing = sorted(dates - set(cache.get(key, {})))
            if not missing:
                continue
            # One request per year keeps each request small enough for Open-Meteo's free quota.
            for year in sorted({day[:4] for day in missing}):
                in_year = [day for day in missing if day.startswith(year)]
                print(f"Moisture for cell {number}/{len(dates_by_cell)} ({lat}, {lon}), {year}")
                cache.setdefault(key, {}).update(fetch_with_rate_limit(lat, lon, in_year[0], in_year[-1]))
            if number % 20 == 0:
                cache_path.write_text(json.dumps(cache), encoding="utf-8")
    finally:  # also on a crash, so a restart skips everything fetched so far
        cache_path.write_text(json.dumps(cache), encoding="utf-8")

    values = []
    for row in rows:
        lat, lon = moisture_cell(float(row["lon"]), float(row["lat"]))
        values.append(cache[f"{lat}_{lon}"].get(row["date"], np.nan))
    return np.array(values, dtype=float)


def fetch_arco_crop(date, rows_slice, cols_slice):
    """ERA5 layer-3 moisture at ARCO_HOUR_UTC on date, cut to the given grid rows and columns."""
    import numcodecs  # only needed for this source

    hour = int((datetime.fromisoformat(date).replace(hour=ARCO_HOUR_UTC) - ARCO_EPOCH).total_seconds() // 3600)
    response = get_with_retries(f"{ARCO_URL}/{ARCO_VARIABLE}/{hour}.0.0", None)
    grid = np.frombuffer(numcodecs.Blosc().decode(response.content), dtype="<f4").reshape(ARCO_SHAPE)
    return grid[rows_slice, cols_slice].copy()


def interpolation_weights(lons, lats, row0, col0, land):
    """For each point, the four surrounding grid cells and bilinear weights over land cells only.
    A point with no land among its four neighbours (small islands, coast) takes the nearest land cell."""
    rows = (90.0 - lats) / ARCO_STEP - row0
    cols = lons % 360.0 / ARCO_STEP - col0
    top, left = np.floor(rows).astype(int), np.floor(cols).astype(int)
    dy, dx = rows - top, cols - left
    index_rows = np.stack([top, top, top + 1, top + 1], axis=1)
    index_cols = np.stack([left, left + 1, left, left + 1], axis=1)
    weights = np.stack([(1 - dy) * (1 - dx), (1 - dy) * dx, dy * (1 - dx), dy * dx], axis=1)
    weights = weights * land[index_rows, index_cols]
    total = weights.sum(axis=1)
    land_rows, land_cols = np.nonzero(land)
    for point in np.nonzero(total == 0)[0]:
        nearest = np.argmin((land_rows - rows[point]) ** 2 + (land_cols - cols[point]) ** 2)
        index_rows[point], index_cols[point] = land_rows[nearest], land_cols[nearest]
        weights[point] = [1.0, 0.0, 0.0, 0.0]
        total[point] = 1.0
    return index_rows, index_cols, weights / total[:, None]


def fetch_arco_soil_type(date, rows_slice, cols_slice):
    """ERA5's (static) HTESSEL soil type codes for the crop, read from the hour of any date."""
    import numcodecs

    hour = int((datetime.fromisoformat(date).replace(hour=ARCO_HOUR_UTC) - ARCO_EPOCH).total_seconds() // 3600)
    response = get_with_retries(f"{ARCO_URL}/soil_type/{hour}.0.0", None)
    grid = np.frombuffer(numcodecs.Blosc().decode(response.content), dtype="<f4").reshape(ARCO_SHAPE)
    return np.nan_to_num(grid[rows_slice, cols_slice]).round().astype(int)


def era5_wetness(theta, soil_type):
    """Relative wetness of ERA5 moisture within ERA5's own soil type: 0 at the wilting point, 1 at
    field capacity, 2 at saturation (linear in between)."""
    table = np.array([HTESSEL_SOIL.get(code, (np.nan, np.nan, np.nan)) for code in range(8)])
    sat, cap, pwp = (table[np.clip(soil_type, 0, 7), column] for column in range(3))
    below = (theta - pwp) / (cap - pwp)
    above = 1.0 + (theta - cap) / (sat - cap)
    return np.clip(np.where(theta <= cap, below, above), 0.0, 2.0)


def wetness_to_theta(wetness, theta_s, alpha, n):
    """Put a relative wetness (see era5_wetness) onto the SoilGrids soil's own HYPRES curve."""
    def theta_at(suction_hpa):
        m = 1.0 - 1.0 / n
        return THETA_RESIDUAL + (theta_s - THETA_RESIDUAL) / (1.0 + (alpha * suction_hpa / HPA_PER_CM_WATER) ** n) ** m

    pwp, cap = theta_at(WILTING_POINT_HPA), theta_at(FIELD_CAPACITY_HPA)
    return np.where(wetness <= 1.0, pwp + wetness * (cap - pwp), cap + (wetness - 1.0) * (theta_s - cap))


def load_moisture_era5(rows, cache_dir, workers, scaling):
    """Return moisture for every row from ARCO-ERA5, downloading each needed day once (cached as .npy).
    With scaling "soil-type" the result is ERA5's relative wetness (see era5_wetness), not theta."""
    lons = np.array([float(row["lon"]) for row in rows])
    lats = np.array([float(row["lat"]) for row in rows])
    row0 = int(np.floor((90.0 - lats.max() - ARCO_MARGIN_DEGREES) / ARCO_STEP))
    row1 = int(np.ceil((90.0 - lats.min() + ARCO_MARGIN_DEGREES) / ARCO_STEP)) + 1
    col0 = int(np.floor((lons.min() - ARCO_MARGIN_DEGREES) % 360.0 / ARCO_STEP))
    col1 = int(np.ceil((lons.max() + ARCO_MARGIN_DEGREES) % 360.0 / ARCO_STEP)) + 1
    if col1 <= col0:
        raise SystemExit("The area crosses longitude 0, which the ERA5 crop doesn't handle.")
    rows_slice, cols_slice = slice(row0, row1), slice(col0, col1)
    day_dir = cache_dir / f"era5_swvl3_r{row0}-{row1}_c{col0}-{col1}"
    day_dir.mkdir(parents=True, exist_ok=True)

    dates = sorted({row["date"] for row in rows})
    missing = [date for date in dates if not (day_dir / f"{date}.npy").exists()]
    print(f"ERA5 moisture: {len(dates)} days needed, {len(missing)} to download")
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_arco_crop, date, rows_slice, cols_slice): date for date in missing}
        for number, future in enumerate(as_completed(futures), start=1):
            date = futures[future]
            try:
                np.save(day_dir / f"{date}.npy", future.result())
            except Exception as error:  # e.g. a day not yet in the archive: its patches are dropped
                failed.append(date)
                print(f"  {date} failed: {type(error).__name__}: {error}")
            if number % 200 == 0 or number == len(missing):
                print(f"  downloaded {number}/{len(missing)} days")
    if failed:
        print(f"ERA5 moisture missing for {len(failed)} days; their patches get no label")

    available = [date for date in dates if (day_dir / f"{date}.npy").exists()]
    if not available:
        raise SystemExit("No ERA5 moisture could be downloaded.")
    crops = {date: np.load(day_dir / f"{date}.npy") for date in available}
    soil_type_path = day_dir / "soil_type.npy"
    if not soil_type_path.exists():
        np.save(soil_type_path, fetch_arco_soil_type(available[0], rows_slice, cols_slice))
    soil_type = np.load(soil_type_path)
    # Google's 0.25-degree grid is regridded from ERA5's own grid, so coastal points mix in sea values
    # (~0). Keep a point as land only if its average moisture is at least its soil type's wilting point.
    wilting = np.array([HTESSEL_SOIL.get(code, (0, 0, np.inf))[2] for code in range(8)])[np.clip(soil_type, 0, 7)]
    land = (soil_type > 0) & (np.nanmean(np.stack(list(crops.values())), axis=0) >= wilting)
    if scaling == "soil-type":
        crops = {date: era5_wetness(crop, soil_type) for date, crop in crops.items()}
    index_rows, index_cols, weights = interpolation_weights(lons, lats, row0, col0, land)

    theta = np.full(len(rows), np.nan)
    by_date = defaultdict(list)
    for index, row in enumerate(rows):
        by_date[row["date"]].append(index)
    for date, indices in by_date.items():
        if date in crops:
            indices = np.array(indices)
            values = np.nan_to_num(crops[date][index_rows[indices], index_cols[indices]])  # NaN only off land
            theta[indices] = np.sum(values * weights[indices], axis=1)
    return theta


def hypres_parameters(clay_pct, silt_pct, om_pct, bulk_density, topsoil=0):
    """Return (theta_s, alpha per cm, n) from the HYPRES continuous pedotransfer functions."""
    C, S, OM, D = clay_pct, silt_pct, om_pct, bulk_density
    theta_s = (
        0.7919 + 0.001691 * C - 0.29619 * D - 0.000001491 * S**2 + 0.0000821 * OM**2
        + 0.02427 / C + 0.01113 / S + 0.01472 * np.log(S)
        - 0.0000733 * OM * C - 0.000619 * D * C - 0.001183 * D * OM - 0.0001664 * topsoil * S
    )
    log_alpha = (
        -14.96 + 0.03135 * C + 0.0351 * S + 0.646 * OM + 15.29 * D - 0.192 * topsoil
        - 4.671 * D**2 - 0.000781 * C**2 - 0.00687 * OM**2 + 0.0449 / OM
        + 0.0663 * np.log(S) + 0.1482 * np.log(OM) - 0.04546 * D * S - 0.4852 * D * OM
        + 0.00673 * topsoil * C
    )
    log_n_minus_1 = (
        -25.23 - 0.02195 * C + 0.0074 * S - 0.1940 * OM + 45.5 * D - 7.24 * D**2
        + 0.0003658 * C**2 + 0.002885 * OM**2 - 12.81 / D - 0.1524 / S - 0.01958 / OM
        - 0.2876 * np.log(S) - 0.0709 * np.log(OM) - 44.6 * np.log(D)
        - 0.02264 * D * C + 0.0896 * D * OM + 0.00718 * topsoil * C
    )
    return theta_s, np.exp(log_alpha), 1.0 + np.exp(log_n_minus_1)


def suction_and_saturation(theta, theta_s, alpha, n):
    """Invert the van Genuchten curve. Returns (suction in hPa, degree of saturation)."""
    effective = np.clip(
        (theta - THETA_RESIDUAL) / (theta_s - THETA_RESIDUAL), MIN_EFFECTIVE_SATURATION, MAX_EFFECTIVE_SATURATION
    )
    m = 1.0 - 1.0 / n
    suction_cm = (effective ** (-1.0 / m) - 1.0) ** (1.0 / n) / alpha
    return suction_cm * HPA_PER_CM_WATER, np.clip(theta / theta_s, 0.0, 1.0)


def main():
    args = parse_args()
    data_dir = Path(args.data)
    cache_dir = data_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "manifest.csv", newline="", encoding="utf-8") as manifest:
        rows = list(csv.DictReader(manifest))
    if not rows:
        raise SystemExit("The manifest is empty. Run fetch_sentinel.py first.")

    lons = np.array([float(row["lon"]) for row in rows])
    lats = np.array([float(row["lat"]) for row in rows])
    bounds = (
        float(lons.min() - RASTER_MARGIN_DEGREES), float(lats.min() - RASTER_MARGIN_DEGREES),
        float(lons.max() + RASTER_MARGIN_DEGREES), float(lats.max() + RASTER_MARGIN_DEGREES),
    )

    soil = {
        name: sample_raster(ensure_soil_raster(name, bounds, cache_dir), lons, lats)
        for name in SOIL_PROPERTIES
    }
    clay = soil["clay"] / 1000.0  # g/kg to kg/kg
    silt = soil["silt"] / 1000.0
    sand = soil["sand"] / 1000.0
    bulk_density = soil["bdod"] / 100.0  # cg/cm3 to g/cm3
    organic_matter = soil["soc"] / 10000.0 * SOM_PER_SOC  # dg/kg to kg/kg
    theta_s, alpha, n = hypres_parameters(clay * 100, silt * 100, organic_matter * 100, bulk_density)

    if args.moisture_source == "era5":
        theta = load_moisture_era5(rows, cache_dir, args.workers, args.moisture_scaling)
        if args.moisture_scaling == "soil-type":
            theta = wetness_to_theta(theta, theta_s, alpha, n)
    else:
        theta = load_moisture(rows, cache_dir / "open_meteo.json")
        theta[theta <= 0] = np.nan  # coastal cells report exactly 0, which isn't a real soil moisture

    usable = np.isfinite(clay + silt + sand + bulk_density + organic_matter + theta)
    suction, saturation = suction_and_saturation(theta, theta_s, alpha, n)
    # Outside its fitted suction range the regression gives impossible strengths (tens of MPa).
    strength = precompression_stress(np.clip(suction, *FITTED_SUCTION_HPA), saturation, bulk_density, organic_matter, clay)
    risk = risk_class(strength)  # rows with missing inputs are dropped before writing

    in_range = (
        (suction >= FITTED_SUCTION_HPA[0]) & (suction <= FITTED_SUCTION_HPA[1])
        & (clay >= FITTED_CLAY[0]) & (clay <= FITTED_CLAY[1])
    )
    class_label = (risk == SAFE_RISK_CLASS).astype(int)
    capacity = np.clip(strength / CAPACITY_FULL_SCALE_KPA * 100.0, 0.0, 100.0)

    columns = {
        "class_label": class_label, "capacity_score": capacity, "risk_class": risk, "strength_kpa": strength,
        "clay": clay, "silt": silt, "sand": sand, "bulk_density": bulk_density, "organic_matter": organic_matter,
        "theta": theta, "theta_s": theta_s, "saturation": saturation, "suction_hpa": suction,
        "in_fitted_range": in_range.astype(int),
    }
    labels_path = data_dir / "labels.csv"
    with open(labels_path, "w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        extra = ["has_optical"] if "has_optical" in rows[0] else []  # fetch_bulk.py manifests
        writer.writerow(["patch_id", "x", "y"] + extra + list(columns))
        for index, row in enumerate(rows):
            if usable[index]:
                writer.writerow(
                    [row["patch_id"], row["x"], row["y"]] + [row[name] for name in extra]
                    + [f"{float(values[index]):.5g}" for values in columns.values()]
                )

    kept = int(usable.sum())
    print(f"Wrote {kept} labels to {labels_path}; {len(rows) - kept} patches dropped for missing soil or moisture")
    if kept:
        print(f"Risk classes low/medium/high: {np.bincount(risk[usable], minlength=3).tolist()}")
        print(f"Safe share: {class_label[usable].mean():.2f}")
        if "has_optical" in rows[0]:
            clear = np.array([row["has_optical"] == "1" for row in rows])
            for name, subset in (("clear (optical) days", clear), ("cloudy (radar-only) days", ~clear)):
                chosen = usable & subset
                if chosen.any():
                    print(f"  Safe share on {name}: {class_label[chosen].mean():.2f} ({int(chosen.sum())} patches)")
        print(f"Inside the regression's fitted range: {in_range[usable].mean():.2f}")
        for name in ("strength_kpa", "suction_hpa", "saturation", "theta", "theta_s", "clay", "bulk_density", "organic_matter"):
            values = columns[name][usable]
            print(f"  {name}: min={values.min():.3g} median={np.median(values):.3g} max={values.max():.3g}")


if __name__ == "__main__":
    main()
