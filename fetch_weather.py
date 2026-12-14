"""Fetch daily weather before each patch's image date and write data/weather.csv.

Weather comes from the Open-Meteo archive (ERA5-based, roughly 10 km), on the same 0.1 degree
grid build_labels.py uses for moisture, so each grid cell is requested once. Only days up to and
including the image date are used.

Soil moisture is left out on purpose: build_labels.py computes the labels from it, so using it
as an input would let the model copy the label instead of predicting it.

Example:
    python fetch_weather.py --data data
"""

import argparse
import csv
import json
import time
from datetime import date as Date
from datetime import timedelta
from pathlib import Path

import numpy as np
import requests

from build_labels import OPEN_METEO_URL, get_with_retries, moisture_cell

DAILY_VARIABLES = (
    "precipitation_sum", "rain_sum", "snowfall_sum",
    "temperature_2m_mean", "temperature_2m_min", "temperature_2m_max",
    "et0_fao_evapotranspiration",
)
assert not any("soil_moisture" in name for name in DAILY_VARIABLES), "soil moisture is a label input"

HISTORY_DAYS = 60  # fetched before each date; the longest feature window is 30 days
PRECIP_WINDOWS = (1, 3, 7, 14, 30)
API_DECAY = 0.9  # antecedent precipitation index: yesterday's rain counts 0.9, the day before 0.81, ...
API_DAYS = 30
RATE_LIMIT_RETRIES = 15
RATE_LIMIT_WAIT_SECONDS = 65
PAUSE_BETWEEN_CELLS_SECONDS = 2

WEATHER_FEATURES = (
    [f"precip_{days}d" for days in PRECIP_WINDOWS]
    + ["api_30d", "et0_7d", "et0_30d", "water_balance_30d", "temp_mean_7d",
       "frost_days_14d", "snowfall_14d", "doy_sin", "doy_cos"]
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    return parser.parse_args()


def fetch_daily(lat, lon, start_date, end_date):
    """Return {date: {variable: value}} for one point from the Open-Meteo archive."""
    params = {
        "latitude": lat, "longitude": lon, "start_date": start_date, "end_date": end_date,
        "daily": ",".join(DAILY_VARIABLES), "timezone": "UTC",
    }
    # Long date ranges use up the free per-minute quota quickly, so wait out the window on 429.
    for attempt in range(RATE_LIMIT_RETRIES):
        try:
            response = get_with_retries(OPEN_METEO_URL, params)
            break
        except requests.HTTPError as error:
            if error.response is None or error.response.status_code != 429 or attempt == RATE_LIMIT_RETRIES - 1:
                raise
            print(f"  Rate limited by Open-Meteo, waiting {RATE_LIMIT_WAIT_SECONDS} s")
            time.sleep(RATE_LIMIT_WAIT_SECONDS)
    daily = response.json()["daily"]
    return {
        day: {name: daily[name][index] for name in DAILY_VARIABLES}
        for index, day in enumerate(daily["time"])
    }


def weather_features(daily, image_date):
    """Feature dict for image_date from {date: {variable: value}}; NaN if any needed day is missing."""
    end = Date.fromisoformat(image_date)
    days = [(end - timedelta(days=offset)).isoformat() for offset in range(API_DAYS)]  # newest first

    def series(name, count):
        values = [daily.get(day, {}).get(name) for day in days[:count]]
        return np.array([np.nan if value is None else value for value in values], dtype=float)

    precip = series("precipitation_sum", API_DAYS)
    et0 = series("et0_fao_evapotranspiration", API_DAYS)
    features = {f"precip_{count}d": precip[:count].sum() for count in PRECIP_WINDOWS}
    features["api_30d"] = float((precip * API_DECAY ** np.arange(API_DAYS)).sum())
    features["et0_7d"] = et0[:7].sum()
    features["et0_30d"] = et0.sum()
    features["water_balance_30d"] = precip.sum() - et0.sum()
    features["temp_mean_7d"] = series("temperature_2m_mean", 7).mean()
    min_temp = series("temperature_2m_min", 14)
    features["frost_days_14d"] = (min_temp < 0).sum() if np.isfinite(min_temp).all() else np.nan
    features["snowfall_14d"] = series("snowfall_sum", 14).sum()
    angle = 2 * np.pi * end.timetuple().tm_yday / 365.25
    features["doy_sin"], features["doy_cos"] = np.sin(angle), np.cos(angle)
    return {name: float(features[name]) for name in WEATHER_FEATURES}


def fetch_point_features(lat, lon, image_date):
    """Weather features for one location and date, used by predict.py."""
    end = Date.fromisoformat(image_date)
    daily = fetch_daily(lat, lon, (end - timedelta(days=HISTORY_DAYS)).isoformat(), image_date)
    features = weather_features(daily, image_date)
    if not all(np.isfinite(list(features.values()))):
        raise SystemExit(
            f"Weather for {image_date} is incomplete. The archive runs about 5 days behind, so try an older date."
        )
    return features


def main():
    args = parse_args()
    data_dir = Path(args.data)
    cache_path = data_dir / "cache" / "open_meteo_weather.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "manifest.csv", newline="", encoding="utf-8") as manifest:
        rows = list(csv.DictReader(manifest))
    if not rows:
        raise SystemExit("The manifest is empty. Run fetch_sentinel.py first.")

    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    dates_by_cell = {}
    for row in rows:
        dates_by_cell.setdefault(moisture_cell(float(row["lon"]), float(row["lat"])), set()).add(row["date"])

    for number, ((lat, lon), dates) in enumerate(sorted(dates_by_cell.items()), start=1):
        key = f"{lat}_{lon}"
        start = (Date.fromisoformat(min(dates)) - timedelta(days=HISTORY_DAYS)).isoformat()
        cached = cache.get(key, {})
        if start not in cached or max(dates) not in cached:
            print(f"Fetching weather for cell {number}/{len(dates_by_cell)} ({lat}, {lon})")
            cache.setdefault(key, {}).update(fetch_daily(lat, lon, start, max(dates)))
            cache_path.write_text(json.dumps(cache), encoding="utf-8")
            time.sleep(PAUSE_BETWEEN_CELLS_SECONDS)

    output_path = data_dir / "weather.csv"
    written = 0
    with open(output_path, "w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["patch_id"] + WEATHER_FEATURES)
        for row in rows:
            lat, lon = moisture_cell(float(row["lon"]), float(row["lat"]))
            features = weather_features(cache[f"{lat}_{lon}"], row["date"])
            if all(np.isfinite(list(features.values()))):
                writer.writerow([row["patch_id"]] + [f"{features[name]:.5g}" for name in WEATHER_FEATURES])
                written += 1

    print(f"Wrote weather for {written} of {len(rows)} patches to {output_path}")


if __name__ == "__main__":
    main()
