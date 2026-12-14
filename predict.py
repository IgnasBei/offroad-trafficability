"""Load a trained checkpoint and predict safe/unsafe and soil strength for one image.

A synthetic checkpoint gets a freshly generated image. A real-data checkpoint gets a patch
from the validation areas it didn't train on, or, with --lat, --lon and --date, the
clearest-available CDSE image of that location nearest the date.

Example:
    python predict.py --lat 55.3 --lon 10.3 --date 2026-06-15
"""

import argparse
import os
import random
from datetime import date as Date
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
from pystac_client import Client
from rasterio.warp import transform as warp_transform

from dataset import (
    EMPTY_TABULAR, SOIL_FEATURES, RealPatchDataset, read_labels, rows_with_radar, rows_with_tabular, rows_with_terrain,
    split_rows,
)
from fetch_sentinel import (
    FUNEN_BBOX, PATCH_PIXELS, PIXEL_METRES, STAC_URL, WGS84,
    CdseSession, cdse_clean_dates, cdse_patch, cdse_read_radar, utm_crs_for_bbox,
)
from build_labels import CAPACITY_FULL_SCALE_KPA
from model import build_model
from soil_labels import REFERENCE_STRESS_KPA
import synthetic_data

DISPLAY_PERCENTILES = (2, 98)  # real reflectance is dark, so stretch it for viewing
SEARCH_MAX_SCENE_CLOUD = 60.0  # lenient, because the patch itself is still checked for cloud
SEARCH_MAX_DATES_TRIED = 10
SEARCH_BOX_DEGREES = 0.01  # the catalogue rejects a zero-size search area


def parse_args():
    parser = argparse.ArgumentParser(description="Predict safe/unsafe and soil strength for a new image")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/model.pt")
    parser.add_argument("--data-dir", type=str, default="data", help="Folder with patches/ and labels.csv (real data)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--lat", type=float, default=None, help="Latitude of the patch centre")
    parser.add_argument("--lon", type=float, default=None, help="Longitude of the patch centre")
    parser.add_argument("--date", type=str, default=None, help="Target image date, YYYY-MM-DD")
    parser.add_argument("--search-days", type=int, default=15, help="Look this many days either side of --date")
    args = parser.parse_args()
    given = [args.lat is not None, args.lon is not None, args.date is not None]
    if any(given) and not all(given):
        parser.error("--lat, --lon and --date must be used together")
    return args


def display_rgb(raw):
    rgb = np.stack([raw[1], raw[2], raw[3]], axis=-1)
    low, high = np.percentile(rgb, DISPLAY_PERCENTILES)
    return np.clip((rgb - low) / max(high - low, 1e-6), 0.0, 1.0)


def location_soil(lat, lon, cache_dir):
    """SoilGrids clay, sand, bulk density and organic matter at one point, in labels.csv units."""
    from build_labels import RASTER_MARGIN_DEGREES, SOM_PER_SOC, ensure_soil_raster, sample_raster

    bounds = (lon - RASTER_MARGIN_DEGREES, lat - RASTER_MARGIN_DEGREES,
              lon + RASTER_MARGIN_DEGREES, lat + RASTER_MARGIN_DEGREES)
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw = {name: float(sample_raster(ensure_soil_raster(name, bounds, cache_dir), [lon], [lat])[0])
           for name in ("clay", "sand", "bdod", "soc")}
    soil = {
        "clay": raw["clay"] / 1000.0, "sand": raw["sand"] / 1000.0, "bulk_density": raw["bdod"] / 100.0,
        "organic_matter": raw["soc"] / 10000.0 * SOM_PER_SOC,
    }
    if not all(np.isfinite(list(soil.values()))):
        raise SystemExit("SoilGrids has no soil data here (water or built-up area?).")
    return soil


def location_tabular(checkpoint, lat, lon, image_date, data_dir):
    """Return (normalised features as the checkpoint expects, {name: raw value})."""
    names = checkpoint.get("tabular_features", [])
    if not names:
        return EMPTY_TABULAR, {}
    values = {}
    if checkpoint.get("weather"):
        from fetch_weather import fetch_point_features

        values.update(fetch_point_features(lat, lon, image_date))
    if checkpoint.get("soil"):
        # A separate cache folder, so the training-area rasters are not replaced by a small one.
        values.update(location_soil(lat, lon, Path(data_dir) / "cache" / "predict_soil"))
    raw = np.array([values[name] for name in names], dtype=np.float32)
    mean = np.asarray(checkpoint["tab_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["tab_std"], dtype=np.float32)
    return torch.from_numpy((raw - mean) / std), {name: float(values[name]) for name in names}


def radar_display(radar):
    """False colour for a radar-only patch: VV, VH and VV-VH stretched to 0-1."""
    channels = np.stack([radar[0], radar[1], radar[0] - radar[1]], axis=-1)
    low, high = np.percentile(channels, DISPLAY_PERCENTILES, axis=(0, 1))
    return np.clip((channels - low) / np.maximum(high - low, 1e-6), 0.0, 1.0)


def bulk_location_sample(checkpoint, lat, lon, target_date, search_days, details=None):
    """Denmark checkpoints: the radar pass nearest the date, plus optical if a clear image is within a day.

    Works on cloudy days, since radar sees through cloud. Terrain comes from DHM when DHM_WCS_URL is
    set in .env, otherwise from the Copernicus 30 m model.
    """
    from dataset import bulk_channels, normalise_bulk
    from fetch_bulk import (DENMARK_BBOX, GRID_CRS, PC_STAC_URL, read_optical, read_radar, search_items)
    from fetch_terrain import CopDem, Dhm, context_bounds, terrain_channels

    west, south, east, north = DENMARK_BBOX
    if not (west <= lon <= east and south <= lat <= north):
        print("Warning: this location is outside Denmark, where the model was trained.")
    xs, ys = warp_transform(WGS84, GRID_CRS, [lon], [lat])
    size = PATCH_PIXELS * PIXEL_METRES
    x0, y0 = xs[0] - size / 2, ys[0] - size / 2
    bounds = (x0, y0, x0 + size, y0 + size)
    box = (lon - SEARCH_BOX_DEGREES, lat - SEARCH_BOX_DEGREES, lon + SEARCH_BOX_DEGREES, lat + SEARCH_BOX_DEGREES)

    target = Date.fromisoformat(target_date)
    window = timedelta(days=search_days)
    catalog = Client.open(PC_STAC_URL)
    scenes = search_items(catalog, "sentinel-1-rtc", box, (target - window).isoformat(), (target + window).isoformat())
    scenes.sort(key=lambda item: abs(item.datetime.date() - target))
    for scene in scenes[:SEARCH_MAX_DATES_TRIED]:
        radar = read_radar(scene, bounds)
        if radar is None:
            continue
        radar_date = scene.datetime.date()
        s2_items = search_items(catalog, "sentinel-2-l2a", box, (radar_date - timedelta(days=1)).isoformat(),
                                (radar_date + timedelta(days=1)).isoformat(), query={"eo:cloud_cover": {"lt": 90}})
        optical, _, optical_date, _ = read_optical(s2_items, bounds, radar_date)
        reader = Dhm() if os.environ.get("DHM_WCS_URL") else CopDem()
        elevation = reader.read(context_bounds(x0, y0))
        if elevation is None:
            raise SystemExit("No elevation data here.")
        raw = bulk_channels(optical, radar, terrain_channels(elevation))
        mean = np.asarray(checkpoint["mean"], dtype=np.float32)[:, None, None]
        std = np.asarray(checkpoint["std"], dtype=np.float32)[:, None, None]
        image = torch.from_numpy(normalise_bulk(raw, mean, std, drop_channels=checkpoint.get("drop_channels", [])))
        if details is not None:
            details.update(image_date=radar_date.isoformat(), optical_date=optical_date or None, inputs={})
        rgb = display_rgb(np.concatenate([optical, raw[8:9]])) if optical is not None else radar_display(radar)
        seen = f"optical {optical_date}" if optical is not None else "radar only (no clear optical image)"
        return image, EMPTY_TABULAR, rgb, None, None, f"lat {lat}, lon {lon}, radar {radar_date}, {seen}"

    raise SystemExit(f"No Sentinel-1 pass covers this point within {search_days} days of {target_date}.")


def location_sample(checkpoint, lat, lon, target_date, search_days, data_dir, details=None):
    """Return (image, tabular, display RGB, None, None, description) for a real location.

    If details is a dict, the image date and raw weather/soil values are stored in it.
    """
    if checkpoint.get("data") != "real":
        raise SystemExit("--lat/--lon/--date needs a checkpoint trained with --data real.")
    if checkpoint.get("bulk"):
        return bulk_location_sample(checkpoint, lat, lon, target_date, search_days, details)

    west, south, east, north = FUNEN_BBOX
    if not (west <= lon <= east and south <= lat <= north):
        print("Warning: this location is outside the Funen area the model was trained on.")

    utm_crs = utm_crs_for_bbox((lon, lat, lon, lat))
    xs, ys = warp_transform(WGS84, utm_crs, [lon], [lat])
    size = PATCH_PIXELS * PIXEL_METRES
    bounds = (xs[0] - size / 2, ys[0] - size / 2, xs[0] + size / 2, ys[0] + size / 2)

    target = Date.fromisoformat(target_date)
    window = timedelta(days=search_days)
    session = CdseSession()
    dates = cdse_clean_dates(
        session,
        (lon - SEARCH_BOX_DEGREES, lat - SEARCH_BOX_DEGREES, lon + SEARCH_BOX_DEGREES, lat + SEARCH_BOX_DEGREES),
        (target - window).isoformat(),
        (target + window).isoformat(),
        SEARCH_MAX_SCENE_CLOUD,
    )
    dates.sort(key=lambda value: abs(Date.fromisoformat(value) - target))

    catalog = Client.open(STAC_URL)
    for image_date in dates[:SEARCH_MAX_DATES_TRIED]:
        raw = cdse_patch(session, image_date, catalog, bounds, utm_crs)
        if raw is not None and checkpoint.get("radar"):
            radar = cdse_read_radar(session, image_date, bounds, utm_crs)
            raw = None if radar is None else np.concatenate([raw, radar], axis=0)
        if raw is not None:
            mean = np.asarray(checkpoint["mean"], dtype=np.float32)[:, None, None]
            std = np.asarray(checkpoint["std"], dtype=np.float32)[:, None, None]
            image = torch.from_numpy(((raw - mean) / std).astype(np.float32))
            tabular, raw_tabular = location_tabular(checkpoint, lat, lon, image_date, data_dir)
            if details is not None:
                details.update(image_date=image_date, inputs=raw_tabular)
            return image, tabular, display_rgb(raw), None, None, f"lat {lat}, lon {lon}, image date {image_date}"

    raise SystemExit(
        f"No clear image found within {search_days} days of {target_date}. The spot may be cloudy, "
        "over water, or near an elevation tile edge. Try another date or a larger --search-days."
    )


def synthetic_sample(checkpoint, seed):
    """Return (image, tabular, display RGB, true class, true score, description)."""
    image, true_class, true_score = synthetic_data.generate_sample(checkpoint["image_size"], seed=seed)
    rgb = np.clip(np.stack([image[1], image[2], image[3]], axis=-1), 0.0, 1.0)
    return torch.from_numpy(image), EMPTY_TABULAR, rgb, true_class, true_score, f"synthetic seed {seed}"


def real_sample(checkpoint, seed, data_dir):
    """Return (image, tabular, display RGB, true class, true score, description)."""
    # Checkpoints without a "split" entry use the spatial-only split. Some store the held-out share
    # as "val_fraction" instead of "test_fraction".
    held_out = checkpoint.get("test_fraction", checkpoint["val_fraction"])
    _, val_rows = split_rows(read_labels(data_dir), checkpoint.get("split", "space"), held_out,
                             checkpoint["split_seed"], checkpoint.get("test_from"))
    use_radar = checkpoint.get("radar", False)
    if use_radar:
        val_rows = rows_with_radar(data_dir, val_rows)
    tab_names = checkpoint.get("tabular_features", [])
    val_rows = rows_with_tabular(data_dir, val_rows, tab_names)
    dataset = RealPatchDataset(
        data_dir, val_rows, checkpoint["mean"], checkpoint["std"], use_radar,
        tab_names, checkpoint.get("tab_mean"), checkpoint.get("tab_std"),
    )
    index = seed % len(dataset)
    image, tabular, true_class, true_score = dataset[index]

    rgb = display_rgb(dataset.raw_image(index))
    description = f"held-out patch {val_rows[index]['patch_id']}"
    return image, tabular, rgb, int(true_class.item()), true_score.item(), description


def load_model(path):
    """Return (model in eval mode, checkpoint dict)."""
    checkpoint = torch.load(path, map_location="cpu")
    model = build_model(
        checkpoint["arch"], checkpoint["in_channels"], checkpoint["image_size"],
        n_tabular=checkpoint.get("n_tabular", 0), use_image=checkpoint.get("use_image", True),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def run_model(model, checkpoint, image, tabular):
    """Return (P(safe), label at the checkpoint's threshold, capacity 0-100)."""
    with torch.no_grad():
        class_logit, capacity_norm = model(image.unsqueeze(0), tabular.unsqueeze(0))
    prob_safe = torch.sigmoid(class_logit).item()
    label = "safe" if prob_safe >= checkpoint.get("threshold", 0.5) else "unsafe"
    return prob_safe, label, capacity_norm.item() * 100.0


def capacity_to_kpa(capacity):
    """Soil strength in kPa from a 0-100 capacity score (real data only). The score is capped at
    CAPACITY_FULL_SCALE_KPA, so 100 means that strength or more."""
    return capacity / 100.0 * CAPACITY_FULL_SCALE_KPA


def strength_text(capacity):
    """Capacity as readable soil strength, e.g. '100.0 kPa' or '250.0 kPa or more'."""
    if capacity >= 99.95:
        return f"{CAPACITY_FULL_SCALE_KPA:.1f} kPa or more"
    return f"{capacity_to_kpa(capacity):.1f} kPa"


def predict_location(model, checkpoint, lat, lon, target_date, search_days=15, data_dir="data"):
    """Download the patch for a location and date and predict it. Raises SystemExit with a message
    if no usable image or soil data is found."""
    details = {}
    image, tabular, rgb, _, _, description = location_sample(
        checkpoint, lat, lon, target_date, search_days, data_dir, details
    )
    prob_safe, label, capacity = run_model(model, checkpoint, image, tabular)
    return {"rgb": rgb, "prob_safe": prob_safe, "label": label, "capacity": capacity,
            "strength_kpa": capacity_to_kpa(capacity), "strength_text": strength_text(capacity),
            "wheel_stress_kpa": REFERENCE_STRESS_KPA,
            "threshold": checkpoint.get("threshold", 0.5), "description": description, **details}


def main():
    args = parse_args()
    seed = args.seed if args.seed is not None else random.randint(0, 1_000_000)
    model, checkpoint = load_model(args.checkpoint)

    if args.lat is not None:
        sample = location_sample(checkpoint, args.lat, args.lon, args.date, args.search_days, args.data_dir)
    elif checkpoint.get("data", "synthetic") == "real":
        sample = real_sample(checkpoint, seed, args.data_dir)
    else:
        sample = synthetic_sample(checkpoint, seed)
    image, tabular, rgb, true_class, true_score, description = sample

    prob_safe, predicted_label, predicted_score = run_model(model, checkpoint, image, tabular)
    threshold = checkpoint.get("threshold", 0.5)
    if checkpoint.get("data", "synthetic") == "real":  # real scores are soil strength / 250 kPa
        describe = lambda score: f"soil strength={strength_text(score)}"
        wheel_note = f" (wheel presses {REFERENCE_STRESS_KPA:.1f} kPa)"
    else:
        describe = lambda score: f"capacity={score:.1f}"
        wheel_note = ""
    title = f"Predicted: {predicted_label} (P(safe)={prob_safe:.2f}), {describe(predicted_score)}"

    print(f"Input: {description}")
    print(f"Predicted: {predicted_label} (P(safe)={prob_safe:.2f}, safe if >= {threshold:.2f}), "
          f"{describe(predicted_score)}{wheel_note}")
    if true_class is not None:  # a location lookup has no label to compare with
        true_label = "safe" if true_class == 1 else "unsafe"
        print(f"Ground truth: {true_label}, {describe(true_score)}")
        title += f"\nTrue: {true_label}, {describe(true_score)}"

    os.makedirs("outputs", exist_ok=True)
    _save_prediction_visualization(rgb, title)
    print("Saved visualization to outputs/prediction_sample.png")


def _save_prediction_visualization(rgb, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(rgb)
    ax.axis("off")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig("outputs/prediction_sample.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
