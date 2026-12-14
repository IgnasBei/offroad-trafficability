"""PyTorch Datasets for synthetic terrain and for real Sentinel-2 patches."""

import csv
import os
from datetime import date, datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import synthetic_data

OLD_SPATIAL_BLOCK_METRES = 5120  # block-only split: smaller than one ERA5 moisture cell
SPATIAL_BLOCK_METRES = 20480  # 32 patches wide, larger than an ERA5 cell (about 11 x 6 km over Denmark)
DATE_GROUP_DAYS = 14  # dates are held out in 14-day windows, because moisture changes slowly
DATE_BUFFER_DAYS = 3  # training dates must also be at least this far from every held-out date
SPLITS = ("space-time", "time", "space", "year")

# Static SoilGrids properties from labels.csv. Moisture-derived columns (theta, saturation,
# suction_hpa, strength_kpa) are label intermediates and must never be used as inputs.
SOIL_FEATURES = ("clay", "sand", "bulk_density", "organic_matter")
EMPTY_TABULAR = torch.zeros(0, dtype=torch.float32)


def tabular_feature_names(use_weather: bool, use_soil: bool) -> list[str]:
    """Weather (ERA5) and SoilGrids inputs. Both share a source with the labels, so they leak.

    They are kept only to measure the leak (train.py --allow-leaky-inputs, evaluate.py --leak-demo).
    """
    names = []
    if use_weather:  # imported only when needed, so the leak-free runs don't depend on fetch_weather.py
        from fetch_weather import WEATHER_FEATURES

        names += list(WEATHER_FEATURES)
    return names + (list(SOIL_FEATURES) if use_soil else [])


def patch_date(patch_id: str) -> date:
    """Image date encoded in a patch id such as S2L2A_CDSE_20260405_576690_6157095."""
    return datetime.strptime(patch_id.split("_")[2], "%Y%m%d").date()


def patch_month(patch_id: str) -> int:
    return patch_date(patch_id).month


class SyntheticTerrainDataset(Dataset):
    """Deterministic synthetic dataset of (image, class_label, capacity_score)."""

    def __init__(self, size: int, image_size: int = 64, seed_offset: int = 0):
        self.size = size
        self.image_size = image_size
        self.seed_offset = seed_offset

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int):
        image, class_label, capacity_score = synthetic_data.generate_sample(
            self.image_size, seed=self.seed_offset + idx
        )
        return (
            torch.from_numpy(image),
            EMPTY_TABULAR,
            torch.tensor(class_label, dtype=torch.float32),
            torch.tensor(capacity_score, dtype=torch.float32),
        )


def get_dataloaders(train_size: int = 2000, val_size: int = 400, batch_size: int = 32, image_size: int = 64):
    """Build disjoint-seed train/val dataloaders over synthetic terrain patches."""
    train_dataset = SyntheticTerrainDataset(train_size, image_size=image_size, seed_offset=0)
    val_dataset = SyntheticTerrainDataset(val_size, image_size=image_size, seed_offset=100_000)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader


def read_labels(data_dir) -> list[dict]:
    with open(Path(data_dir) / "labels.csv", newline="", encoding="utf-8") as labels:
        return list(csv.DictReader(labels))


def spatial_block(row: dict, block_metres: int = SPATIAL_BLOCK_METRES) -> tuple[int, int]:
    return int(row["x"]) // block_metres, int(row["y"]) // block_metres


def date_group(row: dict) -> int:
    return patch_date(row["patch_id"]).toordinal() // DATE_GROUP_DAYS


def _pick(keys, fraction: float, seed: int) -> set:
    """A random share of the keys, at least one and never all of them."""
    keys = sorted(set(keys))
    if len(keys) < 2:
        raise ValueError(f"Need at least 2 groups to split, found {len(keys)}.")
    count = min(max(1, round(len(keys) * fraction)), len(keys) - 1)
    order = np.random.default_rng(seed).permutation(len(keys))
    return {keys[index] for index in order[:count]}


def _far_from(dates: set, buffer_days: int):
    """Test: is a row's date more than buffer_days away from every date in dates?"""
    ordinals = np.array(sorted(day.toordinal() for day in dates))

    def far(row):
        if ordinals.size == 0:
            return True
        return np.abs(ordinals - patch_date(row["patch_id"]).toordinal()).min() > buffer_days

    return far


def split_by_spatial_block(rows: list[dict], val_fraction: float, seed: int,
                           block_metres: int = OLD_SPATIAL_BLOCK_METRES) -> tuple[list[dict], list[dict]]:
    """Split by spatial block only, kept for comparison. Held-out patches share image dates with
    training patches, and on one date the ERA5 moisture is nearly the same over a whole region, so the
    label can be read from the date."""
    val_blocks = _pick([spatial_block(row, block_metres) for row in rows], val_fraction, seed)
    train_rows = [row for row in rows if spatial_block(row, block_metres) not in val_blocks]
    val_rows = [row for row in rows if spatial_block(row, block_metres) in val_blocks]
    return train_rows, val_rows


def split_by_time(rows: list[dict], val_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Hold out whole 14-day date groups. Training also drops dates within the buffer of a held-out date.

    The same split functions make the test set and, inside the rest, the validation set."""
    val_groups = _pick([date_group(row) for row in rows], val_fraction, seed)
    val_rows = [row for row in rows if date_group(row) in val_groups]
    far = _far_from({patch_date(row["patch_id"]) for row in val_rows}, DATE_BUFFER_DAYS)
    train_rows = [row for row in rows if date_group(row) not in val_groups and far(row)]
    return train_rows, val_rows


def split_space_time(rows: list[dict], val_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Held out = held-out 20 km blocks AND held-out date groups; training = neither.

    Patches in a held-out block on a training date (or the other way round) are dropped, so no
    held-out patch shares a place or a time with training. Each axis holds out sqrt(val_fraction),
    so the held-out part is about val_fraction of the data, and about half of all patches are dropped.
    """
    fraction = float(np.sqrt(val_fraction))
    val_blocks = _pick([spatial_block(row) for row in rows], fraction, seed)
    val_groups = _pick([date_group(row) for row in rows], fraction, seed + 1)
    val_rows = [row for row in rows if spatial_block(row) in val_blocks and date_group(row) in val_groups]
    far = _far_from({patch_date(row["patch_id"]) for row in rows if date_group(row) in val_groups}, DATE_BUFFER_DAYS)
    train_rows = [row for row in rows if spatial_block(row) not in val_blocks
                  and date_group(row) not in val_groups and far(row)]
    return train_rows, val_rows


def split_by_year(rows: list[dict], test_from: str) -> tuple[list[dict], list[dict]]:
    """Train on everything before test_from (minus the buffer), test on everything from it on."""
    cutoff = date.fromisoformat(test_from)
    val_rows = [row for row in rows if patch_date(row["patch_id"]) >= cutoff]
    train_rows = [row for row in rows
                  if (cutoff - patch_date(row["patch_id"])).days > DATE_BUFFER_DAYS]
    return train_rows, val_rows


def check_split(train_rows: list[dict], val_rows: list[dict], split: str):
    """Raise if a split lets a place or a date reach both sides."""
    if split == "space":
        return  # the block-only split, kept for comparison
    train_dates = {patch_date(row["patch_id"]) for row in train_rows}
    val_dates = {patch_date(row["patch_id"]) for row in val_rows}
    far = _far_from(val_dates, DATE_BUFFER_DAYS)
    assert all(far(row) for row in train_rows), "a training date is within the buffer of a held-out date"
    assert not train_dates & val_dates, "a date appears in training and in the held-out set"
    if split == "space-time":
        shared = {spatial_block(row) for row in train_rows} & {spatial_block(row) for row in val_rows}
        assert not shared, f"{len(shared)} spatial blocks appear in training and in the held-out set"


def split_rows(rows: list[dict], split: str, fraction: float, seed: int, test_from: str = None):
    if split == "space":
        result = split_by_spatial_block(rows, fraction, seed)
    elif split == "time":
        result = split_by_time(rows, fraction, seed)
    elif split == "space-time":
        result = split_space_time(rows, fraction, seed)
    elif split == "year":
        if not test_from:
            raise ValueError("The year split needs test_from, a date such as 2026-01-01.")
        result = split_by_year(rows, test_from)
    else:
        raise ValueError(f"Unknown split {split!r}; choose from {SPLITS}")
    check_split(*result, split)
    return result


def rows_with_radar(data_dir, rows: list[dict]) -> list[dict]:
    radar_dir = Path(data_dir) / "radar"
    return [row for row in rows if (radar_dir / f"{row['patch_id']}.npz").exists()]


def rows_with_tabular(data_dir, rows: list[dict], names: list[str]) -> list[dict]:
    """Copies of rows with weather columns merged in, keeping only rows that have every named feature."""
    weather_path = Path(data_dir) / "weather.csv"
    weather = {}
    if any(name not in SOIL_FEATURES for name in names):
        if not weather_path.exists():
            raise SystemExit(f"{weather_path} not found. Run fetch_weather.py first.")
        with open(weather_path, newline="", encoding="utf-8") as file:
            weather = {row["patch_id"]: row for row in csv.DictReader(file)}

    kept = []
    for row in rows:
        merged = {**weather.get(row["patch_id"], {}), **row}
        if all(merged.get(name) not in (None, "") and np.isfinite(float(merged[name])) for name in names):
            kept.append(merged)
    return kept


def tabular_statistics(rows: list[dict], names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature mean and standard deviation, to be computed on training rows only."""
    if not names:
        return np.zeros(0), np.ones(0)
    values = np.array([[float(row[name]) for name in names] for row in rows])
    std = values.std(axis=0)
    std[std == 0] = 1.0
    return values.mean(axis=0), std


def load_patch(data_dir, patch_id: str, use_radar: bool) -> np.ndarray:
    """Return [NIR, Red, Green, Blue, elevation], followed by [VV, VH] when use_radar is set."""
    with np.load(Path(data_dir) / "patches" / f"{patch_id}.npz") as patch:
        image = patch["image"].astype(np.float32)
    if use_radar:
        with np.load(Path(data_dir) / "radar" / f"{patch_id}.npz") as radar:
            image = np.concatenate([image, radar["radar"].astype(np.float32)], axis=0)
    return image


# ---------------------------------------------------------------- Denmark data from fetch_bulk.py

BULK_CHANNELS = ("nir", "red", "green", "blue", "has_optical", "vv", "vh", "vv_minus_vh",
                 "elevation", "slope", "wetness")
OPTICAL_CHANNELS = slice(0, 4)
MASK_CHANNEL = 4
CHANNEL_GROUPS = {"optical": (0, 1, 2, 3, 4), "radar": (5, 6, 7), "terrain": (8, 9, 10)}
STATS_SAMPLE = 3000  # patches used for the channel mean and standard deviation


def is_bulk(rows: list[dict]) -> bool:
    """Rows from fetch_bulk.py (radar on every patch, optical only on clear days)."""
    return bool(rows) and "has_optical" in rows[0]


def terrain_path(data_dir, row: dict) -> Path:
    return Path(data_dir) / "terrain" / f"{row['x']}_{row['y']}.npz"


def rows_with_terrain(data_dir, rows: list[dict]) -> list[dict]:
    return [row for row in rows if terrain_path(data_dir, row).exists()]


def load_bulk_patch(data_dir, row: dict) -> np.ndarray:
    """Return the 11 BULK_CHANNELS. Optical channels are 0 and has_optical is 0 on cloudy days."""
    with np.load(Path(data_dir) / "patches" / f"{row['patch_id']}.npz") as patch:
        radar = patch["radar"].astype(np.float32)
        optical = patch["optical"].astype(np.float32) if "optical" in patch else None
    with np.load(terrain_path(data_dir, row)) as saved:
        terrain = saved["terrain"].astype(np.float32)
    return bulk_channels(optical, radar, terrain)


def bulk_channels(optical, radar, terrain) -> np.ndarray:
    """Stack optical (or None on a cloudy day), radar [VV, VH] in dB and terrain into BULK_CHANNELS."""
    size = radar.shape[1:]
    if optical is None:
        optical, mask = np.zeros((4, *size), np.float32), np.zeros((1, *size), np.float32)
    else:
        mask = np.ones((1, *size), np.float32)
    return np.concatenate([optical, mask, radar, radar[:1] - radar[1:2], terrain]).astype(np.float32)


def normalise_bulk(raw, mean, std, hide_optical=False, drop_channels=()) -> np.ndarray:
    """Normalise BULK_CHANNELS. Missing or hidden optical becomes 0 (the training mean) with mask 0."""
    image = (raw - mean) / std
    image[MASK_CHANNEL] = raw[MASK_CHANNEL]  # keep the mask as 0/1
    if hide_optical or raw[MASK_CHANNEL, 0, 0] == 0:
        image[OPTICAL_CHANNELS] = 0.0
        image[MASK_CHANNEL] = 0.0
    image[[index for group in drop_channels for index in CHANNEL_GROUPS[group]]] = 0.0
    return image.astype(np.float32)


class RealPatchDataset(Dataset):
    """Patches from fetch_sentinel.py with labels from build_labels.py, normalised per channel.

    Each item is (image, tabular, class_label, capacity_score). tabular holds the normalised
    weather and soil features named in tab_names, or is empty when none are used.
    """

    def __init__(
        self, data_dir, rows: list[dict], mean: np.ndarray, std: np.ndarray, use_radar: bool = False,
        tab_names=(), tab_mean=None, tab_std=None, optical_dropout: float = 0.0, drop_channels=(),
    ):
        self.data_dir = data_dir
        self.use_radar = use_radar
        self.rows = rows
        self.bulk = is_bulk(rows)
        self.optical_dropout = optical_dropout  # training only: hide optical so radar-only days are learnt
        self.drop_channels = list(drop_channels)
        self.mean = np.asarray(mean, dtype=np.float32)[:, None, None]
        self.std = np.asarray(std, dtype=np.float32)[:, None, None]
        self.tab_names = list(tab_names)
        self.tab_mean = np.asarray(tab_mean if tab_mean is not None else [], dtype=np.float32)
        self.tab_std = np.asarray(tab_std if tab_std is not None else [], dtype=np.float32)

    def tabular(self, idx: int) -> torch.Tensor:
        if not self.tab_names:
            return EMPTY_TABULAR
        values = np.array([float(self.rows[idx][name]) for name in self.tab_names], dtype=np.float32)
        return torch.from_numpy((values - self.tab_mean) / self.tab_std)

    def __len__(self) -> int:
        return len(self.rows)

    def raw_image(self, idx: int) -> np.ndarray:
        if self.bulk:
            return load_bulk_patch(self.data_dir, self.rows[idx])
        return load_patch(self.data_dir, self.rows[idx]["patch_id"], self.use_radar)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        raw = self.raw_image(idx)
        if self.bulk:
            # torch's generator, not numpy's: each loader worker gets its own torch seed.
            hide = self.optical_dropout > 0 and torch.rand(1).item() < self.optical_dropout
            image = normalise_bulk(raw, self.mean, self.std, hide, self.drop_channels)
        else:
            image = (raw - self.mean) / self.std
        return (
            torch.from_numpy(image),
            self.tabular(idx),
            torch.tensor(float(row["class_label"]), dtype=torch.float32),
            torch.tensor(float(row["capacity_score"]), dtype=torch.float32),
        )


def channel_statistics(data_dir, rows: list[dict], use_radar: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and standard deviation, to be computed on training patches only.

    On bulk data, a random sample of patches is used, and optical statistics come only from
    patches that have an optical image.
    """
    if not is_bulk(rows):
        stacked = np.stack([load_patch(data_dir, row["patch_id"], use_radar) for row in rows]).astype(np.float64)
        mean = stacked.mean(axis=(0, 2, 3))
        std = stacked.std(axis=(0, 2, 3))
        std[std == 0] = 1.0
        return mean, std

    order = np.random.default_rng(0).permutation(len(rows))[:STATS_SAMPLE]
    stacked = np.stack([load_bulk_patch(data_dir, rows[index]) for index in order]).astype(np.float64)
    mean, std = stacked.mean(axis=(0, 2, 3)), stacked.std(axis=(0, 2, 3))
    clear = stacked[:, MASK_CHANNEL, 0, 0] == 1
    if clear.any():
        mean[OPTICAL_CHANNELS] = stacked[clear, OPTICAL_CHANNELS].mean(axis=(0, 2, 3))
        std[OPTICAL_CHANNELS] = stacked[clear, OPTICAL_CHANNELS].std(axis=(0, 2, 3))
    mean[MASK_CHANNEL], std[MASK_CHANNEL] = 0.0, 1.0
    std[std == 0] = 1.0
    return mean, std


VAL_SEED_OFFSET = 1000  # the validation split must differ from the test split


def inner_split(split: str, bulk: bool) -> str:
    """How validation is taken out of the training part.

    It mirrors the test split, so hyperparameters are picked on new places and new dates, like the
    test. The Funen data has too few 20 km blocks for a second space-time split, so there it holds
    out dates only; the "space" split holds out blocks only.
    """
    if split == "space":
        return "space"
    if split == "space-time" and bulk:
        return "space-time"
    return "time"


def real_splits(data_dir, test_fraction: float, seed: int, val_fraction: float, use_radar: bool, tab_names=(),
                months=None, split: str = "space-time", test_from: str = None, max_train: int = None):
    """Return (train_rows, val_rows, test_rows).

    split picks how the test set is held out (see split_rows). The validation set is then taken out
    of the rest (see inner_split): it picks the best epoch, the safe/unsafe threshold and the
    hyperparameters (tune.py). The test set is only used for the reported scores.
    Rows are filtered for radar and tabular data after splitting, so models with different
    inputs share the same patches. months, if given, keeps only training/validation images from
    those months; the test set always keeps every month. max_train keeps a random subset of the
    training rows (for quick hyperparameter searches).
    """
    rows = read_labels(data_dir)
    train_rows, test_rows = split_rows(rows, split, test_fraction, seed, test_from)
    val_rows = []
    if val_fraction > 0:
        train_rows, val_rows = split_rows(train_rows, inner_split(split, is_bulk(rows)), val_fraction,
                                          seed + VAL_SEED_OFFSET)
    if months is not None:
        train_rows = [row for row in train_rows if patch_month(row["patch_id"]) in months]
        val_rows = [row for row in val_rows if patch_month(row["patch_id"]) in months]
    if max_train and len(train_rows) > max_train:
        keep = np.sort(np.random.default_rng(seed).permutation(len(train_rows))[:max_train])
        train_rows = [train_rows[index] for index in keep]
    splits = [train_rows, val_rows, test_rows]
    if is_bulk(rows):
        before = sum(len(part) for part in splits)
        splits = [rows_with_terrain(data_dir, rows) for rows in splits]  # radar is in every bulk patch
        dropped = before - sum(len(part) for part in splits)
        if dropped:
            print(f"WARNING: {dropped} of {before} patches have no terrain file and are left out. "
                  "Run fetch_terrain.py again.", flush=True)
        patch_dir = Path(data_dir) / "patches"
        kept = sum(len(part) for part in splits)
        splits = [[row for row in part if (patch_dir / f"{row['patch_id']}.npz").exists()] for part in splits]
        missing = kept - sum(len(part) for part in splits)
        if missing:  # moved away by check_patches.py --move
            print(f"Note: {missing} of {kept} patches have no patch file (damaged) and are left out.", flush=True)
    elif use_radar:
        splits = [rows_with_radar(data_dir, rows) for rows in splits]
    return tuple(rows_with_tabular(data_dir, rows, tab_names) for rows in splits)


def get_real_dataloaders(
    data_dir="data", batch_size: int = 32, test_fraction: float = 0.2, seed: int = 42, use_radar: bool = False,
    tab_names=(), val_fraction: float = 0.0, months=None, split: str = "space-time", test_from: str = None,
    optical_dropout: float = 0.0, drop_channels=(), max_train: int = None,
):
    """Return (train_loader, val_loader, test_loader, stats) over real patches.

    val_loader is None when val_fraction is 0. stats holds mean, std, tab_mean and tab_std,
    all computed on the training rows, and in_channels. optical_dropout applies to training only;
    drop_channels (group names from CHANNEL_GROUPS) blanks inputs everywhere, for ablations.
    """
    train_rows, val_rows, test_rows = real_splits(
        data_dir, test_fraction, seed, val_fraction, use_radar, tab_names, months, split, test_from, max_train
    )
    if len(train_rows) < 2:
        raise ValueError("Need at least 2 training patches.")
    mean, std = channel_statistics(data_dir, train_rows, use_radar)
    tab_mean, tab_std = tabular_statistics(train_rows, tab_names)

    def dataset(rows, dropout=0.0):
        return RealPatchDataset(data_dir, rows, mean, std, use_radar, tab_names, tab_mean, tab_std,
                                dropout, drop_channels)

    train_dataset = dataset(train_rows, optical_dropout)
    # BatchNorm can't train on a final batch of one sample.
    drop_last = len(train_dataset) % batch_size == 1
    # LOADER_WORKERS (e.g. 8 on UCloud) reads patches in parallel; 0 keeps everything in one process.
    workers = int(os.environ.get("LOADER_WORKERS", "0"))
    loader_options = {"batch_size": batch_size, "num_workers": workers, "persistent_workers": workers > 0,
                      "pin_memory": torch.cuda.is_available()}
    train_loader = DataLoader(train_dataset, shuffle=True, drop_last=drop_last, **loader_options)
    val_loader = DataLoader(dataset(val_rows), shuffle=False, **loader_options) if val_rows else None
    test_loader = DataLoader(dataset(test_rows), shuffle=False, **loader_options)
    stats = {"mean": mean, "std": std, "tab_mean": tab_mean, "tab_std": tab_std, "in_channels": len(mean),
             "bulk": is_bulk(train_rows)}
    return train_loader, val_loader, test_loader, stats
