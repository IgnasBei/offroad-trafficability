"""Synthetic Sentinel-2-like terrain patch generator.

Makes random terrain fields (elevation, moisture, vegetation), turns them
into fake multi-band satellite images, and computes the safe/unsafe label and
capacity score from the same fields. So the label can be learnt from the
pixels (plus some noise).

It is used for quick tests that need no download; real patches are loaded
in `dataset.py`.
"""

import os
from typing import Optional

import numpy as np
from PIL import Image


def value_noise(size: int, grid_res: int, rng: np.random.Generator) -> np.ndarray:
    """Coarse random grid bilinearly upsampled to `size x size`, in [0, 1]."""
    grid = rng.random((grid_res, grid_res)).astype(np.float32)
    img = Image.fromarray(grid, mode="F")
    upsampled = img.resize((size, size), resample=Image.BILINEAR)
    return np.asarray(upsampled, dtype=np.float32)


def fractal_noise(size: int, octaves: int, rng: np.random.Generator) -> np.ndarray:
    """Multi-octave (Perlin-like) noise built from summed value-noise layers."""
    field = np.zeros((size, size), dtype=np.float32)
    amplitude = 1.0
    total_amplitude = 0.0
    grid_res = 2
    for _ in range(octaves):
        field += amplitude * value_noise(size, grid_res, rng)
        total_amplitude += amplitude
        amplitude *= 0.5
        grid_res *= 2
    field /= total_amplitude
    field -= field.min()
    max_val = field.max()
    if max_val > 1e-8:
        field /= max_val
    return field


def generate_terrain_fields(size: int, rng: np.random.Generator) -> dict:
    """Three independent [0, 1] terrain fields: elevation, moisture, vegetation."""
    return {
        "elevation": fractal_noise(size, octaves=5, rng=rng),
        "moisture": fractal_noise(size, octaves=4, rng=rng),
        "vegetation": fractal_noise(size, octaves=6, rng=rng),
    }


def synthesize_bands(fields: dict, rng: np.random.Generator) -> np.ndarray:
    """Simulated Sentinel-2-like NIR/Red/Green/Blue bands, shape [4, H, W]."""
    vegetation = fields["vegetation"]
    moisture = fields["moisture"]
    size = vegetation.shape[0]

    def band(base, veg_coef, moist_coef):
        noise = rng.normal(0.0, 0.02, size=(size, size)).astype(np.float32)
        return np.clip(base + veg_coef * vegetation + moist_coef * moisture + noise, 0.0, 1.0)

    nir = band(0.30, 0.55, -0.15)
    red = band(0.35, -0.25, 0.05)
    green = band(0.30, 0.15, -0.05)
    blue = band(0.25, -0.10, 0.25)

    return np.stack([nir, red, green, blue], axis=0).astype(np.float32)


def compute_ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    return (nir - red) / (nir + red + 1e-6)


def compute_roughness(elevation: np.ndarray) -> float:
    gy, gx = np.gradient(elevation)
    gradient_magnitude = np.sqrt(gx**2 + gy**2)
    return float(gradient_magnitude.std())


# Empirical mean/std of each driver over the terrain-field distribution
# (measured offline over 500 samples), used to standardize drivers that have
# very different natural scales (roughness ~1e-2, ndvi/moisture ~0.3-0.5)
# before combining them.
_NDVI_MEAN, _NDVI_STD = 0.31, 0.062
_ROUGHNESS_MEAN, _ROUGHNESS_STD = 0.0135, 0.0023
_MOISTURE_MEAN, _MOISTURE_STD = 0.50, 0.068


def derive_labels(fields: dict, bands: np.ndarray, rng: np.random.Generator):
    """Derive (class_label, capacity_score) from the terrain fields and bands."""
    nir, red = bands[0], bands[1]
    ndvi_mean = float(compute_ndvi(nir, red).mean())
    roughness = compute_roughness(fields["elevation"])
    moisture_mean = float(fields["moisture"].mean())

    ndvi_z = (ndvi_mean - _NDVI_MEAN) / _NDVI_STD
    roughness_z = (roughness - _ROUGHNESS_MEAN) / _ROUGHNESS_STD
    moisture_z = (moisture_mean - _MOISTURE_MEAN) / _MOISTURE_STD

    # Higher vegetation -> higher capacity; higher roughness/moisture -> lower.
    combined_z = 0.9 * ndvi_z - 0.5 * roughness_z - 0.9 * moisture_z
    combined_z += float(rng.normal(0.0, 0.3))  # annotation/measurement noise

    capacity = float(1.0 / (1.0 + np.exp(-combined_z))) * 100.0

    unsafe = capacity < 50.0
    if rng.random() < 0.03:
        unsafe = not unsafe
    class_label = 0 if unsafe else 1

    return class_label, capacity


def generate_sample(image_size: int = 64, seed: Optional[int] = None):
    """Generate one synthetic sample: (image[4,H,W] float32, class_label, capacity_score)."""
    rng = np.random.default_rng(seed)
    fields = generate_terrain_fields(image_size, rng)
    bands = synthesize_bands(fields, rng)
    class_label, capacity_score = derive_labels(fields, bands, rng)
    return bands, class_label, capacity_score


def save_sample_grid(n: int = 9, image_size: int = 64, path: str = "outputs/sample_patches.png", seed_start: int = 0):
    """Save an n-sample grid of RGB composites with label/score titles."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = np.atleast_1d(axes).flatten()

    for i in range(n):
        image, class_label, capacity_score = generate_sample(image_size, seed=seed_start + i)
        # bands are [NIR, Red, Green, Blue]; build an RGB composite from Red/Green/Blue.
        rgb = np.stack([image[1], image[2], image[3]], axis=-1)
        rgb = np.clip(rgb, 0.0, 1.0)
        label_text = "safe" if class_label == 1 else "unsafe"
        axes[i].imshow(rgb)
        axes[i].set_title(f"{label_text} | capacity={capacity_score:.1f}", fontsize=9)
        axes[i].axis("off")

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    save_sample_grid()
    print("Saved sample grid to outputs/sample_patches.png")
