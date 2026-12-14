"""Exploratory and extra result figures for the report (sized for one IEEE column, 3.5 in).

Usage: python make_exploratory_figures.py <project folder> <output folder>
Reads <project>/data_dk/grid.csv and manifest.csv (the local sample of patches), one example
patch, outputs/tuning_dk.json and outputs/eval_dk_spacetime.json.

Writes:
    fig_study_area.pdf    the 640 m grid cells kept as farmland
    fig_monthly_dk.pdf    share of unsafe patches by month (full Denmark labels)
    fig_example_patch.pdf one clear-day patch: optical, VV and VH
    fig_search.pdf        validation AUC of the 72 search settings
    fig_prob_hist.pdf     predicted P(safe) for safe and unsafe test patches
"""
import csv
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

project, out_dir = sys.argv[1], sys.argv[2]
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
WIDTH = 3.5
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{out_dir}/{name}", bbox_inches="tight")
    plt.close(fig)


# 1. Study area: every grid cell that is at least 80% cropland or grassland.
cells = list(csv.DictReader(open(f"{project}/data_dk/grid.csv", encoding="utf-8")))
lon = np.array([float(c["lon"]) for c in cells])
lat = np.array([float(c["lat"]) for c in cells])
fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
ax.scatter(lon, lat, s=0.15, c=BLUE, linewidths=0, rasterized=True)
ax.set_aspect(1 / np.cos(np.radians(56)))
ax.set_xlabel("Longitude (°E)")
ax.set_ylabel("Latitude (°N)")
ax.grid(color=GRID, linewidth=0.5)
ax.set_axisbelow(True)
save(fig, "fig_study_area.pdf")
print(f"study area: {len(cells)} cells")

# 2. Unsafe share by month, from the full label set (Table of monthly safe shares in the report).
safe_pct = [79, 79, 81, 90, 97, 98, 98, 97, 96, 91, 85, 81]
months = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
unsafe = [100 - s for s in safe_pct]
fig, ax = plt.subplots(figsize=(WIDTH, 1.9))
bars = ax.bar(range(12), unsafe, width=0.7, color=BLUE, edgecolor="white", linewidth=1)
for i, value in enumerate(unsafe):
    ax.text(i, value + 0.5, f"{value}", ha="center", va="bottom", fontsize=7, color=TEXT)
ax.set_xticks(range(12), months)
ax.set_ylabel("Unsafe patches (%)")
ax.set_ylim(0, 25)
ax.grid(axis="y", color=GRID, linewidth=0.5)
ax.set_axisbelow(True)
save(fig, "fig_monthly_dk.pdf")

# 3. One clear summer patch: optical true colour, VV and VH.
rows = [r for r in csv.DictReader(open(f"{project}/data_dk/manifest.csv", encoding="utf-8"))
        if r["has_optical"] == "1" and r["date"][5:7] in ("06", "07") and float(r["s2_bad_fraction"]) == 0]
patch = np.load(f"{project}/data_dk/patches/{rows[0]['patch_id']}.npz")
nir, red, green, blue = patch["optical"]
rgb = np.stack([red, green, blue], axis=-1).astype(float)
rgb = np.clip(rgb / np.percentile(rgb, 99), 0, 1)
vv, vh = patch["radar"]
fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.45))
for ax, image, title in zip(axes, (rgb, vv, vh), ("Optical (RGB)", "Radar VV (dB)", "Radar VH (dB)")):
    ax.imshow(image, cmap=None if image.ndim == 3 else "gray")
    ax.set_title(title, fontsize=7.5, color=TEXT)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
save(fig, "fig_example_patch.pdf")
print(f"example patch: {rows[0]['patch_id']} on {rows[0]['date']}")

# 4. Hyperparameter search: validation AUC of every setting, by learning rate and network.
search = json.load(open(f"{project}/outputs/tuning_dk.json", encoding="utf-8"))["search"]
lrs = [1e-4, 3e-4, 1e-3]
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(WIDTH, 2.1))
for arch, color, label, offset in (("simple_cnn", BLUE, "Small CNN", -0.15), ("resnet18", ORANGE, "ResNet-18", 0.15)):
    runs = [run for run in search.values() if run["config"]["arch"] == arch]
    x = [lrs.index(run["config"]["lr"]) + offset + rng.uniform(-0.06, 0.06) for run in runs]
    ax.scatter(x, [run["val_auc"] for run in runs], s=14, color=color, edgecolor="white", linewidth=0.5,
               label=label, zorder=3)
ax.set_xticks(range(3), ["1e-4", "3e-4", "1e-3"])
ax.set_xlabel("Learning rate")
ax.set_ylabel("Validation AUC")
ax.grid(axis="y", color=GRID, linewidth=0.5)
ax.set_axisbelow(True)
ax.legend(loc="upper left", fontsize=7)
save(fig, "fig_search.pdf")

# 5. Predicted P(safe) on the test sets, all inputs, pooled over the five space-time splits.
runs = json.load(open(f"{project}/outputs/eval_dk_spacetime.json", encoding="utf-8"))["results"][
    "All inputs (optical, radar, terrain)"]
truth = np.concatenate([np.array(run["predictions"]["truth"]) for run in runs])
prob = np.concatenate([np.array(run["predictions"]["prob_safe"]) for run in runs])
threshold = float(np.mean([run["threshold"] for run in runs]))
bins = np.linspace(0, 1, 41)
fig, ax = plt.subplots(figsize=(WIDTH, 2.0))
for value, color, label in ((1, BLUE, "Safe patches"), (0, ORANGE, "Unsafe patches")):
    ax.hist(prob[truth == value], bins=bins, density=True, histtype="step", linewidth=2, color=color, label=label)
ax.axvline(threshold, color=MUTED, linestyle="--", linewidth=1)
ax.text(threshold - 0.03, ax.get_ylim()[1] * 0.92, f"tuned threshold\n(mean {threshold:.2f})", ha="right",
        va="top", fontsize=7, color=MUTED)
ax.set_xlabel("Predicted probability of safe")
ax.set_ylabel("Density")
ax.legend(loc="upper left", fontsize=7)
save(fig, "fig_prob_hist.pdf")
print(f"histogram: {len(truth)} test patches, {int((truth == 0).sum())} unsafe, mean threshold {threshold:.3f}")
