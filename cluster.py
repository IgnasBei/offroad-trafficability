"""Unsupervised test: do the patches fall into two groups that match safe and unsafe on their own?

Each patch is summarised by a few physical numbers (no labels are used):
    optical  NDVI and NDWI (mean and spread), NIR and Red means
    radar    VV, VH and VV-VH (mean and spread)
    terrain  elevation spread, mean slope, mean wetness index (elevation spread only on Funen data)
The numbers are standardised, then grouped with k-means and a Gaussian mixture for k = 2 (and k up
to 8, to see whether more groups line up better). Only afterwards are the groups compared with the
labels: adjusted Rand index, normalised mutual information, and accuracy when each cluster is given
its majority label. The groups are also compared with the month, to see what they really follow.

On Denmark data, clustering runs twice: on radar + terrain for every patch, and on all features for
the clear-day patches only.

Example:
    python cluster.py --data data --out outputs/clusters
    python cluster.py --data data_dk --out outputs/clusters_dk
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from dataset import is_bulk, load_bulk_patch, load_patch, patch_month, read_labels, rows_with_radar, rows_with_terrain

MAX_K = 8
EPSILON = 1e-6


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="outputs/clusters")
    parser.add_argument("--max-patches", type=int, default=20000, help="Random sample on large datasets")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def normalised_difference(a, b):
    return (a - b) / (a + b + EPSILON)


def optical_features(nir, red, green):
    ndvi, ndwi = normalised_difference(nir, red), normalised_difference(green, nir)
    return {"ndvi_mean": ndvi.mean(), "ndvi_std": ndvi.std(), "ndwi_mean": ndwi.mean(), "ndwi_std": ndwi.std(),
            "nir_mean": nir.mean(), "red_mean": red.mean()}


def radar_features(vv, vh):
    ratio = vv - vh
    return {"vv_mean": vv.mean(), "vv_std": vv.std(), "vh_mean": vh.mean(), "vh_std": vh.std(),
            "ratio_mean": ratio.mean(), "ratio_std": ratio.std()}


def patch_features(data_dir, row, bulk):
    if bulk:
        image = load_bulk_patch(data_dir, row)
        features = radar_features(image[5], image[6])
        features.update({"elevation_std": image[8].std(), "slope_mean": image[9].mean(),
                         "wetness_mean": image[10].mean()})
        if image[4, 0, 0] == 1:
            features.update(optical_features(image[0], image[1], image[2]))
        return features
    image = load_patch(data_dir, row["patch_id"], use_radar=True)
    features = optical_features(image[0], image[1], image[2])
    features.update(radar_features(image[5], image[6]))
    features["elevation_std"] = image[4].std()
    return features


def best_mapping_accuracy(clusters, truth):
    """Accuracy when every cluster predicts its own majority label."""
    correct = 0
    for cluster in np.unique(clusters):
        members = truth[clusters == cluster]
        correct += max((members == 1).sum(), (members == 0).sum())
    return correct / len(truth)


def scores(clusters, truth):
    return {"ari": float(adjusted_rand_score(truth, clusters)), "nmi": float(normalized_mutual_info_score(truth, clusters)),
            "mapped_accuracy": float(best_mapping_accuracy(clusters, truth))}


def run(name, matrix, truth, months, out_dir, seed):
    """Cluster one feature matrix and return the results; also save a PCA figure."""
    matrix = StandardScaler().fit_transform(matrix)
    majority = max(truth.mean(), 1 - truth.mean())
    result = {"patches": int(len(truth)), "majority_class_accuracy": float(majority), "by_k": {}}
    for k in range(2, MAX_K + 1):
        kmeans = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(matrix)
        mixture = GaussianMixture(n_components=k, random_state=seed).fit(matrix).predict(matrix)
        result["by_k"][k] = {
            "kmeans": scores(kmeans, truth), "gmm": scores(mixture, truth),
            "kmeans_vs_month_nmi": float(normalized_mutual_info_score(months, kmeans)),
        }
        if k == 2:
            two = kmeans
            result["k2_safe_share_per_cluster"] = [float(truth[two == c].mean()) for c in (0, 1)]
            result["k2_size_per_cluster"] = [int((two == c).sum()) for c in (0, 1)]
            result["k2_month_counts_per_cluster"] = [
                [int(((two == c) & (months == m)).sum()) for m in range(1, 13)] for c in (0, 1)]

    points = PCA(n_components=2, random_state=seed).fit_transform(matrix)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for axis, colour, title, cmap in (
        (axes[0], two, "k-means, k = 2", "coolwarm"),
        (axes[1], truth, "True label (1 = safe)", "RdYlGn"),
        (axes[2], months, "Month", "twilight"),
    ):
        scatter = axis.scatter(points[:, 0], points[:, 1], c=colour, s=4, cmap=cmap, alpha=0.6)
        axis.set_title(title)
        axis.set_xlabel("PC 1")
        axis.set_ylabel("PC 2")
        figure.colorbar(scatter, ax=axis)
    figure.suptitle(f"Clusters vs labels: {name}")
    figure.tight_layout()
    figure.savefig(out_dir / f"pca_{name.replace(' ', '_').replace('+', 'and')}.png", dpi=130)
    plt.close(figure)
    return result


def main():
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_labels(args.data)
    bulk = is_bulk(rows)
    rows = rows_with_terrain(args.data, rows) if bulk else rows_with_radar(args.data, rows)
    if len(rows) > args.max_patches:
        order = np.random.default_rng(args.seed).permutation(len(rows))[: args.max_patches]
        rows = [rows[index] for index in sorted(order)]

    features = [patch_features(args.data, row, bulk) for row in rows]
    truth = np.array([int(row["class_label"]) for row in rows])
    months = np.array([patch_month(row["patch_id"]) for row in rows])

    if bulk:
        shared = [name for name in features[0] if all(name in item for item in features)]
        clear = np.array([row["has_optical"] == "1" for row in rows])
        full = sorted({name for item in features for name in item})
        sets = {"radar and terrain, all patches": (np.ones(len(rows), bool), shared),
                "all features, clear days": (clear, full)}
    else:
        sets = {"optical radar elevation": (np.ones(len(rows), bool), list(features[0]))}

    results = {}
    for name, (subset, names) in sets.items():
        if subset.sum() < MAX_K * 5:
            print(f"{name}: too few patches ({int(subset.sum())}), skipped")
            continue
        matrix = np.array([[features[i][n] for n in names] for i in np.nonzero(subset)[0]], dtype=float)
        results[name] = run(name, matrix, truth[subset], months[subset], out_dir, args.seed)
        results[name]["features"] = names
        two = results[name]["by_k"][2]
        print(f"\n{name} ({results[name]['patches']} patches; always guessing the majority class gives "
              f"{results[name]['majority_class_accuracy']:.3f}):")
        print(f"  k=2 k-means: ARI={two['kmeans']['ari']:.3f} NMI={two['kmeans']['nmi']:.3f} "
              f"mapped accuracy={two['kmeans']['mapped_accuracy']:.3f}; NMI with month={two['kmeans_vs_month_nmi']:.3f}")
        print(f"  k=2 GMM:     ARI={two['gmm']['ari']:.3f} NMI={two['gmm']['nmi']:.3f} "
              f"mapped accuracy={two['gmm']['mapped_accuracy']:.3f}")
        print(f"  safe share in the two k-means clusters: "
              + ", ".join(f"{share:.2f}" for share in results[name]["k2_safe_share_per_cluster"]))
        for k, values in results[name]["by_k"].items():
            print(f"  k={k}: k-means mapped accuracy={values['kmeans']['mapped_accuracy']:.3f} "
                  f"NMI(label)={values['kmeans']['nmi']:.3f} NMI(month)={values['kmeans_vs_month_nmi']:.3f}")

    with open(out_dir / "cluster_results.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=1)
    print(f"\nSaved results and PCA figures to {out_dir}")


if __name__ == "__main__":
    main()
