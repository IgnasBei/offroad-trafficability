"""Gradient-boosted trees on the weather and soil features only, as a non-neural comparison.

These features come from the same ERA5 and SoilGrids data as the labels, so this model measures the
leak (evaluate.py --leak-demo); it is not a valid predictor.

Uses the same train / validation / test split as train.py, and only patches that also have radar,
so its scores are directly comparable with the network's. The safe/unsafe threshold is chosen on
the validation set in the same way, and the scores are on the test set.

Example:
    python tabular_baseline.py --weather --soil --seed 42
"""

import argparse

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from dataset import SPLITS, real_splits, tabular_feature_names
from train import choose_threshold, detailed_metrics


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--weather", action="store_true")
    parser.add_argument("--soil", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--split", choices=SPLITS, default="space-time")
    parser.add_argument("--test-from", default=None)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--target-unsafe-recall", type=float, default=0.9)
    return parser


def run(args):
    names = tabular_feature_names(args.weather, args.soil)
    if not names:
        raise SystemExit("Give --weather and/or --soil.")
    train_rows, val_rows, test_rows = real_splits(
        args.data_dir, args.test_fraction, args.seed, args.val_fraction, use_radar=True, tab_names=names,
        split=args.split, test_from=args.test_from,
    )

    def arrays(rows):
        features = np.array([[float(row[name]) for name in names] for row in rows])
        return features, np.array([int(row["class_label"]) for row in rows]), \
            np.array([float(row["capacity_score"]) for row in rows])

    x_train, y_train, cap_train = arrays(train_rows)
    classifier = HistGradientBoostingClassifier(random_state=args.seed).fit(x_train, y_train)
    regressor = HistGradientBoostingRegressor(loss="absolute_error", random_state=args.seed).fit(x_train, cap_train)

    threshold = 0.5
    if val_rows:
        x_val, y_val, _ = arrays(val_rows)
        threshold = choose_threshold(y_val, classifier.predict_proba(x_val)[:, 1], args.target_unsafe_recall)

    x_test, _, _ = arrays(test_rows)
    metrics = detailed_metrics(test_rows, classifier.predict_proba(x_test)[:, 1], regressor.predict(x_test), threshold)
    print(f"Gradient boosting ({', '.join(['weather'] * args.weather + ['soil'] * args.soil)}), seed {args.seed}: "
          f"acc={metrics['acc']:.3f} acc_nov_apr={metrics['acc_wet']:.3f} auc={metrics['auc']:.3f} "
          f"mae={metrics['mae']:.1f} | at threshold {threshold:.3f}: unsafe_recall={metrics['unsafe_recall_t']:.2f} "
          f"false_alarm={metrics['false_alarm_t']:.2f}")
    metrics["n_train"] = len(train_rows)
    return metrics


if __name__ == "__main__":
    run(build_parser().parse_args())
