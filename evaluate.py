"""Compare models over several train/validation/test splits and print averaged tables (mean ± std).

Every model sees only satellite data (optical, elevation, radar). The default split holds out a test
set of new 20 km blocks AND new 14-day date groups (dataset.split_space_time), so no test patch
shares a place or a time with training. Inside the training part, a validation set picks the best
epoch and the safe/unsafe threshold. --hparams takes the settings tune.py picked on validation data.
Baselines: each month's most common training class, and always the overall most common class.

--leak-demo measures the leak from inputs that share a source with the labels. It trains setups
with ERA5 weather and SoilGrids soil inputs on the spatial-only split (5 km blocks) and on the
chosen split, and prints the scores side by side.

--ablations also re-runs the variants that were tried (unsafe-class weighting, ResNet-18,
wet-season-only training, last-epoch training) and prints the change against the reference model,
paired by split.

Per-split results and test predictions go to outputs/eval_results.json.

Example:
    python evaluate.py --epochs 15 --seeds 42 43 44 45 46 --leak-demo --ablations
    python evaluate.py --split year --test-from 2026-01-01 --seeds 42
"""

import argparse
import json
import os

import numpy as np

from dataset import SPLITS, is_bulk, patch_month, read_labels, real_splits
from train import build_parser, detailed_metrics, train
import tabular_baseline
from tune import hparam_flags
from build_labels import CAPACITY_FULL_SCALE_KPA

KPA_PER_POINT = CAPACITY_FULL_SCALE_KPA / 100.0  # the stored score is strength / 250 kPa x 100

RADAR = ["--radar"]
LEAKY = ["--allow-leaky-inputs"]
MAIN_SETUPS = {
    "Optical + elevation + radar": ("net", RADAR),
    "Optical + elevation, no radar": ("net", []),
}
ABLATION_SETUPS = {
    "Unsafe weight 2": ("net", RADAR + ["--unsafe-weight", "2"]),
    "ResNet-18 instead of small CNN": ("net", RADAR + ["--arch", "resnet18"]),
    "Wet-season-only training": ("net", RADAR + ["--wet-season-only"]),
    "Last-epoch training (threshold 0.5)": ("net", RADAR + ["--val-fraction", "0"]),
}
# Setups with weather and soil inputs, each trained on the 5 km block split and on the chosen split.
LEAK_SETUPS = {
    "Image + radar (satellite only)": ("net", RADAR),
    "Image + radar + ERA5 weather": ("net", RADAR + LEAKY + ["--weather"]),
    "Image + radar + weather + SoilGrids": ("net", RADAR + LEAKY + ["--weather", "--soil"]),
    "Gradient boosting, weather + SoilGrids": ("gb", ["--weather", "--soil"]),
}
# Denmark data (fetch_bulk.py): every patch has radar and terrain, optical only on clear days.
BULK_MAIN_SETUPS = {
    "All inputs (optical, radar, terrain)": ("net", []),
    "Radar + terrain (optical hidden)": ("net", ["--drop-channels", "optical"]),
    "Optical + radar, no terrain": ("net", ["--drop-channels", "terrain"]),
    "Optical + terrain, no radar": ("net", ["--drop-channels", "radar"]),
}
BULK_ABLATION_SETUPS = {
    "No optical dropout": ("net", ["--optical-dropout", "0"]),
    "ResNet-18 instead of small CNN": ("net", ["--arch", "resnet18"]),
    "Unsafe weight 1": ("net", ["--unsafe-weight", "1"]),  # the search picked 2; this measures that choice
}
BULK_COMPARISONS = (
    ("Add optical (vs radar + terrain)", "All inputs (optical, radar, terrain)", "Radar + terrain (optical hidden)"),
    ("Add terrain", "All inputs (optical, radar, terrain)", "Optical + radar, no terrain"),
    ("Add radar", "All inputs (optical, radar, terrain)", "Optical + terrain, no radar"),
    ("Optical dropout 0.3 (vs 0)", "All inputs (optical, radar, terrain)", "No optical dropout"),
    ("ResNet-18 (vs small CNN)", "ResNet-18 instead of small CNN", "All inputs (optical, radar, terrain)"),
    ("Tuned unsafe weight (vs 1)", "All inputs (optical, radar, terrain)", "Unsafe weight 1"),
    ("All inputs vs month-only guess", "All inputs (optical, radar, terrain)", "Month-only guess"),
)
BULK_COLUMNS = (("acc", "Accuracy", 100, 1), ("acc_clear", "Clear-day acc.", 100, 1),
                ("acc_cloudy", "Cloudy-day acc.", 100, 1), ("unsafe_recall", "Unsafe found", 100, 0),
                ("false_alarm", "Safe flagged", 100, 0), ("unsafe_recall_t", "Unsafe found (threshold)", 100, 0),
                ("false_alarm_t", "Safe flagged (threshold)", 100, 0), ("auc", "AUC", 1, 3),
                ("mae", "Strength error (kPa)", KPA_PER_POINT, 1))
BASELINES = ("Month-only guess", "Most common class")
# (label, changed model, reference model): the change reported is changed minus reference.
COMPARISONS = (
    ("Add radar", "Optical + elevation + radar", "Optical + elevation, no radar"),
    ("Unsafe weight 2 (vs 1)", "Unsafe weight 2", "Optical + elevation + radar"),
    ("ResNet-18 (vs small CNN)", "ResNet-18 instead of small CNN", "Optical + elevation + radar"),
    ("Train on Nov–Apr only", "Wet-season-only training", "Optical + elevation + radar"),
    ("Early stopping + validation threshold", "Optical + elevation + radar", "Last-epoch training (threshold 0.5)"),
    ("Image + radar vs month-only guess", "Optical + elevation + radar", "Month-only guess"),
)
COLUMNS = (("acc", "Accuracy", 100, 1), ("acc_wet", "Nov–Apr acc.", 100, 1),
           ("unsafe_recall", "Unsafe found", 100, 0), ("false_alarm", "Safe flagged", 100, 0),
           ("unsafe_recall_t", "Unsafe found (threshold)", 100, 0), ("false_alarm_t", "Safe flagged (threshold)", 100, 0),
           ("auc", "AUC", 1, 3), ("mae", "Strength error (kPa)", KPA_PER_POINT, 1))
LEAK_COLUMNS = (("acc", "Accuracy", 100, 1), ("auc", "AUC", 1, 3), ("mae", "Strength error (kPa)", KPA_PER_POINT, 1))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--split", choices=[split for split in SPLITS if split != "space"], default="space-time")
    parser.add_argument("--test-from", default=None, help="First test date for --split year")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--hparams", default=None,
                        help="tune.py's JSON: train the compared models with the hyperparameters it picked")
    parser.add_argument("--ablations", action="store_true", help="Also run the variants that were tried")
    parser.add_argument("--leak-demo", action="store_true", help="Setups with weather and soil inputs, on the block split and the chosen split")
    parser.add_argument("--out", default="outputs/eval_results.json")
    return parser.parse_args()


def split_flags(args, split):
    flags = ["--split", split, "--test-fraction", str(args.test_fraction)]
    return flags + (["--test-from", args.test_from] if split == "year" else [])


def baseline_metrics(args, seed, split):
    """Month-only and most-common-class baselines, fitted on the training + validation rows."""
    train_rows, val_rows, test_rows = real_splits(
        args.data_dir, args.test_fraction, seed, args.val_fraction, use_radar=True,
        split=split, test_from=args.test_from,
    )
    fit_rows = train_rows + val_rows
    labels = np.array([float(row["class_label"]) for row in fit_rows])
    capacity = np.array([float(row["capacity_score"]) for row in fit_rows])
    months = np.array([patch_month(row["patch_id"]) for row in fit_rows])
    overall = (labels.mean(), np.median(capacity))

    def by_month(row):
        month = months == patch_month(row["patch_id"])
        return (labels[month].mean(), np.median(capacity[month])) if month.any() else overall

    month_guess = np.array([by_month(row) for row in test_rows])
    constant = np.tile(overall, (len(test_rows), 1))
    return {
        "Month-only guess": {**detailed_metrics(test_rows, month_guess[:, 0], month_guess[:, 1]),
                             "n_train": len(fit_rows)},
        "Most common class": {**detailed_metrics(test_rows, constant[:, 0], constant[:, 1]),
                              "mae": float("nan"), "auc": float("nan"), "n_train": len(fit_rows)},
    }


def run_setup(args, seed, kind, flags, split, tuned=()):
    """Train one setup. tuned (from --hparams) comes first, so a setup's own flags override it."""
    common = ["--data-dir", args.data_dir, "--seed", str(seed)] + split_flags(args, split)
    if not any(flag == "--val-fraction" for flag in flags):
        common += ["--val-fraction", str(args.val_fraction)]
    if kind == "gb":
        return tabular_baseline.run(tabular_baseline.build_parser().parse_args(common + flags))
    return train(build_parser().parse_args(
        ["--data", "real", "--epochs", str(args.epochs), "--quiet", "--out", f"checkpoints/eval_seed{seed}.pt"]
        + common + list(tuned) + flags
    ))


def summary(runs, key, scale, digits):
    values = np.array([run[key] for run in runs], dtype=float) * scale
    if np.isnan(values).all():
        return "n/a"
    spread = values.std(ddof=1) if len(values) > 1 else 0.0
    return f"{values.mean():.{digits}f} ± {spread:.{digits}f}"


def print_table(results, names, columns):
    print("| | " + " | ".join(title for _, title, _, _ in columns) + " | Train / test patches |")
    print("| --- |" + " --- |" * (len(columns) + 1))
    for name in names:
        runs = results[name]
        sizes = f"{np.mean([run.get('n_train', np.nan) for run in runs]):.0f} / {np.mean([run['n_test'] for run in runs]):.0f}"
        print(f"| {name} | " + " | ".join(summary(runs, key, scale, digits) for key, _, scale, digits in columns)
              + f" | {sizes} |")


def main():
    args = parse_args()
    if args.split == "year" and not args.test_from:
        raise SystemExit("--split year needs --test-from, for example 2026-01-01.")
    bulk = is_bulk(read_labels(args.data_dir))
    main_setups, ablation_setups = (BULK_MAIN_SETUPS, BULK_ABLATION_SETUPS) if bulk else (MAIN_SETUPS, ABLATION_SETUPS)
    comparisons, columns = (BULK_COMPARISONS, BULK_COLUMNS) if bulk else (COMPARISONS, COLUMNS)
    setups = {**main_setups, **(ablation_setups if args.ablations else {})}
    tuned = []
    if args.hparams:
        with open(args.hparams, encoding="utf-8") as file:
            tuned = hparam_flags(json.load(file)["best"])
        print("Hyperparameters from " + args.hparams + ": " + " ".join(tuned))
    results = {name: [] for name in list(setups) + list(BASELINES)}
    leak = {name: {"space": [], args.split: []} for name in list(LEAK_SETUPS) + ["Month-only guess"]}

    # Finished runs are saved after each one, so a restarted job skips them.
    partial_path = args.out + ".partial"
    settings = {"seeds": args.seeds, "epochs": args.epochs, "split": args.split, "test_from": args.test_from,
                "test_fraction": args.test_fraction, "val_fraction": args.val_fraction, "hparams": tuned}
    done = {}
    if os.path.exists(partial_path):
        with open(partial_path, encoding="utf-8") as file:
            previous = json.load(file)
        if previous.get("settings") == settings:
            done = previous["runs"]
            print(f"Resuming: {len(done)} finished runs from {partial_path}")

    def run_once(seed, name, run):
        key = f"{seed}|{name}"
        if key not in done:
            done[key] = run()
            os.makedirs(os.path.dirname(partial_path) or ".", exist_ok=True)
            with open(partial_path, "w", encoding="utf-8") as file:
                json.dump({"settings": settings, "runs": done}, file)
        return done[key]

    for seed in args.seeds:
        for name, (kind, flags) in setups.items():
            print(f"\n=== seed {seed}, {args.split} split: {name} ===", flush=True)
            results[name].append(run_once(seed, name, lambda: run_setup(args, seed, kind, flags, args.split, tuned)))
        for name, metrics in baseline_metrics(args, seed, args.split).items():
            results[name].append(metrics)
        if args.leak_demo:
            for name, (kind, flags) in LEAK_SETUPS.items():
                for split in ("space", args.split):
                    if split == args.split and name == "Image + radar (satellite only)" and not bulk:
                        leak[name][split].append(results["Optical + elevation + radar"][-1])
                        continue
                    print(f"\n=== seed {seed}, {split} split (leak demo): {name} ===", flush=True)
                    leak[name][split].append(run_once(seed, f"leak|{split}|{name}",
                                                      lambda: run_setup(args, seed, kind, flags, split)))
            leak["Month-only guess"]["space"].append(baseline_metrics(args, seed, "space")["Month-only guess"])
            leak["Month-only guess"][args.split].append(results["Month-only guess"][-1])

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as file:
        json.dump({"seeds": args.seeds, "epochs": args.epochs, "split": args.split, "test_from": args.test_from,
                   "hparams": tuned,
                   "results": results, "leak_demo": leak if args.leak_demo else None}, file)

    print(f"\nMean ± std over {len(args.seeds)} seeds, {args.split} split"
          + (f" (test set from {args.test_from})" if args.split == "year" else "")
          + ". Percentages except AUC; strength error in kPa. Inputs are satellite data only.\n")
    print_table(results, list(main_setups) + list(BASELINES), columns)
    if args.ablations:
        print()
        print_table(results, list(ablation_setups), columns)

    print("\nChange from each step, paired by seed (changed minus reference, percentage points):\n")
    print("| Change | " + " | ".join(title for _, title, _, _ in columns) + " |")
    print("| --- |" + " --- |" * len(columns))
    for label, changed, reference in comparisons:
        if changed not in results or reference not in results:
            continue
        diffs = [{key: run.get(key, np.nan) - ref.get(key, np.nan) for key, _, _, _ in columns}
                 for run, ref in zip(results[changed], results[reference])]
        print(f"| {label} | " + " | ".join(summary(diffs, key, scale, digits) for key, _, scale, digits in columns) + " |")

    if args.leak_demo:
        print(f"\nLeak demo: block split (5 km blocks, shared dates) vs {args.split} split:\n")
        header = [f"{title}, blocks" for _, title, _, _ in LEAK_COLUMNS] + [f"{title}, {args.split}" for _, title, _, _ in LEAK_COLUMNS]
        print("| | " + " | ".join(header) + " | Accuracy change |")
        print("| --- |" + " --- |" * (len(header) + 1))
        for name, by_split in leak.items():
            old, new = by_split["space"], by_split[args.split]
            cells = [summary(old, *column[:1], *column[2:]) for column in LEAK_COLUMNS]
            cells += [summary(new, *column[:1], *column[2:]) for column in LEAK_COLUMNS]
            change = summary([{"acc": n["acc"] - o["acc"]} for n, o in zip(new, old)], "acc", 100, 1)
            print(f"| {name} | " + " | ".join(cells) + f" | {change} |")
    print(f"\nSaved per-split results to {args.out}")


if __name__ == "__main__":
    main()
