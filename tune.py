"""Hyperparameter search on the validation set, then one final score on the test set.

The data is split once (--split-seed) into three parts:
  train       fits the weights;
  validation  taken out of the training part the same way the test set is (for space-time on the
              Denmark data: new 20 km blocks and new date groups). It picks the best epoch, the
              safe/unsafe threshold, and here the hyperparameters;
  test        never looked at during the search.

1. Search: every combination in GRID is trained with train.py --no-test, so the test set is never
   scored, and ranked by validation AUC. --max-train and --search-epochs keep the runs short.
2. Final: only the best combination is trained again on the full training part, with several
   weight-initialisation seeds on the same split, and scored on the test set. Those test scores are
   the ones to report; nothing is chosen from them.

Results go to --out (JSON), which also lets an interrupted search resume. evaluate.py --hparams
reads the "best" entry, so the comparison tables use the same settings.

Example:
    python tune.py --data-dir data_dk --split space-time
    python tune.py --data-dir data --split time --quick      # 2 combinations, to test the script
"""

import argparse
import itertools
import json
import os
import time
from argparse import Namespace

import numpy as np

from dataset import SPLITS, is_bulk, read_labels
from build_labels import CAPACITY_FULL_SCALE_KPA

KPA_PER_POINT = CAPACITY_FULL_SCALE_KPA / 100.0  # the stored score is strength / 250 kPa x 100

GRID = {
    "lr": [1e-4, 3e-4, 1e-3],
    "weight_decay": [0.0, 1e-4],
    "optical_dropout": [0.0, 0.3, 0.5],  # Denmark data only: the Funen data has no cloudy patches
    "unsafe_weight": [1.0, 2.0],
    "arch": ["simple_cnn", "resnet18"],
}
QUICK_GRID = {"lr": [3e-4, 1e-3], "weight_decay": [0.0], "optical_dropout": [0.3], "unsafe_weight": [1.0],
              "arch": ["simple_cnn"]}
FLAGS = {"lr": "--lr", "weight_decay": "--weight-decay", "optical_dropout": "--optical-dropout",
         "unsafe_weight": "--unsafe-weight", "arch": "--arch"}
TEST_COLUMNS = (("acc", "Accuracy", 100, 1), ("acc_clear", "Clear-day acc.", 100, 1),
                ("acc_cloudy", "Cloudy-day acc.", 100, 1), ("unsafe_recall_t", "Unsafe found (threshold)", 100, 0),
                ("false_alarm_t", "Safe flagged (threshold)", 100, 0), ("auc", "AUC", 1, 3),
                ("mae", "Strength error (kPa)", KPA_PER_POINT, 1))


def hparam_flags(config: dict) -> list:
    """train.py flags for one combination."""
    return [part for name, value in config.items() for part in (FLAGS[name], str(value))]


def combinations(grid: dict, bulk: bool) -> list:
    if not bulk:
        grid = {name: values for name, values in grid.items() if name != "optical_dropout"}
    names = list(grid)
    return [dict(zip(names, values)) for values in itertools.product(*grid.values())]


def config_key(config: dict) -> str:
    return " ".join(f"{name}={value}" for name, value in sorted(config.items()))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data_dk")
    parser.add_argument("--split", choices=SPLITS, default="space-time")
    parser.add_argument("--test-from", default=None, help="First test date for --split year")
    parser.add_argument("--split-seed", type=int, default=42, help="Seed of the one train/validation/test split")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--search-epochs", type=int, default=10)
    parser.add_argument("--max-train", type=int, default=20000,
                        help="Training patches per search run (0: all). The final runs always use all")
    parser.add_argument("--final-epochs", type=int, default=15)
    parser.add_argument("--final-seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46],
                        help="Weight-initialisation seeds for the final runs (same split)")
    parser.add_argument("--quick", action="store_true", help="Search only 2 combinations (to test the script)")
    parser.add_argument("--skip-final", action="store_true", help="Search only; leave the test set untouched")
    parser.add_argument("--out", default="outputs/tuning.json")
    return parser.parse_args()


def train_flags(args, bulk: bool) -> list:
    flags = ["--data", "real", "--data-dir", args.data_dir, "--split", args.split, "--split-seed",
             str(args.split_seed), "--test-fraction", str(args.test_fraction), "--val-fraction",
             str(args.val_fraction), "--quiet"]
    if args.test_from:
        flags += ["--test-from", args.test_from]
    if not bulk:
        flags.append("--radar")  # Funen data: radar is a separate file, used by the main model
    return flags


def save(args, state):
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as file:
        json.dump(state, file, indent=1)


def summary(values, scale, digits):
    values = np.array(values, dtype=float) * scale
    if np.isnan(values).all():
        return "n/a"
    spread = values.std(ddof=1) if len(values) > 1 else 0.0
    return f"{values.mean():.{digits}f} ± {spread:.{digits}f}"


def main():
    args = parse_args()
    if args.split == "year" and not args.test_from:
        raise SystemExit("--split year needs --test-from, for example 2025-01-01.")
    from train import build_parser, train  # here, so evaluate.py can import hparam_flags cheaply

    bulk = is_bulk(read_labels(args.data_dir))
    configs = combinations(QUICK_GRID if args.quick else GRID, bulk)
    settings = {"data_dir": args.data_dir, "split": args.split, "test_from": args.test_from,
                "split_seed": args.split_seed, "test_fraction": args.test_fraction,
                "val_fraction": args.val_fraction, "search_epochs": args.search_epochs, "max_train": args.max_train}
    state = {"settings": settings, "search": {}, "best": None, "final": None}
    previous_best = previous_final = None
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as file:
            previous = json.load(file)
        if previous.get("settings") == settings:
            state["search"] = previous.get("search", {})
            print(f"Resuming: {len(state['search'])} of {len(configs)} combinations already done")
            previous_best, previous_final = previous.get("best"), previous.get("final")

    base = train_flags(args, bulk)
    # 1. Search on the validation set. --no-test: the test set is never scored here.
    for number, config in enumerate(configs, 1):
        key = config_key(config)
        if key in state["search"]:
            continue
        print(f"\n=== search {number}/{len(configs)}: {key} ===", flush=True)
        started = time.time()
        extra = ["--max-train", str(args.max_train)] if args.max_train else []
        metrics = train(build_parser().parse_args(
            base + extra + hparam_flags(config) + ["--seed", str(args.split_seed), "--epochs",
                                                   str(args.search_epochs), "--no-test",
                                                   "--out", "checkpoints/tune_search.pt"]))
        state["search"][key] = {"config": config, **metrics, "minutes": (time.time() - started) / 60}
        save(args, state)

    ranked = sorted(state["search"].values(),
                    key=lambda run: (-np.nan_to_num(run["val_auc"], nan=-1.0), run["val_loss"]))
    state["best"] = ranked[0]["config"]
    save(args, state)

    print(f"\nSearch: {len(ranked)} combinations, ranked by validation AUC "
          f"({args.split} split, seed {args.split_seed}). The test set was not used.\n")
    names = list(ranked[0]["config"])
    print("| Rank | " + " | ".join(names) + " | Val. AUC | Val. loss | Val. acc. | Best epoch | Minutes |")
    print("| --- |" + " --- |" * (len(names) + 5))
    for rank, run in enumerate(ranked, 1):
        print(f"| {rank} | " + " | ".join(str(run["config"][name]) for name in names)
              + f" | {run['val_auc']:.3f} | {run['val_loss']:.3f} | {run['val_acc'] * 100:.1f} | "
                f"{run['best_epoch']} | {run['minutes']:.1f} |")
    print(f"\nChosen: {config_key(state['best'])}")
    if args.skip_final:
        print(f"Saved to {args.out}. The test set is untouched (--skip-final).")
        return

    # 2. The chosen settings only, on the full training part, scored once on the test set.
    final = []
    if (previous_final and previous_best == state["best"] and previous_final.get("seeds") == args.final_seeds
            and previous_final.get("epochs") == args.final_epochs):
        print("\nThe final runs were already done; printing them again.")
        final, baselines = previous_final["runs"], previous_final["baselines"]
        state["final"] = previous_final
    for seed in ([] if final else args.final_seeds):
        print(f"\n=== final, initialisation seed {seed} ===", flush=True)
        final.append(train(build_parser().parse_args(
            base + hparam_flags(state["best"]) + ["--seed", str(seed), "--epochs", str(args.final_epochs),
                                                  "--out", f"checkpoints/tuned_seed{seed}.pt"])))
    if not state["final"]:
        from evaluate import baseline_metrics
        baselines = baseline_metrics(Namespace(data_dir=args.data_dir, test_fraction=args.test_fraction,
                                               val_fraction=args.val_fraction, test_from=args.test_from),
                                     args.split_seed, args.split)
    state["final"] = {"seeds": args.final_seeds, "epochs": args.final_epochs, "runs": final,
                      "baselines": baselines}
    save(args, state)

    columns = [column for column in TEST_COLUMNS if column[0] in final[0]]
    print(f"\nTest set, chosen settings, mean ± std over {len(final)} initialisation seeds "
          f"(same split). Percentages except AUC; strength error in kPa.\n")
    print("| | " + " | ".join(title for _, title, _, _ in columns) + " | Train / val. / test patches |")
    print("| --- |" + " --- |" * (len(columns) + 1))
    sizes = f"{final[0]['n_train']} / {final[0]['n_val']} / {final[0]['n_test']}"
    print("| Tuned model | " + " | ".join(summary([run.get(key, np.nan) for run in final], scale, digits)
                                         for key, _, scale, digits in columns) + f" | {sizes} |")
    for name, metrics in baselines.items():
        print(f"| {name} | " + " | ".join(summary([metrics.get(key, np.nan)], scale, digits)
                                          for key, _, scale, digits in columns) + " | |")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
