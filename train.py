"""Train the model on synthetic patches or on real satellite patches.

Real-data models see only satellite data. --weather and --soil (ERA5 weather and SoilGrids soil)
come from the same sources as the labels, so they leak; they need --allow-leaky-inputs and are kept
only to measure that leak (evaluate.py --leak-demo).

Real data is split three ways:
  train       fits the weights;
  validation  (--val-fraction, taken from the training part) picks the best epoch, the safe/unsafe
              threshold and, in tune.py, the hyperparameters;
  test        (--test-fraction) is only scored at the end. --no-test skips it (used by tune.py).
--split chooses how the test set is held out: space-time (default: new 20 km blocks and new 14-day
date groups), time (new dates only), year (everything from --test-from on), or space (5 km blocks
only; held-out patches share dates with training, so it is kept for comparison). Validation is held out the same way inside the training part
(dataset.inner_split).
"""

import argparse
import copy
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import CHANNEL_GROUPS, SPLITS, get_dataloaders, get_real_dataloaders, patch_month, tabular_feature_names
from model import build_model
import synthetic_data

SYNTHETIC_IN_CHANNELS = 4
WET_SEASON_MONTHS = (11, 12, 1, 2, 3, 4)  # November to April


def build_parser():
    parser = argparse.ArgumentParser(description="Train the safe/unsafe and soil-strength model")
    parser.add_argument("--data", type=str, default="synthetic", choices=["synthetic", "real"])
    parser.add_argument("--data-dir", type=str, default="data", help="Folder with patches/ and labels.csv (real data)")
    parser.add_argument("--test-fraction", type=float, default=0.2, help="Share of patches in the test set (real data)")
    parser.add_argument("--val-fraction", type=float, default=0.15,
                        help="Share of the training part used for validation: best epoch, threshold and "
                             "hyperparameters (0: last epoch and threshold 0.5)")
    parser.add_argument("--split", choices=SPLITS, default="space-time", help="How the test set is held out (real data)")
    parser.add_argument("--test-from", default=None, help="First test date for --split year, YYYY-MM-DD")
    parser.add_argument("--split-seed", type=int, default=None,
                        help="Seed for the train/validation/test split (default: --seed). Fix it to vary only "
                             "the weight initialisation")
    parser.add_argument("--no-test", action="store_true",
                        help="Never score the test set; return validation scores only (hyperparameter search)")
    parser.add_argument("--max-train", type=int, default=None, help="Use at most this many training patches")
    parser.add_argument("--allow-leaky-inputs", action="store_true",
                        help="Allow --weather/--soil, which share a source with the labels (leak measurement only)")
    parser.add_argument("--unsafe-weight", type=float, default=1.0, help="Loss multiplier for unsafe patches")
    parser.add_argument("--radar", action="store_true", help="Add Sentinel-1 VV and VH from fetch_radar.py (real data)")
    parser.add_argument("--weather", action="store_true", help="Add weather history from fetch_weather.py (real data)")
    parser.add_argument("--soil", action="store_true", help="Add SoilGrids clay, sand, bulk density, organic matter")
    parser.add_argument("--tabular-only", action="store_true", help="Ignore the image; use only --weather/--soil")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--val-size", type=int, default=400)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0, help="AdamW weight decay")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arch", type=str, default="simple_cnn", choices=["simple_cnn", "resnet18"])
    parser.add_argument("--out", type=str, default="checkpoints/model.pt")
    parser.add_argument("--quiet", action="store_true", help="Print only the final epoch")
    parser.add_argument("--target-unsafe-recall", type=float, default=0.9,
                        help="The threshold is set so this share of unsafe validation patches is caught")
    parser.add_argument("--optical-dropout", type=float, default=0.3,
                        help="Denmark data: share of clear training patches whose optical image is hidden, so the "
                             "model also learns to work from radar alone")
    parser.add_argument("--drop-channels", nargs="*", default=[], choices=list(CHANNEL_GROUPS),
                        help="Denmark data: blank these input groups (ablation)")
    parser.add_argument("--wet-season-only", action="store_true",
                        help="Train only on Nov-Apr images (the test set still uses every month)")
    return parser


def choose_threshold(truth, prob_safe, target_unsafe_recall):
    """Lowest P(safe) cut-off that still calls at least the target share of unsafe patches unsafe.

    A patch is called unsafe when P(safe) < threshold, so a lower threshold means fewer false alarms.
    """
    unsafe_probs = np.sort(np.asarray(prob_safe)[np.asarray(truth) == 0])
    if unsafe_probs.size == 0:
        return 0.5
    index = min(int(np.ceil(target_unsafe_recall * unsafe_probs.size)) - 1, unsafe_probs.size - 1)
    return float(np.nextafter(unsafe_probs[max(index, 0)], 1.0))


def rank_auc(truth, score):
    """Area under the ROC curve for score predicting truth == 1 (Mann-Whitney, ties averaged)."""
    truth, score = np.asarray(truth), np.asarray(score, dtype=float)
    positives, negatives = (truth == 1).sum(), (truth == 0).sum()
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty(len(score))
    sorted_scores = score[order]
    position = 0
    while position < len(score):  # average ranks over ties
        end = position
        while end + 1 < len(score) and sorted_scores[end + 1] == sorted_scores[position]:
            end += 1
        ranks[order[position:end + 1]] = (position + end) / 2.0 + 1.0
        position = end + 1
    return float((ranks[truth == 1].sum() - positives * (positives + 1) / 2.0) / (positives * negatives))


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # GPU on UCloud GPU jobs


def run_epoch(model, loader, bce_loss_fn, mae_loss_fn, optimizer=None):
    """Return metrics plus per-sample (probability safe, predicted capacity) in loader order."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss, total_correct, total_abs_error, total_count = 0.0, 0, 0.0, 0
    probabilities, capacities = [], []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch in loader:
            images, tabular, class_labels, capacity_scores = (tensor.to(DEVICE) for tensor in batch)
            class_logits, capacity_norm = model(images, tabular)
            bce_loss = bce_loss_fn(class_logits, class_labels)
            mae_loss = mae_loss_fn(capacity_norm, capacity_scores / 100.0)
            loss = bce_loss + mae_loss

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            batch_size = class_labels.size(0)
            total_loss += loss.item() * batch_size
            probability = torch.sigmoid(class_logits).detach()
            total_correct += ((probability > 0.5).float() == class_labels).sum().item()
            total_abs_error += (capacity_norm.detach() * 100.0 - capacity_scores).abs().sum().item()
            total_count += batch_size
            probabilities.append(probability.cpu())
            capacities.append(capacity_norm.detach().cpu() * 100.0)

    return {
        "loss": total_loss / total_count,
        "acc": total_correct / total_count,
        "mae": total_abs_error / total_count,
        "prob_safe": torch.cat(probabilities).numpy(),
        "capacity": torch.cat(capacities).numpy(),
    }


def detailed_metrics(rows, prob_safe, capacity, threshold=0.5):
    """Scores at the default 0.5 cut-off and at the chosen threshold (suffix _t), AUC and capacity error.

    Also returns the per-patch predictions, so curves can be drawn later.
    """
    prob_safe, capacity = np.asarray(prob_safe, dtype=float), np.asarray(capacity, dtype=float)
    truth = np.array([float(row["class_label"]) for row in rows])
    true_capacity = np.array([float(row["capacity_score"]) for row in rows])
    wet = np.array([patch_month(row["patch_id"]) in WET_SEASON_MONTHS for row in rows])
    unsafe, safe = truth == 0, truth == 1
    nan_mean = lambda values: float(values.mean()) if values.size else float("nan")
    metrics = {}
    for suffix, cut in (("", 0.5), ("_t", threshold)):
        predicted = (prob_safe >= cut).astype(float)
        metrics.update({
            f"acc{suffix}": nan_mean(predicted == truth),
            f"acc_wet{suffix}": nan_mean(predicted[wet] == truth[wet]),
            f"unsafe_recall{suffix}": nan_mean(predicted[unsafe] == 0),
            f"false_alarm{suffix}": nan_mean(predicted[safe] == 0),
        })
    if rows and "has_optical" in rows[0]:  # Denmark data: clear and cloudy days scored separately
        clear = np.array([row["has_optical"] == "1" for row in rows])
        predicted = (prob_safe >= 0.5).astype(float)
        metrics.update({
            "acc_clear": nan_mean(predicted[clear] == truth[clear]),
            "acc_cloudy": nan_mean(predicted[~clear] == truth[~clear]),
            "auc_clear": rank_auc(truth[clear], prob_safe[clear]),
            "auc_cloudy": rank_auc(truth[~clear], prob_safe[~clear]),
        })
    metrics.update({
        "auc": rank_auc(truth, prob_safe),
        "mae": nan_mean(np.abs(capacity - true_capacity)),
        "n_test": int(len(rows)),
        "threshold": float(threshold),
        "predictions": {"truth": truth.tolist(), "prob_safe": prob_safe.round(5).tolist(),
                        "month": [patch_month(row["patch_id"]) for row in rows]},
    })
    return metrics


def train(args):
    """Train with the given arguments, save a checkpoint, and return metrics.

    Real data: test-set metrics (from detailed_metrics) plus val_loss/val_auc/val_acc, the
    validation scores at the kept epoch. With --no-test only the validation scores are returned
    and the test set is never scored.
    """
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    split_seed = args.seed if args.split_seed is None else args.split_seed

    if args.data != "real" and (args.weather or args.soil or args.tabular_only):
        raise SystemExit("--weather, --soil and --tabular-only need --data real.")
    if args.tabular_only and not (args.weather or args.soil):
        raise SystemExit("--tabular-only needs --weather and/or --soil.")
    if (args.weather or args.soil) and not args.allow_leaky_inputs:
        raise SystemExit("--weather and --soil come from the same ERA5 and SoilGrids data as the labels, so they leak "
                         "the answer. Add --allow-leaky-inputs only to measure the leak.")
    if args.no_test and not (args.data == "real" and args.val_fraction > 0):
        raise SystemExit("--no-test needs --data real and a validation set (--val-fraction > 0).")

    tab_names = tabular_feature_names(args.weather, args.soil) if args.data == "real" else []
    checkpoint_extras = {"data": args.data, "unsafe_weight": args.unsafe_weight, "lr": args.lr,
                         "weight_decay": args.weight_decay}
    val_loader = None
    if args.data == "real":
        train_loader, val_loader, test_loader, stats = get_real_dataloaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            test_fraction=args.test_fraction,
            seed=split_seed,
            use_radar=args.radar,
            tab_names=tab_names,
            val_fraction=args.val_fraction,
            months=WET_SEASON_MONTHS if args.wet_season_only else None,
            split=args.split,
            test_from=args.test_from,
            optical_dropout=args.optical_dropout,
            drop_channels=args.drop_channels,
            max_train=args.max_train,
        )
        in_channels = stats["in_channels"]  # 5 or 7 on the Funen data, 11 on the Denmark data
        checkpoint_extras.update(
            mean=stats["mean"].tolist(), std=stats["std"].tolist(), test_fraction=args.test_fraction,
            val_fraction=args.val_fraction, split_seed=split_seed, split=args.split, test_from=args.test_from,
            radar=args.radar, weather=args.weather, soil=args.soil,
            tabular_features=tab_names, tab_mean=stats["tab_mean"].tolist(), tab_std=stats["tab_std"].tolist(),
            use_image=not args.tabular_only, bulk=stats["bulk"], optical_dropout=args.optical_dropout,
            drop_channels=args.drop_channels,
        )
        if not args.quiet:
            n_val = len(val_loader.dataset) if val_loader else 0
            print(f"Real patches: {len(train_loader.dataset)} train, {n_val} validation, "
                  f"{len(test_loader.dataset)} test" + (" (not scored)" if args.no_test else ""))
            if tab_names:
                print(f"Tabular inputs ({len(tab_names)}): {', '.join(tab_names)}")
    else:
        train_loader, test_loader = get_dataloaders(
            train_size=args.train_size,
            val_size=args.val_size,
            batch_size=args.batch_size,
            image_size=args.image_size,
        )
        in_channels = SYNTHETIC_IN_CHANNELS
        synthetic_data.save_sample_grid(path="outputs/sample_patches.png")

    model = build_model(
        args.arch, in_channels=in_channels, image_size=args.image_size,
        n_tabular=len(tab_names), use_image=not args.tabular_only,
    ).to(DEVICE)
    if not args.quiet:
        print(f"Training on {DEVICE}")
    # AdamW with weight_decay 0 is the same as Adam.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def bce_loss_fn(logits, labels):  # labels are 1 for safe, 0 for unsafe
        weights = labels + (1.0 - labels) * args.unsafe_weight
        return F.binary_cross_entropy_with_logits(logits, labels, weight=weights)

    mae_loss_fn = nn.L1Loss()

    best_loss, best_epoch, best_state = float("inf"), args.epochs, None
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, bce_loss_fn, mae_loss_fn, optimizer=optimizer)
        line = (f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_metrics['loss']:.3f} "
                f"acc={train_metrics['acc']:.2f} mae={train_metrics['mae']:.1f}")
        if val_loader is not None:
            val_metrics = run_epoch(model, val_loader, bce_loss_fn, mae_loss_fn, optimizer=None)
            line += f" | val_loss={val_metrics['loss']:.3f} acc={val_metrics['acc']:.2f}"
            if val_metrics["loss"] < best_loss:
                best_loss, best_epoch = val_metrics["loss"], epoch
                best_state = copy.deepcopy(model.state_dict())
        if not args.quiet:
            print(line)

    threshold, validation = 0.5, {}
    if best_state is not None:
        model.load_state_dict(best_state)
        val_metrics = run_epoch(model, val_loader, bce_loss_fn, mae_loss_fn, optimizer=None)
        val_truth = [float(row["class_label"]) for row in val_loader.dataset.rows]
        threshold = choose_threshold(val_truth, val_metrics["prob_safe"], args.target_unsafe_recall)
        validation = {"val_loss": val_metrics["loss"], "val_acc": val_metrics["acc"],
                      "val_auc": rank_auc(val_truth, val_metrics["prob_safe"]), "n_val": len(val_truth)}
        print(f"Kept epoch {best_epoch}/{args.epochs}, threshold P(safe) >= {threshold:.3f} | "
              f"validation: loss={validation['val_loss']:.3f} acc={validation['val_acc']:.3f} "
              f"auc={validation['val_auc']:.3f}")
    checkpoint_extras.update(threshold=threshold, best_epoch=best_epoch)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(
        {
            "model_state_dict": {name: tensor.cpu() for name, tensor in model.state_dict().items()},
            "arch": args.arch,
            "in_channels": in_channels,
            "image_size": args.image_size,
            "n_tabular": len(tab_names),
            **checkpoint_extras,
        },
        args.out,
    )
    if not args.quiet:
        print(f"Saved checkpoint to {args.out}")

    common = {**validation, "best_epoch": best_epoch, "n_train": len(train_loader.dataset)}
    if args.no_test:
        return common
    test_metrics = run_epoch(model, test_loader, bce_loss_fn, mae_loss_fn, optimizer=None)
    if args.data != "real":
        print(f"Test: acc={test_metrics['acc']:.3f} mae={test_metrics['mae']:.1f}")
        return {"acc": test_metrics["acc"], "mae": test_metrics["mae"]}
    metrics = detailed_metrics(test_loader.dataset.rows, test_metrics["prob_safe"], test_metrics["capacity"], threshold)
    print(
        f"Test: acc={metrics['acc']:.3f} acc_nov_apr={metrics['acc_wet']:.3f} "
        f"unsafe_recall={metrics['unsafe_recall']:.2f} false_alarm={metrics['false_alarm']:.2f} "
        f"auc={metrics['auc']:.3f} mae={metrics['mae']:.1f} | at threshold: "
        f"unsafe_recall={metrics['unsafe_recall_t']:.2f} false_alarm={metrics['false_alarm_t']:.2f}"
    )
    return {**metrics, **common}


def main():
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
