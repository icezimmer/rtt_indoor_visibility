#!/usr/bin/env python3
"""Train and test multi-AP visibility classifiers by dataset/scenario."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from masked_standardization import apply_standardization, rows_with_valid_ap
from visibility_regressor import (
    DEFAULT_OOF_FOLDS,
    DEFAULT_SEED,
    PROCESSED_DATA_DIR,
    ScenarioData,
    ScenarioKey,
    append_metrics_csv,
    class_labels,
    discover_test_files,
    discover_train_files,
    is_excluded_scenario,
    load_scenario,
    out_of_fold_splits,
    point_key,
    read_csv_rows,
    row_indices_by_device,
    row_to_features,
    set_reproducible_seed,
    split_points_by_grid,
    standardize,
)


DEFAULT_OUT_DIR = Path("out/visibility_classifier")
DEFAULT_MODELS_DIR = Path("models/visibility_classifier")
DEFAULT_FIGURES_DIR = Path("figures/visibility_classifier")


class VisibilityClassifier(nn.Module):
    def __init__(
        self, input_dim: int, ap_count: int, class_count: int, hidden_dim: int
    ) -> None:
        super().__init__()
        self.ap_count = ap_count
        self.class_count = class_count
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, ap_count * class_count),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).reshape(-1, self.ap_count, self.class_count)


def row_to_class_targets(row: dict[str, str], data: ScenarioData) -> list[int]:
    targets = [int(float(row[name])) for name in data.target_names]
    class_count = len(class_labels(data.key.dataset))
    if any(target < 0 or target >= class_count for target in targets):
        raise ValueError(
            f"Invalid class target in {data.key.dataset}/{data.key.scenario}: {targets}"
        )
    return targets


def has_targets(row: dict[str, str], data: ScenarioData) -> bool:
    return all(name in row and row[name] != "" for name in data.target_names)


def build_arrays(
    data: ScenarioData,
    train_points: set[tuple[float, float]],
    val_points: set[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_x: list[list[float]] = []
    train_y: list[list[int]] = []
    val_x: list[list[float]] = []
    val_y: list[list[int]] = []
    for row in data.rows:
        point = point_key(row)
        if point in train_points:
            train_x.append(row_to_features(row, data))
            train_y.append(row_to_class_targets(row, data))
        elif point in val_points:
            val_x.append(row_to_features(row, data))
            val_y.append(row_to_class_targets(row, data))
    train_x_array = np.asarray(train_x, dtype=np.float32)
    train_y_array = np.asarray(train_y, dtype=np.int64)
    val_x_array = np.asarray(val_x, dtype=np.float32)
    val_y_array = np.asarray(val_y, dtype=np.int64)
    train_keep = rows_with_valid_ap(train_x_array, data.feature_names)
    val_keep = rows_with_valid_ap(val_x_array, data.feature_names)
    return (
        train_x_array[train_keep],
        train_y_array[train_keep],
        val_x_array[val_keep],
        val_y_array[val_keep],
    )


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def metrics_from_classes(
    predicted: np.ndarray, target: np.ndarray, labels: list[str], prefix: str
) -> dict[str, float]:
    predicted_flat = predicted.reshape(-1)
    target_flat = target.reshape(-1)
    result: dict[str, float] = {
        f"{prefix}_accuracy": float(np.mean(predicted_flat == target_flat))
    }
    per_class: list[tuple[float, float, float, int]] = []
    for index, label in enumerate(labels):
        tp = int(np.sum((predicted_flat == index) & (target_flat == index)))
        predicted_count = int(np.sum(predicted_flat == index))
        support = int(np.sum(target_flat == index))
        precision = safe_divide(tp, predicted_count)
        recall = safe_divide(tp, support)
        f1 = safe_divide(2 * precision * recall, precision + recall)
        key = label.lower()
        result[f"{prefix}_{key}_precision"] = precision
        result[f"{prefix}_{key}_recall"] = recall
        result[f"{prefix}_{key}_f1"] = f1
        result[f"{prefix}_{key}_support"] = support
        if support:
            per_class.append((precision, recall, f1, support))

    total = sum(item[3] for item in per_class)
    result[f"{prefix}_macro_precision"] = safe_divide(
        sum(item[0] for item in per_class), len(per_class)
    )
    result[f"{prefix}_macro_recall"] = safe_divide(
        sum(item[1] for item in per_class), len(per_class)
    )
    result[f"{prefix}_macro_f1"] = safe_divide(
        sum(item[2] for item in per_class), len(per_class)
    )
    result[f"{prefix}_weighted_f1"] = safe_divide(
        sum(item[2] * item[3] for item in per_class), total
    )
    return result


def make_loader(
    x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
    )


def train_model(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    labels: list[str],
    hidden_dim: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> tuple[VisibilityClassifier, dict[str, float]]:
    set_reproducible_seed(seed)
    class_count = len(labels)
    model = VisibilityClassifier(
        train_x.shape[1], train_y.shape[1], class_count, hidden_dim
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    loss_fn = nn.CrossEntropyLoss()
    loader = make_loader(train_x, train_y, batch_size, True, seed)
    val_tensor_x = torch.from_numpy(val_x)
    val_tensor_y = torch.from_numpy(val_y)
    best_state = None
    best_val = float("inf")
    stale_epochs = 0

    for _epoch in range(1, epochs + 1):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = loss_fn(logits.reshape(-1, class_count), batch_y.reshape(-1))
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(val_tensor_x)
            val_loss = loss_fn(
                val_logits.reshape(-1, class_count), val_tensor_y.reshape(-1)
            ).item()
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= 40:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        train_pred = model(torch.from_numpy(train_x)).argmax(dim=2).numpy()
        val_pred = model(val_tensor_x).argmax(dim=2).numpy()
    metrics = metrics_from_classes(train_pred, train_y, labels, "train")
    metrics.update(metrics_from_classes(val_pred, val_y, labels, "val"))
    metrics["best_val_loss"] = best_val
    return model, metrics


def save_model(
    model: VisibilityClassifier,
    data: ScenarioData,
    mean: np.ndarray,
    std: np.ndarray,
    missing_fill: np.ndarray,
    train_points: set[tuple[float, float]],
    val_points: set[tuple[float, float]],
    metrics: dict[str, float],
    models_dir: Path,
    seed: int,
) -> Path:
    model_dir = models_dir / data.key.dataset / data.key.scenario
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.pt"
    labels = class_labels(data.key.dataset)
    metadata = {
        "dataset": data.key.dataset,
        "scenario": data.key.scenario,
        "devices": data.devices,
        "ap_count": data.ap_count,
        "class_count": len(labels),
        "class_labels": labels,
        "feature_names": data.feature_names,
        "target_names": data.target_names,
        "normalization_mean": mean.tolist(),
        "normalization_std": std.tolist(),
        "normalization_missing_fill": missing_fill.tolist(),
        "train_points": sorted(train_points),
        "val_points": sorted(val_points),
        "metrics": metrics,
        "seed": seed,
    }
    torch.save({"state_dict": model.state_dict(), "metadata": metadata}, model_path)
    with (model_dir / "metadata.json").open("w") as file:
        json.dump(metadata, file, indent=2)
    return model_path


def load_trained_model(
    model_path: Path,
) -> tuple[VisibilityClassifier, dict[str, object]]:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"]
    metadata = checkpoint["metadata"]
    model = VisibilityClassifier(
        len(metadata["feature_names"]),
        int(metadata["ap_count"]),
        int(metadata["class_count"]),
        int(state_dict["network.0.weight"].shape[0]),
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model, metadata


def data_from_metadata(
    metadata: dict[str, object], rows: list[dict[str, str]]
) -> ScenarioData:
    ap_count = int(metadata["ap_count"])
    return ScenarioData(
        key=ScenarioKey(str(metadata["dataset"]), str(metadata["scenario"])),
        ap_count=ap_count,
        feature_names=list(metadata["feature_names"]),
        target_names=list(metadata["target_names"]),
        target_scale=1.0,
        rows=rows,
        devices=[],
    )


def predict_rows(
    model: VisibilityClassifier,
    data: ScenarioData,
    rows: list[dict[str, str]],
    metadata: dict[str, object],
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray([row_to_features(row, data) for row in rows], dtype=np.float32)
    mean = np.asarray(metadata["normalization_mean"], dtype=np.float32)
    std = np.asarray(metadata["normalization_std"], dtype=np.float32)
    fill_data = metadata.get("normalization_missing_fill")
    missing_fill = (
        None if fill_data is None else np.asarray(fill_data, dtype=np.float32)
    )
    x = apply_standardization(x, data.feature_names, mean, std, missing_fill)
    with torch.no_grad():
        probabilities = torch.softmax(model(torch.from_numpy(x)), dim=2)
    return probabilities.argmax(dim=2).numpy(), probabilities.numpy()


def write_predictions(
    path: Path,
    rows: list[dict[str, str]],
    predicted: np.ndarray,
    probabilities: np.ndarray,
    data: ScenarioData,
    device: str,
    split: str,
) -> None:
    labels = class_labels(data.key.dataset)
    include_targets = bool(rows) and has_targets(rows[0], data)
    fields = ["dataset", "scenario", "device", "split", "x", "y"]
    for ap in range(1, data.ap_count + 1):
        fields += [f"class{ap}", f"label{ap}"]
        fields += [f"prob_{ap}_{label}" for label in labels]
        if include_targets:
            fields += [f"target{ap}", f"target_label{ap}", f"correct{ap}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row_index, row in enumerate(rows):
            output: dict[str, object] = {
                "dataset": data.key.dataset,
                "scenario": data.key.scenario,
                "device": device,
                "split": split,
                "x": row["x"],
                "y": row["y"],
            }
            targets = row_to_class_targets(row, data) if include_targets else []
            for ap_index in range(data.ap_count):
                value = int(predicted[row_index, ap_index])
                ap = ap_index + 1
                output[f"class{ap}"] = value
                output[f"label{ap}"] = labels[value]
                for class_index, label in enumerate(labels):
                    output[f"prob_{ap}_{label}"] = float(
                        probabilities[row_index, ap_index, class_index]
                    )
                if include_targets:
                    target = targets[ap_index]
                    output[f"target{ap}"] = target
                    output[f"target_label{ap}"] = labels[target]
                    output[f"correct{ap}"] = int(value == target)
            writer.writerow(output)


def train_scenario(data: ScenarioData, args: argparse.Namespace) -> dict[str, object]:
    train_points, val_points = split_points_by_grid(
        data.rows, args.val_fraction, args.grid_bins, args.seed
    )
    train_x, train_y, val_x, val_y = build_arrays(data, train_points, val_points)
    train_x, val_x, mean, std, missing_fill = standardize(
        train_x, val_x, data.feature_names
    )
    labels = class_labels(data.key.dataset)
    model, metrics = train_model(
        train_x,
        train_y,
        val_x,
        val_y,
        labels,
        args.hidden_dim,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.seed,
    )
    model_path = save_model(
        model, data, mean, std, missing_fill, train_points, val_points,
        metrics, args.models_dir, args.seed
    )
    result: dict[str, object] = {
        "dataset": data.key.dataset,
        "scenario": data.key.scenario,
        "devices": ",".join(data.devices),
        "ap_count": data.ap_count,
        "class_count": len(labels),
        "classes": ",".join(labels),
        "features": ",".join(data.feature_names),
        "rows": len(data.rows),
        "train_rows": len(train_x),
        "val_rows": len(val_x),
        "train_points": len(train_points),
        "val_points": len(val_points),
        "model_path": str(model_path),
        "seed": args.seed,
    }
    result.update(metrics)
    return result


def oof_scenario(data: ScenarioData, args: argparse.Namespace) -> dict[str, object]:
    """Classify visibility for every training row with a model that did not
    see the row's grid cell, and write the outputs in the test format."""
    labels = class_labels(data.key.dataset)
    probabilities = np.zeros((len(data.rows), data.ap_count, len(labels)), dtype=np.float32)
    for fold_data, train_points, val_points, held_out in out_of_fold_splits(
        data, args.oof_folds, args.val_fraction, args.grid_bins, args.seed
    ):
        train_x, train_y, val_x, val_y = build_arrays(fold_data, train_points, val_points)
        train_x, val_x, mean, std, missing_fill = standardize(
            train_x, val_x, data.feature_names
        )
        model, _metrics = train_model(
            train_x,
            train_y,
            val_x,
            val_y,
            labels,
            args.hidden_dim,
            args.epochs,
            args.batch_size,
            args.learning_rate,
            args.seed,
        )
        normalization = {
            "normalization_mean": mean,
            "normalization_std": std,
            "normalization_missing_fill": missing_fill,
        }
        _predicted, probabilities[held_out] = predict_rows(
            model, data, [data.rows[index] for index in held_out], normalization
        )
    predicted = probabilities.argmax(axis=2)

    for device, indices in row_indices_by_device(data.rows).items():
        path = (
            args.out_dir / "oof_predictions" / data.key.dataset / data.key.scenario
            / device / "train_predictions.csv"
        )
        write_predictions(
            path,
            [data.rows[index] for index in indices],
            predicted[indices],
            probabilities[indices],
            data,
            device,
            "train",
        )

    targets = np.asarray([row_to_class_targets(row, data) for row in data.rows])
    result: dict[str, object] = {
        "dataset": data.key.dataset,
        "scenario": data.key.scenario,
        "rows": len(data.rows),
        "folds": args.oof_folds,
        "seed": args.seed,
    }
    result.update(metrics_from_classes(predicted, targets, labels, "oof"))
    return result


def test_file(path: Path, args: argparse.Namespace) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    dataset, scenario, device = path.parts[-4:-1]
    split = path.stem
    model_path = args.models_dir / dataset / scenario / "model.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model for {dataset}/{scenario}: {model_path}")
    model, metadata = load_trained_model(model_path)
    rows = read_csv_rows(path)
    data = data_from_metadata(metadata, rows)
    predicted, probabilities = predict_rows(model, data, rows, metadata)
    prediction_path = (
        args.out_dir / "predictions" / dataset / scenario / device / f"{split}_predictions.csv"
    )
    write_predictions(prediction_path, rows, predicted, probabilities, data, device, split)
    result: dict[str, object] = {
        "dataset": dataset,
        "scenario": scenario,
        "device": device,
        "split": split,
        "rows": len(rows),
        "predictions_path": str(prediction_path),
        "model_path": str(model_path),
    }
    targets = np.empty((0, data.ap_count), dtype=np.int64)
    if rows and has_targets(rows[0], data):
        targets = np.asarray([row_to_class_targets(row, data) for row in rows])
        result.update(metrics_from_classes(predicted, targets, class_labels(dataset), "test"))
    return result, predicted, targets


def write_confusion_outputs(
    args: argparse.Namespace,
    grouped: dict[ScenarioKey, tuple[list[np.ndarray], list[np.ndarray]]],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summaries: list[dict[str, object]] = []
    for key, (predicted_parts, target_parts) in sorted(
        grouped.items(), key=lambda item: (item[0].dataset, item[0].scenario)
    ):
        predicted = np.concatenate(predicted_parts).reshape(-1)
        targets = np.concatenate(target_parts).reshape(-1)
        labels = class_labels(key.dataset)
        matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
        for actual, prediction in zip(targets, predicted):
            matrix[int(actual), int(prediction)] += 1
        matrix_path = args.out_dir / "confusion_matrices" / key.dataset / f"{key.scenario}_confusion.csv"
        matrix_path.parent.mkdir(parents=True, exist_ok=True)
        with matrix_path.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["actual\\predicted", *labels, "total"])
            for index, label in enumerate(labels):
                writer.writerow([label, *matrix[index].tolist(), int(matrix[index].sum())])
            writer.writerow(["total", *matrix.sum(axis=0).tolist(), int(matrix.sum())])

        metrics = metrics_from_classes(predicted, targets, labels, "test")
        figure_path = args.figures_dir / "confusion_matrices" / key.dataset / f"{key.scenario}_confusion.png"
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        row_totals = matrix.sum(axis=1, keepdims=True)
        percentages = np.divide(matrix, row_totals, out=np.zeros_like(matrix, dtype=float), where=row_totals != 0)
        fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=160)
        image = ax.imshow(percentages, cmap="Blues", vmin=0.0, vmax=1.0)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Row percentage")
        ax.set_title(f"{key.dataset}/{key.scenario}\nAccuracy: {metrics['test_accuracy']:.3f}")
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        ax.set_xticks(np.arange(len(labels)), labels=labels, rotation=30, ha="right")
        ax.set_yticks(np.arange(len(labels)), labels=labels)
        for row in range(len(labels)):
            for column in range(len(labels)):
                ax.text(column, row, f"{matrix[row, column]:,}\n{percentages[row, column] * 100:.1f}%", ha="center", va="center", color="white" if percentages[row, column] > 0.55 else "#222222")
        fig.tight_layout()
        fig.savefig(figure_path)
        plt.close(fig)
        summary: dict[str, object] = {
            "dataset": key.dataset,
            "scenario": key.scenario,
            "total": int(matrix.sum()),
            "matrix_path": str(matrix_path),
            "figure_path": str(figure_path),
        }
        summary.update(metrics)
        summaries.append(summary)
        print(f"{key.dataset}/{key.scenario}: accuracy={metrics['test_accuracy']:.4f}, matrix={matrix_path}")
    if summaries:
        append_metrics_csv(args.out_dir / "confusion_summary.csv", summaries)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train/test multi-AP visibility classifiers by dataset and scenario."
    )
    parser.add_argument("--train", action="store_true", help="Train models (default mode).")
    parser.add_argument("--test", action="store_true", help="Evaluate trained models on test splits.")
    parser.add_argument(
        "--oof",
        action="store_true",
        help=(
            "Write out-of-fold class probabilities for the training rows, from "
            "models trained on the other folds (grid cells grouped), to "
            "<out-dir>/oof_predictions. No model is saved."
        ),
    )
    parser.add_argument("--oof-folds", type=int, default=DEFAULT_OOF_FOLDS)
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--dataset")
    parser.add_argument("--scenario")
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument("--grid-bins", type=int)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def matches(key: ScenarioKey, args: argparse.Namespace) -> bool:
    return (not args.dataset or key.dataset == args.dataset) and (
        not args.scenario or key.scenario == args.scenario
    )


def run_train(args: argparse.Namespace) -> None:
    results: list[dict[str, object]] = []
    for key, paths in sorted(discover_train_files(args.data_dir).items(), key=lambda item: (item[0].dataset, item[0].scenario)):
        if not matches(key, args):
            continue
        result = train_scenario(load_scenario(key, paths), args)
        results.append(result)
        print(f"{key.dataset}/{key.scenario}: val_accuracy={result['val_accuracy']:.4f}, val_macro_f1={result['val_macro_f1']:.4f}, model={result['model_path']}")
    if not results:
        raise SystemExit("No scenarios matched the requested filters")
    append_metrics_csv(args.out_dir / "metrics.csv", results)
    print(f"Wrote metrics to {args.out_dir / 'metrics.csv'}")


def run_test(args: argparse.Namespace) -> None:
    results: list[dict[str, object]] = []
    grouped: dict[ScenarioKey, tuple[list[np.ndarray], list[np.ndarray]]] = defaultdict(lambda: ([], []))
    for key, paths in sorted(discover_test_files(args.data_dir).items(), key=lambda item: (item[0].dataset, item[0].scenario)):
        if not matches(key, args):
            continue
        for path in paths:
            result, predicted, targets = test_file(path, args)
            results.append(result)
            if targets.size:
                grouped[key][0].append(predicted)
                grouped[key][1].append(targets)
            metric = f", test_accuracy={result['test_accuracy']:.4f}" if "test_accuracy" in result else ""
            print(f"{key.dataset}/{key.scenario}/{result['device']}/{result['split']}: predictions={result['predictions_path']}{metric}")
    if not results:
        raise SystemExit("No test splits matched the requested filters")
    append_metrics_csv(args.out_dir / "test_metrics.csv", results)
    write_confusion_outputs(args, grouped)
    print(f"Wrote test metrics to {args.out_dir / 'test_metrics.csv'}")


def run_oof(args: argparse.Namespace) -> None:
    results: list[dict[str, object]] = []
    for key, paths in sorted(discover_train_files(args.data_dir).items(), key=lambda item: (item[0].dataset, item[0].scenario)):
        if not matches(key, args):
            continue
        result = oof_scenario(load_scenario(key, paths), args)
        results.append(result)
        print(f"{key.dataset}/{key.scenario}: oof_accuracy={result['oof_accuracy']:.4f}, oof_macro_f1={result['oof_macro_f1']:.4f}")
    if not results:
        raise SystemExit("No scenarios matched the requested filters")
    append_metrics_csv(args.out_dir / "oof_metrics.csv", results)
    print(f"Wrote out-of-fold metrics to {args.out_dir / 'oof_metrics.csv'}")


def main() -> None:
    args = parse_args()
    set_reproducible_seed(args.seed)
    if not args.train and not args.test and not args.oof:
        args.train = True
    if args.train:
        run_train(args)
    if args.test:
        run_test(args)
    if args.oof:
        run_oof(args)


if __name__ == "__main__":
    main()
