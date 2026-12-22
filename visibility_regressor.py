#!/usr/bin/env python3
"""Train and test visibility regressors for each processed dataset/scenario.

Each model uses all devices for one dataset/scenario, receives AP-wise
measurement features, and predicts one continuous visibility value per AP.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from masked_standardization import (
    apply_standardization,
    masked_standardize,
    rows_with_valid_ap,
)

PROCESSED_DATA_DIR = Path("data/processed")
DEFAULT_OUT_DIR = Path("out/visibility_regressor")
DEFAULT_MODELS_DIR = Path("models/visibility_regressor")
DEFAULT_FIGURES_DIR = Path("figures/visibility_regressor")
DEFAULT_SEED = 32
DEFAULT_OOF_FOLDS = 5
MISSING_RTT = -1000.0
MISSING_RSSI = -200.0
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_OUT_DIR / ".matplotlib"))


@dataclass(frozen=True)
class ScenarioKey:
    dataset: str
    scenario: str


EXCLUDED_SCENARIOS = {
    ScenarioKey("feng2", "corridor"),
    ScenarioKey("feng2", "lecture_theatre"),
    ScenarioKey("uvindoorloc", "s01a"),
    ScenarioKey("uvindoorloc", "s01b"),
}


def is_excluded_scenario(dataset: str, scenario: str) -> bool:
    return ScenarioKey(dataset, scenario) in EXCLUDED_SCENARIOS


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


@dataclass
class ScenarioData:
    key: ScenarioKey
    ap_count: int
    feature_names: list[str]
    target_names: list[str]
    target_scale: float
    rows: list[dict[str, str]]
    devices: list[str]


class VisibilityRegressor(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def numbered_columns(prefix: str, count: int) -> list[str]:
    return [f"{prefix}{index}" for index in range(1, count + 1)]


def discover_train_files(data_dir: Path) -> dict[ScenarioKey, list[Path]]:
    train_files = sorted(data_dir.glob("*/*/*/train.csv"))
    grouped: dict[ScenarioKey, list[Path]] = defaultdict(list)
    for path in train_files:
        dataset, scenario, _device = path.parts[-4:-1]
        if is_excluded_scenario(dataset, scenario):
            continue
        grouped[ScenarioKey(dataset, scenario)].append(path)
    return dict(grouped)


def discover_test_files(data_dir: Path) -> dict[ScenarioKey, list[Path]]:
    test_files = sorted(data_dir.glob("*/*/*/test*.csv"))
    grouped: dict[ScenarioKey, list[Path]] = defaultdict(list)
    for path in test_files:
        dataset, scenario, _device = path.parts[-4:-1]
        if is_excluded_scenario(dataset, scenario):
            continue
        grouped[ScenarioKey(dataset, scenario)].append(path)
    return dict(grouped)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def detect_ap_count(fieldnames: Iterable[str]) -> int:
    count = 0
    fields = set(fieldnames)
    while f"d{count + 1}" in fields:
        count += 1
    if count == 0:
        raise ValueError("No d* columns found")
    return count


def load_scenario(key: ScenarioKey, paths: list[Path]) -> ScenarioData:
    rows: list[dict[str, str]] = []
    devices: list[str] = []
    first_fieldnames: list[str] | None = None

    for path in paths:
        device = path.parent.name
        devices.append(device)
        device_rows = read_csv_rows(path)
        if not device_rows:
            continue
        if first_fieldnames is None:
            first_fieldnames = list(device_rows[0].keys())
        for row in device_rows:
            row["_device"] = device
        rows.extend(device_rows)

    if first_fieldnames is None:
        raise ValueError(f"No rows found for {key.dataset}/{key.scenario}")

    ap_count = detect_ap_count(first_fieldnames)
    target_names = numbered_columns("nlos", ap_count)
    missing_targets = [name for name in target_names if name not in first_fieldnames]
    if missing_targets:
        raise ValueError(
            f"{key.dataset}/{key.scenario} is missing targets: "
            + ", ".join(missing_targets)
        )

    feature_names: list[str] = []
    for prefix in ("d", "rssi", "std", "n"):
        columns = numbered_columns(prefix, ap_count)
        if all(column in first_fieldnames for column in columns):
            feature_names.extend(columns)
    feature_names.extend(numbered_columns("mask", ap_count))

    target_scale = 2.0 if key.dataset == "uvindoorloc" else 1.0

    return ScenarioData(
        key=key,
        ap_count=ap_count,
        feature_names=feature_names,
        target_names=target_names,
        target_scale=target_scale,
        rows=rows,
        devices=sorted(set(devices)),
    )


def parse_float(value: str) -> float:
    if value == "":
        return math.nan
    return float(value)


def valid_distance(value: float) -> bool:
    return math.isfinite(value) and value != MISSING_RTT


def row_to_features(row: dict[str, str], data: ScenarioData) -> list[float]:
    values: dict[str, float] = {}
    for index in range(1, data.ap_count + 1):
        distance = parse_float(row[f"d{index}"])
        values[f"mask{index}"] = 1.0 if valid_distance(distance) else 0.0

    for name in data.feature_names:
        if name.startswith("mask"):
            continue
        value = parse_float(row.get(name, ""))
        if math.isnan(value):
            if name.startswith("d"):
                value = MISSING_RTT
            elif name.startswith("rssi"):
                value = MISSING_RSSI
            else:
                value = 0.0
        values[name] = value

    return [values[name] for name in data.feature_names]


def row_to_targets(row: dict[str, str], data: ScenarioData) -> list[float]:
    raw = [parse_float(row[name]) for name in data.target_names]
    return [value / data.target_scale for value in raw]


def has_targets(row: dict[str, str], data: ScenarioData) -> bool:
    return all(name in row and row[name] != "" for name in data.target_names)


def point_key(row: dict[str, str]) -> tuple[float, float]:
    return (round(parse_float(row["x"]), 6), round(parse_float(row["y"]), 6))


def assign_grid_cells(
    points: list[tuple[float, float]], grid_bins: int
) -> dict[tuple[float, float], tuple[int, int]]:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1e-9)
    span_y = max(max_y - min_y, 1e-9)

    cells = {}
    for x, y in points:
        ix = min(grid_bins - 1, int((x - min_x) / span_x * grid_bins))
        iy = min(grid_bins - 1, int((y - min_y) / span_y * grid_bins))
        cells[(x, y)] = (ix, iy)
    return cells


def split_points_by_grid(
    rows: list[dict[str, str]],
    val_fraction: float,
    grid_bins: int | None,
    seed: int,
) -> tuple[set[tuple[float, float]], set[tuple[float, float]]]:
    points = sorted({point_key(row) for row in rows})
    if len(points) < 2:
        raise ValueError("Need at least two physical points to create train/val split")

    if grid_bins is None:
        grid_bins = max(2, min(12, round(math.sqrt(len(points)))))

    cells = assign_grid_cells(points, grid_bins)
    points_by_cell: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
    for point in points:
        points_by_cell[cells[point]].append(point)

    rng = random.Random(seed)
    train_points: set[tuple[float, float]] = set()
    val_points: set[tuple[float, float]] = set()

    for cell, cell_points in sorted(points_by_cell.items()):
        ordered = sorted(cell_points)
        rng.shuffle(ordered)
        if len(ordered) == 1:
            target = val_points if (cell[0] + cell[1]) % max(2, round(1 / val_fraction)) == 0 else train_points
            target.add(ordered[0])
            continue

        val_count = max(1, round(len(ordered) * val_fraction))
        val_count = min(val_count, len(ordered) - 1)
        val_points.update(ordered[:val_count])
        train_points.update(ordered[val_count:])

    if not train_points or not val_points:
        shuffled = points[:]
        rng.shuffle(shuffled)
        val_count = max(1, min(len(shuffled) - 1, round(len(shuffled) * val_fraction)))
        val_points = set(shuffled[:val_count])
        train_points = set(shuffled[val_count:])

    return train_points, val_points


def assign_point_folds(
    rows: list[dict[str, str]],
    folds: int,
    grid_bins: int | None,
    seed: int,
) -> dict[tuple[float, float], int]:
    """Assign every physical point to a fold, keeping each grid cell in one fold.

    Cells are shuffled with the seed and placed, largest first, in the fold
    with the fewest points, so that folds hold similar numbers of points.
    """
    points = sorted({point_key(row) for row in rows})
    if grid_bins is None:
        grid_bins = max(2, min(12, round(math.sqrt(len(points)))))

    cells = assign_grid_cells(points, grid_bins)
    points_by_cell: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
    for point in points:
        points_by_cell[cells[point]].append(point)
    if len(points_by_cell) < folds:
        raise ValueError(
            f"Need at least {folds} occupied grid cells for {folds} folds, "
            f"found {len(points_by_cell)}"
        )

    ordered_cells = sorted(points_by_cell)
    random.Random(seed).shuffle(ordered_cells)
    # The sort is stable, so cells of equal size keep their shuffled order.
    ordered_cells.sort(key=lambda cell: len(points_by_cell[cell]), reverse=True)
    fold_sizes = [0] * folds
    fold_of_point: dict[tuple[float, float], int] = {}
    for cell in ordered_cells:
        fold = min(range(folds), key=fold_sizes.__getitem__)
        for point in points_by_cell[cell]:
            fold_of_point[point] = fold
        fold_sizes[fold] += len(points_by_cell[cell])
    return fold_of_point


def out_of_fold_splits(
    data: ScenarioData,
    folds: int,
    val_fraction: float,
    grid_bins: int | None,
    seed: int,
) -> Iterator[tuple[ScenarioData, set[tuple[float, float]], set[tuple[float, float]], list[int]]]:
    """Yield, per fold, the data without the fold, its spatial train/validation
    split and the indices of the held-out rows in ``data.rows``."""
    fold_of_point = assign_point_folds(data.rows, folds, grid_bins, seed)
    row_folds = [fold_of_point[point_key(row)] for row in data.rows]
    for fold in range(folds):
        fold_data = replace(
            data,
            rows=[row for row, row_fold in zip(data.rows, row_folds) if row_fold != fold],
        )
        train_points, val_points = split_points_by_grid(
            fold_data.rows, val_fraction, grid_bins, seed
        )
        held_out = [index for index, row_fold in enumerate(row_folds) if row_fold == fold]
        yield fold_data, train_points, val_points, held_out


def row_indices_by_device(rows: list[dict[str, str]]) -> dict[str, list[int]]:
    """Group row indices by source device, preserving the file row order."""
    indices: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        indices[row["_device"]].append(index)
    return dict(indices)


def build_arrays(
    data: ScenarioData,
    train_points: set[tuple[float, float]],
    val_points: set[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_x: list[list[float]] = []
    train_y: list[list[float]] = []
    val_x: list[list[float]] = []
    val_y: list[list[float]] = []

    for row in data.rows:
        point = point_key(row)
        features = row_to_features(row, data)
        targets = row_to_targets(row, data)
        if point in train_points:
            train_x.append(features)
            train_y.append(targets)
        elif point in val_points:
            val_x.append(features)
            val_y.append(targets)

    train_x_array = np.asarray(train_x, dtype=np.float32)
    train_y_array = np.asarray(train_y, dtype=np.float32)
    val_x_array = np.asarray(val_x, dtype=np.float32)
    val_y_array = np.asarray(val_y, dtype=np.float32)
    train_keep = rows_with_valid_ap(train_x_array, data.feature_names)
    val_keep = rows_with_valid_ap(val_x_array, data.feature_names)
    return (
        train_x_array[train_keep],
        train_y_array[train_keep],
        val_x_array[val_keep],
        val_y_array[val_keep],
    )


def standardize(
    train_x: np.ndarray, val_x: np.ndarray, feature_names: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return masked_standardize(train_x, val_x, feature_names)


def make_loader(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
    )


def train_model(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    hidden_dim: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> tuple[VisibilityRegressor, dict[str, float]]:
    set_reproducible_seed(seed)
    model = VisibilityRegressor(train_x.shape[1], train_y.shape[1], hidden_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()
    train_loader = make_loader(train_x, train_y, batch_size, shuffle=True, seed=seed)
    val_tensor_x = torch.from_numpy(val_x)
    val_tensor_y = torch.from_numpy(val_y)

    best_state = None
    best_val = float("inf")
    patience = 40
    stale_epochs = 0

    for _epoch in range(1, epochs + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(val_tensor_x), val_tensor_y).item()

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1

        if stale_epochs >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        train_pred = model(torch.from_numpy(train_x)).numpy()
        val_pred = model(val_tensor_x).numpy()

    metrics = calculate_metrics(train_pred, train_y, val_pred, val_y)
    metrics["best_val_loss"] = best_val
    return model, metrics


def calculate_metrics(
    train_pred: np.ndarray,
    train_y: np.ndarray,
    val_pred: np.ndarray,
    val_y: np.ndarray,
) -> dict[str, float]:
    def mae(pred: np.ndarray, target: np.ndarray) -> float:
        return float(np.mean(np.abs(pred - target)))

    def rmse(pred: np.ndarray, target: np.ndarray) -> float:
        return float(np.sqrt(np.mean((pred - target) ** 2)))

    metrics = {
        "train_mae": mae(train_pred, train_y),
        "val_mae": mae(val_pred, val_y),
        "train_rmse": rmse(train_pred, train_y),
        "val_rmse": rmse(val_pred, val_y),
    }
    for index in range(val_y.shape[1]):
        metrics[f"val_mae_v{index + 1}"] = mae(val_pred[:, index], val_y[:, index])
    return metrics


def calculate_named_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    prefix: str,
) -> dict[str, float]:
    metrics = {
        f"{prefix}_mae": float(np.mean(np.abs(pred - target))),
        f"{prefix}_rmse": float(np.sqrt(np.mean((pred - target) ** 2))),
    }
    for index in range(target.shape[1]):
        metrics[f"{prefix}_mae_v{index + 1}"] = float(
            np.mean(np.abs(pred[:, index] - target[:, index]))
        )
    return metrics


def save_model(
    model: VisibilityRegressor,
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
    metadata = {
        "dataset": data.key.dataset,
        "scenario": data.key.scenario,
        "devices": data.devices,
        "ap_count": data.ap_count,
        "feature_names": data.feature_names,
        "target_names": [f"v{index}" for index in range(1, data.ap_count + 1)],
        "target_scale": data.target_scale,
        "normalization_mean": mean.tolist(),
        "normalization_std": std.tolist(),
        "normalization_missing_fill": missing_fill.tolist(),
        "train_points": sorted(train_points),
        "val_points": sorted(val_points),
        "metrics": metrics,
        "seed": seed,
    }
    torch.save(
        {
            "state_dict": model.state_dict(),
            "metadata": metadata,
        },
        model_path,
    )
    with (model_dir / "metadata.json").open("w") as file:
        json.dump(metadata, file, indent=2)
    return model_path


def append_metrics_csv(
    metrics_path: Path,
    rows: list[dict[str, object]],
) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with metrics_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_trained_model(model_path: Path) -> tuple[VisibilityRegressor, dict[str, object]]:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"]
    metadata = checkpoint["metadata"]
    hidden_dim = int(state_dict["network.0.weight"].shape[0])
    model = VisibilityRegressor(
        input_dim=len(metadata["feature_names"]),
        output_dim=int(metadata["ap_count"]),
        hidden_dim=hidden_dim,
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model, metadata


def scenario_from_metadata(metadata: dict[str, object], rows: list[dict[str, str]]) -> ScenarioData:
    ap_count = int(metadata["ap_count"])
    return ScenarioData(
        key=ScenarioKey(str(metadata["dataset"]), str(metadata["scenario"])),
        ap_count=ap_count,
        feature_names=list(metadata["feature_names"]),
        target_names=numbered_columns("nlos", ap_count),
        target_scale=float(metadata.get("target_scale", 1.0)),
        rows=rows,
        devices=[],
    )


def predict_rows(
    model: VisibilityRegressor,
    data: ScenarioData,
    rows: list[dict[str, str]],
    metadata: dict[str, object],
) -> np.ndarray:
    x = np.asarray([row_to_features(row, data) for row in rows], dtype=np.float32)
    mean = np.asarray(metadata["normalization_mean"], dtype=np.float32)
    std = np.asarray(metadata["normalization_std"], dtype=np.float32)
    fill_data = metadata.get("normalization_missing_fill")
    missing_fill = None if fill_data is None else np.asarray(fill_data, dtype=np.float32)
    x = apply_standardization(x, data.feature_names, mean, std, missing_fill)
    with torch.no_grad():
        return model(torch.from_numpy(x)).numpy()


def write_predictions(
    path: Path,
    rows: list[dict[str, str]],
    predictions: np.ndarray,
    data: ScenarioData,
    dataset: str,
    scenario: str,
    device: str,
    split: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    has_test_targets = bool(rows) and has_targets(rows[0], data)
    fieldnames = (
        ["dataset", "scenario", "device", "split", "x", "y"]
        + numbered_columns("v", data.ap_count)
    )
    if has_test_targets:
        fieldnames += data.target_names
        fieldnames += [f"error_v{index}" for index in range(1, data.ap_count + 1)]

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row, pred in zip(rows, predictions):
            output: dict[str, object] = {
                "dataset": dataset,
                "scenario": scenario,
                "device": device,
                "split": split,
                "x": row["x"],
                "y": row["y"],
            }
            for index, value in enumerate(pred, start=1):
                output[f"v{index}"] = float(value)
            if has_test_targets:
                target = row_to_targets(row, data)
                for index, value in enumerate(target, start=1):
                    output[f"nlos{index}"] = value
                    output[f"error_v{index}"] = abs(float(pred[index - 1]) - value)
            writer.writerow(output)


def test_file(
    test_path: Path,
    args: argparse.Namespace,
) -> dict[str, object]:
    dataset, scenario, device = test_path.parts[-4:-1]
    split = test_path.stem
    model_path = args.models_dir / dataset / scenario / "model.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model for {dataset}/{scenario}: {model_path}")

    model, metadata = load_trained_model(model_path)
    rows = read_csv_rows(test_path)
    data = scenario_from_metadata(metadata, rows)
    predictions = predict_rows(model, data, rows, metadata)

    predictions_path = (
        args.out_dir
        / "predictions"
        / dataset
        / scenario
        / device
        / f"{split}_predictions.csv"
    )
    write_predictions(
        path=predictions_path,
        rows=rows,
        predictions=predictions,
        data=data,
        dataset=dataset,
        scenario=scenario,
        device=device,
        split=split,
    )

    result: dict[str, object] = {
        "dataset": dataset,
        "scenario": scenario,
        "device": device,
        "split": split,
        "rows": len(rows),
        "predictions_path": str(predictions_path),
        "model_path": str(model_path),
    }
    if rows and has_targets(rows[0], data):
        targets = np.asarray([row_to_targets(row, data) for row in rows], dtype=np.float32)
        result.update(calculate_named_metrics(predictions, targets, "test"))
    return result


def predicted_value_columns(fieldnames: Iterable[str]) -> list[str]:
    fields = set(fieldnames)
    columns: list[str] = []
    index = 1
    while f"v{index}" in fields:
        columns.append(f"v{index}")
        index += 1
    return columns


def class_labels(dataset: str) -> list[str]:
    if dataset == "uvindoorloc":
        return ["LoS", "Partial_NLoS", "Full_NLoS"]
    return ["LoS", "NLoS"]


def classify_visibility(dataset: str, value: float) -> str:
    if dataset == "uvindoorloc":
        if value < 0.35:
            return "LoS"
        if value > 0.65:
            return "Full_NLoS"
        return "Partial_NLoS"
    return "LoS" if value < 0.5 else "NLoS"


def confusion_counts_for_file(path: Path) -> tuple[dict[tuple[str, str], int], int]:
    counts: dict[tuple[str, str], int] = defaultdict(int)
    total = 0
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames or []
        value_columns = predicted_value_columns(fieldnames)
        target_columns = numbered_columns("nlos", len(value_columns))
        if not value_columns or not all(column in fieldnames for column in target_columns):
            return counts, total

        for row in reader:
            dataset = row["dataset"]
            for pred_column, target_column in zip(value_columns, target_columns):
                actual = classify_visibility(dataset, float(row[target_column]))
                predicted = classify_visibility(dataset, float(row[pred_column]))
                counts[(actual, predicted)] += 1
                total += 1
    return counts, total


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def classification_metrics(
    labels: list[str],
    counts: dict[tuple[str, str], int],
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    per_class: dict[str, dict[str, float]] = {}
    present_metrics: list[dict[str, float]] = []
    weighted_f1_sum = 0.0
    weighted_precision_sum = 0.0
    weighted_recall_sum = 0.0
    total_support = 0

    for label in labels:
        tp = counts[(label, label)]
        support = sum(counts[(label, predicted)] for predicted in labels)
        predicted_total = sum(counts[(actual, label)] for actual in labels)
        precision = safe_divide(tp, predicted_total)
        recall = safe_divide(tp, support)
        f1 = safe_divide(2 * precision * recall, precision + recall)
        metrics = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        per_class[label] = metrics

        if support:
            present_metrics.append(metrics)
            weighted_precision_sum += precision * support
            weighted_recall_sum += recall * support
            weighted_f1_sum += f1 * support
            total_support += support

    macro = {
        "macro_precision": safe_divide(
            sum(item["precision"] for item in present_metrics),
            len(present_metrics),
        ),
        "macro_recall": safe_divide(
            sum(item["recall"] for item in present_metrics),
            len(present_metrics),
        ),
        "macro_f1": safe_divide(
            sum(item["f1"] for item in present_metrics),
            len(present_metrics),
        ),
        "weighted_precision": safe_divide(weighted_precision_sum, total_support),
        "weighted_recall": safe_divide(weighted_recall_sum, total_support),
        "weighted_f1": safe_divide(weighted_f1_sum, total_support),
    }
    return per_class, macro


def write_confusion_matrix(
    path: Path,
    dataset: str,
    scenario: str,
    counts: dict[tuple[str, str], int],
    total: int,
) -> dict[str, object]:
    labels = class_labels(dataset)
    correct = sum(counts[(label, label)] for label in labels)
    accuracy = correct / total if total else 0.0
    per_class, aggregate_metrics = classification_metrics(labels, counts)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["actual\\predicted", *labels, "total"])
        for actual in labels:
            row_counts = [counts[(actual, predicted)] for predicted in labels]
            writer.writerow([actual, *row_counts, sum(row_counts)])
        writer.writerow(
            [
                "total",
                *[sum(counts[(actual, predicted)] for actual in labels) for predicted in labels],
                total,
            ]
        )
        writer.writerow(["accuracy", accuracy])
        writer.writerow([])
        writer.writerow(["class", "precision", "recall", "f1", "support"])
        for label in labels:
            metrics = per_class[label]
            writer.writerow(
                [
                    label,
                    metrics["precision"],
                    metrics["recall"],
                    metrics["f1"],
                    metrics["support"],
                ]
            )
        writer.writerow([])
        writer.writerow(["metric", "value"])
        for name, value in aggregate_metrics.items():
            writer.writerow([name, value])

    summary: dict[str, object] = {
        "dataset": dataset,
        "scenario": scenario,
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "matrix_path": str(path),
    }
    for actual in labels:
        for predicted in labels:
            summary[f"actual_{actual}_pred_{predicted}"] = counts[(actual, predicted)]
    for label in labels:
        metrics = per_class[label]
        metric_prefix = label.lower()
        summary[f"{metric_prefix}_precision"] = metrics["precision"]
        summary[f"{metric_prefix}_recall"] = metrics["recall"]
        summary[f"{metric_prefix}_f1"] = metrics["f1"]
        summary[f"{metric_prefix}_support"] = metrics["support"]
    summary.update(aggregate_metrics)
    return summary


def read_confusion_matrix(path: Path) -> tuple[list[str], np.ndarray, float]:
    rows: list[list[str]] = []
    with path.open(newline="") as file:
        for row in csv.reader(file):
            if not row:
                break
            rows.append(row)

    labels = rows[0][1:-1]
    values = []
    for row in rows[1 : 1 + len(labels)]:
        values.append([int(value) for value in row[1 : 1 + len(labels)]])

    accuracy = 0.0
    for row in rows:
        if row and row[0] == "accuracy":
            accuracy = float(row[1])
            break
    return labels, np.asarray(values, dtype=np.int64), accuracy


def plot_confusion_matrix(
    matrix_path: Path,
    figure_path: Path,
    dataset: str,
    scenario: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels, matrix, accuracy = read_confusion_matrix(matrix_path)
    row_totals = matrix.sum(axis=1, keepdims=True)
    percentages = np.divide(
        matrix,
        row_totals,
        out=np.zeros(matrix.shape, dtype=float),
        where=row_totals != 0,
    )

    size = 4.8 if len(labels) == 2 else 5.8
    fig, ax = plt.subplots(figsize=(size, size), dpi=160)
    image = ax.imshow(percentages, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Row percentage")

    ax.set_title(f"{dataset}/{scenario}\nAccuracy: {accuracy:.3f}", pad=12)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_xticks(np.arange(len(labels)), labels=labels, rotation=30, ha="right")
    ax.set_yticks(np.arange(len(labels)), labels=labels)

    max_count = matrix.max() if matrix.size else 0
    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            count = matrix[row_index, col_index]
            pct = percentages[row_index, col_index] * 100
            color = "white" if percentages[row_index, col_index] > 0.55 else "#222222"
            ax.text(
                col_index,
                row_index,
                f"{count:,}\n{pct:.1f}%",
                ha="center",
                va="center",
                color=color,
                fontsize=9 if max_count < 100000 else 8,
            )

    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    fig.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path)
    plt.close(fig)


def train_scenario(
    data: ScenarioData,
    args: argparse.Namespace,
) -> dict[str, object]:
    train_points, val_points = split_points_by_grid(
        data.rows,
        val_fraction=args.val_fraction,
        grid_bins=args.grid_bins,
        seed=args.seed,
    )
    train_x, train_y, val_x, val_y = build_arrays(data, train_points, val_points)
    train_x, val_x, mean, std, missing_fill = standardize(
        train_x, val_x, data.feature_names
    )
    model, metrics = train_model(
        train_x=train_x,
        train_y=train_y,
        val_x=val_x,
        val_y=val_y,
        hidden_dim=args.hidden_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    model_path = save_model(
        model=model,
        data=data,
        mean=mean,
        std=std,
        missing_fill=missing_fill,
        train_points=train_points,
        val_points=val_points,
        metrics=metrics,
        models_dir=args.models_dir,
        seed=args.seed,
    )

    result: dict[str, object] = {
        "dataset": data.key.dataset,
        "scenario": data.key.scenario,
        "devices": ",".join(data.devices),
        "ap_count": data.ap_count,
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


def oof_scenario(
    data: ScenarioData,
    args: argparse.Namespace,
) -> dict[str, object]:
    """Estimate visibility for every training row with a model that did not
    see the row's grid cell, and write the estimates in the test format."""
    predictions = np.zeros((len(data.rows), data.ap_count), dtype=np.float32)
    for fold_data, train_points, val_points, held_out in out_of_fold_splits(
        data, args.oof_folds, args.val_fraction, args.grid_bins, args.seed
    ):
        train_x, train_y, val_x, val_y = build_arrays(fold_data, train_points, val_points)
        train_x, val_x, mean, std, missing_fill = standardize(
            train_x, val_x, data.feature_names
        )
        model, _metrics = train_model(
            train_x=train_x,
            train_y=train_y,
            val_x=val_x,
            val_y=val_y,
            hidden_dim=args.hidden_dim,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
        )
        normalization = {
            "normalization_mean": mean,
            "normalization_std": std,
            "normalization_missing_fill": missing_fill,
        }
        predictions[held_out] = predict_rows(
            model, data, [data.rows[index] for index in held_out], normalization
        )

    for device, indices in row_indices_by_device(data.rows).items():
        write_predictions(
            path=args.out_dir
            / "oof_predictions"
            / data.key.dataset
            / data.key.scenario
            / device
            / "train_predictions.csv",
            rows=[data.rows[index] for index in indices],
            predictions=predictions[indices],
            data=data,
            dataset=data.key.dataset,
            scenario=data.key.scenario,
            device=device,
            split="train",
        )

    targets = np.asarray([row_to_targets(row, data) for row in data.rows], dtype=np.float32)
    result: dict[str, object] = {
        "dataset": data.key.dataset,
        "scenario": data.key.scenario,
        "rows": len(data.rows),
        "folds": args.oof_folds,
        "seed": args.seed,
    }
    result.update(calculate_named_metrics(predictions, targets, "oof"))
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train/test multi-AP visibility regressors by dataset and scenario."
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train models. This is the default when neither --train nor --test is set.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run trained models on test splits, then build confusion matrices and figures.",
    )
    parser.add_argument(
        "--oof",
        action="store_true",
        help=(
            "Write out-of-fold estimates for the training rows, from models "
            "trained on the other folds (grid cells grouped), to "
            "<out-dir>/oof_predictions. No model is saved."
        ),
    )
    parser.add_argument("--oof-folds", type=int, default=DEFAULT_OOF_FOLDS)
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--dataset", help="Optional dataset filter, e.g. uvindoorloc")
    parser.add_argument("--scenario", help="Optional scenario filter, e.g. s01")
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument("--grid-bins", type=int)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed used for split and training reproducibility. Default: {DEFAULT_SEED}.",
    )
    return parser.parse_args()


def run_train(args: argparse.Namespace) -> None:
    grouped = discover_train_files(args.data_dir)
    metric_rows: list[dict[str, object]] = []

    for key, paths in sorted(grouped.items(), key=lambda item: (item[0].dataset, item[0].scenario)):
        if args.dataset and key.dataset != args.dataset:
            continue
        if args.scenario and key.scenario != args.scenario:
            continue

        data = load_scenario(key, paths)
        result = train_scenario(data, args)
        metric_rows.append(result)
        print(
            f"{key.dataset}/{key.scenario}: "
            f"val_mae={result['val_mae']:.4f}, "
            f"val_rmse={result['val_rmse']:.4f}, "
            f"model={result['model_path']}"
        )

    if not metric_rows:
        raise SystemExit("No scenarios matched the requested filters")

    append_metrics_csv(args.out_dir / "metrics.csv", metric_rows)
    print(f"Wrote metrics to {args.out_dir / 'metrics.csv'}")


def run_test(args: argparse.Namespace) -> None:
    grouped = discover_test_files(args.data_dir)
    metric_rows: list[dict[str, object]] = []

    for key, paths in sorted(grouped.items(), key=lambda item: (item[0].dataset, item[0].scenario)):
        if args.dataset and key.dataset != args.dataset:
            continue
        if args.scenario and key.scenario != args.scenario:
            continue

        for path in paths:
            result = test_file(path, args)
            metric_rows.append(result)
            metric_text = ""
            if "test_mae" in result:
                metric_text = (
                    f", test_mae={result['test_mae']:.4f}, "
                    f"test_rmse={result['test_rmse']:.4f}"
                )
            print(
                f"{result['dataset']}/{result['scenario']}/"
                f"{result['device']}/{result['split']}: "
                f"predictions={result['predictions_path']}{metric_text}"
            )

    if not metric_rows:
        raise SystemExit("No test splits matched the requested filters")

    append_metrics_csv(args.out_dir / "test_metrics.csv", metric_rows)
    print(f"Wrote test metrics to {args.out_dir / 'test_metrics.csv'}")


def run_oof(args: argparse.Namespace) -> None:
    grouped = discover_train_files(args.data_dir)
    metric_rows: list[dict[str, object]] = []

    for key, paths in sorted(grouped.items(), key=lambda item: (item[0].dataset, item[0].scenario)):
        if args.dataset and key.dataset != args.dataset:
            continue
        if args.scenario and key.scenario != args.scenario:
            continue

        result = oof_scenario(load_scenario(key, paths), args)
        metric_rows.append(result)
        print(
            f"{key.dataset}/{key.scenario}: "
            f"oof_mae={result['oof_mae']:.4f}, "
            f"oof_rmse={result['oof_rmse']:.4f}"
        )

    if not metric_rows:
        raise SystemExit("No scenarios matched the requested filters")

    append_metrics_csv(args.out_dir / "oof_metrics.csv", metric_rows)
    print(f"Wrote out-of-fold metrics to {args.out_dir / 'oof_metrics.csv'}")


def run_confusion(args: argparse.Namespace) -> None:
    prediction_files = sorted((args.out_dir / "predictions").glob("*/*/*/*_predictions.csv"))
    grouped_counts: dict[ScenarioKey, dict[tuple[str, str], int]] = defaultdict(
        lambda: defaultdict(int)
    )
    grouped_totals: dict[ScenarioKey, int] = defaultdict(int)

    for path in prediction_files:
        dataset, scenario = path.parts[-4:-2]
        if is_excluded_scenario(dataset, scenario):
            continue
        if args.dataset and dataset != args.dataset:
            continue
        if args.scenario and scenario != args.scenario:
            continue
        counts, total = confusion_counts_for_file(path)
        key = ScenarioKey(dataset, scenario)
        for matrix_key, value in counts.items():
            grouped_counts[key][matrix_key] += value
        grouped_totals[key] += total

    if not grouped_totals:
        raise SystemExit("No prediction files matched the requested filters")

    summary_rows: list[dict[str, object]] = []
    matrices_dir = args.out_dir / "confusion_matrices"
    for key in sorted(grouped_totals, key=lambda item: (item.dataset, item.scenario)):
        path = matrices_dir / key.dataset / f"{key.scenario}_confusion.csv"
        summary = write_confusion_matrix(
            path=path,
            dataset=key.dataset,
            scenario=key.scenario,
            counts=grouped_counts[key],
            total=grouped_totals[key],
        )
        summary_rows.append(summary)
        print(
            f"{key.dataset}/{key.scenario}: "
            f"accuracy={summary['accuracy']:.4f}, matrix={summary['matrix_path']}"
        )

    append_metrics_csv(args.out_dir / "confusion_summary.csv", summary_rows)
    print(f"Wrote confusion summary to {args.out_dir / 'confusion_summary.csv'}")


def run_plot_confusion(args: argparse.Namespace) -> None:
    matrix_files = sorted((args.out_dir / "confusion_matrices").glob("*/*_confusion.csv"))
    figure_rows: list[dict[str, object]] = []

    for matrix_path in matrix_files:
        dataset = matrix_path.parent.name
        scenario = matrix_path.stem.removesuffix("_confusion")
        if is_excluded_scenario(dataset, scenario):
            continue
        if args.dataset and dataset != args.dataset:
            continue
        if args.scenario and scenario != args.scenario:
            continue

        figure_path = (
            args.figures_dir
            / "confusion_matrices"
            / dataset
            / f"{scenario}_confusion.png"
        )
        plot_confusion_matrix(
            matrix_path=matrix_path,
            figure_path=figure_path,
            dataset=dataset,
            scenario=scenario,
        )
        figure_rows.append(
            {
                "dataset": dataset,
                "scenario": scenario,
                "matrix_path": str(matrix_path),
                "figure_path": str(figure_path),
            }
        )
        print(f"{dataset}/{scenario}: figure={figure_path}")

    if not figure_rows:
        raise SystemExit("No confusion matrices matched the requested filters")

    append_metrics_csv(args.out_dir / "confusion_figures.csv", figure_rows)
    print(f"Wrote confusion figure index to {args.out_dir / 'confusion_figures.csv'}")


def main() -> None:
    args = parse_args()
    set_reproducible_seed(args.seed)

    if not args.train and not args.test and not args.oof:
        args.train = True

    if args.train:
        run_train(args)
    if args.test:
        run_test(args)
        run_confusion(args)
        run_plot_confusion(args)
    if args.oof:
        run_oof(args)


if __name__ == "__main__":
    main()
