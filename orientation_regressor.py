#!/usr/bin/env python3
"""Train and test relative AP-orientation regressors for UVIndoorLoc.

Each model is trained per UVIndoorLoc scenario, merges all devices in that
scenario, and predicts the device orientation relative to each AP. The source
`ori` column is the absolute device orientation in the scenario coordinate
system; the regression target is the AP-relative angle stored in `ori_ap*`.
Targets are represented as sin/cos pairs to avoid the 0/360 degree discontinuity.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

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
DEFAULT_OUT_DIR = Path("out/orientation_regressor")
DEFAULT_MODELS_DIR = Path("models/orientation_regressor")
DEFAULT_FIGURES_DIR = Path("figures/orientation_regressor")
DEFAULT_SEED = 32
MISSING_RTT = -1000.0
MISSING_RSSI = -200.0
ACTIVE_SCENARIOS = {"s01", "s02", "s03"}
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_OUT_DIR / ".matplotlib"))


@dataclass(frozen=True)
class ScenarioKey:
    dataset: str
    scenario: str


@dataclass
class ScenarioData:
    key: ScenarioKey
    ap_count: int
    feature_names: list[str]
    target_angle_names: list[str]
    rows: list[dict[str, str]]
    devices: list[str]


class OrientationRegressor(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def numbered_columns(prefix: str, count: int) -> list[str]:
    return [f"{prefix}{index}" for index in range(1, count + 1)]


def discover_train_files(data_dir: Path) -> dict[ScenarioKey, list[Path]]:
    grouped: dict[ScenarioKey, list[Path]] = defaultdict(list)
    for path in sorted(data_dir.glob("uvindoorloc/*/*/train.csv")):
        dataset, scenario, _device = path.parts[-4:-1]
        if scenario in ACTIVE_SCENARIOS:
            grouped[ScenarioKey(dataset, scenario)].append(path)
    return dict(grouped)


def discover_test_files(data_dir: Path) -> dict[ScenarioKey, list[Path]]:
    grouped: dict[ScenarioKey, list[Path]] = defaultdict(list)
    for path in sorted(data_dir.glob("uvindoorloc/*/*/test*.csv")):
        dataset, scenario, _device = path.parts[-4:-1]
        if scenario in ACTIVE_SCENARIOS:
            grouped[ScenarioKey(dataset, scenario)].append(path)
    return dict(grouped)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def detect_ap_count(fieldnames: Iterable[str]) -> int:
    fields = set(fieldnames)
    count = 0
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
    target_angle_names = numbered_columns("ori_ap", ap_count)
    missing_targets = [name for name in target_angle_names if name not in first_fieldnames]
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

    rows = [row for row in rows if has_targets(row, target_angle_names)]
    if not rows:
        raise ValueError(f"No rows with orientation targets for {key.dataset}/{key.scenario}")

    return ScenarioData(
        key=key,
        ap_count=ap_count,
        feature_names=feature_names,
        target_angle_names=target_angle_names,
        rows=rows,
        devices=sorted(set(devices)),
    )


def parse_float(value: str | None) -> float:
    if value is None or value == "":
        return math.nan
    return float(value)


def valid_distance(value: float) -> bool:
    return math.isfinite(value) and value != MISSING_RTT


def has_targets(row: dict[str, str], target_names: list[str]) -> bool:
    return all(name in row and row[name] != "" for name in target_names)


def row_to_features(row: dict[str, str], data: ScenarioData) -> list[float]:
    values: dict[str, float] = {}
    for index in range(1, data.ap_count + 1):
        distance = parse_float(row[f"d{index}"])
        values[f"mask{index}"] = 1.0 if valid_distance(distance) else 0.0

    for name in data.feature_names:
        if name.startswith("mask"):
            continue
        value = parse_float(row.get(name))
        if math.isnan(value):
            if name.startswith("d"):
                value = MISSING_RTT
            elif name.startswith("rssi"):
                value = MISSING_RSSI
            else:
                value = 0.0
        values[name] = value

    return [values[name] for name in data.feature_names]


def wrap_360(angle_deg: np.ndarray | float) -> np.ndarray | float:
    return np.mod(angle_deg, 360.0)


def signed_to_360(angle_deg: np.ndarray | float) -> np.ndarray | float:
    return wrap_360(angle_deg)


def angle_to_sincos(angle_deg: float) -> tuple[float, float]:
    radians = math.radians(angle_deg)
    return math.sin(radians), math.cos(radians)


def row_to_targets(row: dict[str, str], data: ScenarioData) -> list[float]:
    targets: list[float] = []
    for name in data.target_angle_names:
        angle = parse_float(row[name])
        sin_value, cos_value = angle_to_sincos(angle)
        targets.extend([sin_value, cos_value])
    return targets


def row_to_target_angles(row: dict[str, str], data: ScenarioData) -> list[float]:
    return [float(signed_to_360(parse_float(row[name]))) for name in data.target_angle_names]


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
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def sincos_to_degrees(values: np.ndarray) -> np.ndarray:
    pairs = values.reshape(values.shape[0], -1, 2)
    sin_values = pairs[:, :, 0]
    cos_values = pairs[:, :, 1]
    angles = np.degrees(np.arctan2(sin_values, cos_values))
    return np.mod(angles, 360.0)


def circular_error_deg(pred_angles: np.ndarray, true_angles: np.ndarray) -> np.ndarray:
    diff = np.abs(pred_angles - true_angles)
    return np.minimum(diff, 360.0 - diff)


def angular_metrics_from_sincos(
    pred: np.ndarray,
    target: np.ndarray,
    prefix: str,
) -> dict[str, float]:
    pred_angles = sincos_to_degrees(pred)
    true_angles = sincos_to_degrees(target)
    errors = circular_error_deg(pred_angles, true_angles)
    metrics = {
        f"{prefix}_angular_mae_deg": float(np.mean(errors)),
        f"{prefix}_angular_rmse_deg": float(np.sqrt(np.mean(errors**2))),
    }
    for index in range(errors.shape[1]):
        metrics[f"{prefix}_angular_mae_ap{index + 1}_deg"] = float(np.mean(errors[:, index]))
    return metrics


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
) -> tuple[OrientationRegressor, dict[str, float]]:
    set_reproducible_seed(seed)
    model = OrientationRegressor(train_x.shape[1], train_y.shape[1], hidden_dim)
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

    metrics = angular_metrics_from_sincos(train_pred, train_y, "train")
    metrics.update(angular_metrics_from_sincos(val_pred, val_y, "val"))
    metrics["best_val_loss"] = best_val
    return model, metrics


def save_model(
    model: OrientationRegressor,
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
        "target_angle_names": data.target_angle_names,
        "target_representation": "sin_cos_pairs",
        "target_description": "device orientation relative to each AP, not absolute ori",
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


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()}) if rows else []
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_trained_model(model_path: Path) -> tuple[OrientationRegressor, dict[str, object]]:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"]
    metadata = checkpoint["metadata"]
    hidden_dim = int(state_dict["network.0.weight"].shape[0])
    model = OrientationRegressor(
        input_dim=len(metadata["feature_names"]),
        output_dim=int(metadata["ap_count"]) * 2,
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
        target_angle_names=list(metadata["target_angle_names"]),
        rows=rows,
        devices=[],
    )


def predict_rows(
    model: OrientationRegressor,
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
) -> dict[str, float]:
    path.parent.mkdir(parents=True, exist_ok=True)
    pred_angles = sincos_to_degrees(predictions)
    has_test_targets = bool(rows) and has_targets(rows[0], data.target_angle_names)

    fieldnames = ["dataset", "scenario", "device", "split", "x", "y", "ori"]
    fieldnames += [f"pred_angle_ap{index}" for index in range(1, data.ap_count + 1)]
    fieldnames += [f"pred_sin_ap{index}" for index in range(1, data.ap_count + 1)]
    fieldnames += [f"pred_cos_ap{index}" for index in range(1, data.ap_count + 1)]
    if has_test_targets:
        fieldnames += [f"target_angle_ap{index}" for index in range(1, data.ap_count + 1)]
        fieldnames += [f"error_angle_ap{index}" for index in range(1, data.ap_count + 1)]

    all_errors: list[np.ndarray] = []
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row_index, (row, pred) in enumerate(zip(rows, predictions)):
            output: dict[str, object] = {
                "dataset": dataset,
                "scenario": scenario,
                "device": device,
                "split": split,
                "x": row["x"],
                "y": row["y"],
                "ori": row.get("ori", ""),
            }
            pairs = pred.reshape(-1, 2)
            for index in range(1, data.ap_count + 1):
                output[f"pred_angle_ap{index}"] = float(pred_angles[row_index, index - 1])
                output[f"pred_sin_ap{index}"] = float(pairs[index - 1, 0])
                output[f"pred_cos_ap{index}"] = float(pairs[index - 1, 1])

            if has_test_targets:
                target_angles = np.asarray(row_to_target_angles(row, data), dtype=np.float32)
                errors = circular_error_deg(pred_angles[row_index], target_angles)
                all_errors.append(errors)
                for index in range(1, data.ap_count + 1):
                    output[f"target_angle_ap{index}"] = float(target_angles[index - 1])
                    output[f"error_angle_ap{index}"] = float(errors[index - 1])
            writer.writerow(output)

    if not all_errors:
        return {}
    errors_array = np.vstack(all_errors)
    metrics = {
        "test_angular_mae_deg": float(np.mean(errors_array)),
        "test_angular_rmse_deg": float(np.sqrt(np.mean(errors_array**2))),
    }
    for index in range(errors_array.shape[1]):
        metrics[f"test_angular_mae_ap{index + 1}_deg"] = float(np.mean(errors_array[:, index]))
    return metrics


def train_scenario(data: ScenarioData, args: argparse.Namespace) -> dict[str, object]:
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
        "samples": len(data.rows),
        "train_samples": len(train_x),
        "val_samples": len(val_x),
        "train_points": len(train_points),
        "val_points": len(val_points),
        "model_path": str(model_path),
        "seed": args.seed,
    }
    result.update(metrics)
    return result


def test_file(test_path: Path, args: argparse.Namespace) -> dict[str, object]:
    dataset, scenario, device = test_path.parts[-4:-1]
    split = test_path.stem
    model_path = args.models_dir / dataset / scenario / "model.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model for {dataset}/{scenario}: {model_path}")

    model, metadata = load_trained_model(model_path)
    rows = read_csv_rows(test_path)
    data = scenario_from_metadata(metadata, rows)
    rows = [row for row in rows if has_targets(row, data.target_angle_names)]
    predictions = predict_rows(model, data, rows, metadata)
    predictions_path = (
        args.out_dir
        / "predictions"
        / dataset
        / scenario
        / device
        / f"{split}_predictions.csv"
    )
    metrics = write_predictions(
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
        "samples": len(rows),
        "predictions_path": str(predictions_path),
        "model_path": str(model_path),
    }
    result.update(metrics)
    return result


def aggregate_test_metrics(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["dataset"]), str(row["scenario"]))].append(row)

    output: list[dict[str, object]] = []
    for (dataset, scenario), group in sorted(grouped.items()):
        total_samples = sum(int(row["samples"]) for row in group)
        summary: dict[str, object] = {
            "dataset": dataset,
            "scenario": scenario,
            "samples": total_samples,
            "files": len(group),
        }
        metric_names = sorted(
            key for row in group for key in row.keys() if key.startswith("test_angular_")
        )
        for name in metric_names:
            numerator = sum(float(row[name]) * int(row["samples"]) for row in group if name in row)
            denominator = sum(int(row["samples"]) for row in group if name in row)
            if denominator:
                summary[name] = numerator / denominator
        output.append(summary)
    return output


ORIENTATION_CLASS_LABELS = ["Facing", "Side", "Back"]


def classify_orientation(angle_deg: float) -> str:
    angle = angle_deg % 360.0
    if 0.0 <= angle <= 60.0 or 300.0 <= angle < 360.0:
        return "Facing"
    if 120.0 <= angle <= 240.0:
        return "Back"
    return "Side"


def orientation_value_columns(fieldnames: Iterable[str], prefix: str) -> list[str]:
    fields = set(fieldnames)
    columns: list[str] = []
    index = 1
    while f"{prefix}{index}" in fields:
        columns.append(f"{prefix}{index}")
        index += 1
    return columns


def orientation_confusion_counts_for_file(path: Path) -> tuple[dict[tuple[str, str], int], int]:
    counts: dict[tuple[str, str], int] = defaultdict(int)
    total = 0
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames or []
        pred_columns = orientation_value_columns(fieldnames, "pred_angle_ap")
        target_columns = orientation_value_columns(fieldnames, "target_angle_ap")
        if not pred_columns or len(pred_columns) != len(target_columns):
            return counts, total

        for row in reader:
            for pred_column, target_column in zip(pred_columns, target_columns):
                actual = classify_orientation(float(row[target_column]))
                predicted = classify_orientation(float(row[pred_column]))
                counts[(actual, predicted)] += 1
                total += 1
    return counts, total


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def orientation_classification_metrics(
    counts: dict[tuple[str, str], int],
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    per_class: dict[str, dict[str, float]] = {}
    present_metrics: list[dict[str, float]] = []
    weighted_f1_sum = 0.0
    total_support = 0

    for label in ORIENTATION_CLASS_LABELS:
        tp = counts[(label, label)]
        support = sum(counts[(label, predicted)] for predicted in ORIENTATION_CLASS_LABELS)
        predicted_total = sum(counts[(actual, label)] for actual in ORIENTATION_CLASS_LABELS)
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
            weighted_f1_sum += f1 * support
            total_support += support

    aggregate = {
        "macro_f1": safe_divide(sum(item["f1"] for item in present_metrics), len(present_metrics)),
        "weighted_f1": safe_divide(weighted_f1_sum, total_support),
    }
    return per_class, aggregate


def write_orientation_confusion_matrix(
    path: Path,
    dataset: str,
    scenario: str,
    counts: dict[tuple[str, str], int],
    total: int,
) -> dict[str, object]:
    correct = sum(counts[(label, label)] for label in ORIENTATION_CLASS_LABELS)
    accuracy = safe_divide(correct, total)
    per_class, aggregate_metrics = orientation_classification_metrics(counts)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["actual\\predicted", *ORIENTATION_CLASS_LABELS, "total"])
        for actual in ORIENTATION_CLASS_LABELS:
            row_counts = [counts[(actual, predicted)] for predicted in ORIENTATION_CLASS_LABELS]
            writer.writerow([actual, *row_counts, sum(row_counts)])
        writer.writerow(
            [
                "total",
                *[sum(counts[(actual, predicted)] for actual in ORIENTATION_CLASS_LABELS) for predicted in ORIENTATION_CLASS_LABELS],
                total,
            ]
        )
        writer.writerow(["accuracy", accuracy])
        writer.writerow([])
        writer.writerow(["class", "precision", "recall", "f1", "support"])
        for label in ORIENTATION_CLASS_LABELS:
            metrics = per_class[label]
            writer.writerow([label, metrics["precision"], metrics["recall"], metrics["f1"], metrics["support"]])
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
    for actual in ORIENTATION_CLASS_LABELS:
        for predicted in ORIENTATION_CLASS_LABELS:
            summary[f"actual_{actual}_pred_{predicted}"] = counts[(actual, predicted)]
    for label in ORIENTATION_CLASS_LABELS:
        metrics = per_class[label]
        metric_prefix = label.lower()
        summary[f"{metric_prefix}_precision"] = metrics["precision"]
        summary[f"{metric_prefix}_recall"] = metrics["recall"]
        summary[f"{metric_prefix}_f1"] = metrics["f1"]
        summary[f"{metric_prefix}_support"] = metrics["support"]
    summary.update(aggregate_metrics)
    return summary


def read_orientation_confusion_matrix(path: Path) -> tuple[list[str], np.ndarray, float]:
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


def plot_orientation_confusion_matrix(
    matrix_path: Path,
    figure_path: Path,
    dataset: str,
    scenario: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels, matrix, accuracy = read_orientation_confusion_matrix(matrix_path)
    row_totals = matrix.sum(axis=1, keepdims=True)
    percentages = np.divide(
        matrix,
        row_totals,
        out=np.zeros(matrix.shape, dtype=float),
        where=row_totals != 0,
    )

    fig, ax = plt.subplots(figsize=(5.6, 5.2), dpi=160)
    image = ax.imshow(percentages, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Row percentage")

    ax.set_title(f"{dataset}/{scenario} orientation classes\nAccuracy: {accuracy:.3f}", pad=12)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_xticks(np.arange(len(labels)), labels=labels)
    ax.set_yticks(np.arange(len(labels)), labels=labels)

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
                fontsize=9,
            )

    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    fig.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path)
    plt.close(fig)


def build_orientation_confusions(args: argparse.Namespace) -> list[dict[str, object]]:
    prediction_root = args.out_dir / "predictions"
    grouped_paths: dict[tuple[str, str], list[Path]] = defaultdict(list)
    for path in sorted(prediction_root.glob("*/*/*/*_predictions.csv")):
        dataset, scenario, _device = path.parts[-4:-1]
        if args.scenario and scenario != args.scenario:
            continue
        grouped_paths[(dataset, scenario)].append(path)

    summaries: list[dict[str, object]] = []
    for (dataset, scenario), paths in sorted(grouped_paths.items()):
        counts: dict[tuple[str, str], int] = defaultdict(int)
        total = 0
        for path in paths:
            file_counts, file_total = orientation_confusion_counts_for_file(path)
            total += file_total
            for key, value in file_counts.items():
                counts[key] += value

        matrix_path = args.out_dir / "orientation_confusion_matrices" / dataset / f"{scenario}_confusion.csv"
        figure_path = args.figures_dir / "orientation_confusion_matrices" / dataset / f"{scenario}_confusion.png"
        summary = write_orientation_confusion_matrix(matrix_path, dataset, scenario, counts, total)
        plot_orientation_confusion_matrix(matrix_path, figure_path, dataset, scenario)
        summary["figure_path"] = str(figure_path)
        summary["files"] = len(paths)
        summaries.append(summary)
    return summaries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train/test UVIndoorLoc AP-relative orientation regressors."
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train models. This is the default when neither --train nor --test is set.",
    )
    parser.add_argument("--test", action="store_true", help="Run trained models on test splits, then build orientation class confusion matrices and figures.")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--scenario", choices=sorted(ACTIVE_SCENARIOS), help="Optional scenario filter")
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
    for key, paths in sorted(grouped.items(), key=lambda item: item[0].scenario):
        if args.scenario and key.scenario != args.scenario:
            continue
        data = load_scenario(key, paths)
        result = train_scenario(data, args)
        metric_rows.append(result)
        print(
            f"Trained {key.dataset}/{key.scenario}: "
            f"val angular MAE {result['val_angular_mae_deg']:.2f} deg"
        )
    write_csv(args.out_dir / "metrics.csv", metric_rows)


def run_test(args: argparse.Namespace) -> None:
    grouped = discover_test_files(args.data_dir)
    result_rows: list[dict[str, object]] = []
    for key, paths in sorted(grouped.items(), key=lambda item: item[0].scenario):
        if args.scenario and key.scenario != args.scenario:
            continue
        for path in sorted(paths):
            result = test_file(path, args)
            result_rows.append(result)
            print(
                f"Tested {result['dataset']}/{result['scenario']}/"
                f"{result['device']}/{result['split']}: "
                f"angular MAE {result.get('test_angular_mae_deg', float('nan')):.2f} deg"
            )
    write_csv(args.out_dir / "test_metrics_by_file.csv", result_rows)
    write_csv(args.out_dir / "test_metrics.csv", aggregate_test_metrics(result_rows))
    confusion_rows = build_orientation_confusions(args)
    write_csv(args.out_dir / "orientation_confusion_summary.csv", confusion_rows)


def main() -> None:
    args = parse_args()
    if not args.train and not args.test:
        args.train = True
    set_reproducible_seed(args.seed)
    if args.train:
        run_train(args)
    if args.test:
        run_test(args)


if __name__ == "__main__":
    main()
