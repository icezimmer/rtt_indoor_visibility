#!/usr/bin/env python3
"""Train and test neural positioning regressors for processed datasets.

The script trains one small MLP per dataset/scenario, optionally per device for
UVIndoorLoc, and compares feature variants without visibility and with
different LoS/NLoS visibility encodings.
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
DEFAULT_OUT_DIR = Path("out/positioning")
DEFAULT_MODELS_DIR = Path("models/positioning")
DEFAULT_VISIBILITY_PREDICTIONS_DIR = Path("out/visibility_regressor/predictions")
DEFAULT_SEED = 123
DEFAULT_HIDDEN_DIMS = [64, 128, 64]
# Per-AP class probabilities of the visibility classifier. They exist only as
# estimates, so this variant always reads them from prediction files.
PROBABILITY_VARIANT = "visibility_probabilities"
MISSING_RTT = -1000.0
MISSING_RSSI = -200.0
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_OUT_DIR / ".matplotlib"))


@dataclass(frozen=True)
class ModelKey:
    dataset: str
    scenario: str
    target_mode: str
    device_group: str
    variant: str


@dataclass
class ScenarioData:
    key: ModelKey
    ap_count: int
    feature_names: list[str]
    target_names: list[str]
    rows: list[dict[str, str]]
    devices: list[str]
    include_visibility: bool
    visibility_scale: float


class PositioningRegressor(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous_dim = input_dim
        for index, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(previous_dim, hidden_dim))
            layers.append(nn.ReLU())
            if index < len(hidden_dims) - 1:
                layers.append(nn.Dropout(0.10))
            previous_dim = hidden_dim
        layers.append(nn.Linear(previous_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def numbered_columns(prefix: str, count: int) -> list[str]:
    return [f"{prefix}{index}" for index in range(1, count + 1)]


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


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


def parse_float(value: str) -> float:
    if value == "":
        return math.nan
    return float(value)


def valid_distance(value: float) -> bool:
    return math.isfinite(value) and value != MISSING_RTT


def visibility_scale_for_dataset(dataset: str) -> float:
    return 2.0 if dataset == "uvindoorloc" else 1.0


def visibility_class_labels(dataset: str) -> list[str]:
    """Visibility classifier labels, in its output order."""
    if dataset == "uvindoorloc":
        return ["LoS", "Partial_NLoS", "Full_NLoS"]
    return ["LoS", "NLoS"]


def probability_columns(dataset: str, ap_count: int) -> list[str]:
    """Classifier probability columns, named as in its prediction files."""
    return [
        f"prob_{ap}_{label}"
        for ap in range(1, ap_count + 1)
        for label in visibility_class_labels(dataset)
    ]


def encode_visibility(value: float, variant: str, visibility_scale: float) -> float:
    """Encode a raw visibility label for the selected positioning variant."""
    if math.isnan(value):
        return 0.0
    normalized = value / visibility_scale
    if variant == "with_visibility":
        return normalized
    if variant == "visibility_full_nlos":
        return 1.0 if normalized >= 1.0 else 0.0
    if variant == "visibility_any_nlos":
        return 1.0 if normalized > 0.0 else 0.0
    raise ValueError(f"Unsupported visibility variant: {variant}")


def target_mode_from_names(target_names: list[str]) -> str:
    return "xyz" if "z" in target_names else "xy"


def target_mode_from_include_z(include_z: bool) -> str:
    return "xyz" if include_z else "xy"


def parse_hidden_dims(text: str) -> list[int]:
    try:
        dims = [int(item.strip()) for item in text.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Hidden dimensions must be comma-separated integers") from exc
    if not dims or any(dim <= 0 for dim in dims):
        raise argparse.ArgumentTypeError("Hidden dimensions must be positive integers")
    return dims


def discover_train_groups(
    data_dir: Path,
    uv_device_mode: str,
) -> dict[tuple[str, str, str], list[Path]]:
    grouped: dict[tuple[str, str, str], list[Path]] = defaultdict(list)
    for path in sorted(data_dir.glob("*/*/*/train.csv")):
        dataset, scenario, device = path.parts[-4:-1]
        device_group = device if dataset == "uvindoorloc" and uv_device_mode == "per-device" else "all"
        grouped[(dataset, scenario, device_group)].append(path)
    return dict(grouped)


def discover_test_files(data_dir: Path) -> list[Path]:
    return sorted(data_dir.glob("*/*/*/test*.csv"))


def load_scenario(
    dataset: str,
    scenario: str,
    device_group: str,
    variant: str,
    paths: list[Path],
    include_z: bool,
) -> ScenarioData:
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
        raise ValueError(f"No rows found for {dataset}/{scenario}/{device_group}")

    ap_count = detect_ap_count(first_fieldnames)
    feature_names: list[str] = []
    for prefix in ("d", "rssi", "std", "n"):
        columns = numbered_columns(prefix, ap_count)
        if all(column in first_fieldnames for column in columns):
            feature_names.extend(columns)
    feature_names.extend(numbered_columns("mask", ap_count))

    include_visibility = variant != "without_visibility"
    nlos_columns = numbered_columns("nlos", ap_count)
    if variant == PROBABILITY_VARIANT:
        feature_names.extend(probability_columns(dataset, ap_count))
    elif include_visibility:
        missing = [column for column in nlos_columns if column not in first_fieldnames]
        if missing:
            raise ValueError(
                f"{dataset}/{scenario}/{device_group} cannot use visibility; missing "
                + ", ".join(missing)
            )
        feature_names.extend(nlos_columns)

    target_names = ["x", "y"]
    if include_z:
        if "z" not in first_fieldnames:
            raise ValueError(f"{dataset}/{scenario}/{device_group} is missing z target")
        target_names.append("z")

    return ScenarioData(
        key=ModelKey(dataset, scenario, target_mode_from_names(target_names), device_group, variant),
        ap_count=ap_count,
        feature_names=feature_names,
        target_names=target_names,
        rows=rows,
        devices=sorted(set(devices)),
        include_visibility=include_visibility,
        visibility_scale=visibility_scale_for_dataset(dataset),
    )


def row_to_features(row: dict[str, str], data: ScenarioData) -> list[float]:
    values: dict[str, float] = {}
    for index in range(1, data.ap_count + 1):
        distance = parse_float(row[f"d{index}"])
        values[f"mask{index}"] = 1.0 if valid_distance(distance) else 0.0

    for name in data.feature_names:
        if name.startswith("mask"):
            continue
        value = parse_float(row.get(name, ""))
        if name.startswith("nlos"):
            value = encode_visibility(value, data.key.variant, data.visibility_scale)
        elif math.isnan(value):
            if name.startswith("d"):
                value = MISSING_RTT
            elif name.startswith("rssi"):
                value = MISSING_RSSI
            else:
                value = 0.0
        values[name] = value

    return [values[name] for name in data.feature_names]


def row_to_targets(row: dict[str, str], data: ScenarioData) -> list[float]:
    return [parse_float(row[name]) for name in data.target_names]


def predicted_visibility_path(
    predictions_dir: Path,
    dataset: str,
    scenario: str,
    device: str,
    split: str,
) -> Path:
    return predictions_dir / dataset / scenario / device / f"{split}_predictions.csv"


def read_predicted_visibility_values(path: Path, value_columns: list[str]) -> list[list[float]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing predicted visibility file: {path}. "
            "Run visibility_regressor.py --test first, or use "
            "--visibility-source ground_truth for an oracle comparison."
        )

    predictions: list[list[float]] = []
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames or []
        missing = [column for column in value_columns if column not in fieldnames]
        if missing:
            raise ValueError(f"{path} is missing predicted visibility columns: {', '.join(missing)}")
        for row in reader:
            predictions.append([parse_float(row[column]) for column in value_columns])
    return predictions


def discretize_predicted_visibility(dataset: str, value: float) -> float:
    if dataset == "uvindoorloc":
        if value < 0.35:
            return 0.0
        if value > 0.65:
            return 1.0
        return 0.5
    return 0.0 if value < 0.5 else 1.0


def rows_with_predicted_visibility(
    rows: list[dict[str, str]],
    data: ScenarioData,
    visibility_predictions_dir: Path,
    dataset: str,
    scenario: str,
    device: str,
    split: str,
    discretize: bool,
) -> list[dict[str, str]]:
    path = predicted_visibility_path(visibility_predictions_dir, dataset, scenario, device, split)
    if data.key.variant == PROBABILITY_VARIANT:
        value_columns = probability_columns(dataset, data.ap_count)
    else:
        value_columns = numbered_columns("v", data.ap_count)
    predictions = read_predicted_visibility_values(path, value_columns)
    if len(predictions) != len(rows):
        raise ValueError(
            f"Predicted visibility row count mismatch for {path}: "
            f"{len(predictions)} predictions vs {len(rows)} positioning rows"
        )

    updated_rows: list[dict[str, str]] = []
    for row, predicted_values in zip(rows, predictions):
        updated = dict(row)
        if data.key.variant == PROBABILITY_VARIANT:
            for column, value in zip(value_columns, predicted_values):
                updated[column] = str(value)
        else:
            for index, value in enumerate(predicted_values, start=1):
                if discretize:
                    value = discretize_predicted_visibility(dataset, value)
                updated[f"nlos{index}"] = str(value * data.visibility_scale)
        updated_rows.append(updated)
    return updated_rows


def with_training_predicted_visibility(
    data: ScenarioData,
    visibility_predictions_dir: Path,
) -> ScenarioData:
    """Replace training visibility with the per-device ``train`` estimates,
    which must be out-of-fold so that their error matches test time."""
    rows_by_device: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in data.rows:
        rows_by_device[row["_device"]].append(row)
    rows: list[dict[str, str]] = []
    for device, device_rows in rows_by_device.items():
        rows.extend(
            rows_with_predicted_visibility(
                rows=device_rows,
                data=data,
                visibility_predictions_dir=visibility_predictions_dir,
                dataset=data.key.dataset,
                scenario=data.key.scenario,
                device=device,
                split="train",
                discretize=False,
            )
        )
    data.rows = rows
    return data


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
    train_x: np.ndarray,
    val_x: np.ndarray,
    feature_names: list[str],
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


def coordinate_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    prefix: str,
    target_names: list[str],
) -> dict[str, float]:
    diff = pred - target
    squared = diff**2
    distances = np.sqrt(np.sum(squared, axis=1))
    metrics = {
        f"{prefix}_mae": float(np.mean(np.abs(diff))),
        f"{prefix}_rmse": float(np.sqrt(np.mean(squared))),
        f"{prefix}_position_error_mean": float(np.mean(distances)),
        f"{prefix}_position_error_median": float(np.median(distances)),
        f"{prefix}_position_error_rmse": float(np.sqrt(np.mean(distances**2))),
        f"{prefix}_position_error_p95": float(np.percentile(distances, 95)),
    }
    if pred.shape[1] >= 2:
        errors_2d = np.sqrt(np.sum(squared[:, :2], axis=1))
        metrics[f"{prefix}_2d_error_mean"] = float(np.mean(errors_2d))
        metrics[f"{prefix}_2d_error_median"] = float(np.median(errors_2d))
        metrics[f"{prefix}_2d_error_rmse"] = float(np.sqrt(np.mean(errors_2d**2)))
        metrics[f"{prefix}_2d_error_p95"] = float(np.percentile(errors_2d, 95))
    for index, name in enumerate(target_names):
        metrics[f"{prefix}_mae_{name}"] = float(np.mean(np.abs(diff[:, index])))
        metrics[f"{prefix}_rmse_{name}"] = float(np.sqrt(np.mean(squared[:, index])))
    return metrics


def train_model(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    target_names: list[str],
    hidden_dims: list[int],
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> tuple[PositioningRegressor, dict[str, float]]:
    set_reproducible_seed(seed)
    model = PositioningRegressor(train_x.shape[1], train_y.shape[1], hidden_dims)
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

    metrics = coordinate_metrics(train_pred, train_y, "train", target_names)
    metrics.update(coordinate_metrics(val_pred, val_y, "val", target_names))
    metrics["best_val_loss"] = best_val
    return model, metrics


def model_path_for(models_dir: Path, key: ModelKey) -> Path:
    return (
        models_dir
        / key.variant
        / key.dataset
        / key.scenario
        / key.target_mode
        / key.device_group
        / "model.pt"
    )


def save_model(
    model: PositioningRegressor,
    data: ScenarioData,
    mean: np.ndarray,
    std: np.ndarray,
    missing_fill: np.ndarray,
    train_points: set[tuple[float, float]],
    val_points: set[tuple[float, float]],
    metrics: dict[str, float],
    models_dir: Path,
    seed: int,
    train_visibility_source: str,
) -> Path:
    model_path = model_path_for(models_dir, data.key)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "dataset": data.key.dataset,
        "scenario": data.key.scenario,
        "target_mode": data.key.target_mode,
        "device_group": data.key.device_group,
        "variant": data.key.variant,
        "devices": data.devices,
        "ap_count": data.ap_count,
        "feature_names": data.feature_names,
        "target_names": data.target_names,
        "hidden_dims": [module.out_features for module in model.network if isinstance(module, nn.Linear)][:-1],
        "include_visibility": data.include_visibility,
        "visibility_scale": data.visibility_scale,
        "train_visibility_source": train_visibility_source,
        "normalization_mean": mean.tolist(),
        "normalization_std": std.tolist(),
        "normalization_missing_fill": missing_fill.tolist(),
        "train_points": sorted(train_points),
        "val_points": sorted(val_points),
        "metrics": metrics,
        "seed": seed,
    }
    torch.save({"state_dict": model.state_dict(), "metadata": metadata}, model_path)
    with (model_path.parent / "metadata.json").open("w") as file:
        json.dump(metadata, file, indent=2)
    return model_path


def append_metrics_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_rows: list[dict[str, object]] = []
    if path.exists():
        with path.open(newline="") as file:
            existing_rows.extend(csv.DictReader(file))

    all_rows = existing_rows + rows
    identity = ["dataset", "scenario", "target_mode", "device_group", "variant"]
    if any("split" in row for row in all_rows):
        identity.extend(["device", "split"])

    merged: dict[tuple[str, ...], dict[str, object]] = {}
    for row in all_rows:
        key = tuple(str(row.get(name, "")) for name in identity)
        merged[key] = row

    merged_rows = list(merged.values())
    fieldnames = sorted({key for row in merged_rows for key in row.keys()})
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(merged_rows)


def load_trained_model(model_path: Path) -> tuple[PositioningRegressor, dict[str, object]]:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"]
    metadata = checkpoint["metadata"]
    hidden_dims = metadata.get("hidden_dims")
    if hidden_dims is None:
        hidden_dim = int(state_dict["network.0.weight"].shape[0])
        hidden_dims = [hidden_dim, hidden_dim]
    model = PositioningRegressor(
        input_dim=len(metadata["feature_names"]),
        output_dim=len(metadata["target_names"]),
        hidden_dims=[int(dim) for dim in hidden_dims],
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model, metadata


def scenario_from_metadata(metadata: dict[str, object], rows: list[dict[str, str]]) -> ScenarioData:
    return ScenarioData(
        key=ModelKey(
            str(metadata["dataset"]),
            str(metadata["scenario"]),
            str(metadata.get("target_mode", target_mode_from_names(list(metadata["target_names"])))),
            str(metadata["device_group"]),
            str(metadata["variant"]),
        ),
        ap_count=int(metadata["ap_count"]),
        feature_names=list(metadata["feature_names"]),
        target_names=list(metadata["target_names"]),
        rows=rows,
        devices=list(metadata.get("devices", [])),
        include_visibility=bool(metadata["include_visibility"]),
        visibility_scale=float(metadata["visibility_scale"]),
    )


def predict_rows(
    model: PositioningRegressor,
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


def has_targets(rows: list[dict[str, str]], target_names: list[str]) -> bool:
    return bool(rows) and all(name in rows[0] and rows[0][name] != "" for name in target_names)


def write_predictions(
    path: Path,
    rows: list[dict[str, str]],
    predictions: np.ndarray,
    data: ScenarioData,
    dataset: str,
    scenario: str,
    device: str,
    split: str,
    visibility_source: str,
) -> dict[str, float]:
    path.parent.mkdir(parents=True, exist_ok=True)
    include_targets = has_targets(rows, data.target_names)
    fieldnames = [
        "dataset",
        "scenario",
        "device",
        "split",
        "variant",
        "target_mode",
        "device_group",
        "visibility_source",
    ]
    fieldnames += [f"pred_{name}" for name in data.target_names]
    if include_targets:
        fieldnames += data.target_names + ["error_2d"]
        if len(data.target_names) == 3:
            fieldnames.append("error_3d")

    targets = np.asarray([row_to_targets(row, data) for row in rows], dtype=np.float32) if include_targets else None

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row_index, (row, pred) in enumerate(zip(rows, predictions)):
            output: dict[str, object] = {
                "dataset": dataset,
                "scenario": scenario,
                "device": device,
                "split": split,
                "variant": data.key.variant,
                "target_mode": data.key.target_mode,
                "device_group": data.key.device_group,
                "visibility_source": visibility_source,
            }
            for name, value in zip(data.target_names, pred):
                output[f"pred_{name}"] = float(value)
            if targets is not None:
                target = targets[row_index]
                for name, value in zip(data.target_names, target):
                    output[name] = float(value)
                output["error_2d"] = float(np.linalg.norm(pred[:2] - target[:2]))
                if len(data.target_names) == 3:
                    output["error_3d"] = float(np.linalg.norm(pred - target))
            writer.writerow(output)

    if targets is None:
        return {}
    return coordinate_metrics(predictions, targets, "test", data.target_names)


def variant_names(selection: str) -> list[str]:
    if selection == "both":
        return ["without_visibility", "with_visibility"]
    return [selection]


def train_scenario(data: ScenarioData, args: argparse.Namespace) -> dict[str, object]:
    train_visibility_source = "none"
    if data.include_visibility:
        train_visibility_source = args.train_visibility_source
        if args.train_visibility_source == "predicted":
            data = with_training_predicted_visibility(data, args.visibility_predictions_dir)
        elif data.key.variant == PROBABILITY_VARIANT:
            raise SystemExit(
                f"{PROBABILITY_VARIANT} has no ground-truth values; "
                "use --train-visibility-source predicted"
            )
    train_points, val_points = split_points_by_grid(
        data.rows,
        val_fraction=args.val_fraction,
        grid_bins=args.grid_bins,
        seed=args.seed,
    )
    train_x, train_y, val_x, val_y = build_arrays(data, train_points, val_points)
    train_x, val_x, mean, std, missing_fill = standardize(
        train_x,
        val_x,
        data.feature_names,
    )
    model, metrics = train_model(
        train_x=train_x,
        train_y=train_y,
        val_x=val_x,
        val_y=val_y,
        target_names=data.target_names,
        hidden_dims=args.hidden_dims,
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
        train_visibility_source=train_visibility_source,
    )

    result: dict[str, object] = {
        "dataset": data.key.dataset,
        "scenario": data.key.scenario,
        "target_mode": data.key.target_mode,
        "device_group": data.key.device_group,
        "variant": data.key.variant,
        "train_visibility_source": train_visibility_source,
        "devices": ",".join(data.devices),
        "ap_count": data.ap_count,
        "targets": ",".join(data.target_names),
        "features": ",".join(data.feature_names),
        "hidden_dims": ",".join(str(dim) for dim in args.hidden_dims),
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


def test_file_for_variant(
    test_path: Path,
    variant: str,
    args: argparse.Namespace,
) -> dict[str, object] | None:
    dataset, scenario, device = test_path.parts[-4:-1]
    split = test_path.stem
    target_mode = target_mode_from_include_z(args.include_z)
    device_groups = [device, "all"] if dataset == "uvindoorloc" and args.uv_device_mode == "per-device" else ["all"]
    model_path = None
    for device_group in device_groups:
        candidate = model_path_for(
            args.models_dir,
            ModelKey(dataset, scenario, target_mode, device_group, variant),
        )
        if candidate.exists():
            model_path = candidate
            break
    if model_path is None:
        return None

    model, metadata = load_trained_model(model_path)
    rows = read_csv_rows(test_path)
    data = scenario_from_metadata(metadata, rows)
    visibility_source = "none"
    if data.include_visibility:
        visibility_source = args.visibility_source
        if variant == PROBABILITY_VARIANT and args.visibility_source != "predicted":
            raise SystemExit(
                f"{PROBABILITY_VARIANT} has no ground-truth values; "
                "use --visibility-source predicted"
            )
        if args.visibility_source == "predicted":
            if args.discretize_predicted_visibility and variant != PROBABILITY_VARIANT:
                visibility_source = "predicted_discretized"
            rows = rows_with_predicted_visibility(
                rows=rows,
                data=data,
                visibility_predictions_dir=args.visibility_predictions_dir,
                dataset=dataset,
                scenario=scenario,
                device=device,
                split=split,
                discretize=args.discretize_predicted_visibility,
            )
    predictions = predict_rows(model, data, rows, metadata)

    predictions_path = (
        args.out_dir
        / "predictions"
        / variant
        / dataset
        / scenario
        / data.key.target_mode
        / data.key.device_group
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
        visibility_source=visibility_source,
    )

    result: dict[str, object] = {
        "dataset": dataset,
        "scenario": scenario,
        "device": device,
        "split": split,
        "target_mode": data.key.target_mode,
        "device_group": data.key.device_group,
        "variant": variant,
        "visibility_source": visibility_source,
        "rows": len(rows),
        "predictions_path": str(predictions_path),
        "model_path": str(model_path),
    }
    result.update(metrics)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train/test neural positioning regressors by dataset and scenario."
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train models. This is the default when neither --train nor --test is set.",
    )
    parser.add_argument("--test", action="store_true", help="Run trained models on test splits.")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument(
        "--visibility-predictions-dir",
        type=Path,
        default=DEFAULT_VISIBILITY_PREDICTIONS_DIR,
        help=(
            "Directory with visibility prediction CSVs (<split>_predictions.csv) used by "
            "visibility variants with a predicted visibility source: regressor v* columns, "
            f"or classifier prob_* columns for {PROBABILITY_VARIANT}."
        ),
    )
    parser.add_argument(
        "--train-visibility-source",
        choices=["ground_truth", "predicted"],
        default="ground_truth",
        help=(
            "Visibility values used by visibility variants during training. "
            "predicted reads train_predictions.csv from --visibility-predictions-dir; "
            "use out-of-fold estimates so that their error matches test time."
        ),
    )
    parser.add_argument(
        "--visibility-source",
        choices=["predicted", "ground_truth"],
        default="predicted",
        help=(
            "Visibility values used by visibility variants during test. "
            "Default: predicted from visibility_regressor outputs. "
            "Use ground_truth only for oracle comparisons."
        ),
    )
    parser.add_argument(
        "--discretize-predicted-visibility",
        action="store_true",
        help=(
            "Discretize predicted visibility before positioning: Feng uses 0/1 "
            "with threshold 0.5; UVIndoorLoc uses 0/0.5/1 with thresholds 0.35/0.65."
        ),
    )
    parser.add_argument("--dataset", help="Optional dataset filter, e.g. uvindoorloc")
    parser.add_argument("--scenario", help="Optional scenario filter, e.g. s01")
    parser.add_argument(
        "--variant",
        choices=[
            "both",
            "without_visibility",
            "with_visibility",
            "visibility_full_nlos",
            "visibility_any_nlos",
            PROBABILITY_VARIANT,
        ],
        default="both",
        help=(
            "Feature variant to train/test. with_visibility keeps the ternary "
            "UVIndoorLoc encoding; visibility_full_nlos maps LoS/Partial to 0; "
            "visibility_any_nlos maps Partial/Full NLoS to 1; "
            f"{PROBABILITY_VARIANT} uses the visibility classifier probabilities "
            "(predicted sources only). Default: both."
        ),
    )
    parser.add_argument(
        "--uv-device-mode",
        choices=["combined", "per-device"],
        default="combined",
        help="For UVIndoorLoc, train one model with all devices or one model per device.",
    )
    parser.add_argument("--include-z", action="store_true", help="Predict z in addition to x,y.")
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument("--grid-bins", type=int)
    parser.add_argument(
        "--hidden-dims",
        type=parse_hidden_dims,
        default=DEFAULT_HIDDEN_DIMS,
        help="Comma-separated hidden layer sizes. Default: 64,128,64.",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        help="Compatibility shortcut for a single hidden layer size.",
    )
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed used for split and training reproducibility. Default: {DEFAULT_SEED}.",
    )
    args = parser.parse_args()
    if args.hidden_dim is not None:
        args.hidden_dims = [args.hidden_dim]
    return args


def run_train(args: argparse.Namespace) -> None:
    grouped = discover_train_groups(args.data_dir, args.uv_device_mode)
    metric_rows: list[dict[str, object]] = []

    for (dataset, scenario, device_group), paths in sorted(grouped.items()):
        if args.dataset and dataset != args.dataset:
            continue
        if args.scenario and scenario != args.scenario:
            continue

        for variant in variant_names(args.variant):
            data = load_scenario(
                dataset=dataset,
                scenario=scenario,
                device_group=device_group,
                variant=variant,
                paths=paths,
                include_z=args.include_z,
            )
            result = train_scenario(data, args)
            metric_rows.append(result)
            print(
                f"{dataset}/{scenario}/{device_group}/{variant}: "
                f"val_error={result['val_position_error_mean']:.4f}, "
                f"val_rmse={result['val_position_error_rmse']:.4f}, "
                f"model={result['model_path']}"
            )

    if not metric_rows:
        raise SystemExit("No scenarios matched the requested filters")

    metrics_path = args.out_dir / "metrics.csv"
    append_metrics_csv(metrics_path, metric_rows)
    print(f"Wrote metrics to {metrics_path}")


def run_test(args: argparse.Namespace) -> None:
    metric_rows: list[dict[str, object]] = []

    for test_path in discover_test_files(args.data_dir):
        dataset, scenario, _device = test_path.parts[-4:-1]
        if args.dataset and dataset != args.dataset:
            continue
        if args.scenario and scenario != args.scenario:
            continue

        for variant in variant_names(args.variant):
            result = test_file_for_variant(test_path, variant, args)
            if result is None:
                continue
            metric_rows.append(result)
            metric_text = ""
            if "test_position_error_mean" in result:
                metric_text = (
                    f", test_error={result['test_position_error_mean']:.4f}, "
                    f"test_rmse={result['test_position_error_rmse']:.4f}"
                )
            print(
                f"{result['dataset']}/{result['scenario']}/{result['device']}/"
                f"{result['split']}/{variant}: predictions={result['predictions_path']}"
                f"{metric_text}"
            )

    if not metric_rows:
        raise SystemExit("No test splits matched the requested filters/models")

    metrics_path = args.out_dir / "test_metrics.csv"
    append_metrics_csv(metrics_path, metric_rows)
    print(f"Wrote test metrics to {metrics_path}")


def main() -> None:
    args = parse_args()
    set_reproducible_seed(args.seed)

    if not args.train and not args.test:
        args.train = True

    if args.train:
        run_train(args)
    if args.test:
        run_test(args)


if __name__ == "__main__":
    main()
