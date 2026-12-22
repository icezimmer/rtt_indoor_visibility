from __future__ import annotations

import re

import numpy as np


_AP_FEATURE = re.compile(r"^(d|rssi|std|n)(\d+)$")


def rows_with_valid_ap(x: np.ndarray, feature_names: list[str]) -> np.ndarray:
    mask_indices = [
        index for index, name in enumerate(feature_names) if name.startswith("mask")
    ]
    if not mask_indices:
        raise ValueError("No mask columns found")
    return np.any(x[:, mask_indices] > 0.5, axis=1)


def apply_standardization(
    x: np.ndarray,
    feature_names: list[str],
    mean: np.ndarray,
    std: np.ndarray,
    missing_fill: np.ndarray | None = None,
) -> np.ndarray:
    standardized = (x - mean) / std
    if missing_fill is None:
        return standardized

    for index, name in enumerate(feature_names):
        match = _AP_FEATURE.fullmatch(name)
        if match is None:
            continue
        mask_index = feature_names.index(f"mask{match.group(2)}")
        standardized[x[:, mask_index] <= 0.5, index] = missing_fill[index]
    return standardized


def masked_standardize(
    train_x: np.ndarray,
    val_x: np.ndarray,
    feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if train_x.shape[1] != len(feature_names):
        raise ValueError(
            f"Feature count mismatch: array has {train_x.shape[1]} columns "
            f"but {len(feature_names)} names were provided"
        )

    mean = np.zeros(train_x.shape[1], dtype=np.float32)
    std = np.ones(train_x.shape[1], dtype=np.float32)
    missing_fill = np.zeros(train_x.shape[1], dtype=np.float32)

    for index, name in enumerate(feature_names):
        match = _AP_FEATURE.fullmatch(name)
        if match is None:
            # mask* and nlos* retain their meaningful native scale.
            continue

        prefix, ap_number = match.groups()
        mask_index = feature_names.index(f"mask{ap_number}")
        valid = train_x[:, mask_index] > 0.5
        valid_values = train_x[valid, index]
        if valid_values.size == 0:
            continue

        mean[index] = valid_values.mean()
        feature_std = valid_values.std()
        std[index] = feature_std if feature_std >= 1e-6 else 1.0

        if prefix == "d":
            raw_fill = np.percentile(valid_values, 99)
            missing_fill[index] = (raw_fill - mean[index]) / std[index]
        elif prefix == "rssi":
            raw_fill = np.percentile(valid_values, 1)
            missing_fill[index] = (raw_fill - mean[index]) / std[index]
        # std* and n* remain zero: the mean in standardized space.

    return (
        apply_standardization(train_x, feature_names, mean, std, missing_fill),
        apply_standardization(val_x, feature_names, mean, std, missing_fill),
        mean,
        std,
        missing_fill,
    )
