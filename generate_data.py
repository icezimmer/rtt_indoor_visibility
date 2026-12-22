#!/usr/bin/env python3
"""Normalize the UVIndoorLoc, Feng1, and Feng2 datasets."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Iterable, Iterator


BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

OUTPUT_MISSING_RTT = -1000.0
OUTPUT_MISSING_RSSI = -200.0


# UVIndoorLoc -----------------------------------------------------------------

UV_SOURCE_DIR = RAW_DATA_DIR / "uvindoorloc"
UV_SPLITS = {
    "train": "01_training.csv",
    "test1": "02_test1.csv",
    "test2": "02_test2.csv",
}
UV_SCENARIOS = {
    "S01": {
        "name": "s01",
        "source": "S01",
        "aps": range(1, 9),
    },
    "S01A": {
        "name": "s01a",
        "source": "S01",
        "aps": range(5, 9),
        "area": "corridor",
    },
    "S01B": {
        "name": "s01b",
        "source": "S01",
        "aps": range(1, 5),
        "area": "laboratory",
    },
    "S02": {
        "name": "s02",
        "source": "S02",
        "aps": range(9, 15),
    },
    "S03": {
        "name": "s03",
        "source": "S03",
        "aps": range(15, 21),
    },
}
UV_SOURCE_SCENARIOS = {scenario["source"] for scenario in UV_SCENARIOS.values()}
UV_DEVICES = ("POCO", "GP10", "S24U")
UV_SOURCE_MISSING_DISTANCE_MM = -1000000.0
UV_S01_CORRIDOR_Y_THRESHOLD_M = 1.5


def read_uv_aps() -> dict[int, tuple[float, float, float]]:
    """Load the UVIndoorLoc AP coordinates."""
    aps: dict[int, tuple[float, float, float]] = {}

    with (UV_SOURCE_DIR / "00_aps.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            aps[int(row["id"])] = (
                float(row["x"]),
                float(row["y"]),
                float(row["z"]),
            )

    return aps


def uv_valid_distance_m(value: str) -> float | None:
    """Convert a UVIndoorLoc RTT distance to metres."""
    millimetres = float(value)
    if millimetres == UV_SOURCE_MISSING_DISTANCE_MM:
        return None
    return millimetres / 1000.0


def millimetres_to_metres(value: str) -> float:
    """Convert a numeric millimetre value to metres."""
    return float(value) / 1000.0


def uv_has_valid_distance(row: dict[str, str], ap_ids: range) -> bool:
    """Return whether a row has at least one RTT value for the scenario."""
    return any(
        float(row[f"dist_ap{ap_id}"]) != UV_SOURCE_MISSING_DISTANCE_MM
        for ap_id in ap_ids
    )


def uv_real_distance(
    row: dict[str, str],
    ap_xyz: tuple[float, float, float],
) -> float:
    """Calculate the three-dimensional sample-to-AP distance."""
    x = float(row["x"])
    y = float(row["y"])
    z = float(row["z"])
    ap_x, ap_y, ap_z = ap_xyz
    return math.sqrt((x - ap_x) ** 2 + (y - ap_y) ** 2 + (z - ap_z) ** 2)


def wrap_degrees(angle: float) -> float:
    """Wrap an angle in degrees to the interval [-180, 180)."""
    return (angle + 180.0) % 360.0 - 180.0


def uv_relative_ap_orientation(
    row: dict[str, str],
    ap_xyz: tuple[float, float, float],
) -> str:
    """Return the signed horizontal angle from device heading to an AP."""
    x = float(row["x"])
    y = float(row["y"])
    ap_x, ap_y, _ = ap_xyz
    delta_x = ap_x - x
    delta_y = ap_y - y
    if delta_x == 0.0 and delta_y == 0.0:
        return ""

    bearing = math.degrees(math.atan2(delta_y, delta_x))
    relative_orientation = wrap_degrees(
        bearing - float(row["orientation"])
    )
    if abs(relative_orientation) < 0.0005:
        relative_orientation = 0.0
    return f"{relative_orientation:.3f}"


def uv_row_belongs_to_scenario(
    row: dict[str, str],
    scenario: dict[str, object],
) -> bool:
    """Return whether a source row belongs to a generated UV scenario."""
    if row["scenario"] != scenario["source"]:
        return False

    area = scenario.get("area")
    if area == "corridor":
        return float(row["y"]) < UV_S01_CORRIDOR_Y_THRESHOLD_M
    if area == "laboratory":
        return float(row["y"]) >= UV_S01_CORRIDOR_Y_THRESHOLD_M
    return True


def uv_output_columns(ap_count: int) -> list[str]:
    """Return the complete UVIndoorLoc output schema."""
    return (
        ["timestamp", "x", "y", "z"]
        + numbered_columns("d", ap_count)
        + numbered_columns("std", ap_count)
        + numbered_columns("rssi", ap_count)
        + numbered_columns("n", ap_count)
        + numbered_columns("nlos", ap_count)
        + numbered_columns("r", ap_count)
        + numbered_columns("ori_ap", ap_count)
        + ["ori"]
    )


def build_uv_output_row(
    row: dict[str, str],
    ap_ids: range,
    aps: dict[int, tuple[float, float, float]],
) -> dict[str, str | float]:
    """Map one UVIndoorLoc row to the normalized schema."""
    output: dict[str, str | float] = {
        "timestamp": row["timestamp_start"],
        "x": row["x"],
        "y": row["y"],
        "z": row["z"],
        "ori": row["orientation"],
    }

    for output_index, ap_id in enumerate(ap_ids, start=1):
        distance_m = uv_valid_distance_m(row[f"dist_ap{ap_id}"])
        output[f"d{output_index}"] = (
            distance_m if distance_m is not None else OUTPUT_MISSING_RTT
        )
        output[f"std{output_index}"] = millimetres_to_metres(
            row[f"std_ap{ap_id}"]
        )
        output[f"rssi{output_index}"] = normalize_rssi(
            row[f"rssi_ap{ap_id}"]
        )
        output[f"n{output_index}"] = row[f"meas_ap{ap_id}"]
        output[f"nlos{output_index}"] = row[f"nlos_ap{ap_id}"]
        output[f"r{output_index}"] = format_real_distance(
            uv_real_distance(row, aps[ap_id])
        )
        output[f"ori_ap{output_index}"] = uv_relative_ap_orientation(
            row, aps[ap_id]
        )

    return output


def generate_uvindoorloc() -> None:
    """Generate every UVIndoorLoc scenario/device/split combination."""
    aps = read_uv_aps()

    for split_name, source_file in UV_SPLITS.items():
        rows_by_output: dict[
            tuple[str, str], list[dict[str, str | float]]
        ] = {
            (scenario_id, device): []
            for scenario_id in UV_SCENARIOS
            for device in UV_DEVICES
        }

        with (UV_SOURCE_DIR / source_file).open(newline="") as file:
            for row in csv.DictReader(file):
                if row["scenario"] not in UV_SOURCE_SCENARIOS:
                    continue

                for scenario_id, scenario in UV_SCENARIOS.items():
                    if not uv_row_belongs_to_scenario(row, scenario):
                        continue
                    if not uv_has_valid_distance(row, scenario["aps"]):
                        continue

                    rows_by_output[(scenario_id, row["smartphone"])].append(
                        build_uv_output_row(row, scenario["aps"], aps)
                    )

        for scenario_id, scenario in UV_SCENARIOS.items():
            fieldnames = uv_output_columns(len(scenario["aps"]))
            for device in UV_DEVICES:
                rows = rows_by_output[(scenario_id, device)]
                rows.sort(key=lambda item: int(item["timestamp"]))
                output_path = combination_path(
                    "uvindoorloc",
                    str(scenario["name"]),
                    device.lower(),
                    split_name,
                )
                write_rows(output_path, fieldnames, rows)


# Feng1 and Feng2 -------------------------------------------------------------

FENG_AP_PATTERN = re.compile(r"^AP(\d+) RTT\(mm\)$")
FENG_DATASETS = {
    "feng1": {
        "device": "lg",
        "source_dir": RAW_DATA_DIR / "feng1" / "dataset",
        "ap_coordinates": "Floor+office+apartment_AP_coords.txt",
        "scenarios": {
            "building_floor": {
                "source_stem": "dataset_building_floor",
                "coordinates_name": "floor",
            },
            "office": {
                "source_stem": "database_office",
                "coordinates_name": "office",
            },
            "apartment": {
                "source_stem": "database_apartment",
                "coordinates_name": "apartment",
            },
        },
    },
    "feng2": {
        "device": "gp3",
        "source_dir": RAW_DATA_DIR / "feng2" / "data",
        "ap_coordinates": "lecture theatre+office+corridor_AP_position.txt",
        "scenarios": {
            "corridor": {
                "source_stem": "database_corridor",
                "coordinates_name": "corridor",
                # Raw AP1 is an empty placeholder; processed AP1 is raw AP2.
                "excluded_ap_ids": [1],
            },
            "lecture_theatre": {
                "source_stem": "database_lecture_theatre",
                "coordinates_name": "lecture theatre",
            },
            "office": {
                "source_stem": "database_office",
                "coordinates_name": "office",
            },
        },
    },
}


def read_feng_ap_coordinates(
    source_path: Path,
) -> dict[str, list[tuple[float, float]]]:
    """Load the ordered AP coordinates for every scenario in a Feng file."""
    coordinates: dict[str, list[tuple[float, float]]] = {}
    scenario_name: str | None = None
    x_values: list[float] | None = None

    with source_path.open() as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line:
                continue
            label, separator, values_text = line.partition(":")
            if label.strip().lower() not in {"ap x", "ap y"}:
                scenario_name = line.rstrip(":").strip().lower()
                x_values = None
                continue
            if scenario_name is None:
                raise ValueError(
                    f"Coordinate values precede a scenario in {source_path}"
                )

            if not separator:
                raise ValueError(f"Malformed coordinate line in {source_path}")
            values = [
                float(value.strip()) for value in values_text.split(",")
            ]
            if label.strip().lower() == "ap x":
                x_values = values
            elif label.strip().lower() == "ap y":
                if x_values is None:
                    raise ValueError(
                        f"AP Y precedes AP X for {scenario_name} "
                        f"in {source_path}"
                    )
                if len(x_values) != len(values):
                    raise ValueError(
                        f"Different AP X/Y counts for {scenario_name} "
                        f"in {source_path}"
                    )
                coordinates[scenario_name] = list(zip(x_values, values))

    return coordinates


def feng_delimiter(source_path: Path) -> str:
    """Return the delimiter used by a Feng source file."""
    with source_path.open(newline="") as file:
        first_line = file.readline()
    return "\t" if "\t" in first_line else ","


def feng_rows(
    source_path: Path,
    ap_coordinates: list[tuple[float, float]],
    excluded_ap_ids: list[int] | None = None,
) -> tuple[list[str], Iterator[dict[str, str | float | int]]]:
    """Read and normalize one Feng source file."""
    file = source_path.open(newline="")
    reader = csv.DictReader(file, delimiter=feng_delimiter(source_path))
    source_columns = reader.fieldnames
    if not source_columns:
        file.close()
        raise ValueError(f"Missing Feng header: {source_path}")

    ap_ids = [
        int(match.group(1))
        for column in source_columns
        if (match := FENG_AP_PATTERN.match(column))
        and int(match.group(1)) not in (excluded_ap_ids or [])
    ]
    if not ap_ids:
        file.close()
        raise ValueError(f"No RTT columns found in {source_path}")
    if len(ap_coordinates) != len(ap_ids):
        file.close()
        raise ValueError(
            f"{len(ap_coordinates)} AP coordinates but {len(ap_ids)} RTT "
            f"columns after exclusions "
            f"in {source_path}"
        )

    has_los = "LOS APs" in source_columns
    fieldnames = (
        ["x", "y"]
        + numbered_columns("d", len(ap_ids))
        + numbered_columns("rssi", len(ap_ids))
        + (numbered_columns("nlos", len(ap_ids)) if has_los else [])
        + numbered_columns("r", len(ap_ids))
    )

    def convert() -> Iterator[dict[str, str | float | int]]:
        try:
            for source_row in reader:
                x = float(source_row["X"])
                y = float(source_row["Y"])
                output: dict[str, str | float | int] = {
                    "x": source_row["X"],
                    "y": source_row["Y"],
                }
                los_aps = (
                    parse_los_aps(source_row.get("LOS APs", ""))
                    if has_los
                    else set()
                )

                for output_index, ap_id in enumerate(ap_ids, start=1):
                    output[f"d{output_index}"] = normalize_feng_rtt(
                        source_row[f"AP{ap_id} RTT(mm)"]
                    )
                    output[f"rssi{output_index}"] = normalize_rssi(
                        source_row.get(f"AP{ap_id} RSS(dBm)", "")
                    )
                    if has_los:
                        output[f"nlos{output_index}"] = (
                            0 if ap_id in los_aps else 1
                        )
                    ap_x, ap_y = ap_coordinates[output_index - 1]
                    output[f"r{output_index}"] = format_real_distance(
                        math.hypot(x - ap_x, y - ap_y)
                    )
                yield output
        finally:
            file.close()

    return fieldnames, convert()


def normalize_feng_rtt(value: str) -> float:
    """Convert Feng RTT millimetres and its missing sentinel to output form."""
    if not value.strip():
        return OUTPUT_MISSING_RTT
    millimetres = float(value)
    if millimetres == 100000.0:
        return OUTPUT_MISSING_RTT
    return millimetres / 1000.0


def normalize_rssi(value: str) -> float:
    """Normalize a missing or numeric RSS value."""
    if not value.strip():
        return OUTPUT_MISSING_RSSI
    rssi = float(value)
    if rssi == OUTPUT_MISSING_RSSI:
        return OUTPUT_MISSING_RSSI
    return rssi


def parse_los_aps(value: str | None) -> set[int]:
    """Parse the Feng space-separated list of LOS AP identifiers."""
    if value is None:
        return set()
    text = value.strip()
    if not text or text.lower() in {"none", "nan"}:
        return set()
    return {int(item) for item in text.split()}


def generate_feng() -> None:
    """Generate every Feng1 and Feng2 scenario/split file."""
    for dataset_name, config in FENG_DATASETS.items():
        source_dir = config["source_dir"]
        coordinates_by_scenario = read_feng_ap_coordinates(
            source_dir / config["ap_coordinates"]
        )
        for scenario_name, scenario in config["scenarios"].items():
            source_stem = scenario["source_stem"]
            coordinates_name = scenario["coordinates_name"]
            excluded_ap_ids = scenario.get("excluded_ap_ids")
            try:
                ap_coordinates = coordinates_by_scenario[coordinates_name]
            except KeyError:
                raise ValueError(
                    f"No AP coordinates found for {coordinates_name!r} "
                    f"in {source_dir / config['ap_coordinates']}"
                ) from None
            for split_name in ("train", "test"):
                source_path = source_dir / f"{source_stem}_{split_name}.csv"
                fieldnames, rows = feng_rows(
                    source_path, ap_coordinates, excluded_ap_ids
                )
                write_rows(
                    combination_path(
                        dataset_name,
                        scenario_name,
                        str(config["device"]),
                        split_name,
                    ),
                    fieldnames,
                    rows,
                )


# Shared output helpers --------------------------------------------------------

def format_real_distance(value: float) -> str:
    """Format a geometric distance with exactly three decimal places."""
    return f"{value:.3f}"


def numbered_columns(prefix: str, count: int) -> list[str]:
    """Build names such as d1, d2, ..., dN."""
    return [f"{prefix}{index}" for index in range(1, count + 1)]


def combination_path(
    dataset: str,
    scenario: str,
    device: str,
    split: str,
) -> Path:
    """Build a normalized dataset/scenario/device/split path."""
    return PROCESSED_DATA_DIR / dataset / scenario / device / f"{split}.csv"


def write_rows(
    path: Path,
    fieldnames: list[str],
    rows: Iterable[dict[str, object]],
) -> None:
    """Write normalized rows and report the resulting row count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            count += 1
    print(f"{path}: {count} rows")


def main() -> None:
    """Generate all normalized datasets."""
    generate_uvindoorloc()
    generate_feng()


if __name__ == "__main__":
    main()
