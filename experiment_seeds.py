"""Load the experiment seeds shared by the RQ runners."""

from __future__ import annotations

import csv
from pathlib import Path


DEFAULT_SEEDS_PATH = Path(__file__).resolve().with_name("seeds.csv")


def load_experiment_seeds(path: Path = DEFAULT_SEEDS_PATH) -> tuple[int, ...]:
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or "seed" not in reader.fieldnames:
            raise ValueError(f"{path} must contain a 'seed' column")

        seeds: list[int] = []
        for line_number, row in enumerate(reader, start=2):
            value = (row.get("seed") or "").strip()
            if not value:
                continue
            try:
                seed = int(value)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid seed on line {line_number} of {path}: {value!r}"
                ) from exc
            if seed < 0:
                raise ValueError(
                    f"Seed on line {line_number} of {path} must be non-negative"
                )
            seeds.append(seed)

    if not seeds:
        raise ValueError(f"{path} does not contain any seeds")
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"{path} contains duplicate seeds")
    return tuple(seeds)
