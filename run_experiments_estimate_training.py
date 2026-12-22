#!/usr/bin/env python3
"""Train the RQ3 positioning models on estimated visibility.

For every seed, the visibility regressor and classifier estimate visibility
for the training rows out of fold: each fold of grid cells is estimated by a
model trained on the other folds, so that the estimation error matches the
error of the RQ2 estimates used at test time. Visibility-aware positioning
models are then trained on these estimates: the continuous regressor output
(with_visibility) and the classifier probabilities (visibility_probabilities).

The script depends only on the processed data and the seeds; it can run before
or after run_experiments_rq1.py and run_experiments_rq2.py. Run
run_experiments_rq3.py afterwards to evaluate the models.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from experiment_seeds import load_experiment_seeds
from run_experiments_rq1 import build_jobs, run_command
from run_experiments_rq3 import (
    DEFAULT_ESTIMATE_TRAINED_MODELS_DIR,
    ESTIMATE_TRAINED_CONFIGURATIONS,
    build_positioning_command,
    seed_name,
)


ESTIMATOR_SCRIPTS = {
    "visibility_regressor": Path(__file__).with_name("visibility_regressor.py"),
    "visibility_classifier": Path(__file__).with_name("visibility_classifier.py"),
}
DEFAULT_OUT_DIR = Path("out/estimate_training")
# All RQ runners read the same version-controlled list.
EXPERIMENT_SEEDS = load_experiment_seeds()


def generate_out_of_fold_estimates(
    *,
    oof_dir: Path,
    seed: int,
    oof_folds: int | None,
    estimator_extra_args: list[str],
    dry_run: bool,
) -> dict[str, Path]:
    """Estimate visibility for the training rows out of fold and return the
    prediction directories keyed by the estimator names of the configurations."""
    for estimator, script in ESTIMATOR_SCRIPTS.items():
        command = [
            sys.executable,
            str(script),
            "--oof",
            *estimator_extra_args,
            "--out-dir",
            str(oof_dir / estimator),
            "--seed",
            str(seed),
        ]
        if oof_folds is not None:
            command.extend(["--oof-folds", str(oof_folds)])
        run_command(command, dry_run)
    return {
        "visibility_regressor": oof_dir / "visibility_regressor" / "oof_predictions",
        "visibility_classifier_probabilities": (
            oof_dir / "visibility_classifier" / "oof_predictions"
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate training visibility out of fold and train the RQ3 "
            "positioning models on the estimates, for every seed in seeds.csv."
        )
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them.")
    parser.add_argument(
        "--oof-folds",
        type=int,
        help="Folds of the out-of-fold estimates. Default: the estimators' default (5).",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_ESTIMATE_TRAINED_MODELS_DIR,
        help="Root of the per-seed positioning models trained on estimated visibility.",
    )
    parser.add_argument(
        "--estimator-extra-arg",
        action="append",
        default=[],
        help=(
            "Extra argument passed to every visibility_regressor.py and "
            "visibility_classifier.py call. Use the same hyperparameters as "
            "RQ2, so that the training estimates have the error of the test "
            "estimates, e.g. --estimator-extra-arg=--epochs --estimator-extra-arg=100."
        ),
    )
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help=(
            "Extra argument passed to every positioning.py call. Use the same "
            "hyperparameters as RQ1, e.g. --extra-arg=--epochs --extra-arg=100."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    jobs = build_jobs()

    for seed_index, seed in enumerate(EXPERIMENT_SEEDS, start=1):
        name = seed_name(seed)
        seed_out_dir = args.out_dir / "seeds" / name
        seed_models_dir = args.models_dir / "seeds" / name
        print(
            f"\n=== Seed {seed} ({seed_index}/{len(EXPERIMENT_SEEDS)}) ===",
            flush=True,
        )

        print(f"\nEstimating training visibility out of fold for seed {seed}", flush=True)
        oof_dirs = generate_out_of_fold_estimates(
            oof_dir=seed_out_dir,
            seed=seed,
            oof_folds=args.oof_folds,
            estimator_extra_args=args.estimator_extra_arg,
            dry_run=args.dry_run,
        )

        print(f"\nTraining on estimated visibility for seed {seed}", flush=True)
        for index, job in enumerate(jobs, start=1):
            print(f"\n[seed {seed} train {index}/{len(jobs)}]", flush=True)
            for configuration in ESTIMATE_TRAINED_CONFIGURATIONS:
                command = build_positioning_command(
                    job=job,
                    configuration=configuration,
                    out_dir=seed_out_dir / "positioning",
                    models_dir=seed_models_dir,
                    visibility_predictions_dir=oof_dirs[configuration.estimator],
                    seed=seed,
                    extra_args=args.extra_arg,
                    action="--train",
                )
                run_command(command, args.dry_run)


if __name__ == "__main__":
    main()
