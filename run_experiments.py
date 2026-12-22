#!/usr/bin/env python3
"""Reproduce every experiment of the paper with one command.

Runs the existing experiment scripts in the order they depend on each other:

1. ``data``              generate_data.py (only with --regenerate-data: the
                         processed CSVs are already committed)
2. ``rq2``               run_experiments_rq2.py
3. ``rq1``               run_experiments_rq1.py
4. ``estimate-training`` run_experiments_estimate_training.py
5. ``rq3``               run_experiments_rq3.py (needs steps 2-4)
6. ``cdfs``              plot_seed_cdfs.py (needs steps 3 and 5)

Every step runs over the seeds of seeds.csv and writes to out/, models/,
figures/ and tex/, exactly as when the scripts are launched one by one.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


REPOSITORY_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Step:
    name: str
    script: str
    description: str


STEPS = (
    Step("data", "generate_data.py", "Regenerate data/processed from data/raw"),
    Step("rq2", "run_experiments_rq2.py", "RQ2: visibility regressor and classifier"),
    Step("rq1", "run_experiments_rq1.py", "RQ1: positioning with ground-truth visibility"),
    Step(
        "estimate-training",
        "run_experiments_estimate_training.py",
        "RQ3: positioning models trained on out-of-fold visibility estimates",
    ),
    Step("rq3", "run_experiments_rq3.py", "RQ3: positioning with estimated visibility"),
    Step("cdfs", "plot_seed_cdfs.py", "Error CDFs and error-distribution table over the seeds"),
)
STEP_NAMES = [step.name for step in STEPS]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run all the experiments of the paper (RQ2, RQ1, training on "
            "estimates, RQ3, CDFs) over the seeds of seeds.csv."
        )
    )
    parser.add_argument(
        "--regenerate-data",
        action="store_true",
        help="Also regenerate data/processed from data/raw first (not needed: the processed data is committed).",
    )
    parser.add_argument(
        "--from",
        dest="from_step",
        choices=STEP_NAMES,
        help="Start from this step, e.g. to resume after a failure (earlier outputs must exist).",
    )
    parser.add_argument(
        "--to",
        dest="to_step",
        choices=STEP_NAMES,
        help="Stop after this step.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the commands of every step without training or writing anything.",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Skip the per-seed figures of RQ1 and RQ3 (tables and summaries are still written).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        help=(
            "Train every model for at most this many epochs instead of the default 250, "
            "for a quick smoke test. The results differ from the paper, so --tex-dir is required."
        ),
    )
    parser.add_argument(
        "--tex-dir",
        type=Path,
        help="Where the LaTeX tables are written (default: tex, i.e. the committed paper tables).",
    )
    args = parser.parse_args()

    if args.epochs is not None:
        if args.epochs < 1:
            parser.error("--epochs must be at least 1")
        if args.tex_dir is None:
            parser.error(
                "--epochs changes the results: also pass --tex-dir (e.g. --tex-dir out/tex_smoke) "
                "so that the paper tables in tex/ are not overwritten"
            )
    if args.from_step and args.to_step and STEP_NAMES.index(args.from_step) > STEP_NAMES.index(args.to_step):
        parser.error("--from must not come after --to")
    if args.from_step == "data" and not args.regenerate_data:
        args.regenerate_data = True
    return args


def selected_steps(args: argparse.Namespace) -> list[Step]:
    first = STEP_NAMES.index(args.from_step) if args.from_step else 0
    last = STEP_NAMES.index(args.to_step) if args.to_step else len(STEPS) - 1
    steps = list(STEPS[first : last + 1])
    if not args.regenerate_data:
        steps = [step for step in steps if step.name != "data"]
    return steps


def step_arguments(step: Step, args: argparse.Namespace) -> list[str]:
    """Translate the options of this script into the options of each step."""
    arguments: list[str] = []
    epochs = [] if args.epochs is None else ["--epochs", str(args.epochs)]

    if step.name == "rq2":
        if args.dry_run:
            arguments.append("--dry-run")
        arguments += epochs  # unknown options are forwarded to both estimators
    elif step.name == "rq1":
        if args.dry_run:
            arguments.append("--dry-run")
        if args.skip_figures:
            arguments.append("--skip-figures")
        arguments += [f"--extra-arg={value}" for value in epochs]
    elif step.name == "estimate-training":
        if args.dry_run:
            arguments.append("--dry-run")
        arguments += [f"--estimator-extra-arg={value}" for value in epochs]
        arguments += [f"--extra-arg={value}" for value in epochs]
    elif step.name == "rq3":
        if args.dry_run:
            arguments.append("--dry-run")
        if args.skip_figures:
            arguments.append("--skip-figures")

    if args.tex_dir is not None and step.name in {"rq2", "rq1", "rq3", "cdfs"}:
        arguments += ["--tex-dir", str(args.tex_dir)]
    return arguments


def format_duration(seconds: float) -> str:
    minutes, seconds = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m {seconds:02d}s" if hours else f"{minutes}m {seconds:02d}s"


def main() -> None:
    args = parse_args()
    steps = selected_steps(args)
    started = time.monotonic()

    for index, step in enumerate(steps, start=1):
        command = [sys.executable, str(REPOSITORY_DIR / step.script), *step_arguments(step, args)]
        print(f"\n=== [{index}/{len(steps)}] {step.name}: {step.description}", flush=True)
        print("$ " + " ".join(command[1:]), flush=True)

        # generate_data.py and plot_seed_cdfs.py have no --dry-run: only print them.
        if args.dry_run and step.name in {"data", "cdfs"}:
            continue

        step_started = time.monotonic()
        result = subprocess.run(command, cwd=REPOSITORY_DIR)
        if result.returncode != 0:
            print(
                f"\nStep '{step.name}' failed (exit code {result.returncode}). "
                f"Fix the error and resume with: python3 run_experiments.py --from {step.name}",
                file=sys.stderr,
            )
            sys.exit(result.returncode)
        print(f"=== {step.name} done in {format_duration(time.monotonic() - step_started)}", flush=True)

    print(f"\nAll steps done in {format_duration(time.monotonic() - started)}.")


if __name__ == "__main__":
    main()
