#!/usr/bin/env python3
"""Run the RQ3 estimated-visibility positioning experiments.

RQ3 asks whether the propagation visibility estimated by the RQ2 models
improves localization compared with conventional fingerprinting. For every
seed, the visibility-aware positioning models trained by RQ1 with ground-truth
visibility are evaluated with visibility estimated by the RQ2 regressor
(continuous and discretized) and classifier (predicted class and expected
value under the class probabilities) of the same seed, and compared
with the model without visibility (conventional fingerprinting) and with the
oracle evaluation that uses ground-truth visibility at test time.

In addition, the visibility-aware models trained by
run_experiments_estimate_training.py on out-of-fold estimated visibility (the
continuous regressor output and the classifier probabilities) are evaluated
with the RQ2 estimates of the same seed.

Run run_experiments_rq1.py, run_experiments_rq2.py and
run_experiments_estimate_training.py first.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiment_seeds import load_experiment_seeds
from run_experiments_rq1 import (
    STUDY_ERROR_LIMITS,
    STUDY_SCENARIOS,
    UVINDOORLOC_SCENARIOS,
    ExperimentJob,
    SeedResultKey,
    build_jobs,
    paired_wilcoxon_two_sided,
    read_prediction_errors,
    read_seed_mean_errors,
    run_command,
    wilcoxon_signed_rank_greater,
    write_csv,
)


POSITIONING_SCRIPT = Path(__file__).with_name("positioning.py")
DEFAULT_OUT_DIR = Path("out/rq3")
# RQ3 reuses the RQ1 positioning models, trained with ground-truth visibility.
DEFAULT_MODELS_DIR = Path("models/positioning")
# Positioning models trained on estimated visibility by
# run_experiments_estimate_training.py.
DEFAULT_ESTIMATE_TRAINED_MODELS_DIR = Path("models/estimate_training")
PROBABILITY_VARIANT = "visibility_probabilities"
# RQ2 writes the per-seed visibility estimator outputs below this root.
DEFAULT_VISIBILITY_OUT_ROOT = Path("out")
DEFAULT_FIGURES_DIR = Path("figures/rq3")
DEFAULT_TEX_DIR = Path("tex")
# All RQ runners read the same version-controlled list.
EXPERIMENT_SEEDS = load_experiment_seeds()
FENG_TABLE_SCENARIOS = (
    ("feng1", "apartment"),
    ("feng1", "building_floor"),
    ("feng1", "office"),
    ("feng2", "office"),
)
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_OUT_DIR / ".matplotlib"))


@dataclass(frozen=True)
class VisibilityConfiguration:
    name: str
    label: str
    # Column header in the LaTeX tables, below the training-strategy header.
    column_label: str
    variant: str
    visibility_source: str | None
    estimator: str | None = None
    discretize: bool = False
    trained_on_estimates: bool = False
    # Configuration with the same estimates at test time but trained with
    # ground-truth visibility.
    counterpart: str | None = None


BASELINE = "without_visibility"
ORACLE = "oracle"
# Only the ternary with_visibility encoding is evaluated: the binary
# full/any-NLoS encodings threshold exact label values and are not defined for
# continuous visibility estimates.
CONFIGURATIONS = (
    VisibilityConfiguration(
        BASELINE, "Without visibility", "Without", "without_visibility", None
    ),
    VisibilityConfiguration(
        ORACLE, "Oracle visibility", "Oracle", "with_visibility", "ground_truth"
    ),
    VisibilityConfiguration(
        "regressor",
        "Regressor",
        "Regressor",
        "with_visibility",
        "predicted",
        estimator="visibility_regressor",
    ),
    VisibilityConfiguration(
        "regressor_discretized",
        "Discretized regressor",
        "Discretized regressor",
        "with_visibility",
        "predicted",
        estimator="visibility_regressor",
        discretize=True,
    ),
    VisibilityConfiguration(
        "classifier",
        "Classifier",
        "Classifier",
        "with_visibility",
        "predicted",
        estimator="visibility_classifier",
    ),
    # Continuous counterpart of the classifier: the expected visibility under
    # its class probabilities, as the regressor is to its discretization.
    VisibilityConfiguration(
        "classifier_expected",
        "Classifier expected value",
        "Classifier expected value",
        "with_visibility",
        "predicted",
        estimator="visibility_classifier_expected",
    ),
    # Trained on out-of-fold estimates instead of ground-truth visibility.
    VisibilityConfiguration(
        "regressor_estimate_trained",
        "Regressor, trained on estimates",
        "Regressor",
        "with_visibility",
        "predicted",
        estimator="visibility_regressor",
        trained_on_estimates=True,
        counterpart="regressor",
    ),
    VisibilityConfiguration(
        "classifier_estimate_trained",
        "Classifier probabilities, trained on estimates",
        "Classifier probabilities",
        PROBABILITY_VARIANT,
        "predicted",
        estimator="visibility_classifier_probabilities",
        trained_on_estimates=True,
        counterpart="classifier",
    ),
)
ESTIMATED_CONFIGURATIONS = tuple(
    configuration
    for configuration in CONFIGURATIONS
    if configuration.visibility_source == "predicted"
)
ESTIMATE_TRAINED_CONFIGURATIONS = tuple(
    configuration for configuration in CONFIGURATIONS if configuration.trained_on_estimates
)

GroupKey = tuple[str, str, str, str, str]


def seed_name(seed: int) -> str:
    return f"seed_{seed:03d}"


def build_positioning_command(
    *,
    job: ExperimentJob,
    configuration: VisibilityConfiguration,
    out_dir: Path,
    models_dir: Path,
    visibility_predictions_dir: Path | None,
    seed: int,
    extra_args: list[str],
    action: str = "--test",
) -> list[str]:
    command = [
        sys.executable,
        str(POSITIONING_SCRIPT),
        action,
        "--dataset",
        job.dataset,
        "--scenario",
        job.scenario,
        "--variant",
        configuration.variant,
        "--out-dir",
        str(out_dir),
        "--models-dir",
        str(models_dir),
    ]
    if job.include_z:
        command.append("--include-z")
    if job.uv_device_mode is not None:
        command.extend(["--uv-device-mode", job.uv_device_mode])
    command.extend(extra_args)
    # Keep reproducibility-critical arguments last so --extra-arg cannot
    # override them (argparse resolves repeated options last-one-wins).
    command.extend(["--seed", str(seed)])
    if configuration.visibility_source is not None:
        command.extend(["--visibility-source", configuration.visibility_source])
    if configuration.trained_on_estimates:
        command.extend(["--train-visibility-source", "predicted"])
    if visibility_predictions_dir is not None:
        command.extend(["--visibility-predictions-dir", str(visibility_predictions_dir)])
    if configuration.discretize:
        command.append("--discretize-predicted-visibility")
    return command


def reset_generated_results(out_dir: Path, figures_dir: Path, dry_run: bool) -> None:
    # positioning.py merges into existing test_metrics.csv files, so stale
    # per-seed outputs are removed before inference.
    for target in (out_dir, figures_dir):
        if not target.exists():
            continue
        print(f"Removing stale generated result: {target}", flush=True)
        if not dry_run:
            shutil.rmtree(target)


def export_classifier_visibility(
    source_dir: Path, class_dir: Path, expected_dir: Path
) -> int:
    """Convert classifier outputs to the visibility files read by positioning.py.

    Class ``c`` of ``C`` ordered classes (LoS first, Full NLoS last) becomes
    ``c / (C - 1)``: 0/1 for Feng and 0/0.5/1 for UVIndoorLoc, the same scale
    as the regressor estimates. ``class_dir`` receives the level of the
    predicted class and ``expected_dir`` the expected level under the class
    probabilities, ``sum_c p_c c / (C - 1)`` (``p(NLoS)`` for Feng).
    """
    paths = sorted(source_dir.glob("*/*/*/*_predictions.csv"))
    if not paths:
        raise SystemExit(
            f"No visibility classifier predictions found in {source_dir}. "
            "Run run_experiments_rq2.py first."
        )
    identity = ["dataset", "scenario", "device", "split", "x", "y"]
    for path in paths:
        with path.open(newline="") as file:
            reader = csv.DictReader(file)
            fieldnames = reader.fieldnames or []
            ap_count = sum(
                1 for name in fieldnames if name.startswith("class") and name[5:].isdigit()
            )
            # The probability columns follow the class order.
            probability_columns = {
                ap: [name for name in fieldnames if name.startswith(f"prob_{ap}_")]
                for ap in range(1, ap_count + 1)
            }
            class_count = len(probability_columns[1])
            levels = np.arange(class_count, dtype=np.float64) / (class_count - 1)
            value_columns = [f"v{ap}" for ap in range(1, ap_count + 1)]
            class_rows: list[dict[str, object]] = []
            expected_rows: list[dict[str, object]] = []
            for row in reader:
                class_output: dict[str, object] = {name: row[name] for name in identity}
                expected_output: dict[str, object] = dict(class_output)
                for ap, column in enumerate(value_columns, start=1):
                    class_output[column] = int(row[f"class{ap}"]) / (class_count - 1)
                    probabilities = np.asarray(
                        [float(row[name]) for name in probability_columns[ap]],
                        dtype=np.float64,
                    )
                    expected_output[column] = float(probabilities @ levels)
                class_rows.append(class_output)
                expected_rows.append(expected_output)

        for target_dir, rows in ((class_dir, class_rows), (expected_dir, expected_rows)):
            output_path = target_dir / path.relative_to(source_dir)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=identity + value_columns)
                writer.writeheader()
                writer.writerows(rows)
    return len(paths)


def prepare_visibility_predictions(
    *,
    name: str,
    seed_out_dir: Path,
    visibility_out_root: Path,
    dry_run: bool,
) -> dict[str, Path]:
    """Locate the RQ2 visibility estimates of one seed, keyed by estimator."""
    regressor_dir = visibility_out_root / "visibility_regressor" / "seeds" / name / "predictions"
    classifier_source = (
        visibility_out_root / "visibility_classifier" / "seeds" / name / "predictions"
    )
    # positioning.py reads continuous v columns, so classes are exported first.
    classifier_dir = seed_out_dir / "classifier_visibility"
    classifier_expected_dir = seed_out_dir / "classifier_expected_visibility"
    print(
        f"Exporting classifier visibility: {classifier_source} -> "
        f"{classifier_dir}, {classifier_expected_dir}",
        flush=True,
    )
    if not dry_run:
        if not regressor_dir.is_dir():
            raise SystemExit(
                f"Missing visibility regressor predictions: {regressor_dir}. "
                "Run run_experiments_rq2.py first."
            )
        count = export_classifier_visibility(
            classifier_source, classifier_dir, classifier_expected_dir
        )
        print(f"Exported {count} classifier prediction files", flush=True)
    return {
        "visibility_regressor": regressor_dir,
        "visibility_classifier": classifier_dir,
        "visibility_classifier_expected": classifier_expected_dir,
        # The probability variant reads the prob_* columns directly.
        "visibility_classifier_probabilities": classifier_source,
    }


def read_configuration_errors(seed_out_dir: Path) -> dict[GroupKey, dict[str, list[float]]]:
    """Read sample-level errors of every configuration of one seed.

    Each configuration writes its predictions to its own directory with the
    same layout, so the sample order is identical and errors can be paired.
    """
    grouped: dict[GroupKey, dict[str, list[float]]] = defaultdict(dict)
    for configuration in CONFIGURATIONS:
        errors = read_prediction_errors(seed_out_dir / configuration.name / "predictions")
        for group, values_by_variant in errors.items():
            if configuration.variant in values_by_variant:
                grouped[group][configuration.name] = values_by_variant[configuration.variant]
    return grouped


def generate_wilcoxon_tests(
    seed_out_dir: Path,
    grouped: dict[GroupKey, dict[str, list[float]]],
) -> None:
    """One-sided sample-level tests: estimated visibility against the model
    without visibility, the oracle against estimated visibility, and training
    on estimates against training with ground truth."""
    comparisons = (
        [
            (BASELINE, configuration.name)
            for configuration in CONFIGURATIONS
            if configuration.name != BASELINE
        ]
        + [(configuration.name, ORACLE) for configuration in ESTIMATED_CONFIGURATIONS]
        + [
            (configuration.counterpart, configuration.name)
            for configuration in ESTIMATE_TRAINED_CONFIGURATIONS
        ]
    )

    rows: list[dict[str, object]] = []
    for (dataset, scenario, target_mode, device_group, error_column), values in sorted(grouped.items()):
        for first, second in comparisons:
            if first not in values or second not in values:
                continue
            first_errors = np.asarray(values[first], dtype=np.float64)
            second_errors = np.asarray(values[second], dtype=np.float64)
            if first_errors.shape != second_errors.shape:
                raise ValueError(
                    "Cannot run paired Wilcoxon with different sample counts for "
                    f"{dataset}/{scenario}/{target_mode}/{device_group}/{error_column} "
                    f"{first} vs {second}: {first_errors.size} vs {second_errors.size}"
                )
            differences = first_errors - second_errors
            statistic, pvalue = wilcoxon_signed_rank_greater(differences)
            rows.append(
                {
                    "dataset": dataset,
                    "scenario": scenario,
                    "target_mode": target_mode,
                    "device_group": device_group,
                    "error_column": error_column,
                    "first": first,
                    "second": second,
                    "alternative": f"{first}_error > {second}_error",
                    "n": int(differences.size),
                    "n_nonzero": int(np.count_nonzero(differences)),
                    "mean_first": float(np.mean(first_errors)),
                    "mean_second": float(np.mean(second_errors)),
                    "median_first": float(np.median(first_errors)),
                    "median_second": float(np.median(second_errors)),
                    "mean_delta": float(np.mean(differences)),
                    "median_delta": float(np.median(differences)),
                    "first_greater_fraction": float(np.mean(differences > 0.0)),
                    "second_greater_fraction": float(np.mean(differences < 0.0)),
                    "wilcoxon_statistic": statistic,
                    "wilcoxon_pvalue": pvalue,
                    "significant_0_05": pvalue < 0.05,
                }
            )

    output_path = seed_out_dir / "visibility_wilcoxon.csv"
    write_csv(output_path, rows)
    print(f"Wrote {len(rows)} Wilcoxon tests; path={output_path}")


def ordered_configurations(
    values_by_configuration: dict[str, list[float]],
) -> list[VisibilityConfiguration]:
    return [
        configuration
        for configuration in CONFIGURATIONS
        if configuration.name in values_by_configuration
    ]


def plot_error_cdf(
    figure_path: Path,
    values_by_configuration: dict[str, list[float]],
    error_label: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=160)
    for configuration in ordered_configurations(values_by_configuration):
        values = np.sort(
            np.asarray(values_by_configuration[configuration.name], dtype=np.float32)
        )
        if values.size == 0:
            continue
        y = np.arange(1, values.size + 1) / values.size
        linestyle = "--" if configuration.name == ORACLE else "-"
        ax.plot(values, y, linewidth=2, linestyle=linestyle, label=configuration.label)

    ax.set_xlabel(error_label)
    ax.set_ylabel("CDF")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path)
    plt.close(fig)


def plot_error_boxplot(
    figure_path: Path,
    values_by_configuration: dict[str, list[float]],
    error_label: str,
    y_limits: tuple[float, float] | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configurations = ordered_configurations(values_by_configuration)
    data = [values_by_configuration[configuration.name] for configuration in configurations]
    labels = [configuration.label for configuration in configurations]

    fig, ax = plt.subplots(figsize=(9.6, 4.8), dpi=160)
    ax.boxplot(data, tick_labels=labels, showfliers=False)
    ax.tick_params(axis="x", labelrotation=25)
    ax.set_ylabel(error_label)
    if y_limits is not None:
        ax.set_ylim(*y_limits)
        ax.set_yticks(np.arange(y_limits[0], y_limits[1] + 0.1, 1.0))
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path)
    plt.close(fig)


def generate_figures(
    seed_out_dir: Path,
    figures_dir: Path,
    grouped: dict[GroupKey, dict[str, list[float]]],
) -> None:
    figure_rows: list[dict[str, object]] = []
    for (dataset, scenario, target_mode, device_group, error_column), values in sorted(grouped.items()):
        error_label = "Positioning error (m)"
        figure_dir = figures_dir / dataset / scenario / target_mode / device_group
        figures = {
            "cdf": figure_dir / f"{error_column}_cdf.png",
            "boxplot": figure_dir / f"{error_column}_boxplot.png",
        }
        is_primary_study_figure = (
            (dataset, scenario) in STUDY_SCENARIOS
            and target_mode == "xy"
            and device_group == "all"
            and error_column == "error_2d"
        )
        error_limits = STUDY_ERROR_LIMITS if is_primary_study_figure else None

        plot_error_cdf(figures["cdf"], values, error_label)
        plot_error_boxplot(figures["boxplot"], values, error_label, y_limits=error_limits)
        for figure_type, figure_path in figures.items():
            figure_rows.append(
                {
                    "dataset": dataset,
                    "scenario": scenario,
                    "target_mode": target_mode,
                    "device_group": device_group,
                    "error_column": error_column,
                    "figure_type": figure_type,
                    "figure_path": str(figure_path),
                }
            )

    index_path = seed_out_dir / "test_figures.csv"
    write_csv(index_path, figure_rows)
    print(f"Wrote {len(figure_rows)} figures; index={index_path}")


def read_configuration_seed_errors(
    seed_out_dirs: dict[int, Path],
) -> dict[SeedResultKey, dict[int, float]]:
    """Read one sample-weighted mean error per seed and configuration.

    The returned keys end with the configuration name instead of the
    positioning variant, since several configurations share a variant.
    """
    results: dict[SeedResultKey, dict[int, float]] = {}
    for configuration in CONFIGURATIONS:
        per_seed = read_seed_mean_errors(
            {seed: out_dir / configuration.name for seed, out_dir in seed_out_dirs.items()}
        )
        for key, values_by_seed in per_seed.items():
            if key[-1] == configuration.variant:
                results[key[:-1] + (configuration.name,)] = values_by_seed
    return results


def seed_values(values_by_seed: dict[int, float], key: SeedResultKey) -> np.ndarray:
    missing = sorted(set(EXPERIMENT_SEEDS) - set(values_by_seed))
    if missing:
        raise ValueError(f"{key} is missing seeds: {missing}")
    return np.asarray([values_by_seed[seed] for seed in EXPERIMENT_SEEDS], dtype=np.float64)


def generate_seed_summary(
    out_dir: Path,
    seed_results: dict[SeedResultKey, dict[int, float]],
) -> list[dict[str, object]]:
    """Aggregate every configuration across the fixed independent seeds.

    Each configuration is compared with the model without visibility and,
    for estimated visibility, with the oracle. The recovered oracle gain is
    the share of the oracle improvement retained with estimated visibility.
    Configurations trained on estimates are also compared with their
    counterpart trained with ground-truth visibility.
    """
    rows: list[dict[str, object]] = []
    for group in sorted({key[:-1] for key in seed_results}):
        baseline_key: SeedResultKey = group + (BASELINE,)
        if baseline_key not in seed_results:
            continue
        baseline = seed_values(seed_results[baseline_key], baseline_key)
        mean_baseline = float(np.mean(baseline))
        oracle_key: SeedResultKey = group + (ORACLE,)
        oracle = (
            seed_values(seed_results[oracle_key], oracle_key)
            if oracle_key in seed_results
            else None
        )
        for configuration in CONFIGURATIONS:
            key: SeedResultKey = group + (configuration.name,)
            if key not in seed_results:
                continue
            values = seed_values(seed_results[key], key)
            deltas = values - baseline
            mean_value = float(np.mean(values))
            pvalue = (
                1.0
                if configuration.name == BASELINE
                else paired_wilcoxon_two_sided(values, baseline)
            )
            dataset, scenario, target_mode, device_group, error_column = group
            row: dict[str, object] = {
                "dataset": dataset,
                "scenario": scenario,
                "target_mode": target_mode,
                "device_group": device_group,
                "error_column": error_column,
                "configuration": configuration.name,
                "variant": configuration.variant,
                "seeds": len(EXPERIMENT_SEEDS),
                "seed_values": ",".join(f"{value:.9g}" for value in values),
                "mean_error": mean_value,
                "std_error": float(np.std(values, ddof=1)),
                "mean_delta": float(np.mean(deltas)),
                "std_delta": float(np.std(deltas, ddof=1)),
                "relative_improvement_percent": (
                    (mean_baseline - mean_value) / mean_baseline * 100.0
                    if mean_baseline
                    else 0.0
                ),
                "wilcoxon_pvalue": pvalue,
                "significant_0_05": configuration.name != BASELINE and pvalue < 0.05,
            }
            if oracle is not None and configuration in ESTIMATED_CONFIGURATIONS:
                mean_oracle = float(np.mean(oracle))
                oracle_gain = mean_baseline - mean_oracle
                oracle_pvalue = paired_wilcoxon_two_sided(values, oracle)
                row.update(
                    {
                        "mean_oracle_gap": float(np.mean(values - oracle)),
                        "recovered_oracle_gain_percent": (
                            (mean_baseline - mean_value) / oracle_gain * 100.0
                            if oracle_gain > 0.0
                            else math.nan
                        ),
                        "oracle_wilcoxon_pvalue": oracle_pvalue,
                        "differs_from_oracle_0_05": oracle_pvalue < 0.05,
                    }
                )
            counterpart_key: SeedResultKey = group + (str(configuration.counterpart),)
            if configuration.counterpart is not None and counterpart_key in seed_results:
                counterpart = seed_values(seed_results[counterpart_key], counterpart_key)
                counterpart_pvalue = paired_wilcoxon_two_sided(values, counterpart)
                row.update(
                    {
                        "counterpart": configuration.counterpart,
                        "mean_counterpart_delta": float(np.mean(values - counterpart)),
                        "counterpart_wilcoxon_pvalue": counterpart_pvalue,
                        "differs_from_counterpart_0_05": counterpart_pvalue < 0.05,
                    }
                )
            rows.append(row)
    output_path = out_dir / "seed_summary.csv"
    write_csv(output_path, rows)
    print(f"Wrote {len(rows)} multi-seed summaries; path={output_path}")
    return rows


def latex_cell(row: dict[str, object] | None, bold: bool) -> str:
    if row is None:
        return "--"
    mean = float(row["mean_error"])
    std = float(row["std_error"])
    if row["configuration"] == BASELINE:
        body = f"{mean:.3f} \\pm {std:.3f}"
    else:
        delta = float(row["mean_delta"])
        improvement = float(row["relative_improvement_percent"])
        body = (
            f"{mean:.3f} \\pm {std:.3f} "
            f"({delta:+.3f}; {improvement:+.2f}\\%)"
        )
        if bool(row["significant_0_05"]):
            body += r"^{\checkmark}"
    return f"$\\mathbf{{{body}}}$" if bold else f"${body}$"


def results_table_lines(
    by_key: dict[tuple[str, ...], dict[str, object]],
    table_rows: list[tuple[str, tuple[str, str, str, str, str]]],
    caption: str,
    label: str,
) -> list[str]:
    # Columns: the baseline, then the configurations trained with ground-truth
    # visibility (oracle first), then those trained on estimates.
    ground_truth_count = sum(
        1
        for configuration in CONFIGURATIONS
        if configuration.name != BASELINE and not configuration.trained_on_estimates
    )
    estimate_count = len(ESTIMATE_TRAINED_CONFIGURATIONS)
    ground_truth_end = 2 + ground_truth_count
    estimate_end = ground_truth_end + estimate_count
    headers = " & ".join(configuration.column_label for configuration in CONFIGURATIONS)
    lines = [
        r"\begin{table*}[htbp]",
        r"    \centering",
        rf"    \caption{{{caption}}}",
        rf"    \label{{{label}}}",
        r"    \small",
        r"    \resizebox{\textwidth}{!}{%",
        rf"    \begin{{tabular}}{{l{'c' * len(CONFIGURATIONS)}}}",
        r"        \toprule",
        (
            rf"        & & \multicolumn{{{ground_truth_count}}}{{c}}"
            r"{Trained with ground-truth visibility} "
            rf"& \multicolumn{{{estimate_count}}}{{c}}"
            r"{Trained with estimated visibility} \\"
        ),
        (
            rf"        \cmidrule(lr){{3-{ground_truth_end}}} "
            rf"\cmidrule(lr){{{ground_truth_end + 1}-{estimate_end}}}"
        ),
        rf"        Dataset/scenario & {headers} \\",
        r"        \midrule",
    ]
    for row_label, prefix in table_rows:
        rows = [by_key.get(prefix + (configuration.name,)) for configuration in CONFIGURATIONS]
        # Bold the lowest mean error among the configurations deployable
        # without oracle information, at the reported precision.
        deployable_means = [
            round(float(row["mean_error"]), 3)
            for configuration, row in zip(CONFIGURATIONS, rows)
            if row is not None and configuration.name != ORACLE
        ]
        best = min(deployable_means) if deployable_means else None
        cells = [
            latex_cell(
                row,
                row is not None
                and configuration.name != ORACLE
                and round(float(row["mean_error"]), 3) == best,
            )
            for configuration, row in zip(CONFIGURATIONS, rows)
        ]
        lines.append(f"        {row_label} & " + " & ".join(cells) + r" \\")
    lines.extend([r"        \bottomrule", r"    \end{tabular}%", r"    }", r"\end{table*}", ""])
    return lines


def generate_latex_tables(
    tex_dir: Path,
    summary_rows: list[dict[str, object]],
) -> None:
    by_key = {
        (
            row["dataset"],
            row["scenario"],
            row["target_mode"],
            row["device_group"],
            row["error_column"],
            row["configuration"],
        ): row
        for row in summary_rows
    }
    caption_common = (
        r"Visibility-aware models are either trained with ground-truth "
        r"visibility and evaluated with ground-truth (oracle) or estimated "
        r"visibility, or trained and evaluated with estimated visibility "
        r"(continuous regressor output or classifier probabilities; "
        r"out-of-fold estimates on the training set). The classifier expected "
        r"value is the expected visibility under the classifier class "
        r"probabilities. "
        r"Visibility cells also report $(\Delta e;I_{\mathrm{rel}})$ with respect "
        r"to the model without visibility. A check mark denotes a significant "
        r"two-sided paired Wilcoxon test across seeds against the model without "
        r"visibility ($p<0.05$). The lowest mean error among the configurations "
        r"that do not use oracle information is shown in bold."
    )
    tex_dir.mkdir(parents=True, exist_ok=True)

    feng_lines = results_table_lines(
        by_key,
        [
            (
                f"{dataset}/{scenario.replace('_', chr(92) + '_')}",
                (dataset, scenario, "xy", "all", "error_2d"),
            )
            for dataset, scenario in FENG_TABLE_SCENARIOS
        ],
        caption=(
            r"Mean $\pm$ standard deviation of the 2D positioning error over "
            f"{len(EXPERIMENT_SEEDS)} fixed seeds for the Feng datasets. "
            + caption_common
        ),
        label="tab:rq3_feng_estimated_visibility_results",
    )
    feng_path = tex_dir / "rq3_feng_estimated_visibility_results.tex"
    feng_path.write_text("\n".join(feng_lines))

    uv_lines = results_table_lines(
        by_key,
        [
            (scenario.upper(), ("uvindoorloc", scenario, "xyz", "all", "error_3d"))
            for scenario in UVINDOORLOC_SCENARIOS
        ],
        caption=(
            r"Mean $\pm$ standard deviation of the 3D positioning error over "
            f"{len(EXPERIMENT_SEEDS)} fixed seeds for the combined-device "
            r"UVIndoorLoc XYZ models. "
            + caption_common
        ),
        label="tab:rq3_uvindoorloc_estimated_visibility_results",
    )
    uv_path = tex_dir / "rq3_uvindoorloc_estimated_visibility_results.tex"
    uv_path.write_text("\n".join(uv_lines))
    print(f"Wrote LaTeX tables: {feng_path}, {uv_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the RQ3 positioning comparison: RQ1 visibility-aware models "
            "and models trained on out-of-fold estimates, evaluated with RQ2 "
            "visibility estimates against conventional fingerprinting and the "
            "ground-truth visibility oracle."
        )
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them.")
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Generate summaries and LaTeX tables from existing per-seed results.",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Root of the per-seed RQ1 positioning models.",
    )
    parser.add_argument(
        "--estimate-trained-models-dir",
        type=Path,
        default=DEFAULT_ESTIMATE_TRAINED_MODELS_DIR,
        help="Root of the per-seed positioning models trained on estimated visibility.",
    )
    parser.add_argument(
        "--visibility-out-root",
        type=Path,
        default=DEFAULT_VISIBILITY_OUT_ROOT,
        help="Root of the per-seed RQ2 visibility regressor and classifier outputs.",
    )
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--tex-dir", type=Path, default=DEFAULT_TEX_DIR)
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Skip per-seed figure generation; tables and summaries are still generated.",
    )
    parser.add_argument(
        "--configurations",
        nargs="+",
        choices=[configuration.name for configuration in CONFIGURATIONS],
        help=(
            "Run inference only for these configurations, keeping the existing "
            "per-seed results of the others (default: all, from scratch). "
            "Summaries and tables always include every configuration."
        ),
    )
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help=(
            "Extra argument passed to every positioning.py call. "
            "Use multiple times, e.g. --extra-arg --data-dir --extra-arg data/processed."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["MPLCONFIGDIR"] = str(args.out_dir / ".matplotlib")
    jobs = build_jobs()
    seed_out_dirs = {
        seed: args.out_dir / "seeds" / seed_name(seed) for seed in EXPERIMENT_SEEDS
    }

    selected = (
        CONFIGURATIONS
        if args.configurations is None
        else tuple(
            configuration
            for configuration in CONFIGURATIONS
            if configuration.name in args.configurations
        )
    )
    needs_estimate_trained_models = any(
        configuration.trained_on_estimates for configuration in selected
    )

    if not args.summarize_only:
        for seed_index, seed in enumerate(EXPERIMENT_SEEDS, start=1):
            name = seed_name(seed)
            seed_out_dir = seed_out_dirs[seed]
            seed_models_dir = args.models_dir / "seeds" / name
            seed_estimate_trained_models_dir = args.estimate_trained_models_dir / "seeds" / name
            seed_figures_dir = args.figures_dir / "seeds" / name
            print(
                f"\n=== Seed {seed} ({seed_index}/{len(EXPERIMENT_SEEDS)}) ===",
                flush=True,
            )
            if not args.dry_run and not seed_models_dir.is_dir():
                raise SystemExit(
                    f"Missing RQ1 positioning models: {seed_models_dir}. "
                    "Run run_experiments_rq1.py first."
                )
            if (
                not args.dry_run
                and needs_estimate_trained_models
                and not seed_estimate_trained_models_dir.is_dir()
            ):
                raise SystemExit(
                    f"Missing positioning models trained on estimates: "
                    f"{seed_estimate_trained_models_dir}. "
                    "Run run_experiments_estimate_training.py first."
                )

            if args.configurations is None:
                reset_generated_results(seed_out_dir, seed_figures_dir, args.dry_run)
            else:
                # Keep the other configurations; figures are regenerated below.
                for configuration in selected:
                    reset_generated_results(
                        seed_out_dir / configuration.name, seed_figures_dir, args.dry_run
                    )
            predictions_dirs = prepare_visibility_predictions(
                name=name,
                seed_out_dir=seed_out_dir,
                visibility_out_root=args.visibility_out_root,
                dry_run=args.dry_run,
            )

            print(f"\nRunning inference for seed {seed}", flush=True)
            for index, job in enumerate(jobs, start=1):
                print(f"\n[seed {seed} test {index}/{len(jobs)}]", flush=True)
                for configuration in selected:
                    command = build_positioning_command(
                        job=job,
                        configuration=configuration,
                        out_dir=seed_out_dir / configuration.name,
                        models_dir=(
                            seed_estimate_trained_models_dir
                            if configuration.trained_on_estimates
                            else seed_models_dir
                        ),
                        visibility_predictions_dir=(
                            predictions_dirs[configuration.estimator]
                            if configuration.estimator is not None
                            else None
                        ),
                        seed=seed,
                        extra_args=args.extra_arg,
                    )
                    run_command(command, args.dry_run)

            if args.dry_run:
                continue
            grouped = read_configuration_errors(seed_out_dir)
            if not grouped:
                raise SystemExit(f"No prediction CSVs with errors were found in {seed_out_dir}")
            if not args.skip_figures:
                print(f"\nGenerating figures for seed {seed}", flush=True)
                generate_figures(seed_out_dir, seed_figures_dir, grouped)
            print(f"\nRunning sample-level Wilcoxon tests for seed {seed}", flush=True)
            generate_wilcoxon_tests(seed_out_dir, grouped)

    if args.dry_run:
        print(f"\nWould aggregate fixed seeds: {', '.join(map(str, EXPERIMENT_SEEDS))}")
        return

    print("\nAggregating independent seed results", flush=True)
    seed_results = read_configuration_seed_errors(seed_out_dirs)
    summary_rows = generate_seed_summary(args.out_dir, seed_results)
    generate_latex_tables(args.tex_dir, summary_rows)


if __name__ == "__main__":
    main()
