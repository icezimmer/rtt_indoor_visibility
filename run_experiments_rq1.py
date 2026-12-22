#!/usr/bin/env python3
"""Run the RQ1 oracle-visibility positioning experiments."""

from __future__ import annotations

import argparse
import csv
import math
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiment_seeds import load_experiment_seeds


POSITIONING_SCRIPT = Path(__file__).with_name("positioning.py")
DEFAULT_OUT_DIR = Path("out/positioning")
DEFAULT_MODELS_DIR = Path("models/positioning")
DEFAULT_FIGURES_DIR = Path("figures/positioning")
DEFAULT_TEX_DIR = Path("tex")
# Both RQ runners read the same version-controlled list.
EXPERIMENT_SEEDS = load_experiment_seeds()
STUDY_SCENARIOS = {
    ("feng1", "apartment"),
    ("feng1", "building_floor"),
    ("feng1", "office"),
    ("feng2", "office"),
    ("uvindoorloc", "s01"),
    ("uvindoorloc", "s02"),
    ("uvindoorloc", "s03"),
}
STUDY_ERROR_LIMITS = (0.0, 7.0)
STUDY_IMPROVEMENT_LIMITS = (-65.0, 65.0)
FENG1_SCENARIOS = ("apartment", "building_floor", "office")
FENG2_SCENARIOS = ("office",)
UVINDOORLOC_SCENARIOS = ("s01", "s02", "s03")
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_OUT_DIR / ".matplotlib"))


@dataclass(frozen=True)
class ExperimentJob:
    dataset: str
    scenario: str
    include_z: bool
    uv_device_mode: str | None


def build_jobs() -> list[ExperimentJob]:
    jobs: list[ExperimentJob] = []
    for scenario in FENG1_SCENARIOS:
        jobs.append(ExperimentJob("feng1", scenario, include_z=False, uv_device_mode=None))
    for scenario in FENG2_SCENARIOS:
        jobs.append(ExperimentJob("feng2", scenario, include_z=False, uv_device_mode=None))
    for scenario in UVINDOORLOC_SCENARIOS:
        for include_z in (False, True):
            for uv_device_mode in ("combined", "per-device"):
                jobs.append(ExperimentJob("uvindoorloc", scenario, include_z, uv_device_mode))
    return jobs


def variants_for_job(job: ExperimentJob) -> list[str]:
    """Return the distinct, informative RQ1 variants for one experiment job."""
    variants = ["without_visibility", "with_visibility"]
    if job.dataset != "uvindoorloc":
        # Feng visibility is already binary, so all visibility encodings coincide.
        return variants
    if job.scenario != "s03":
        # S03 contains no Full NLoS labels, making this encoding constant zero.
        variants.append("visibility_full_nlos")
    variants.append("visibility_any_nlos")
    return variants


def build_positioning_command(
    *,
    job: ExperimentJob,
    action: str,
    variant: str,
    out_dir: Path,
    models_dir: Path,
    seed: int,
    extra_args: list[str],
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
        variant,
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
    # Keep this last so --extra-arg cannot accidentally turn RQ1 into a
    # predicted-visibility experiment (argparse resolves repeats last-one-wins).
    command.extend(["--visibility-source", "ground_truth"])
    return command


def run_command(command: list[str], dry_run: bool) -> None:
    print(" ".join(command), flush=True)
    if dry_run:
        return
    subprocess.run(command, check=True)


def reset_generated_results(out_dir: Path, figures_dir: Path, dry_run: bool) -> None:
    targets = [
        out_dir / "predictions",
        out_dir / "test_figures.csv",
        out_dir / "visibility_wilcoxon.csv",
        figures_dir,
    ]
    for target in targets:
        if not target.exists():
            continue
        print(f"Removing stale generated result: {target}", flush=True)
        if dry_run:
            continue
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()


def parse_float(value: str) -> float:
    if value == "":
        return math.nan
    return float(value)


def read_prediction_errors(
    predictions_dir: Path,
) -> dict[tuple[str, str, str, str, str], dict[str, list[float]]]:
    grouped: dict[tuple[str, str, str, str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for path in sorted(predictions_dir.glob("*/*/*/*/*/*/*_predictions.csv")):
        with path.open(newline="") as file:
            reader = csv.DictReader(file)
            fieldnames = reader.fieldnames or []
            error_columns = [name for name in ("error_2d", "error_3d") if name in fieldnames]
            if not error_columns:
                continue
            for row in reader:
                dataset = row["dataset"]
                scenario = row["scenario"]
                target_mode = row["target_mode"]
                device_group = row["device_group"]
                variant = row["variant"]
                for error_column in error_columns:
                    value = parse_float(row[error_column])
                    if math.isfinite(value):
                        key = (dataset, scenario, target_mode, device_group, error_column)
                        grouped[key][variant].append(value)
    return grouped


def wilcoxon_signed_rank_greater(differences: np.ndarray) -> tuple[float, float]:
    try:
        from scipy.stats import wilcoxon
    except ImportError as exc:
        raise SystemExit("scipy is required to compute the Wilcoxon signed-rank test") from exc

    nonzero = differences[differences != 0.0]
    if nonzero.size == 0:
        return 0.0, 1.0
    result = wilcoxon(nonzero, alternative="greater", zero_method="wilcox")
    return float(result.statistic), float(result.pvalue)


def generate_wilcoxon_tests(out_dir: Path) -> None:
    grouped = read_prediction_errors(out_dir / "predictions")
    if not grouped:
        raise SystemExit("No prediction CSVs with errors were found")

    rows: list[dict[str, object]] = []
    for (dataset, scenario, target_mode, device_group, error_column), values_by_variant in sorted(grouped.items()):
        if "without_visibility" not in values_by_variant or "with_visibility" not in values_by_variant:
            continue

        without = np.asarray(values_by_variant["without_visibility"], dtype=np.float64)
        with_visibility = np.asarray(values_by_variant["with_visibility"], dtype=np.float64)
        if without.shape != with_visibility.shape:
            raise ValueError(
                "Cannot run paired Wilcoxon with different sample counts for "
                f"{dataset}/{scenario}/{target_mode}/{device_group}/{error_column}: "
                f"{without.size} vs {with_visibility.size}"
            )

        differences = without - with_visibility
        statistic, pvalue = wilcoxon_signed_rank_greater(differences)
        rows.append(
            {
                "dataset": dataset,
                "scenario": scenario,
                "target_mode": target_mode,
                "device_group": device_group,
                "error_column": error_column,
                "alternative": "without_visibility_error > with_visibility_error",
                "n": int(differences.size),
                "n_nonzero": int(np.count_nonzero(differences)),
                "mean_without": float(np.mean(without)),
                "mean_with": float(np.mean(with_visibility)),
                "median_without": float(np.median(without)),
                "median_with": float(np.median(with_visibility)),
                "mean_delta": float(np.mean(differences)),
                "median_delta": float(np.median(differences)),
                "improved_fraction": float(np.mean(differences > 0.0)),
                "worse_fraction": float(np.mean(differences < 0.0)),
                "wilcoxon_statistic": statistic,
                "wilcoxon_pvalue": pvalue,
                "significant_0_05": pvalue < 0.05,
            }
        )

    output_path = out_dir / "visibility_wilcoxon.csv"
    write_csv(output_path, rows)
    print(f"Wrote {len(rows)} Wilcoxon tests; path={output_path}")


def variant_label(variant: str) -> str:
    return {
        "without_visibility": "Without visibility",
        "with_visibility": "Ternary visibility",
        "visibility_full_nlos": "Full NLoS",
        "visibility_any_nlos": "Any NLoS",
    }.get(variant, variant)


def ordered_variants(values_by_variant: dict[str, list[float]]) -> list[str]:
    preferred = [
        "without_visibility",
        "with_visibility",
        "visibility_full_nlos",
        "visibility_any_nlos",
    ]
    return [name for name in preferred if name in values_by_variant] + [
        name for name in sorted(values_by_variant) if name not in preferred
    ]


def error_summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float32)
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "rmse": float(np.sqrt(np.mean(array**2))),
        "p95": float(np.percentile(array, 95)),
    }


def plot_error_cdf(
    figure_path: Path,
    title: str,
    values_by_variant: dict[str, list[float]],
    error_label: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=160)
    for variant in ordered_variants(values_by_variant):
        values = np.sort(np.asarray(values_by_variant[variant], dtype=np.float32))
        if values.size == 0:
            continue
        y = np.arange(1, values.size + 1) / values.size
        ax.plot(values, y, linewidth=2, label=variant_label(variant))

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
    title: str,
    values_by_variant: dict[str, list[float]],
    error_label: str,
    y_limits: tuple[float, float] | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    variants = ordered_variants(values_by_variant)
    data = [values_by_variant[variant] for variant in variants]
    labels = [variant_label(variant) for variant in variants]

    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=160)
    ax.boxplot(data, tick_labels=labels, showfliers=False)
    ax.set_ylabel(error_label)
    if y_limits is not None:
        ax.set_ylim(*y_limits)
        ax.set_yticks(np.arange(y_limits[0], y_limits[1] + 0.1, 1.0))
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path)
    plt.close(fig)


def plot_metric_bars(
    figure_path: Path,
    title: str,
    values_by_variant: dict[str, list[float]],
    error_label: str,
    y_limits: tuple[float, float] | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = ["mean", "median", "rmse", "p95"]
    variants = ordered_variants(values_by_variant)
    x = np.arange(len(metrics))
    width = 0.36 if len(variants) <= 2 else 0.8 / len(variants)

    fig, ax = plt.subplots(figsize=(6.6, 4.2), dpi=160)
    for index, variant in enumerate(variants):
        summary = error_summary(values_by_variant[variant])
        offset = (index - (len(variants) - 1) / 2) * width
        ax.bar(x + offset, [summary[name] for name in metrics], width, label=variant_label(variant))

    ax.set_ylabel(error_label)
    if y_limits is not None:
        ax.set_ylim(*y_limits)
        ax.set_yticks(np.arange(y_limits[0], y_limits[1] + 0.1, 1.0))
    ax.set_xticks(x, labels=[name.upper() if name == "rmse" else name.capitalize() for name in metrics])
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path)
    plt.close(fig)


def plot_visibility_improvement(
    figure_path: Path,
    title: str,
    values_by_variant: dict[str, list[float]],
    y_limits: tuple[float, float] | None = None,
) -> bool:
    if "without_visibility" not in values_by_variant or "with_visibility" not in values_by_variant:
        return False

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    baseline = error_summary(values_by_variant["without_visibility"])
    visibility = error_summary(values_by_variant["with_visibility"])
    metrics = ["mean", "median", "rmse", "p95"]
    improvements = [
        ((baseline[name] - visibility[name]) / baseline[name] * 100.0) if baseline[name] else 0.0
        for name in metrics
    ]

    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=160)
    colors = ["#2e7d32" if value >= 0 else "#b3261e" for value in improvements]
    ax.bar(metrics, improvements, color=colors)
    ax.axhline(0.0, color="#222222", linewidth=1)
    ax.set_ylabel("Improvement with visibility (%)")
    if y_limits is not None:
        ax.set_ylim(*y_limits)
        ax.set_yticks(np.arange(-60.0, 60.1, 10.0))
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path)
    plt.close(fig)
    return True


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def generate_figures(out_dir: Path, figures_dir: Path) -> None:
    grouped = read_prediction_errors(out_dir / "predictions")
    if not grouped:
        raise SystemExit("No prediction CSVs with errors were found")

    figure_rows: list[dict[str, object]] = []
    for (dataset, scenario, target_mode, device_group, error_column), values_by_variant in sorted(grouped.items()):
        error_label = "Positioning error (m)"
        title_base = f"{dataset}/{scenario}/{target_mode}/{device_group} - {error_label}"
        figure_dir = figures_dir / dataset / scenario / target_mode / device_group
        figures = {
            "cdf": figure_dir / f"{error_column}_cdf.png",
            "boxplot": figure_dir / f"{error_column}_boxplot.png",
            "metrics": figure_dir / f"{error_column}_metrics.png",
            "visibility_improvement": figure_dir / f"{error_column}_visibility_improvement.png",
        }

        is_primary_study_figure = (
            (dataset, scenario) in STUDY_SCENARIOS
            and target_mode == "xy"
            and device_group == "all"
            and error_column == "error_2d"
        )
        error_limits = STUDY_ERROR_LIMITS if is_primary_study_figure else None
        improvement_limits = STUDY_IMPROVEMENT_LIMITS if is_primary_study_figure else None

        plot_error_cdf(figures["cdf"], f"{title_base} CDF", values_by_variant, error_label)
        plot_error_boxplot(
            figures["boxplot"],
            f"{title_base} boxplot",
            values_by_variant,
            error_label,
            y_limits=error_limits,
        )
        plot_metric_bars(
            figures["metrics"],
            f"{title_base} metrics",
            values_by_variant,
            error_label,
            y_limits=error_limits,
        )
        wrote_improvement = plot_visibility_improvement(
            figures["visibility_improvement"],
            f"{title_base} improvement",
            values_by_variant,
            y_limits=improvement_limits,
        )

        for figure_type in ("cdf", "boxplot", "metrics"):
            figure_rows.append(
                {
                    "dataset": dataset,
                    "scenario": scenario,
                    "target_mode": target_mode,
                    "device_group": device_group,
                    "error_column": error_column,
                    "figure_type": figure_type,
                    "figure_path": str(figures[figure_type]),
                }
            )
        if wrote_improvement:
            figure_rows.append(
                {
                    "dataset": dataset,
                    "scenario": scenario,
                    "target_mode": target_mode,
                    "device_group": device_group,
                    "error_column": error_column,
                    "figure_type": "visibility_improvement",
                    "figure_path": str(figures["visibility_improvement"]),
                }
            )

    index_path = out_dir / "test_figures.csv"
    write_csv(index_path, figure_rows)
    print(f"Wrote {len(figure_rows)} figures; index={index_path}")


SeedResultKey = tuple[str, str, str, str, str, str]


def read_seed_mean_errors(
    seed_out_dirs: dict[int, Path],
) -> dict[SeedResultKey, dict[int, float]]:
    """Read one sample-weighted mean error per seed and experiment variant."""
    totals: dict[tuple[SeedResultKey, int], list[float]] = defaultdict(
        lambda: [0.0, 0.0]
    )
    for seed, out_dir in seed_out_dirs.items():
        metrics_path = out_dir / "test_metrics.csv"
        if not metrics_path.exists():
            raise FileNotFoundError(f"Missing per-seed metrics: {metrics_path}")
        with metrics_path.open(newline="") as file:
            for row in csv.DictReader(file):
                count = int(row["rows"])
                common = (
                    row["dataset"],
                    row["scenario"],
                    row["target_mode"],
                    row["device_group"],
                )
                columns = [("error_2d", "test_2d_error_mean")]
                if row["target_mode"] == "xyz":
                    columns.append(("error_3d", "test_position_error_mean"))
                for error_column, metric_column in columns:
                    value = parse_float(row.get(metric_column, ""))
                    if not math.isfinite(value):
                        continue
                    key: SeedResultKey = common + (error_column, row["variant"])
                    aggregate = totals[(key, seed)]
                    aggregate[0] += value * count
                    aggregate[1] += count

    results: dict[SeedResultKey, dict[int, float]] = defaultdict(dict)
    for (key, seed), (weighted_sum, count) in totals.items():
        results[key][seed] = weighted_sum / count
    return results


def paired_wilcoxon_two_sided(first: np.ndarray, second: np.ndarray) -> float:
    try:
        from scipy.stats import wilcoxon
    except ImportError as exc:
        raise SystemExit("scipy is required to compute the Wilcoxon test") from exc
    differences = first - second
    if np.all(differences == 0.0):
        return 1.0
    return float(wilcoxon(differences, alternative="two-sided").pvalue)


def generate_seed_summary(
    out_dir: Path,
    seed_results: dict[SeedResultKey, dict[int, float]],
) -> list[dict[str, object]]:
    """Aggregate model performance across the fixed independent seeds."""
    rows: list[dict[str, object]] = []
    group_keys = sorted({key[:-1] for key in seed_results})
    for group in group_keys:
        baseline_key: SeedResultKey = group + ("without_visibility",)
        if baseline_key not in seed_results:
            continue
        baseline_by_seed = seed_results[baseline_key]
        for variant in (
            "without_visibility",
            "with_visibility",
            "visibility_full_nlos",
            "visibility_any_nlos",
        ):
            key: SeedResultKey = group + (variant,)
            if key not in seed_results:
                continue
            values_by_seed = seed_results[key]
            missing = sorted(set(EXPERIMENT_SEEDS) - set(values_by_seed))
            if missing:
                raise ValueError(f"{key} is missing seeds: {missing}")
            values = np.asarray(
                [values_by_seed[seed] for seed in EXPERIMENT_SEEDS], dtype=np.float64
            )
            baseline = np.asarray(
                [baseline_by_seed[seed] for seed in EXPERIMENT_SEEDS], dtype=np.float64
            )
            deltas = values - baseline
            mean_value = float(np.mean(values))
            mean_baseline = float(np.mean(baseline))
            pvalue = (
                1.0
                if variant == "without_visibility"
                else paired_wilcoxon_two_sided(values, baseline)
            )
            dataset, scenario, target_mode, device_group, error_column = group
            rows.append(
                {
                    "dataset": dataset,
                    "scenario": scenario,
                    "target_mode": target_mode,
                    "device_group": device_group,
                    "error_column": error_column,
                    "variant": variant,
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
                    "significant_0_05": variant != "without_visibility" and pvalue < 0.05,
                }
            )
    output_path = out_dir / "seed_summary.csv"
    write_csv(output_path, rows)
    print(f"Wrote {len(rows)} multi-seed summaries; path={output_path}")
    return rows


def latex_cell(row: dict[str, object], bold: bool) -> str:
    mean = float(row["mean_error"])
    std = float(row["std_error"])
    if row["variant"] == "without_visibility":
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
            row["variant"],
        ): row
        for row in summary_rows
    }
    tex_dir.mkdir(parents=True, exist_ok=True)

    feng_lines = [
        r"\begin{table}[htbp]",
        r"    \centering",
        rf"    \caption{{Mean $\pm$ standard deviation of the 2D positioning error over {len(EXPERIMENT_SEEDS)} fixed seeds for the Feng datasets. The binary-visibility column also reports $(\Delta e;I_{{\mathrm{{rel}}}})$. A check mark denotes a significant two-sided paired Wilcoxon test across seeds ($p<0.05$).}}",
        r"    \label{tab:feng_oracle_visibility_results}",
        r"    \small",
        r"    \resizebox{\columnwidth}{!}{%",
        r"    \begin{tabular}{lcc}",
        r"        \toprule",
        r"        Dataset/scenario & Without & Binary visibility \\",
        r"        \midrule",
    ]
    for dataset, scenario in (
        ("feng1", "apartment"),
        ("feng1", "building_floor"),
        ("feng1", "office"),
        ("feng2", "office"),
    ):
        prefix = (dataset, scenario, "xy", "all", "error_2d")
        baseline = by_key[prefix + ("without_visibility",)]
        binary = by_key[prefix + ("with_visibility",)]
        binary_better = float(binary["mean_error"]) < float(baseline["mean_error"])
        escaped_scenario = scenario.replace("_", "\\_")
        label = f"{dataset}/{escaped_scenario}"
        feng_lines.append(
            f"        {label} & {latex_cell(baseline, not binary_better)} "
            f"& {latex_cell(binary, binary_better)} \\\\"
        )
    feng_lines.extend(
        [r"        \bottomrule", r"    \end{tabular}%", r"    }", r"\end{table}", ""]
    )
    feng_path = tex_dir / "feng_oracle_visibility_results.tex"
    feng_path.write_text("\n".join(feng_lines))

    uv_lines = [
        r"\begin{table*}[htbp]",
        r"    \centering",
        rf"    \caption{{Mean $\pm$ standard deviation of the 3D positioning error over {len(EXPERIMENT_SEEDS)} fixed seeds for the combined-device UVIndoorLoc XYZ models. Visibility cells also report $(\Delta e;I_{{\mathrm{{rel}}}})$. A check mark denotes a significant two-sided paired Wilcoxon test across seeds ($p<0.05$). Ternary results are bold when they improve over the model without visibility.}}",
        r"    \label{tab:uvindoorloc_oracle_visibility_results}",
        r"    \small",
        r"    \resizebox{\textwidth}{!}{%",
        r"    \begin{tabular}{lcccc}",
        r"        \toprule",
        r"        Scenario & Without & Ternary & LoS/Partial vs Full & LoS vs Partial/Full \\",
        r"        \midrule",
    ]
    for scenario in UVINDOORLOC_SCENARIOS:
        prefix = ("uvindoorloc", scenario, "xyz", "all", "error_3d")
        baseline = by_key[prefix + ("without_visibility",)]
        ternary = by_key[prefix + ("with_visibility",)]
        full = by_key.get(prefix + ("visibility_full_nlos",))
        any_nlos = by_key[prefix + ("visibility_any_nlos",)]
        ternary_better = float(ternary["mean_error"]) < float(baseline["mean_error"])
        uv_lines.append(
            f"        {scenario.upper()} & {latex_cell(baseline, False)} "
            f"& {latex_cell(ternary, ternary_better)} "
            f"& {latex_cell(full, False) if full else '--'} "
            f"& {latex_cell(any_nlos, False)} \\\\"
        )
    uv_lines.extend(
        [r"        \bottomrule", r"    \end{tabular}%", r"    }", r"\end{table*}", ""]
    )
    uv_path = tex_dir / "uvindoorloc_oracle_visibility_results.tex"
    uv_path.write_text("\n".join(uv_lines))
    print(f"Wrote LaTeX tables: {feng_path}, {uv_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the RQ1 positioning comparison using ground-truth propagation "
            "visibility during both training and inference."
        )
    )
    parser.add_argument(
        "--skip",
        "--skip-training",
        action="store_true",
        help="Skip training and only run inference plus figure generation.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--tex-dir", type=Path, default=DEFAULT_TEX_DIR)
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Skip per-seed figure generation; tables and summaries are still generated.",
    )
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help=(
            "Extra argument passed to every positioning.py call. "
            "Use multiple times, e.g. --extra-arg=--epochs --extra-arg=100."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["MPLCONFIGDIR"] = str(args.out_dir / ".matplotlib")
    jobs = build_jobs()
    seed_out_dirs: dict[int, Path] = {}

    for seed_index, seed in enumerate(EXPERIMENT_SEEDS, start=1):
        seed_name = f"seed_{seed:03d}"
        seed_out_dir = args.out_dir / "seeds" / seed_name
        seed_models_dir = args.models_dir / "seeds" / seed_name
        seed_figures_dir = args.figures_dir / "seeds" / seed_name
        seed_out_dirs[seed] = seed_out_dir
        print(
            f"\n=== Seed {seed} ({seed_index}/{len(EXPERIMENT_SEEDS)}) ===",
            flush=True,
        )

        if not args.skip:
            print(f"Training {len(jobs)} experiment launches", flush=True)
            for index, job in enumerate(jobs, start=1):
                print(f"\n[seed {seed} train {index}/{len(jobs)}]", flush=True)
                for variant in variants_for_job(job):
                    command = build_positioning_command(
                        job=job,
                        action="--train",
                        variant=variant,
                        out_dir=seed_out_dir,
                        models_dir=seed_models_dir,
                        seed=seed,
                        extra_args=args.extra_arg,
                    )
                    run_command(command, args.dry_run)
        else:
            print(f"Skipping training for seed {seed}", flush=True)

        reset_generated_results(seed_out_dir, seed_figures_dir, args.dry_run)
        print(f"\nRunning inference for seed {seed}", flush=True)
        for index, job in enumerate(jobs, start=1):
            print(f"\n[seed {seed} test {index}/{len(jobs)}]", flush=True)
            for variant in variants_for_job(job):
                command = build_positioning_command(
                    job=job,
                    action="--test",
                    variant=variant,
                    out_dir=seed_out_dir,
                    models_dir=seed_models_dir,
                    seed=seed,
                    extra_args=args.extra_arg,
                )
                run_command(command, args.dry_run)

        if args.dry_run:
            continue
        if not args.skip_figures:
            print(f"\nGenerating figures for seed {seed}", flush=True)
            generate_figures(seed_out_dir, seed_figures_dir)
        print(f"\nRunning sample-level Wilcoxon tests for seed {seed}", flush=True)
        generate_wilcoxon_tests(seed_out_dir)

    if args.dry_run:
        print(f"\nWould aggregate fixed seeds: {', '.join(map(str, EXPERIMENT_SEEDS))}")
        return

    print("\nAggregating independent seed results", flush=True)
    seed_results = read_seed_mean_errors(seed_out_dirs)
    summary_rows = generate_seed_summary(args.out_dir, seed_results)
    generate_latex_tables(args.tex_dir, summary_rows)


if __name__ == "__main__":
    main()
