#!/usr/bin/env python3
"""Run the RQ2 visibility experiments over the shared experiment seeds."""

from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiment_seeds import load_experiment_seeds


REPOSITORY_DIR = Path(__file__).resolve().parent
VISIBILITY_REGRESSOR = REPOSITORY_DIR / "visibility_regressor.py"
VISIBILITY_CLASSIFIER = REPOSITORY_DIR / "visibility_classifier.py"
EXPERIMENT_SEEDS = load_experiment_seeds()
DEFAULT_TEX_DIR = Path("tex")
# Confusion matrices are drawn at their size in the paper, in inches: four per
# row for the two-class scenarios (0.24 of the text width) and three per row for
# the three-class ones (0.32).
CONFUSION_FIGSIZE = {2: (1.72, 1.48), 3: (2.29, 1.83)}
CONFUSION_FONT_SIZE = 7
CONFUSION_CLASS_NAMES = {"Partial_NLoS": "Partial", "Full_NLoS": "Full"}
os.environ.setdefault("MPLCONFIGDIR", str(Path("out/rq2/.matplotlib")))


def run_experiment(
    script: Path,
    *,
    out_dir: Path,
    models_dir: Path,
    figures_dir: Path,
    seed: int,
    extra_args: list[str],
    skip_training: bool,
    dry_run: bool,
) -> None:
    command = [
        sys.executable,
        str(script),
        "--test",
        *extra_args,
        "--out-dir",
        str(out_dir),
        "--models-dir",
        str(models_dir),
        "--figures-dir",
        str(figures_dir),
        "--seed",
        str(seed),
    ]
    if not skip_training:
        command.insert(2, "--train")
    print(" ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, check=True, cwd=REPOSITORY_DIR)


def seed_directory(root: Path, experiment: str, seed: int) -> Path:
    return root / experiment / "seeds" / f"seed_{seed:03d}"


def mean_std(values: list[float]) -> tuple[float, float]:
    if len(values) != len(EXPERIMENT_SEEDS):
        raise ValueError(
            f"Expected {len(EXPERIMENT_SEEDS)} seed values, found {len(values)}"
        )
    return statistics.mean(values), statistics.stdev(values)


def classification_seed_results(
    out_root: Path,
    experiment: str,
    accuracy_column: str,
    weighted_f1_column: str,
) -> dict[tuple[str, str], list[tuple[float, float]]]:
    """Read per-seed accuracy and weighted F1 from a confusion summary.

    The classifier stores test metrics with a ``test_`` prefix, whereas the
    regressor stores the metrics of its discretized predictions without it.
    """
    results: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for seed in EXPERIMENT_SEEDS:
        path = seed_directory(out_root, experiment, seed) / "confusion_summary.csv"
        with path.open(newline="") as file:
            for row in csv.DictReader(file):
                results[(row["dataset"], row["scenario"])].append(
                    (float(row[accuracy_column]), float(row[weighted_f1_column]))
                )
    return dict(results)


def regressor_seed_results(
    out_root: Path,
) -> dict[tuple[str, str], list[tuple[float, float]]]:
    results: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for seed in EXPERIMENT_SEEDS:
        path = (
            seed_directory(out_root, "visibility_regressor", seed)
            / "test_metrics.csv"
        )
        pooled: dict[tuple[str, str], list[float]] = defaultdict(
            lambda: [0.0, 0.0, 0.0]
        )
        with path.open(newline="") as file:
            for row in csv.DictReader(file):
                key = (row["dataset"], row["scenario"])
                weight = float(row["rows"])
                pooled[key][0] += weight
                pooled[key][1] += weight * float(row["test_mae"])
                pooled[key][2] += weight * float(row["test_rmse"]) ** 2
        for key, (weight, mae_sum, squared_error_sum) in pooled.items():
            results[key].append(
                (mae_sum / weight, math.sqrt(squared_error_sum / weight))
            )
    return dict(results)


def classifier_expected_visibility(
    row: dict[str, str], ap_count: int, class_count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Expected visibility of one classifier prediction row and its target.

    Class ``c`` of ``C`` ordered classes (LoS first, Full NLoS last) has the
    visibility level ``c / (C - 1)``, the regressor target scale, so the
    expected value is ``sum_c p_c c / (C - 1)``: ``p(NLoS)`` for Feng.
    """
    levels = np.arange(class_count, dtype=np.float64) / (class_count - 1)
    expected = np.empty(ap_count, dtype=np.float64)
    targets = np.empty(ap_count, dtype=np.float64)
    for ap_index in range(ap_count):
        ap = ap_index + 1
        probabilities = np.asarray(
            [float(row[f"prob_{ap}_{label}"]) for label in row_labels(row, ap)],
            dtype=np.float64,
        )
        expected[ap_index] = float(probabilities @ levels)
        targets[ap_index] = int(row[f"target{ap}"]) / (class_count - 1)
    return expected, targets


def row_labels(row: dict[str, str], ap: int) -> list[str]:
    # DictReader preserves the file column order, which follows the class order.
    prefix = f"prob_{ap}_"
    return [name[len(prefix):] for name in row if name.startswith(prefix)]


def classifier_continuous_seed_results(
    out_root: Path,
) -> dict[tuple[str, str], list[tuple[float, float]]]:
    """Per-seed MAE and RMSE of the classifier expected visibility.

    Errors are pooled over all test sample--AP pairs of a scenario, as for the
    regressor MAE and RMSE.
    """
    results: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for seed in EXPERIMENT_SEEDS:
        predictions_dir = (
            seed_directory(out_root, "visibility_classifier", seed) / "predictions"
        )
        paths = sorted(predictions_dir.glob("*/*/*/*_predictions.csv"))
        if not paths:
            raise SystemExit(f"No classifier predictions found in {predictions_dir}")
        pooled: dict[tuple[str, str], list[float]] = defaultdict(
            lambda: [0.0, 0.0, 0.0]
        )
        for path in paths:
            with path.open(newline="") as file:
                reader = csv.DictReader(file)
                fieldnames = reader.fieldnames or []
                ap_count = sum(
                    1
                    for name in fieldnames
                    if name.startswith("class") and name[5:].isdigit()
                )
                class_count = sum(1 for name in fieldnames if name.startswith("prob_1_"))
                if "target1" not in fieldnames:
                    raise SystemExit(f"Classifier predictions without targets: {path}")
                for row in reader:
                    expected, targets = classifier_expected_visibility(
                        row, ap_count, class_count
                    )
                    errors = expected - targets
                    key = (row["dataset"], row["scenario"])
                    pooled[key][0] += errors.size
                    pooled[key][1] += float(np.abs(errors).sum())
                    pooled[key][2] += float((errors**2).sum())
        for key, (count, absolute_sum, squared_sum) in pooled.items():
            results[key].append((absolute_sum / count, math.sqrt(squared_sum / count)))
    return dict(results)


def display_name(dataset: str, scenario: str) -> tuple[str, str]:
    dataset_name = {
        "feng1": "Feng1",
        "feng2": "Feng2",
        "uvindoorloc": "UVIndoorLoc",
    }.get(dataset, dataset)
    scenario_name = scenario.replace("_", " ").capitalize()
    return dataset_name, scenario_name


def format_metric(
    values: list[float], significant: bool = False, bold: bool = False
) -> str:
    mean, std = mean_std(values)
    mark = r"^{\checkmark}" if significant else ""
    body = rf"{mean:.4f} \pm {std:.4f}{mark}"
    return rf"$\mathbf{{{body}}}$" if bold else f"${body}$"


def paired_wilcoxon_two_sided(first: list[float], second: list[float]) -> float:
    try:
        from scipy.stats import wilcoxon
    except ImportError as exc:
        raise SystemExit("scipy is required to compute the Wilcoxon test") from exc
    differences = np.asarray(first) - np.asarray(second)
    if np.all(differences == 0.0):
        return 1.0
    return float(wilcoxon(differences, alternative="two-sided").pvalue)


def compare_classification_results(
    reference: dict[tuple[str, str], list[tuple[float, float]]],
    candidate: dict[tuple[str, str], list[tuple[float, float]]],
    output_path: Path,
    metrics: tuple[str, str] = ("accuracy", "weighted_f1"),
    description: str = "classifier vs discretized regressor",
) -> dict[tuple[str, str], tuple[bool, bool]]:
    """Paired Wilcoxon tests of two per-seed metrics across seeds.

    ``reference`` holds the classifier and ``candidate`` the regressor
    results. Returns, per scenario, whether each metric differs significantly
    (p<0.05) between the two models.
    """
    rows: list[dict[str, object]] = []
    significance: dict[tuple[str, str], tuple[bool, bool]] = {}
    for key in sorted(candidate):
        if key not in reference:
            continue
        pvalues = []
        row: dict[str, object] = {"dataset": key[0], "scenario": key[1]}
        for index, metric in enumerate(metrics):
            reference_values = [value[index] for value in reference[key]]
            candidate_values = [value[index] for value in candidate[key]]
            pvalue = paired_wilcoxon_two_sided(candidate_values, reference_values)
            pvalues.append(pvalue)
            row[f"classifier_{metric}"] = statistics.mean(reference_values)
            row[f"regressor_{metric}"] = statistics.mean(candidate_values)
            row[f"{metric}_wilcoxon_pvalue"] = pvalue
        significance[key] = (pvalues[0] < 0.05, pvalues[1] < 0.05)
        rows.append(row)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {description} tests: {output_path}")
    return significance


def classification_table_lines(
    results: dict[tuple[str, str], list[tuple[float, float]]],
    caption: str,
    label: str,
    significance: dict[tuple[str, str], tuple[bool, bool]] | None = None,
) -> list[str]:
    lines = [
        r"\begin{table}[t]",
        r"    \centering",
        rf"    \caption{{{caption}}}",
        rf"    \label{{{label}}}",
        r"    \setlength{\tabcolsep}{4pt}",
        r"    \begin{tabular}{llcc}",
        r"        \toprule",
        r"        Dataset & Scenario & Accuracy & Weighted F1 \\",
        r"        \midrule",
    ]
    for (dataset, scenario), values in sorted(results.items()):
        dataset_name, scenario_name = display_name(dataset, scenario)
        accuracy_mark, f1_mark = (significance or {}).get(
            (dataset, scenario), (False, False)
        )
        lines.append(
            f"        {dataset_name} & {scenario_name} & "
            f"{format_metric([value[0] for value in values], accuracy_mark)} & "
            f"{format_metric([value[1] for value in values], f1_mark)} \\\\"
        )
    lines.extend([r"        \bottomrule", r"    \end{tabular}", r"\end{table}", ""])
    return lines


def classification_comparison_lines(
    classifier: dict[tuple[str, str], list[tuple[float, float]]],
    regressor: dict[tuple[str, str], list[tuple[float, float]]],
    significance: dict[tuple[str, str], tuple[bool, bool]],
) -> list[str]:
    """Side-by-side table of the classifier and the discretized regressor."""
    return comparison_table_lines(
        classifier,
        regressor,
        significance,
        caption=(
            r"Propagation-visibility classification performance of "
            r"the visibility classifier and of the discretized visibility "
            f"regressor over {len(EXPERIMENT_SEEDS)} independent seeds. "
            r"Regressor estimates are mapped to visibility classes using the "
            r"thresholds of Section~\ref{sec:visibility_regressor}. Values "
            r"report mean $\pm$ sample standard deviation over all test "
            r"sample--AP pairs. For each metric, the higher mean is shown in "
            r"bold, and a check mark denotes a significant difference between "
            r"the two models according to a two-sided paired Wilcoxon test "
            r"across seeds ($p<0.05$)."
        ),
        label="tab:rq2_visibility_classification_comparison",
        metric_headers=("Accuracy", r"Weighted $F_1$"),
        higher_is_better=True,
    )


def continuous_comparison_lines(
    classifier: dict[tuple[str, str], list[tuple[float, float]]],
    regressor: dict[tuple[str, str], list[tuple[float, float]]],
    significance: dict[tuple[str, str], tuple[bool, bool]],
) -> list[str]:
    """Side-by-side table of the classifier expected visibility and the
    continuous regressor estimates."""
    return comparison_table_lines(
        classifier,
        regressor,
        significance,
        caption=(
            r"Continuous propagation-visibility estimation performance of the "
            r"visibility classifier and of the visibility regressor over "
            f"{len(EXPERIMENT_SEEDS)} independent seeds. The classifier "
            r"estimate is the expected visibility under its predicted class "
            r"probabilities, on the visibility scale of the regressor. Values "
            r"report mean $\pm$ sample standard deviation over all test "
            r"sample--AP pairs. For each metric, the lower mean is shown in "
            r"bold, and a check mark denotes a significant difference between "
            r"the two models according to a two-sided paired Wilcoxon test "
            r"across seeds ($p<0.05$)."
        ),
        label="tab:rq2_visibility_continuous_comparison",
        metric_headers=("MAE", "RMSE"),
        higher_is_better=False,
    )


def comparison_table_lines(
    classifier: dict[tuple[str, str], list[tuple[float, float]]],
    regressor: dict[tuple[str, str], list[tuple[float, float]]],
    significance: dict[tuple[str, str], tuple[bool, bool]],
    *,
    caption: str,
    label: str,
    metric_headers: tuple[str, str],
    higher_is_better: bool,
) -> list[str]:
    """Side-by-side table of two metrics for the classifier and the regressor.

    For each metric, the better mean (at the reported precision) is bold, and
    a significant paired Wilcoxon difference is marked on the bold value.
    """
    lines = [
        r"\begin{table*}[t]",
        r"    \centering",
        rf"    \caption{{{caption}}}",
        rf"    \label{{{label}}}",
        r"    \begin{tabular}{llcccc}",
        r"        \toprule",
        (
            rf"        & & \multicolumn{{2}}{{c}}{{{metric_headers[0]}}} "
            rf"& \multicolumn{{2}}{{c}}{{{metric_headers[1]}}} \\"
        ),
        r"        \cmidrule(lr){3-4} \cmidrule(lr){5-6}",
        r"        Dataset & Scenario & Classifier & Regressor & Classifier & Regressor \\",
        r"        \midrule",
    ]
    sign = 1.0 if higher_is_better else -1.0
    for key in sorted(classifier):
        if key not in regressor:
            continue
        dataset_name, scenario_name = display_name(*key)
        cells = []
        for index in range(2):
            classifier_values = [value[index] for value in classifier[key]]
            regressor_values = [value[index] for value in regressor[key]]
            classifier_mean = sign * round(statistics.mean(classifier_values), 4)
            regressor_mean = sign * round(statistics.mean(regressor_values), 4)
            significant = significance[key][index]
            classifier_best = classifier_mean >= regressor_mean
            regressor_best = regressor_mean >= classifier_mean
            cells.append(
                format_metric(
                    classifier_values,
                    significant and classifier_best,
                    classifier_best,
                )
            )
            cells.append(
                format_metric(
                    regressor_values,
                    significant and regressor_best,
                    regressor_best,
                )
            )
        lines.append(
            f"        {dataset_name} & {scenario_name} & " + " & ".join(cells) + r" \\"
        )
    lines.extend([r"        \bottomrule", r"    \end{tabular}", r"\end{table*}", ""])
    return lines


def generate_latex_tables(out_root: Path, tex_dir: Path) -> None:
    classifier = classification_seed_results(
        out_root, "visibility_classifier", "test_accuracy", "test_weighted_f1"
    )
    discretized_regressor = classification_seed_results(
        out_root, "visibility_regressor", "accuracy", "weighted_f1"
    )
    significance = compare_classification_results(
        classifier,
        discretized_regressor,
        out_root / "rq2" / "classifier_vs_discretized_regressor_wilcoxon.csv",
    )
    comparison_lines = classification_comparison_lines(
        classifier, discretized_regressor, significance
    )
    # Separate per-model tables, kept alongside the comparison table.
    classifier_lines = classification_table_lines(
        classifier,
        caption=(
            r"Propagation-visibility classification performance over "
            f"{len(EXPERIMENT_SEEDS)} independent seeds. Values report mean "
            r"$\pm$ sample standard deviation over all test sample--AP pairs."
        ),
        label="tab:rq2_visibility_classifier",
    )
    discretized_regressor_lines = classification_table_lines(
        discretized_regressor,
        caption=(
            r"Propagation-visibility classification performance of the "
            r"discretized regressor predictions over "
            f"{len(EXPERIMENT_SEEDS)} independent seeds. Continuous estimates "
            r"are mapped to visibility classes using the thresholds of "
            r"Section~\ref{sec:visibility_regressor}. Values report mean "
            r"$\pm$ sample standard deviation over all test sample--AP pairs. "
            r"A check mark denotes a significant difference from the "
            r"classifier according to a two-sided paired Wilcoxon test across "
            r"seeds ($p<0.05$)."
        ),
        label="tab:rq2_visibility_regressor_discretized",
        significance=significance,
    )

    regressor = regressor_seed_results(out_root)
    regressor_lines = [
        r"\begin{table}[t]",
        r"    \centering",
        (
            r"    \caption{Continuous propagation-visibility estimation performance "
            f"over {len(EXPERIMENT_SEEDS)} independent seeds. Values report mean "
            r"$\pm$ sample standard deviation over all test sample--AP pairs. "
            r"Lower values are better.}"
        ),
        r"    \label{tab:rq2_visibility_regressor}",
        r"    \setlength{\tabcolsep}{4pt}",
        r"    \begin{tabular}{llcc}",
        r"        \toprule",
        r"        Dataset & Scenario & MAE & RMSE \\",
        r"        \midrule",
    ]
    for (dataset, scenario), values in sorted(regressor.items()):
        dataset_name, scenario_name = display_name(dataset, scenario)
        regressor_lines.append(
            f"        {dataset_name} & {scenario_name} & "
            f"{format_metric([value[0] for value in values])} & "
            f"{format_metric([value[1] for value in values])} \\\\"
        )
    regressor_lines.extend(
        [r"        \bottomrule", r"    \end{tabular}", r"\end{table}", ""]
    )

    classifier_continuous = classifier_continuous_seed_results(out_root)
    continuous_significance = compare_classification_results(
        classifier_continuous,
        regressor,
        out_root / "rq2" / "classifier_expected_vs_regressor_wilcoxon.csv",
        metrics=("mae", "rmse"),
        description="classifier expected visibility vs regressor",
    )
    continuous_lines = continuous_comparison_lines(
        classifier_continuous, regressor, continuous_significance
    )

    tex_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "rq2_visibility_classification_comparison.tex": comparison_lines,
        "rq2_visibility_continuous_comparison.tex": continuous_lines,
        "rq2_visibility_classifier_results.tex": classifier_lines,
        "rq2_visibility_regressor_discretized_results.tex": (
            discretized_regressor_lines
        ),
        "rq2_visibility_regressor_results.tex": regressor_lines,
    }
    for name, lines in outputs.items():
        (tex_dir / name).write_text("\n".join(lines))
    print(
        "Wrote LaTeX tables: "
        + ", ".join(str(tex_dir / name) for name in outputs)
    )


def read_confusion_counts(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open(newline="") as file:
        rows = list(csv.reader(file))
    labels = rows[0][1:-1]
    matrix = np.asarray(
        [
            [int(value) for value in row[1 : 1 + len(labels)]]
            for row in rows[1 : 1 + len(labels)]
        ],
        dtype=np.int64,
    )
    return labels, matrix


def _plot_confusion_matrix(plt, figure_path, labels, means, stds, supports) -> None:
    """Draw one matrix at its size in the paper, so that fonts are not rescaled.

    The scenario name is in the subfigure caption and the accuracy in the
    classification table, so neither is repeated in the figure.
    """
    fig, ax = plt.subplots(figsize=CONFUSION_FIGSIZE[len(labels)])
    ax.imshow(means, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    names = [CONFUSION_CLASS_NAMES.get(label, label) for label in labels]
    ticks = np.arange(len(labels))
    ax.set_xticks(ticks, labels=names)
    ax.set_yticks(
        ticks,
        labels=[f"{name}\n({support:,})" for name, support in zip(names, supports)],
    )
    ax.set_xlabel("Predicted class", labelpad=2)
    ax.set_ylabel("Actual class", labelpad=2)
    for row_index in range(len(labels)):
        for column_index in range(len(labels)):
            mean_value = means[row_index, column_index]
            std_value = stds[row_index, column_index]
            ax.text(
                column_index,
                row_index,
                f"{mean_value * 100:.1f}%\n± {std_value * 100:.1f}%",
                ha="center",
                va="center",
                color="white" if mean_value > 0.55 else "#222222",
            )
    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.0)
    ax.tick_params(which="major", length=2, pad=2)
    ax.tick_params(which="minor", bottom=False, left=False)
    fig.tight_layout(pad=0.2)
    fig.savefig(figure_path, dpi=600)
    plt.close(fig)


def generate_confusion_figures(
    out_root: Path, figures_root: Path, experiment: str
) -> None:
    """Plot mean row-normalized confusion matrices across seeds.

    For the regressor, the matrices are built from its discretized predictions.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scenario_matrices: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    scenario_labels: dict[tuple[str, str], list[str]] = {}
    for seed in EXPERIMENT_SEEDS:
        confusion_root = (
            seed_directory(out_root, experiment, seed) / "confusion_matrices"
        )
        for path in sorted(confusion_root.glob("*/*_confusion.csv")):
            dataset = path.parent.name
            scenario = path.stem.removesuffix("_confusion")
            key = (dataset, scenario)
            labels, matrix = read_confusion_counts(path)
            if key in scenario_labels and scenario_labels[key] != labels:
                raise ValueError(f"Inconsistent class labels for {dataset}/{scenario}")
            scenario_labels[key] = labels
            scenario_matrices[key].append(matrix)

    output_root = figures_root / experiment / "confusion_mean"
    output_root.mkdir(parents=True, exist_ok=True)
    for (dataset, scenario), matrices in sorted(scenario_matrices.items()):
        if len(matrices) != len(EXPERIMENT_SEEDS):
            raise ValueError(
                f"{dataset}/{scenario} has {len(matrices)} confusion matrices; "
                f"expected {len(EXPERIMENT_SEEDS)}"
            )
        stack = np.stack(matrices)
        row_totals = stack.sum(axis=2, keepdims=True)
        percentages = np.divide(
            stack,
            row_totals,
            out=np.zeros(stack.shape, dtype=float),
            where=row_totals != 0,
        )
        mean_percentages = percentages.mean(axis=0)
        std_percentages = percentages.std(axis=0, ddof=1)
        supports = stack[0].sum(axis=1)
        labels = scenario_labels[(dataset, scenario)]
        figure_path = output_root / dataset / f"{scenario}_confusion_mean.png"
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        with plt.rc_context({"font.size": CONFUSION_FONT_SIZE}):
            _plot_confusion_matrix(
                plt, figure_path, labels, mean_percentages, std_percentages, supports
            )
        print(f"Wrote mean confusion figure: {figure_path}")


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "Train and test the RQ2 visibility regressor and classifier for "
            "every seed listed in seeds.csv."
        )
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Reuse existing per-seed models and only run test evaluation.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the commands without executing them.",
    )
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Generate LaTeX tables from existing results without running models.",
    )
    parser.add_argument("--out-root", type=Path, default=Path("out"))
    parser.add_argument("--models-root", type=Path, default=Path("models"))
    parser.add_argument("--figures-root", type=Path, default=Path("figures"))
    parser.add_argument("--tex-dir", type=Path, default=DEFAULT_TEX_DIR)
    args, extra_args = parser.parse_known_args()
    return args, extra_args


def main() -> None:
    args, extra_args = parse_args()
    experiments = (
        ("visibility_regressor", VISIBILITY_REGRESSOR),
        ("visibility_classifier", VISIBILITY_CLASSIFIER),
    )

    if not args.summarize_only:
        for seed_index, seed in enumerate(EXPERIMENT_SEEDS, start=1):
            seed_name = f"seed_{seed:03d}"
            print(
                f"\n=== Seed {seed} ({seed_index}/{len(EXPERIMENT_SEEDS)}) ===",
                flush=True,
            )
            for experiment_name, script in experiments:
                print(f"\nRunning {experiment_name}", flush=True)
                run_experiment(
                    script,
                    out_dir=args.out_root / experiment_name / "seeds" / seed_name,
                    models_dir=args.models_root
                    / experiment_name
                    / "seeds"
                    / seed_name,
                    figures_dir=args.figures_root
                    / experiment_name
                    / "seeds"
                    / seed_name,
                    seed=seed,
                    extra_args=extra_args,
                    skip_training=args.skip_training,
                    dry_run=args.dry_run,
                )

    if not args.dry_run:
        generate_latex_tables(args.out_root, args.tex_dir)
        for experiment_name, _script in experiments:
            generate_confusion_figures(
                args.out_root, args.figures_root, experiment_name
            )


if __name__ == "__main__":
    main()
