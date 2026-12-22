#!/usr/bin/env python3
"""Plot positioning-error CDFs aggregated over the experiment seeds.

For RQ1 (``out/positioning``) and RQ3 (``out/rq3``), the per-sample errors of
every seed are read from the prediction CSVs that the runners already write,
so no model is trained or evaluated again. For each result group (dataset,
scenario, target mode, device group and error column) and each RQ1 variant or
RQ3 configuration, the figure shows the mean of the per-seed empirical CDFs
and, as a band, their minimum and maximum. All seeds evaluate the same test
samples, so the mean curve is also the CDF of the errors of all seeds pooled.

A CSV also summarizes, per group and curve, the mean, median, RMSE and 95th
percentile of the positioning error as mean and sample standard deviation
across seeds, with the per-seed values and a two-sided paired Wilcoxon test
across seeds against the model without visibility.

For the manuscript, the script also writes the RQ1 table of the median, RMSE
and 95th-percentile error (tex/rq1_error_distribution_results.tex) and one
grid figure per experiment with the CDFs of the seven study scenarios
(figures/seed_cdfs/paper/{rq1,rq3}_cdf_grid.{pdf,png}).

Run run_experiments_rq1.py and run_experiments_rq3.py first.
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiment_seeds import load_experiment_seeds
from run_experiments_rq1 import (
    UVINDOORLOC_SCENARIOS,
    error_summary,
    paired_wilcoxon_two_sided,
    read_prediction_errors,
    write_csv,
)
import run_experiments_rq3 as rq3


EXPERIMENT_SEEDS = load_experiment_seeds()
DEFAULT_RQ1_OUT_DIR = Path("out/positioning")
DEFAULT_RQ3_OUT_DIR = Path("out/rq3")
DEFAULT_FIGURES_DIR = Path("figures/seed_cdfs")
DEFAULT_SUMMARY_PATH = Path("out/seed_cdfs/error_distribution_summary.csv")
DEFAULT_TEX_DIR = Path("tex")
GRID_POINTS = 2000
BASELINE = "without_visibility"
METRICS = ("mean", "median", "rmse", "p95")
# The seven study scenarios as in the RQ1 and RQ3 tables: 2D error for Feng,
# 3D error of the combined-device XYZ models for UVIndoorLoc.
PAPER_GROUPS: tuple[GroupKey, ...] = tuple(
    (dataset, scenario, "xy", "all", "error_2d")
    for dataset, scenario in rq3.FENG_TABLE_SCENARIOS
) + tuple(
    ("uvindoorloc", scenario, "xyz", "all", "error_3d")
    for scenario in UVINDOORLOC_SCENARIOS
)
# Curves of the paper figures: RQ1 compares the two models of its tables
# (binary visibility for Feng, ternary for UVIndoorLoc); RQ3 shows the
# baseline, the oracle and the two continuous estimators by default.
RQ1_PAPER_CURVES = ("without_visibility", "with_visibility")
RQ3_PAPER_CURVES = ("without_visibility", "oracle", "regressor", "classifier_expected")

# Fixed color per curve, shared by RQ1 and RQ3 so that the same model keeps
# its color in every figure: RQ1 "with_visibility" is the RQ3 oracle. The hues
# are the reference categorical palette of the dataviz guidelines, in its
# validated order (adjacent pairs pass the CVD and normal-vision gates).
PALETTE = (
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#e87ba4",  # magenta
    "#008300",  # green
    "#6250d6",  # violet
    "#e34948",  # red
)
RQ1_ORDER = (
    "without_visibility",
    "with_visibility",
    "visibility_full_nlos",
    "visibility_any_nlos",
)
RQ1_COLORS = dict(zip(RQ1_ORDER, PALETTE))
RQ3_ORDER = tuple(configuration.name for configuration in rq3.CONFIGURATIONS)
RQ3_COLORS = dict(zip(RQ3_ORDER, PALETTE))
# The two continuous estimators of the paper figure would otherwise get aqua
# and green, too close to tell apart: the classifier expected value takes the
# magenta of the (discrete) classifier and vice versa.
RQ3_COLORS["classifier_expected"], RQ3_COLORS["classifier"] = (
    RQ3_COLORS["classifier"],
    RQ3_COLORS["classifier_expected"],
)
# Secondary encoding, so that the curves stay distinguishable without color:
# the RQ3 oracle is dashed and the classifier expected value dash-dotted.
LINESTYLES = {rq3.ORACLE: "--", "classifier_expected": "-."}
# The thinner lines of the paper grid get longer dashes, which matplotlib
# otherwise shortens with the line width.
PAPER_LINEWIDTH = 0.9
PAPER_LINESTYLES = {rq3.ORACLE: (0, (5, 2)), "classifier_expected": (0, (6, 2, 1.2, 2))}
# Zoom of each paper panel, in its empty lower-right corner: CDF from 0.80 to
# 0.90 around the mean pooled 85th percentile of the curves.
INSET_CENTER = 0.85
INSET_HALF_HEIGHT = 0.05
INSET_BOUNDS = (0.53, 0.08, 0.44, 0.44)  # axes fraction: x0, y0, width, height
RQ3_LABELS = {configuration.name: configuration.label for configuration in rq3.CONFIGURATIONS}

GroupKey = tuple[str, str, str, str, str]
# group -> curve name -> one error array per seed, in EXPERIMENT_SEEDS order.
SeedErrors = dict[GroupKey, dict[str, list[np.ndarray]]]


def rq1_label(dataset: str, variant: str) -> str:
    """Curve names of the RQ1 tables of the manuscript."""
    if variant == "with_visibility":
        return "Ternary visibility" if dataset == "uvindoorloc" else "Binary visibility"
    return {
        "without_visibility": "Without visibility",
        "visibility_full_nlos": "LoS/Partial vs Full",
        "visibility_any_nlos": "LoS vs Partial/Full",
    }.get(variant, variant)


def seed_directory(out_dir: Path, seed: int) -> Path:
    return out_dir / "seeds" / f"seed_{seed:03d}"


def collect(per_seed: list[dict[GroupKey, dict[str, list[float]]]]) -> SeedErrors:
    """Stack the per-seed errors, keeping only curves present in every seed
    with the same number of test samples."""
    collected: SeedErrors = defaultdict(dict)
    groups = sorted({group for errors in per_seed for group in errors})
    for group in groups:
        curves = sorted({curve for errors in per_seed for curve in errors.get(group, {})})
        for curve in curves:
            arrays = [
                np.asarray(errors.get(group, {}).get(curve, []), dtype=np.float64)
                for errors in per_seed
            ]
            sizes = {array.size for array in arrays}
            if 0 in sizes:
                missing = [
                    seed for seed, array in zip(EXPERIMENT_SEEDS, arrays) if array.size == 0
                ]
                print(f"Skipping {'/'.join(group)} {curve}: missing seeds {missing}")
                continue
            if len(sizes) != 1:
                print(f"Skipping {'/'.join(group)} {curve}: sample counts differ {sorted(sizes)}")
                continue
            collected[group][curve] = arrays
    return dict(collected)


def load_rq1(out_dir: Path) -> SeedErrors:
    return collect(
        [
            read_prediction_errors(seed_directory(out_dir, seed) / "predictions")
            for seed in EXPERIMENT_SEEDS
        ]
    )


def load_rq3(out_dir: Path) -> SeedErrors:
    return collect(
        [
            rq3.read_configuration_errors(seed_directory(out_dir, seed))
            for seed in EXPERIMENT_SEEDS
        ]
    )


def cdf_band(arrays: list[np.ndarray], grid: np.ndarray) -> tuple[np.ndarray, ...]:
    """Mean, minimum and maximum of the per-seed empirical CDFs on ``grid``."""
    cdfs = np.stack(
        [
            np.searchsorted(np.sort(array), grid, side="right") / array.size
            for array in arrays
        ]
    )
    return cdfs.mean(axis=0), cdfs.min(axis=0), cdfs.max(axis=0)


def x_limit(curves: dict[str, list[np.ndarray]], quantile: float) -> float:
    """Largest pooled ``quantile`` of the errors among the curves."""
    return max(
        float(np.quantile(np.concatenate(arrays), quantile)) for arrays in curves.values()
    )


def plot_group(
    figure_base: Path,
    group: GroupKey,
    curves: dict[str, list[np.ndarray]],
    order: tuple[str, ...],
    colors: dict[str, str],
    label_of,
    *,
    x_quantile: float,
    formats: list[str],
    title: bool,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dataset, scenario, target_mode, device_group, error_column = group
    names = [name for name in order if name in curves] + sorted(
        name for name in curves if name not in order
    )
    upper = x_limit(curves, x_quantile)
    grid = np.linspace(0.0, upper, GRID_POINTS)

    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=160)
    for index, name in enumerate(names):
        color = colors.get(name, PALETTE[index % len(PALETTE)])
        mean, low, high = cdf_band(curves[name], grid)
        ax.fill_between(grid, low, high, color=color, alpha=0.18, linewidth=0)
        ax.plot(
            grid,
            mean,
            color=color,
            linewidth=2,
            linestyle=LINESTYLES.get(name, "-"),
            label=label_of(name),
        )

    dimension = "3D" if error_column == "error_3d" else "2D"
    ax.set_xlabel(f"{dimension} positioning error (m)")
    ax.set_ylabel("CDF")
    ax.set_xlim(0.0, upper)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.25)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    if title:
        ax.set_title(
            f"{dataset}/{scenario} ({target_mode}, {device_group}): "
            f"mean and min–max over {len(EXPERIMENT_SEEDS)} seeds",
            fontsize=10,
        )
    fig.tight_layout()
    figure_base.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for extension in formats:
        path = figure_base.with_suffix(f".{extension}")
        fig.savefig(path, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def seed_metrics(arrays: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Per-seed mean, median, RMSE and 95th percentile of the error."""
    per_seed = [error_summary(array.tolist()) for array in arrays]
    return {
        metric: np.asarray([summary[metric] for summary in per_seed], dtype=np.float64)
        for metric in METRICS
    }


def summary_rows(experiment: str, errors: SeedErrors, label_of) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for group, curves in sorted(errors.items()):
        dataset, scenario, target_mode, device_group, error_column = group
        baseline = seed_metrics(curves[BASELINE]) if BASELINE in curves else None
        for name, arrays in sorted(curves.items()):
            values_by_metric = seed_metrics(arrays)
            row: dict[str, object] = {
                "experiment": experiment,
                "dataset": dataset,
                "scenario": scenario,
                "target_mode": target_mode,
                "device_group": device_group,
                "error_column": error_column,
                "curve": name,
                "label": label_of(dataset, name),
                "seeds": len(arrays),
                "samples_per_seed": arrays[0].size,
            }
            for metric, values in values_by_metric.items():
                row[f"{metric}_mean"] = float(values.mean())
                row[f"{metric}_std"] = float(values.std(ddof=1))
                row[f"{metric}_seed_values"] = ",".join(f"{value:.9g}" for value in values)
                if baseline is not None and name != BASELINE:
                    row[f"{metric}_wilcoxon_pvalue"] = paired_wilcoxon_two_sided(
                        values, baseline[metric]
                    )
            rows.append(row)
    return rows


def rq1_distribution_table(errors: SeedErrors) -> list[str]:
    """Median, RMSE and 95th percentile without and with visibility (RQ1).

    Same notation as the RQ1 tables: mean +- standard deviation across seeds,
    the lower mean of each metric in bold, and a check mark on the visibility
    cell for a significant two-sided paired Wilcoxon test across seeds.
    """
    metrics = (("median", "Median"), ("rmse", "RMSE"), ("p95", "95th percentile"))
    lines = [
        r"\begin{table*}[t]",
        r"    \centering",
        (
            r"    \caption{Median, root mean squared, and 95th-percentile "
            r"positioning error (m) without and with ground-truth visibility "
            f"over {len(EXPERIMENT_SEEDS)} fixed seeds: 2D error for the Feng "
            r"datasets (binary visibility) and 3D error of the combined-device "
            r"UVIndoorLoc XYZ models (ternary visibility). Values report mean "
            r"$\pm$ standard deviation across seeds, and the lower mean of each "
            r"metric is shown in bold. A check mark denotes a significant "
            r"two-sided paired Wilcoxon test across seeds ($p<0.05$).}"
        ),
        r"    \label{tab:rq1_error_distribution}",
        r"    \begin{tabular}{lcccccc}",
        r"        \toprule",
        "        & "
        + " & ".join(rf"\multicolumn{{2}}{{c}}{{{title}}}" for _metric, title in metrics)
        + r" \\",
        r"        \cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
        r"        Dataset/scenario & Without & With & Without & With & Without & With \\",
        r"        \midrule",
    ]
    for index, group in enumerate(PAPER_GROUPS):
        curves = errors.get(group, {})
        if BASELINE not in curves or "with_visibility" not in curves:
            raise SystemExit(f"Missing RQ1 curves for {'/'.join(group)}")
        if index == len(rq3.FENG_TABLE_SCENARIOS):
            lines.append(r"        \midrule")
        dataset, scenario = group[:2]
        label = (
            scenario.upper()
            if dataset == "uvindoorloc"
            else f"{dataset}/{scenario.replace('_', chr(92) + '_')}"
        )
        without = seed_metrics(curves[BASELINE])
        with_visibility = seed_metrics(curves["with_visibility"])
        cells = []
        for metric, _title in metrics:
            significant = (
                paired_wilcoxon_two_sided(with_visibility[metric], without[metric]) < 0.05
            )
            without_mean = round(float(without[metric].mean()), 3)
            with_mean = round(float(with_visibility[metric].mean()), 3)
            for values, bold, mark in (
                (without[metric], without_mean <= with_mean, False),
                (with_visibility[metric], with_mean <= without_mean, significant),
            ):
                body = f"{values.mean():.3f} \\pm {values.std(ddof=1):.3f}"
                if mark:
                    body += r"^{\checkmark}"
                cells.append(f"$\\mathbf{{{body}}}$" if bold else f"${body}$")
        lines.append(f"        {label} & " + " & ".join(cells) + r" \\")
    lines.extend([r"        \bottomrule", r"    \end{tabular}", r"\end{table*}", ""])
    return lines


def plot_paper_grid(
    figure_base: Path,
    errors: SeedErrors,
    names: tuple[str, ...],
    colors: dict[str, str],
    labels: dict[str, str],
    *,
    x_quantile: float,
    inset: bool = True,
) -> list[Path]:
    """CDFs of the seven study scenarios in one figure for a two-column page.

    Panels follow the order of the tables; the last cell holds the legend.
    Each panel zooms, in its lower-right corner, on the upper part of the
    CDFs where the curves separate.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context({"font.size": 7}):
        return _plot_paper_grid(
            plt, figure_base, errors, names, colors, labels, x_quantile, inset
        )


def inset_x_window(curves: dict[str, list[np.ndarray]]) -> tuple[float, float]:
    """x range of the zoom, centered on the mean pooled 85th percentile of the
    curves and wide enough for every curve to cross the CDF band of the zoom."""
    low_q, high_q = INSET_CENTER - INSET_HALF_HEIGHT, INSET_CENTER + INSET_HALF_HEIGHT
    pooled = [np.concatenate(arrays) for arrays in curves.values()]
    center = float(np.mean([np.quantile(values, INSET_CENTER) for values in pooled]))
    half = max(
        max(center - float(np.quantile(values, low_q)) for values in pooled),
        max(float(np.quantile(values, high_q)) - center for values in pooled),
    )
    half *= 1.05
    return max(center - half, 0.0), center + half


def _draw_curves(ax, curves, names, colors, labels, grid, band_alpha):
    for name in names:
        if name not in curves:
            continue
        mean, low, high = cdf_band(curves[name], grid)
        ax.fill_between(grid, low, high, color=colors[name], alpha=band_alpha, linewidth=0)
        ax.plot(
            grid,
            mean,
            color=colors[name],
            linewidth=PAPER_LINEWIDTH,
            linestyle=PAPER_LINESTYLES.get(name, "-"),
            label=labels[name],
        )


def _plot_paper_grid(plt, figure_base, errors, names, colors, labels, x_quantile, inset):
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.5))
    for ax, group in zip(axes.flat, PAPER_GROUPS):
        curves = {name: errors[group][name] for name in names if name in errors.get(group, {})}
        if not curves:
            raise SystemExit(f"No curves to plot for {'/'.join(group)}")
        # Overlapping translucent bands turn muddy beyond two curves.
        band_alpha = 0.18 if len(curves) <= 2 else 0.10
        upper = x_limit(curves, x_quantile)
        grid = np.linspace(0.0, upper, GRID_POINTS)
        _draw_curves(ax, curves, names, colors, labels, grid, band_alpha)
        if inset:
            x0, x1 = inset_x_window(curves)
            zoom = ax.inset_axes(INSET_BOUNDS)
            _draw_curves(
                zoom, curves, names, colors, labels, np.linspace(x0, x1, GRID_POINTS), band_alpha
            )
            zoom.set_xlim(x0, x1)
            zoom.set_ylim(INSET_CENTER - INSET_HALF_HEIGHT, INSET_CENTER + INSET_HALF_HEIGHT)
            zoom.set_yticks(
                [INSET_CENTER - INSET_HALF_HEIGHT, INSET_CENTER, INSET_CENTER + INSET_HALF_HEIGHT]
            )
            zoom.yaxis.set_major_formatter("{x:g}")
            # The lowest x label would collide with the lowest y label.
            zoom.xaxis.set_major_locator(MaxNLocator(3, prune="lower"))
            zoom.tick_params(labelsize=5, length=1.5, width=0.4, pad=1)
            zoom.grid(True, alpha=0.25, linewidth=0.4)
            for spine in zoom.spines.values():
                spine.set_linewidth(0.4)
                spine.set_color("0.4")
            # Only the zoomed rectangle: connectors would cross the curves.
            indicator = ax.indicate_inset_zoom(zoom, edgecolor="0.4", linewidth=0.4, alpha=1)
            connectors = getattr(indicator, "connectors", None)
            if connectors is None and isinstance(indicator, tuple):
                connectors = indicator[1]
            for connector in connectors or ():
                connector.set_visible(False)
        dataset, scenario, _target, _device, error_column = group
        dataset_name = {"feng1": "Feng1", "feng2": "Feng2", "uvindoorloc": "UVIndoorLoc"}[dataset]
        scenario_name = scenario.upper() if dataset == "uvindoorloc" else scenario.replace("_", " ")
        ax.set_title(f"{dataset_name} {scenario_name}", fontsize=7)
        ax.set_xlabel(f"{'3D' if error_column == 'error_3d' else '2D'} error (m)")
        ax.set_xlim(0.0, upper)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.25)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("CDF")
    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    legend_ax.legend(handles, legend_labels, loc="center", frameon=False)
    fig.tight_layout()
    figure_base.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for extension in ("pdf", "png"):
        path = figure_base.with_suffix(f".{extension}")
        fig.savefig(path, bbox_inches="tight", dpi=300)
        paths.append(path)
    plt.close(fig)
    return paths


def plot_rq1_grid(args: argparse.Namespace, errors: SeedErrors) -> int:
    return len(
        plot_paper_grid(
            args.figures_dir / "paper" / "rq1_cdf_grid",
            errors,
            RQ1_PAPER_CURVES,
            RQ1_COLORS,
            {"without_visibility": "Without visibility", "with_visibility": "With visibility"},
            x_quantile=args.x_quantile,
            inset=not args.no_inset,
        )
    )


def plot_rq3_grid(args: argparse.Namespace, errors: SeedErrors) -> int:
    return len(
        plot_paper_grid(
            args.figures_dir / "paper" / "rq3_cdf_grid",
            errors,
            tuple(name for name in RQ3_ORDER if name in args.rq3_paper_configurations),
            RQ3_COLORS,
            RQ3_LABELS,
            x_quantile=args.x_quantile,
            inset=not args.no_inset,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot RQ1 and RQ3 positioning-error CDFs aggregated over the seeds "
            "of seeds.csv (mean curve and min-max band) from existing "
            "per-seed predictions."
        )
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=("rq1", "rq3"),
        default=["rq1", "rq3"],
    )
    parser.add_argument("--rq1-out-dir", type=Path, default=DEFAULT_RQ1_OUT_DIR)
    parser.add_argument("--rq3-out-dir", type=Path, default=DEFAULT_RQ3_OUT_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--summary-path", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument(
        "--tex-dir",
        type=Path,
        default=DEFAULT_TEX_DIR,
        help="Where the RQ1 error-distribution table is written (default: tex).",
    )
    parser.add_argument(
        "--rq3-configurations",
        nargs="+",
        choices=RQ3_ORDER,
        help="Plot only these RQ3 configurations (default: all available).",
    )
    parser.add_argument(
        "--rq3-paper-configurations",
        nargs="+",
        choices=RQ3_ORDER,
        default=list(RQ3_PAPER_CURVES),
        help=(
            "RQ3 configurations of the paper grid figure (default: "
            + " ".join(RQ3_PAPER_CURVES)
            + ")."
        ),
    )
    parser.add_argument(
        "--x-quantile",
        type=float,
        default=0.99,
        help=(
            "The x axis ends at the largest pooled quantile of the errors among "
            "the curves of a figure (default 0.99; 1 shows the full range)."
        ),
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["png"],
        help="Figure file formats, e.g. png pdf (default: png).",
    )
    parser.add_argument(
        "--no-title",
        action="store_true",
        help="Omit the figure titles (for figures captioned in the paper).",
    )
    parser.add_argument(
        "--no-inset",
        action="store_true",
        help="Omit the zoom on the 0.80-0.90 CDF band in the paper grid panels.",
    )
    args = parser.parse_args()
    if not 0.0 < args.x_quantile <= 1.0:
        parser.error("--x-quantile must be in (0, 1]")
    return args


def main() -> None:
    args = parse_args()
    os.environ.setdefault("MPLCONFIGDIR", str(args.summary_path.parent / ".matplotlib"))
    rows: list[dict[str, object]] = []
    figure_count = 0

    if "rq1" in args.experiments:
        errors = load_rq1(args.rq1_out_dir)
        if not errors:
            raise SystemExit(f"No RQ1 prediction errors found in {args.rq1_out_dir}")
        for group, curves in sorted(errors.items()):
            dataset = group[0]
            figure_base = args.figures_dir / "rq1" / Path(*group[:4]) / f"{group[4]}_cdf"
            figure_count += len(
                plot_group(
                    figure_base,
                    group,
                    curves,
                    RQ1_ORDER,
                    RQ1_COLORS,
                    lambda name, dataset=dataset: rq1_label(dataset, name),
                    x_quantile=args.x_quantile,
                    formats=args.formats,
                    title=not args.no_title,
                )
            )
        rows.extend(summary_rows("rq1", errors, rq1_label))
        figure_count += plot_rq1_grid(args, errors)
        args.tex_dir.mkdir(parents=True, exist_ok=True)
        table_path = args.tex_dir / "rq1_error_distribution_results.tex"
        table_path.write_text("\n".join(rq1_distribution_table(errors)))
        print(f"Wrote LaTeX table: {table_path}")

    if "rq3" in args.experiments:
        errors = load_rq3(args.rq3_out_dir)
        if not errors:
            raise SystemExit(f"No RQ3 prediction errors found in {args.rq3_out_dir}")
        rows.extend(
            summary_rows("rq3", errors, lambda _dataset, name: RQ3_LABELS.get(name, name))
        )
        selected = set(args.rq3_configurations or RQ3_ORDER)
        for group, curves in sorted(errors.items()):
            curves = {name: arrays for name, arrays in curves.items() if name in selected}
            if not curves:
                continue
            figure_base = args.figures_dir / "rq3" / Path(*group[:4]) / f"{group[4]}_cdf"
            figure_count += len(
                plot_group(
                    figure_base,
                    group,
                    curves,
                    RQ3_ORDER,
                    RQ3_COLORS,
                    lambda name: RQ3_LABELS.get(name, name),
                    x_quantile=args.x_quantile,
                    formats=args.formats,
                    title=not args.no_title,
                )
            )
        figure_count += plot_rq3_grid(args, errors)

    write_csv(args.summary_path, rows)
    print(f"Wrote {figure_count} figures below {args.figures_dir}")
    print(f"Wrote {len(rows)} summary rows: {args.summary_path}")


if __name__ == "__main__":
    main()
