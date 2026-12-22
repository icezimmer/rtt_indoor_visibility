# RQ1: Propagation Visibility and Localization

`run_experiments_rq1.py` answers the research question:

> Does incorporating propagation visibility improve Wi-Fi RTT/RSSI
> fingerprinting localization?

It orchestrates the complete positioning experiment:

```text
for each seed: train models -> run test inference -> per-seed figures and Wilcoxon tests
then:          aggregate across seeds -> multi-seed summary and LaTeX tables
```

The seeds are read from the version-controlled file `seeds.csv` (column `seed`)
by `load_experiment_seeds()` in `experiment_seeds.py`, which all RQ runners
share. The file currently lists 10 seeds:

```text
13, 23, 32, 42, 53, 67, 79, 97, 109, 123
```

They are intentionally not generated at runtime, so future executions use the
same train/validation splits, initializations, and data-loader shuffle orders.
Seeds must be unique non-negative integers; the counts below assume the current
10 seeds.

The script calls `positioning.py` repeatedly, then reads the generated prediction
CSVs to build the per-seed figures and Wilcoxon tests, and the per-seed
`test_metrics.csv` files to build the multi-seed summary and tables.

The comparison is an oracle experiment. Every visibility variant uses the
ground-truth `nlos*` values in both training (the `positioning.py` default
`--train-visibility-source ground_truth`) and test inference (`--visibility-source
ground_truth`, always appended by the runner). This measures whether
propagation visibility can improve localization under the best possible
visibility information, independently of visibility-regressor errors. The
script deliberately provides no option to use predicted visibility.

The evaluated feature variants are:

- `without_visibility`: no visibility input;
- `with_visibility`: ternary `LoS=0`, `Partial NLoS=0.5`, `Full NLoS=1`
  (binary `LoS=0`, `NLoS=1` for Feng);
- `visibility_full_nlos`: `LoS/Partial NLoS=0`, `Full NLoS=1`;
- `visibility_any_nlos`: `LoS=0`, `Partial/Full NLoS=1`.

Feng has binary visibility labels, so its three visibility encodings are
identical and only `without_visibility` and `with_visibility` are run. S03 has
no Full NLoS labels, so `visibility_full_nlos` would be constant and is omitted.

## Usage

Run the full experiment:

```bash
python3 run_experiments_rq1.py
```

Skip the per-seed figures (1,600 in total) while retaining training, inference, statistical
summaries, and LaTeX table generation:

```bash
python3 run_experiments_rq1.py --skip-figures
```

Skip training and reuse existing models (`--skip-training` is an alias):

```bash
python3 run_experiments_rq1.py --skip
```

Print commands without running them (no figures, tests, summary, or tables are
produced):

```bash
python3 run_experiments_rq1.py --dry-run
python3 run_experiments_rq1.py --dry-run --skip
```

Pass extra arguments to every `positioning.py` call:

```bash
python3 run_experiments_rq1.py --extra-arg=--epochs --extra-arg=100
```

`--seed <seed>` and `--visibility-source ground_truth` are appended after the
extra arguments, so `--extra-arg` cannot override them.

Options:

| Option | Default | Meaning |
|---|---|---|
| `--skip`, `--skip-training` | off | Skip training; run inference, figures, tests, summary, and tables. |
| `--skip-figures` | off | Skip per-seed figures; everything else still runs. |
| `--dry-run` | off | Print the commands only. |
| `--extra-arg ARG` | none | Forward `ARG` to every `positioning.py` call (repeatable). |
| `--out-dir` | `out/positioning` | Root of per-seed outputs and of `seed_summary.csv`. |
| `--models-dir` | `models/positioning` | Root of per-seed models. |
| `--figures-dir` | `figures/positioning` | Root of per-seed figures. |
| `--tex-dir` | `tex` | Output directory of the LaTeX tables. |

Before each seed's inference, the runner removes that seed's stale
`predictions/`, `test_figures.csv`, `visibility_wilcoxon.csv`, and figure
directory.

## Experiment Matrix

There are 16 experiment jobs per seed (`build_jobs()`). For each job, the runner
calls `positioning.py` once per variant, with the maximum number of distinct,
informative variants: two for Feng, four for UVIndoorLoc S01/S02, and three for
UVIndoorLoc S03 (`variants_for_job()`).

| # | Dataset | Scenario | Target | UV device mode |
|---:|---|---|---|---|
| 1 | `feng1` | `apartment` | `xy` | - |
| 2 | `feng1` | `building_floor` | `xy` | - |
| 3 | `feng1` | `office` | `xy` | - |
| 4 | `feng2` | `office` | `xy` | - |
| 5 | `uvindoorloc` | `s01` | `xy` | `combined` |
| 6 | `uvindoorloc` | `s01` | `xy` | `per-device` |
| 7 | `uvindoorloc` | `s01` | `xyz` | `combined` |
| 8 | `uvindoorloc` | `s01` | `xyz` | `per-device` |
| 9 | `uvindoorloc` | `s02` | `xy` | `combined` |
| 10 | `uvindoorloc` | `s02` | `xy` | `per-device` |
| 11 | `uvindoorloc` | `s02` | `xyz` | `combined` |
| 12 | `uvindoorloc` | `s02` | `xyz` | `per-device` |
| 13 | `uvindoorloc` | `s03` | `xy` | `combined` |
| 14 | `uvindoorloc` | `s03` | `xy` | `per-device` |
| 15 | `uvindoorloc` | `s03` | `xyz` | `combined` |
| 16 | `uvindoorloc` | `s03` | `xyz` | `per-device` |

`feng2/corridor`, `feng2/lecture_theatre`, `uvindoorloc/s01a`, and
`uvindoorloc/s01b` are outside the scenario matrix selected for this
comparison. Because UVIndoorLoc `per-device` expands to `gp10`, `poco`, and
`s24u`, each seed produces 96 model files: 8 for Feng (4 jobs x 2 variants),
32 for S01 and 32 for S02 (8 device groups x 4 variants), and 24 for S03
(8 device groups x 3 variants).

## Generated Outputs

Results for each seed are stored independently under a `seed_NNN` directory
(the seed zero-padded to three digits, e.g. `seed_013`, `seed_123`).
After the completed ten-seed run:

| Output | Count | Path |
|---|---:|---|
| Models | 960 | `models/positioning/seeds/seed_NNN/` |
| Prediction CSVs | 2,720 | `out/positioning/seeds/seed_NNN/predictions/` |
| Per-seed test metrics | 10 | `out/positioning/seeds/seed_NNN/test_metrics.csv` |
| Figures | 1,600 | `figures/positioning/seeds/seed_NNN/` |
| Figure index | 10 | `out/positioning/seeds/seed_NNN/test_figures.csv` |
| Per-seed Wilcoxon tests | 400 rows total | `out/positioning/seeds/seed_NNN/visibility_wilcoxon.csv` |
| Multi-seed summary | one row per variant/result group | `out/positioning/seed_summary.csv` |
| Feng LaTeX table | 1 | `tex/feng_oracle_visibility_results.tex` |
| UVIndoorLoc LaTeX table | 1 | `tex/uvindoorloc_oracle_visibility_results.tex` |

Per seed, there are 272 prediction CSVs (8 for Feng, 96 for S01, 96 for S02,
72 for S03: each UVIndoorLoc job writes one file per variant, device, and test
split), 40 result groups, 160 figures, and 40 Wilcoxon rows.

Prediction CSVs are stored separately by variant, dataset, scenario, target
mode, device group, device, and split:

```text
out/positioning/seeds/seed_NNN/predictions/<variant>/<dataset>/<scenario>/<xy|xyz>/<device_group>/<device>/<split>_predictions.csv
```

The multi-seed summary (`seed_summary.csv`) first computes, for each seed,
variant, and result group, the mean error over all test rows (the per-file
means of `test_metrics.csv` weighted by their row counts). It then reports the
mean and sample standard deviation of these per-seed means, the mean
difference from `without_visibility`, the relative improvement, and a
two-sided paired Wilcoxon test against `without_visibility` on the per-seed
means. This treats independent training runs, rather than individual test
samples from one model, as the experimental replicates.

The two LaTeX tables are built from this summary:

- `feng_oracle_visibility_results.tex`: 2D error of the Feng `xy` models
  (`device_group=all`), without and with binary visibility.
- `uvindoorloc_oracle_visibility_results.tex`: 3D error of the combined-device
  UVIndoorLoc `xyz` models (`device_group=all`) for S01, S02, and S03, with the
  ternary, Full NLoS (`--` for S03), and Any NLoS encodings.

Visibility cells report $(\Delta e; I_{\mathrm{rel}})$ and a check mark when
$p < 0.05$. The per-device and `xy` UVIndoorLoc runs appear only in the
per-seed outputs and in `seed_summary.csv`.

Figures are stored per seed by dataset, scenario, target mode, and device group:

```text
figures/positioning/seeds/seed_NNN/<dataset>/<scenario>/<xy|xyz>/<device_group>/
```

## Figure Types

For each result group, the runner generates:

| Figure | Description |
|---|---|
| `error_2d_cdf.png` | CDF of 2D positioning error, comparing visibility variants. |
| `error_2d_boxplot.png` | Boxplot of 2D positioning error, comparing visibility variants. |
| `error_2d_metrics.png` | Bar chart with mean, median, RMSE, and P95 2D error. |
| `error_2d_visibility_improvement.png` | Relative improvement of `with_visibility` over `without_visibility`. |
| `error_3d_*` | Same figures for 3D error when target mode is `xyz`. |

The Wilcoxon output compares paired positioning errors:

```text
error_without_visibility - error_with_visibility
```

with one-sided alternative:

```text
without_visibility_error > with_visibility_error
```

A positive `mean_delta` means the visibility-based model reduced the error on
average. A negative value means it increased the error on average. These
sample-level tests are computed for each seed separately and compare only
`with_visibility` with `without_visibility`; they are not used by the LaTeX
tables, whose check marks come from the across-seed test described above.
Zero differences are discarded before the test.

## Result Groups

Each seed has 40 result groups, each with its CDF, boxplot, metric bars, and
visibility improvement figure:

| Dataset | Scenario | Target | Device groups | Error |
|---|---|---|---|---|
| `feng1` | `apartment`, `building_floor`, `office` | `xy` | `all` | 2D |
| `feng2` | `office` | `xy` | `all` | 2D |
| `uvindoorloc` | `s01`, `s02`, `s03` | `xy` | `all`, `gp10`, `poco`, `s24u` | 2D |
| `uvindoorloc` | `s01`, `s02`, `s03` | `xyz` | `all`, `gp10`, `poco`, `s24u` | 2D and 3D |

The figures of one group are:

```text
figures/positioning/seeds/seed_NNN/<dataset>/<scenario>/<xy|xyz>/<device_group>/error_<2d|3d>_{cdf,boxplot,metrics,visibility_improvement}.png
```

For the `xy`, `device_group=all`, 2D groups of the seven study scenarios, the
boxplot and metric axes are fixed to 0-7 m and the improvement axis to
-65 % to +65 %, so that these figures are comparable across scenarios.

The complete machine-readable figure list of each seed is available at:

```text
out/positioning/seeds/seed_NNN/test_figures.csv
```

That CSV contains all generated figure paths for the oracle ground-truth
visibility setting.
