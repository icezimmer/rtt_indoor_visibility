# Exploiting Propagation Visibility to Improve Wi-Fi RTT/RSSI Indoor Fingerprinting

This repository contains the code and data of the paper *Exploiting
Propagation Visibility to Improve Wi-Fi RTT/RSSI Indoor Fingerprinting* (see
[Citation](#citation)), a study on **propagation visibility** (Line-of-Sight
vs. Non-Line-of-Sight, LoS/NLoS) in **Wi-Fi Fine Time Measurement (FTM / RTT)**
and **RSSI** fingerprinting localization.

Starting from three public datasets (UVIndoorLoc, Feng1, Feng2), the code:

1. normalizes all source datasets into one common CSV format
   ([generate_data.py](generate_data.py));
2. trains neural networks that **estimate the visibility condition** of every
   Access Point (AP) from radio measurements — both as a continuous regressor
   ([visibility_regressor.py](visibility_regressor.py)) and as a categorical
   classifier ([visibility_classifier.py](visibility_classifier.py));
3. trains neural **positioning** models with and without visibility features
   and compares them ([positioning.py](positioning.py));
4. optionally estimates the **device-to-AP relative orientation**
   ([orientation_regressor.py](orientation_regressor.py); auxiliary, not used
   in the paper);
5. runs the three research-question experiments over ten fixed seeds, performs
   statistical tests and writes the paper-ready LaTeX tables and figures
   ([run_experiments_rq1.py](run_experiments_rq1.py),
   [run_experiments_rq2.py](run_experiments_rq2.py),
   [run_experiments_estimate_training.py](run_experiments_estimate_training.py),
   [run_experiments_rq3.py](run_experiments_rq3.py)).

---

## Reproduce the paper

Requires Python 3.12. From a terminal:

```bash
git clone https://github.com/icezimmer/rtt_indoor_visibility.git
cd rtt_indoor_visibility
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 run_experiments.py
```

`run_experiments.py` trains and evaluates every model of the paper over the
10 seeds of [seeds.csv](seeds.csv) and rewrites the tables in [tex/](tex/)
(Tables V–XI of the paper) and the figures in `figures/`. The full run trains
thousands of small models on the CPU and takes a long time.

Before the full run, you can check the setup:

```bash
python3 run_experiments.py --dry-run                              # print every command, run nothing
python3 run_experiments.py --epochs 1 --tex-dir out/tex_smoke     # quick run, keeps tex/ intact
```

Options, step-by-step commands and a lighter CPU-only install are described in
[Quick start](#quick-start-reproduce-everything) and
[Requirements and installation](#requirements-and-installation).

---

## Table of contents

- [Reproduce the paper](#reproduce-the-paper)
- [Research questions](#research-questions)
- [Headline results](#headline-results)
- [Repository layout](#repository-layout)
- [Requirements and installation](#requirements-and-installation)
- [Quick start: reproduce everything](#quick-start-reproduce-everything)
- [Datasets](#datasets)
  - [UVIndoorLoc](#uvindoorloc)
  - [Feng1](#feng1)
  - [Feng2](#feng2)
  - [Processed sample counts](#processed-sample-counts)
- [Processed data format](#processed-data-format)
- [Shared modelling pipeline](#shared-modelling-pipeline)
- [Models](#models)
  - [Visibility regressor](#visibility-regressor)
  - [Visibility classifier](#visibility-classifier)
  - [Positioning regressor](#positioning-regressor)
  - [Orientation regressor](#orientation-regressor)
- [Experiment runners](#experiment-runners)
  - [RQ1 — oracle visibility for positioning](#rq1--oracle-visibility-for-positioning)
  - [RQ2 — estimating visibility](#rq2--estimating-visibility)
  - [RQ3 — estimated visibility for positioning](#rq3--estimated-visibility-for-positioning)
  - [Error CDFs aggregated over the seeds](#error-cdfs-aggregated-over-the-seeds)
- [Output directory reference](#output-directory-reference)
- [Metric definitions](#metric-definitions)
- [Reproducibility](#reproducibility)
- [Caveats and gotchas](#caveats-and-gotchas)
- [Further documentation](#further-documentation)
- [License](#license)
- [Dataset licenses and attribution](#dataset-licenses-and-attribution)
- [Citation](#citation)

---

## Research questions

| ID | Question | Runner | Models involved |
|---|---|---|---|
| **RQ1** | Does incorporating propagation visibility improve Wi-Fi RTT/RSSI fingerprinting localization? | [run_experiments_rq1.py](run_experiments_rq1.py) | [positioning.py](positioning.py) |
| **RQ2** | How accurately can propagation visibility be estimated from RTT/RSSI measurements alone? | [run_experiments_rq2.py](run_experiments_rq2.py) | [visibility_regressor.py](visibility_regressor.py), [visibility_classifier.py](visibility_classifier.py) |
| **RQ3** | Does the estimated propagation visibility improve localization performance compared with conventional fingerprinting methods? | [run_experiments_estimate_training.py](run_experiments_estimate_training.py) (training on estimates), [run_experiments_rq3.py](run_experiments_rq3.py) (evaluation) | [positioning.py](positioning.py): RQ1 models fed with the RQ2 estimates, and models trained on out-of-fold estimates |

RQ1 is an **oracle** experiment: ground-truth visibility labels are given to the
positioning network at both training and test time. It measures the *upper
bound* of the benefit of visibility, independent of how well visibility can be
estimated. RQ2 then measures how well that information can actually be
recovered from the measurements. RQ3 closes the loop: the RQ1 visibility-aware
models are evaluated with the visibility **estimated** by the RQ2 models (no
oracle information at test time) and compared with conventional fingerprinting
(the model without visibility) and with the oracle. Since those models are
trained on clean ground truth but receive noisy estimates at test time, RQ3
also trains visibility-aware models **on estimated visibility** (the continuous
regressor output and the classifier probabilities), using out-of-fold estimates
for the training rows so that training and test inputs have the same error.

---

## Headline results

The tables below are copied from the LaTeX files generated in [tex/](tex/)
(mean ± sample standard deviation over the 10 seeds in [seeds.csv](seeds.csv)).
`Δe` is the change in mean error versus the model without visibility (negative
= better) and `I_rel` the relative improvement. ✓ = significant two-sided paired
Wilcoxon test across seeds (p < 0.05).

### RQ1 — Feng datasets (2D positioning error, metres)

Source: [tex/feng_oracle_visibility_results.tex](tex/feng_oracle_visibility_results.tex).
Bold = lower mean error.

| Dataset/scenario | Without visibility | Binary visibility (Δe; I_rel) |
|---|---:|---:|
| feng1/apartment | 1.424 ± 0.130 | **1.375 ± 0.074** (−0.049; +3.43%) |
| feng1/building_floor | **2.083 ± 0.369** | 2.247 ± 0.296 (+0.164; −7.87%) |
| feng1/office | 0.901 ± 0.100 | **0.769 ± 0.087** (−0.132; +14.60%) ✓ |
| feng2/office | 1.449 ± 0.074 | **1.424 ± 0.129** (−0.025; +1.74%) |

### RQ1 — UVIndoorLoc (3D positioning error, metres, combined-device XYZ models)

Source: [tex/uvindoorloc_oracle_visibility_results.tex](tex/uvindoorloc_oracle_visibility_results.tex).
Bold = ternary encoding better than the model without visibility.

| Scenario | Without | Ternary | LoS/Partial vs Full | LoS vs Partial/Full |
|---|---:|---:|---:|---:|
| S01 | 1.055 ± 0.040 | **1.049 ± 0.039** (−0.006; +0.54%) | 1.067 ± 0.059 (+0.012; −1.12%) | 1.074 ± 0.042 (+0.019; −1.85%) |
| S02 | 0.873 ± 0.024 | **0.793 ± 0.031** (−0.080; +9.21%) ✓ | 0.810 ± 0.027 (−0.063; +7.27%) ✓ | 0.801 ± 0.037 (−0.072; +8.25%) ✓ |
| S03 | 1.312 ± 0.053 | **1.203 ± 0.044** (−0.109; +8.30%) ✓ | — | 1.231 ± 0.053 (−0.081; +6.21%) ✓ |

S03 contains no Full-NLoS labels, so the "LoS/Partial vs Full" encoding would be
constant and is not evaluated.

### RQ1 — Error distribution without and with visibility (metres)

Source: [tex/rq1_error_distribution_results.tex](tex/rq1_error_distribution_results.tex).
2D error for Feng (binary visibility), 3D error of the combined-device
UVIndoorLoc XYZ models (ternary visibility). Bold = lower mean per metric.

| Dataset/scenario | Median — without | Median — with | RMSE — without | RMSE — with | P95 — without | P95 — with |
|---|---:|---:|---:|---:|---:|---:|
| feng1/apartment | **1.177 ± 0.112** | 1.230 ± 0.138 | 1.719 ± 0.160 | **1.630 ± 0.078** | 3.284 ± 0.519 | **3.008 ± 0.193** |
| feng1/building_floor | **1.751 ± 0.292** | 1.834 ± 0.206 | **2.605 ± 0.490** | 2.844 ± 0.390 | **4.736 ± 0.920** | 5.279 ± 1.019 |
| feng1/office | 0.847 ± 0.138 | **0.733 ± 0.079** | 1.008 ± 0.112 | **0.847 ± 0.106** ✓ | 1.758 ± 0.280 | **1.380 ± 0.241** ✓ |
| feng2/office | 1.256 ± 0.072 | **1.250 ± 0.131** | 1.768 ± 0.115 | **1.760 ± 0.188** | 3.282 ± 0.385 | **3.065 ± 0.320** |
| S01 | **0.824 ± 0.039** | 0.840 ± 0.046 | 1.875 ± 0.184 | **1.764 ± 0.131** | 2.143 ± 0.144 | **2.102 ± 0.199** |
| S02 | 0.743 ± 0.023 | **0.684 ± 0.026** ✓ | 1.065 ± 0.027 | **0.960 ± 0.042** ✓ | 1.931 ± 0.060 | **1.753 ± 0.113** ✓ |
| S03 | 1.015 ± 0.058 | **0.928 ± 0.050** ✓ | 1.815 ± 0.047 | **1.641 ± 0.047** ✓ | 3.359 ± 0.197 | **3.000 ± 0.451** ✓ |

### RQ2 — Visibility classification: classifier vs. discretized regressor

Source: [tex/rq2_visibility_classification_comparison.tex](tex/rq2_visibility_classification_comparison.tex).
All test sample–AP pairs. The regressor's continuous estimates are mapped to
classes with the thresholds of the [visibility regressor](#visibility-regressor).
Bold = higher mean per metric; ✓ = significant difference between the two
models.

| Dataset | Scenario | Accuracy — classifier | Accuracy — regressor | Weighted F1 — classifier | Weighted F1 — regressor |
|---|---|---:|---:|---:|---:|
| Feng1 | Apartment | **0.9563 ± 0.0124** | 0.9557 ± 0.0098 | **0.9563 ± 0.0124** | 0.9557 ± 0.0098 |
| Feng1 | Building floor | 0.9922 ± 0.0011 | **0.9925 ± 0.0005** | 0.9923 ± 0.0010 | **0.9926 ± 0.0005** |
| Feng1 | Office | **0.8796 ± 0.0175** | **0.8796 ± 0.0234** | 0.8836 ± 0.0159 | **0.8837 ± 0.0216** |
| Feng2 | Office | 0.8895 ± 0.0123 | **0.8996 ± 0.0081** | 0.8894 ± 0.0123 | **0.8996 ± 0.0081** ✓ |
| UVIndoorLoc | S01 | 0.9677 ± 0.0055 | **0.9755 ± 0.0032** ✓ | 0.9682 ± 0.0054 | **0.9755 ± 0.0033** ✓ |
| UVIndoorLoc | S02 | **0.8388 ± 0.0125** | 0.8208 ± 0.0333 | **0.8409 ± 0.0117** | 0.8243 ± 0.0309 |
| UVIndoorLoc | S03 | **0.7939 ± 0.0103** ✓ | 0.7657 ± 0.0136 | **0.8065 ± 0.0094** ✓ | 0.7811 ± 0.0125 |

### RQ2 — Continuous visibility estimation: classifier expected value vs. regressor (lower is better)

Source: [tex/rq2_visibility_continuous_comparison.tex](tex/rq2_visibility_continuous_comparison.tex).
The classifier estimate is the expected visibility under its class
probabilities, on the regressor's scale. Bold = lower mean per metric; ✓ =
significant difference between the two models.

| Dataset | Scenario | MAE — classifier | MAE — regressor | RMSE — classifier | RMSE — regressor |
|---|---|---:|---:|---:|---:|
| Feng1 | Apartment | 0.0633 ± 0.0109 | **0.0622 ± 0.0088** | **0.1808 ± 0.0153** | 0.1827 ± 0.0145 |
| Feng1 | Building floor | 0.0109 ± 0.0017 | **0.0097 ± 0.0020** | 0.0745 ± 0.0038 | **0.0743 ± 0.0030** |
| Feng1 | Office | **0.1206 ± 0.0146** | 0.1222 ± 0.0205 | 0.3170 ± 0.0386 | **0.3079 ± 0.0408** |
| Feng2 | Office | 0.1528 ± 0.0261 | **0.1232 ± 0.0218** ✓ | 0.2866 ± 0.0148 | **0.2862 ± 0.0136** |
| UVIndoorLoc | S01 | 0.0214 ± 0.0062 | **0.0187 ± 0.0054** | 0.0859 ± 0.0079 | **0.0777 ± 0.0030** ✓ |
| UVIndoorLoc | S02 | **0.1168 ± 0.0080** | 0.1231 ± 0.0231 | **0.2441 ± 0.0101** | 0.2465 ± 0.0116 |
| UVIndoorLoc | S03 | **0.1053 ± 0.0066** | 0.1120 ± 0.0054 | **0.2157 ± 0.0027** ✓ | 0.2194 ± 0.0032 |

The single-model tables [tex/rq2_visibility_classifier_results.tex](tex/rq2_visibility_classifier_results.tex),
[tex/rq2_visibility_regressor_discretized_results.tex](tex/rq2_visibility_regressor_discretized_results.tex)
and [tex/rq2_visibility_regressor_results.tex](tex/rq2_visibility_regressor_results.tex)
repeat columns of the two comparisons above.

### RQ3 — Estimated visibility, Feng datasets (2D positioning error, metres)

Source: [tex/rq3_feng_estimated_visibility_results.tex](tex/rq3_feng_estimated_visibility_results.tex).
The first six columns use models trained with ground-truth visibility,
evaluated with ground-truth (oracle) or estimated visibility; the last two use
models trained and evaluated with estimated visibility (out-of-fold estimates
on the training set). `(Δe; I_rel)` and ✓ are relative to the model without
visibility. Bold = lowest mean error among the configurations that use no
oracle information.

| Dataset/scenario | Without | Oracle | Regressor | Discretized regressor | Classifier | Classifier expected value | Regressor (trained on estimates) | Classifier probabilities (trained on estimates) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| feng1/apartment | **1.424 ± 0.130** | 1.375 ± 0.074 (−0.049; +3.43%) | 1.496 ± 0.099 (+0.072; −5.07%) | 1.518 ± 0.129 (+0.095; −6.64%) | 1.508 ± 0.143 (+0.084; −5.88%) | 1.496 ± 0.102 (+0.072; −5.07%) | 1.443 ± 0.097 (+0.020; −1.37%) | 1.473 ± 0.091 (+0.049; −3.43%) |
| feng1/building_floor | **2.083 ± 0.369** | 2.247 ± 0.296 (+0.164; −7.87%) | 2.248 ± 0.292 (+0.165; −7.92%) | 2.250 ± 0.289 (+0.166; −7.97%) | 2.256 ± 0.283 (+0.172; −8.26%) | 2.253 ± 0.286 (+0.170; −8.15%) | 2.226 ± 0.217 (+0.143; −6.86%) | 2.261 ± 0.159 (+0.178; −8.53%) |
| feng1/office | **0.901 ± 0.100** | 0.769 ± 0.087 (−0.132; +14.60%) ✓ | 0.967 ± 0.112 (+0.066; −7.29%) | 0.976 ± 0.110 (+0.076; −8.38%) | 0.980 ± 0.120 (+0.079; −8.79%) | 0.977 ± 0.115 (+0.076; −8.49%) | 0.917 ± 0.099 (+0.017; −1.84%) | 0.932 ± 0.153 (+0.031; −3.43%) |
| feng2/office | **1.449 ± 0.074** | 1.424 ± 0.129 (−0.025; +1.74%) | 1.498 ± 0.088 (+0.048; −3.32%) | 1.538 ± 0.074 (+0.089; −6.14%) ✓ | 1.562 ± 0.074 (+0.113; −7.77%) ✓ | 1.508 ± 0.088 (+0.058; −4.02%) | 1.572 ± 0.100 (+0.123; −8.47%) ✓ | 1.499 ± 0.110 (+0.049; −3.41%) |

### RQ3 — Estimated visibility, UVIndoorLoc (3D positioning error, metres, combined-device XYZ models)

Source: [tex/rq3_uvindoorloc_estimated_visibility_results.tex](tex/rq3_uvindoorloc_estimated_visibility_results.tex).
Same columns and notation as the Feng table.

| Scenario | Without | Oracle | Regressor | Discretized regressor | Classifier | Classifier expected value | Regressor (trained on estimates) | Classifier probabilities (trained on estimates) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S01 | 1.055 ± 0.040 | 1.049 ± 0.039 (−0.006; +0.54%) | 1.059 ± 0.038 (+0.004; −0.35%) | 1.075 ± 0.041 (+0.020; −1.91%) | 1.084 ± 0.045 (+0.029; −2.79%) | 1.071 ± 0.041 (+0.016; −1.56%) | **1.048 ± 0.052** (−0.007; +0.66%) | 1.080 ± 0.057 (+0.025; −2.35%) |
| S02 | 0.873 ± 0.024 | 0.793 ± 0.031 (−0.080; +9.21%) ✓ | 0.855 ± 0.039 (−0.018; +2.05%) | 0.869 ± 0.045 (−0.004; +0.51%) | 0.861 ± 0.036 (−0.012; +1.39%) | **0.851 ± 0.035** (−0.022; +2.47%) | 0.869 ± 0.022 (−0.004; +0.44%) | 0.909 ± 0.050 (+0.036; −4.16%) |
| S03 | **1.312 ± 0.053** | 1.203 ± 0.044 (−0.109; +8.30%) ✓ | 1.326 ± 0.021 (+0.014; −1.06%) | 1.361 ± 0.025 (+0.049; −3.70%) ✓ | 1.337 ± 0.022 (+0.025; −1.91%) | 1.320 ± 0.021 (+0.008; −0.62%) | 1.332 ± 0.067 (+0.020; −1.51%) | 1.373 ± 0.076 (+0.061; −4.66%) |

In short: with oracle visibility the gain is significant in UVIndoorLoc S02/S03
and in feng1/office, but with estimated visibility no configuration
significantly beats the model without visibility. A lower mean error than the
baseline with estimated visibility occurs only in UVIndoorLoc S01 (regressor
trained on estimates) and S02 (every estimated configuration except the
classifier probabilities), and none of these differences is significant. Every
significant difference with estimated visibility (feng2/office: discretized
regressor, classifier and regressor trained on estimates; S03: discretized
regressor) is an increase in error.

> These numbers are a snapshot of the committed `.tex` files. Re-running the
> experiments regenerates the tables in place; the README is **not** updated
> automatically.

---

## Repository layout

```text
rtt_indoor_visibility/
├── README.md                    ← this file
├── LICENSE                      ← MIT license of the code (not of the data)
├── requirements.txt             ← pinned Python dependencies
├── generate_data.py             ← raw → processed dataset normalization
├── masked_standardization.py    ← mask-aware feature standardization (shared)
├── experiment_seeds.py          ← loads and validates seeds.csv (shared)
├── seeds.csv                    ← the 10 fixed experiment seeds
├── visibility_regressor.py      ← continuous LoS/NLoS estimator (RQ2)
├── visibility_classifier.py     ← categorical LoS/NLoS classifier (RQ2)
├── positioning.py               ← positioning MLP with/without visibility (RQ1, RQ3)
├── orientation_regressor.py     ← AP-relative device orientation (auxiliary)
├── run_experiments_rq1.py       ← RQ1 multi-seed orchestration, stats, tables, figures
├── run_experiments_rq2.py       ← RQ2 multi-seed orchestration, tables, figures
├── run_experiments_estimate_training.py ← RQ3 positioning models trained on out-of-fold estimates
├── run_experiments_rq3.py       ← RQ3 estimated-visibility positioning, stats, tables, figures
├── run_experiments.py           ← runs the whole pipeline below in order (one command)
├── plot_seed_cdfs.py            ← RQ1/RQ3 error CDFs aggregated over the seeds (mean + min–max band)
├── data/
│   ├── raw/                     ← original datasets, never modified
│   │   ├── uvindoorloc/
│   │   ├── feng1/
│   │   └── feng2/
│   └── processed/               ← normalized CSVs produced by generate_data.py
│       └── <dataset>/<scenario>/<device>/<split>.csv
├── doc/                         ← per-script technical notes
├── tex/                         ← generated LaTeX result tables
├── out/          (git-ignored)  ← metrics, predictions, statistics
├── models/       (git-ignored)  ← trained checkpoints + metadata
├── figures/      (git-ignored)  ← generated PNG figures
└── manuscript/   (git-ignored)  ← local paper sources, not part of the repository
```

`out/`, `models/` and `figures/` are listed in [.gitignore](.gitignore): they are
created on demand by the scripts and are never committed. `manuscript/` is also
ignored and is not used by any script.

---

## Requirements and installation

[requirements.txt](requirements.txt) pins, with `==`, the four third-party
packages imported by the code, at the versions used for the paper; pip installs
their own dependencies automatically:

| Package | Pinned version | Used by | Notes |
|---|---|---|---|
| `numpy` | 2.5.4 | all model scripts and runners | |
| `torch` | 2.14.1 | all model scripts | The models are small and run on the CPU; no GPU is used. |
| `matplotlib` | 3.11.2 | figures (confusion matrices, CDFs, boxplots) | Imported lazily; the `Agg` backend is used, no display needed. |
| `scipy` | 1.18.1 | Wilcoxon tests (RQ1, RQ2, RQ3) | Only `scipy.stats.wilcoxon` is used. |

[generate_data.py](generate_data.py) and [experiment_seeds.py](experiment_seeds.py)
use only the standard library. The experiments were run with **Python 3.12**.
The source code needs Python ≥ 3.9, but recent pinned releases (e.g. NumPy 2.5)
may not publish wheels for older Python versions.

Setup (Linux, macOS, Windows):

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

On Linux, `pip` installs the CUDA build of PyTorch together with the `nvidia-*`
CUDA libraries (several GB). The code never uses the GPU, so the CPU build of
the same `torch` version gives the same results with a much smaller download:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

All scripts use paths relative to the current directory (`data/processed`,
`out/`, `models/`, `figures/`, `tex/`), so **always run them from the repository
root**.

The scripts set `MPLCONFIGDIR` to a folder inside `out/` so that Matplotlib's
cache does not need a writable home directory.

---

## Quick start: reproduce everything

One command runs every experiment of the paper, in the right order, over the 10
seeds of [seeds.csv](seeds.csv), and rewrites the tables in [tex/](tex/) and
the figures in `figures/`:

```bash
python3 run_experiments.py
```

[run_experiments.py](run_experiments.py) only calls the scripts listed below,
one after the other, and stops at the first failing step. Useful options:

| Option | Effect |
|---|---|
| `--dry-run` | Print the commands of every step without training or writing anything. |
| `--from STEP`, `--to STEP` | Run only part of the pipeline, e.g. `--from rq3` to resume after a failure. Steps: `data`, `rq2`, `rq1`, `estimate-training`, `rq3`, `cdfs`. |
| `--regenerate-data` | Also regenerate `data/processed` from `data/raw` first (not needed: the processed CSVs are committed). |
| `--skip-figures` | Skip the per-seed RQ1/RQ3 figures; tables, summaries and the aggregated CDFs are still produced. |
| `--epochs N`, `--tex-dir DIR` | Quick smoke test with at most `N` epochs per model. Its results differ from the paper, so `--tex-dir` is required, to keep the tables in `tex/` intact. |

The full run trains thousands of small models, so it takes a long time. The
equivalent step-by-step commands are below. The processed CSVs are already
committed, so step 1 is only needed if you change the generator or the raw
data.

```bash
# 1. (optional) regenerate data/processed from data/raw
python3 generate_data.py

# 2. RQ2: visibility regressor + classifier, 10 seeds,
#    then tex/rq2_*.tex and mean confusion-matrix figures
python3 run_experiments_rq2.py

# 3. RQ1: oracle-visibility positioning, 10 seeds, Wilcoxon tests,
#    seed summary, tex/*_oracle_visibility_results.tex
python3 run_experiments_rq1.py            # add --skip-figures to save time/disk

# 4. Positioning models trained on out-of-fold visibility estimates, 10 seeds
python3 run_experiments_estimate_training.py

# 5. RQ3: RQ1 models and the models of step 4 evaluated with the RQ2
#    visibility estimates (inference only), 10 seeds,
#    tex/rq3_*_estimated_visibility_results.tex
python3 run_experiments_rq3.py

# 6. (optional) RQ1 and RQ3 error CDFs aggregated over the 10 seeds,
#    from the per-seed predictions of steps 3 and 5 (no inference)
python3 plot_seed_cdfs.py
```

Steps 2, 3 and 4 are independent: RQ1 uses ground-truth visibility, so it does
not need the RQ2 models, and step 4 trains its own out-of-fold visibility
models. RQ3 trains nothing and needs all three: it uses the per-seed RQ1
models, the per-seed RQ2 test predictions and the per-seed models of step 4 of
the same seed, so it must run **last**.

Useful variations:

```bash
# Print every command without executing anything
python3 run_experiments_rq1.py --dry-run
python3 run_experiments_rq2.py --dry-run
python3 run_experiments_estimate_training.py --dry-run
python3 run_experiments_rq3.py --dry-run

# Re-use already trained per-seed models (inference + aggregation only)
python3 run_experiments_rq1.py --skip
python3 run_experiments_rq2.py --skip-training

# Rebuild RQ2 / RQ3 tables from existing per-seed outputs
python3 run_experiments_rq2.py --summarize-only
python3 run_experiments_rq3.py --summarize-only

# Quick smoke run with fewer epochs (forwarded to every child script)
python3 run_experiments_rq1.py --extra-arg=--epochs --extra-arg=5
python3 run_experiments_rq2.py --epochs 5
```

Single-model, single-seed runs (useful while developing):

```bash
python3 visibility_regressor.py --train --test --dataset uvindoorloc --scenario s02
python3 visibility_classifier.py --train --test --dataset feng1 --scenario office
python3 positioning.py --train --test --dataset feng1 --scenario office \
        --variant both --visibility-source ground_truth
python3 orientation_regressor.py --train --test --scenario s03
```

---

## Datasets

The raw data lives in [data/raw/](data/raw/) and is **never modified**. Each
source folder keeps its original README.

### UVIndoorLoc

Source: *UVIndoorLoc-RTT&RSSI*, Matey-Sanz et al., 2026,
[doi:10.5281/zenodo.20051265](https://doi.org/10.5281/zenodo.20051265)
([data/raw/uvindoorloc/README.md](data/raw/uvindoorloc/README.md)).
A 534 m² multi-scenario dataset with 228 reference locations, 20 Google Nest
WiFi Pro APs (mounted at 0.52 m) and three Android phones on a tripod at 0.8 m.

| Source scenario | Environment | APs |
|---|---|---|
| `S01` | Laboratory (9.02 × 6.57 m) + long corridor (62.61 × 2.16 m) | AP1–AP8 |
| `S02` | Large meeting room (18.25 × 10.26 m) | AP9–AP14 |
| `S03` | Auditorium (16.38 × 9.29 m) | AP15–AP20 |

| Device code | Phone |
|---|---|
| `poco` | Xiaomi Poco X3 Pro |
| `gp10` | Google Pixel 10 |
| `s24u` | Samsung Galaxy S24 Ultra |

Splits: `train` (`01_training.csv`), `test1` (`02_test1.csv`, collected the
**same day** as training) and `test2` (`02_test2.csv`, collected on a
**different day**).

Visibility labels are **ternary**: `0` = LoS, `1` = partial NLoS, `2` = full NLoS.
UVIndoorLoc is the only dataset with `z`, per-AP RTT standard deviation (`std*`),
number of FTM bursts (`n*`), timestamps and device orientation.

[generate_data.py](generate_data.py) derives five processed scenarios:

| Processed scenario | Source rows | APs (source → local) |
|---|---|---|
| `s01` | all `S01` | AP1–AP8 → 1–8 |
| `s01a` | `S01` corridor, `y < 1.5 m` | AP5–AP8 → 1–4 |
| `s01b` | `S01` laboratory, `y ≥ 1.5 m` | AP1–AP4 → 1–4 |
| `s02` | all `S02` | AP9–AP14 → 1–6 |
| `s03` | all `S03` | AP15–AP20 → 1–6 |

`s01a`/`s01b` are generated but **not used** by the paper experiments (they are
excluded from the visibility models and not part of the RQ1 matrix).

The `camera/` and `corridor/` sub-folders of the raw UVIndoorLoc directory are
kept for completeness but are not read by any script.

### Feng1

Source: *WiFi RTT RSS dataset for indoor positioning*, Feng et al.,
[doi:10.5281/zenodo.11558192](https://doi.org/10.5281/zenodo.11558192)
([data/raw/feng1/README.md](data/raw/feng1/README.md)),
recorded with an LG phone (processed device code `lg`). Visibility labels are
**binary** (the source lists the LoS APs of each reference point).

| Processed scenario | Source file prefix | APs | Area |
|---|---|---|---|
| `building_floor` | `dataset_building_floor` | AP1–AP13 | 92 × 15 m university floor |
| `office` | `database_office` | AP1, AP6, AP7 → 1–3 | ~4.5 × 5.5 m |
| `apartment` | `database_apartment` | AP2–AP5 → 1–4 | ~7.7 × 9.4 m |

AP coordinates come from `Floor+office+apartment_AP_coords.txt`. Splits are
`train` and `test`.

### Feng2

Source: *WiFi RSS & RTT dataset with different LOS conditions for indoor
positioning*, Feng et al.,
[doi:10.5281/zenodo.11558792](https://doi.org/10.5281/zenodo.11558792)
([data/raw/feng2/README.md](data/raw/feng2/README.md)),
recorded with a Google Pixel 3 (processed device code `gp3`). Binary
visibility labels.

| Processed scenario | Source file prefix | Raw APs → local | Visibility |
|---|---|---|---|
| `corridor` | `database_corridor` | AP2–AP5 → 1–4 | entirely NLoS |
| `lecture_theatre` | `database_lecture_theatre` | AP1–AP5 → 1–5 | entirely LoS |
| `office` | `database_office` | AP1–AP5 → 1–5 | mixed LoS/NLoS |

`corridor` and `lecture_theatre` contain a single visibility class, so they are
excluded from the visibility models and from RQ1.

**Corridor AP renumbering.** The Feng2 documentation and the AP-coordinate file
describe 4 corridor APs, but the raw CSVs contain AP1–AP5. Raw AP1 is entirely
missing in both splits (every RTT is the `100000` sentinel and every RSS is
`-200`), so it is dropped and raw AP2–AP5 become local AP1–AP4. The renumbering
is applied consistently to `d*`, `rssi*`, `nlos*` and `r*`.

### Processed sample counts

Rows per processed CSV (header excluded):

| Dataset | Scenario | Device | train | test / test1 | test2 |
|---|---|---|---:|---:|---:|
| feng1 | apartment | lg | 9,720 | 3,480 | — |
| feng1 | building_floor | lg | 57,960 | 19,080 | — |
| feng1 | office | lg | 3,360 | 1,080 | — |
| feng2 | corridor | gp3 | 5,100 | 1,740 | — |
| feng2 | lecture_theatre | gp3 | 5,280 | 1,920 | — |
| feng2 | office | gp3 | 4,860 | 1,620 | — |
| uvindoorloc | s01 | gp10 / poco / s24u | 5,361 / 18,383 / 12,231 | 3,893 / 13,315 / 8,803 | 3,858 / 13,574 / 8,742 |
| uvindoorloc | s01a | gp10 / poco / s24u | 2,545 / 8,561 / 5,860 | 2,085 / 7,146 / 4,730 | 2,081 / 7,298 / 4,665 |
| uvindoorloc | s01b | gp10 / poco / s24u | 2,816 / 9,794 / 6,371 | 1,808 / 6,169 / 4,073 | 1,777 / 6,276 / 4,077 |
| uvindoorloc | s02 | gp10 / poco / s24u | 7,160 / 26,944 / 16,719 | 3,575 / 13,292 / 8,328 | 3,587 / 14,972 / 8,387 |
| uvindoorloc | s03 | gp10 / poco / s24u | 3,215 / 12,416 / 7,256 | 2,199 / 8,285 / 5,005 | 2,155 / 8,067 / 5,023 |

UVIndoorLoc rows without any valid RTT among the scenario's APs are dropped by
the generator, which is why a few test counts are slightly lower than in the
source README.

---

## Processed data format

Every processed file lives at:

```text
data/processed/<dataset>/<scenario>/<device>/<split>.csv
```

Columns follow this order, and a whole **family is omitted** when the source
does not provide it (no placeholder columns are created):

```text
timestamp, x, y, z,
d1..dN, std1..stdN, rssi1..rssiN, n1..nN, nlos1..nlosN,
r1..rN, ori_ap1..ori_apN, ori
```

| Column | Meaning | Unit | UVIndoorLoc | Feng1/2 |
|---|---|---|:---:|:---:|
| `timestamp` | Ranging request timestamp | source | ✓ | |
| `x`, `y` | Reference-point coordinates | m | ✓ | ✓ |
| `z` | Reference-point height | m | ✓ | |
| `d*` | RTT-measured distance to AP | m | ✓ | ✓ |
| `std*` | Std. dev. of the RTT distance | m | ✓ | |
| `rssi*` | Received signal strength | dBm | ✓ | ✓ |
| `n*` | Number of RTT measurements used | count | ✓ | |
| `nlos*` | Visibility label | 0/1/2 (UV), 0/1 (Feng) | ✓ | ✓ |
| `r*` | Geometric (true) distance sample→AP | m (3D for UV, 2D for Feng) | ✓ | ✓ |
| `ori_ap*` | Signed angle from device heading to AP, in `[-180, 180)`; 0 = facing AP, positive = AP counter-clockwise | deg | ✓ | |
| `ori` | Absolute device orientation, 0 = +X axis, counter-clockwise | deg | ✓ | |

APs are always numbered **locally** from 1 to N within each output file.

**Missing-measurement sentinels** (applied to missing values, not to absent
column families):

| Measurement | Source sentinel | Output sentinel |
|---|---|---:|
| RTT distance (UVIndoorLoc) | `-1000000` mm | `-1000` |
| RTT distance (Feng) | `100000` mm, or blank | `-1000` |
| RSS | `-200`, or blank | `-200` |

All RTT values are converted from millimetres to metres. Feng's `LOS APs`
column is expanded into one `nlos*` column per AP (`0` if the AP is in the LoS
list, `1` otherwise).

The generator has no CLI options and overwrites existing processed files. Full
details: [doc/generate_data.md](doc/generate_data.md).

---

## Shared modelling pipeline

All four model scripts share the same data handling, so this section applies to
each of them.

### Input features

For a scenario with N APs, the input vector is built from whichever families
exist in the CSV, in this order:

```text
d1..dN, rssi1..rssiN, [std1..stdN], [n1..nN], mask1..maskN, [nlos1..nlosN]
```

- `mask_j` is **generated** (not read from the CSV): `1` if `d_j` is a valid
  distance (finite and ≠ −1000), else `0`. It lets the network distinguish a
  missing AP from a real measurement instead of relying on sentinel values.
- `std*` and `n*` exist only for UVIndoorLoc; they are skipped for Feng.
- `nlos*` is appended only by the positioning visibility variants.
- Blank cells become `-1000` (distance), `-200` (RSSI) or `0` (others).

### Mask-aware standardization

Implemented in [masked_standardization.py](masked_standardization.py):

1. For each `d*`, `rssi*`, `std*`, `n*` feature, mean and standard deviation are
   computed on the **training subset only**, using **only rows where the
   corresponding `mask` is 1**. A std below `1e-6` is replaced by 1.
2. All rows are standardized with those statistics.
3. Values whose mask is 0 are then overwritten with a fill value in standardized
   space:
   - missing `d_j` → training **P99** of `d_j` (missing AP ≈ "very far");
   - missing `rssi_j` → training **P1** of `rssi_j` (≈ "very weak");
   - missing `std_j`, `n_j` → `0` (the training mean).
4. `mask*` and `nlos*` are **not** standardized (stored as mean 0 / std 1 in the
   metadata), since they already lie in `[0, 1]`.
5. Rows where **all** masks are 0 are dropped from training and validation.

The same mean, std and fill values are saved with each model and re-applied at
inference.

### Spatial train/validation split

Validation data is carved out of each scenario's `train.csv` by **physical
point**, never by row:

1. Samples are grouped by `(x, y)` (rounded to 1e-6).
2. Points are placed in a `grid_bins × grid_bins` grid over the bounding box.
   By default `grid_bins = clamp(round(sqrt(#points)), 2, 12)`.
3. In each cell, points are shuffled (seeded) and `round(val_fraction × n)`
   of them (at least 1, leaving at least 1 for training) go to validation.
   Single-point cells are assigned with a deterministic checkerboard rule.
4. If either side ends up empty, a plain seeded random point split is used.

All measurements of a given location are therefore entirely in train or
entirely in validation, avoiding leakage, while validation still covers the
whole area. The original `test*.csv` files are used only for testing.

### Training loop

Common to every model:

| Setting | Value |
|---|---|
| Optimizer | AdamW, weight decay `1e-4` |
| Learning rate | `1e-3` (`--learning-rate`) |
| Max epochs | `250` (`--epochs`) |
| Batch size | `128` (`--batch-size`), shuffled with a seeded generator |
| Early stopping | patience 40 epochs on validation loss (min. improvement `1e-6`) |
| Checkpoint | weights from the best validation epoch are restored |
| Validation fraction | `0.20` (`--val-fraction`) |

Common CLI options on every model script: `--train`, `--test` (if neither is
given, `--train` is assumed), `--data-dir`, `--out-dir`, `--models-dir`,
`--dataset`/`--scenario` filters, `--val-fraction`, `--grid-bins`, `--epochs`,
`--batch-size`, `--learning-rate`, `--seed`. The visibility and orientation
scripts also accept `--figures-dir` and `--hidden-dim`.

---

## Models

All models are small fully-connected MLPs. One model is trained per
`dataset/scenario` (optionally per device for UVIndoorLoc positioning), merging
all devices of that scenario.

### Visibility regressor

[visibility_regressor.py](visibility_regressor.py) — details in
[doc/visibility_regressor.md](doc/visibility_regressor.md).

Predicts a continuous visibility value `v_j ∈ [0, 1]` per AP (0 = fully LoS,
1 = fully NLoS). Targets are `nlos* / 2` for UVIndoorLoc (so partial NLoS = 0.5)
and `nlos*` for Feng.

```text
Linear(in, 64) → ReLU → Dropout(0.10) → Linear(64, 64) → ReLU → Linear(64, N) → Sigmoid
```

- Loss: `SmoothL1Loss`. Hidden size: `--hidden-dim` (default 64). Default seed: **32**.
- Scenarios: `feng1/{apartment, building_floor, office}`, `feng2/office`,
  `uvindoorloc/{s01, s02, s03}`.
- Excluded (`EXCLUDED_SCENARIOS`): `feng2/corridor`, `feng2/lecture_theatre`
  (single class), `uvindoorloc/s01a`, `uvindoorloc/s01b` (subsets of s01).
- `--test` runs inference, then builds confusion matrices by thresholding:
  Feng `v < 0.5` → LoS, else NLoS; UVIndoorLoc `v < 0.35` → LoS,
  `0.35 ≤ v ≤ 0.65` → Partial NLoS, `v > 0.65` → Full NLoS.

- `--oof` writes **out-of-fold** estimates for the training rows: the physical
  points are split into `--oof-folds` folds (default 5), each grid cell of the
  spatial split in a single fold; a model trained on the other folds predicts
  each fold. Fold models are not saved. Used by RQ3 to train positioning
  models on estimated visibility.

```bash
python3 visibility_regressor.py --train
python3 visibility_regressor.py --test
python3 visibility_regressor.py --train --test --dataset uvindoorloc --scenario s01 --seed 123
python3 visibility_regressor.py --oof --seed 13
```

Outputs (defaults):

| Artifact | Path |
|---|---|
| Models | `models/visibility_regressor/<dataset>/<scenario>/model.pt` (+ metadata) |
| Validation metrics | `out/visibility_regressor/metrics.csv` |
| Test predictions (`v1..vN` + targets) | `out/visibility_regressor/predictions/<dataset>/<scenario>/<device>/<split>_predictions.csv` |
| Test metrics per file | `out/visibility_regressor/test_metrics.csv` |
| Confusion matrices | `out/visibility_regressor/confusion_matrices/<dataset>/<scenario>_confusion.csv` |
| Confusion summary | `out/visibility_regressor/confusion_summary.csv` |
| Confusion figures | `figures/visibility_regressor/confusion_matrices/<dataset>/<scenario>_confusion.png` |
| Figure index | `out/visibility_regressor/confusion_figures.csv` |
| Out-of-fold training estimates (`--oof`) | `out/visibility_regressor/oof_predictions/<dataset>/<scenario>/<device>/train_predictions.csv` |
| Out-of-fold metrics (`--oof`) | `out/visibility_regressor/oof_metrics.csv` |

### Visibility classifier

[visibility_classifier.py](visibility_classifier.py) — details in
[doc/visibility_classifier.md](doc/visibility_classifier.md).

Same features, scenario exclusions, split and standardization as the regressor
(it imports them from [visibility_regressor.py](visibility_regressor.py)), but
predicts a **class per AP** directly instead of thresholding a continuous value.

| Dataset | Classes |
|---|---|
| Feng | `LoS` (0), `NLoS` (1) |
| UVIndoorLoc | `LoS` (0), `Partial_NLoS` (1), `Full_NLoS` (2) |

```text
Linear(in, 64) → ReLU → Dropout(0.10) → Linear(64, 64) → ReLU → Linear(64, N·C)
→ reshape (batch, N, C)
```

- Loss: `CrossEntropyLoss` over every sample–AP pair; prediction = `argmax`.
- Default seed: **32**.
- Reported metrics: accuracy, per-class precision/recall/F1, macro
  precision/recall/F1, weighted F1, all pooled over sample–AP pairs.

```bash
python3 visibility_classifier.py --train
python3 visibility_classifier.py --test
```

`--oof` writes out-of-fold class probabilities for the training rows, with the
same folds as the regressor.

Outputs go to `models/visibility_classifier/`, `out/visibility_classifier/`
(`metrics.csv`, `test_metrics.csv`, `predictions/` with per-class
probabilities, `confusion_matrices/`, `confusion_summary.csv`, and with `--oof`
`oof_predictions/` and `oof_metrics.csv`) and
`figures/visibility_classifier/confusion_matrices/`.

### Positioning regressor

[positioning.py](positioning.py) — details in [doc/positioning.md](doc/positioning.md).

Predicts the receiver position `(x, y)` or, with `--include-z`, `(x, y, z)`.

```text
Linear(in, 64) → ReLU → Dropout(0.10)
→ Linear(64, 128) → ReLU → Dropout(0.10)
→ Linear(128, 64) → ReLU
→ Linear(64, 2 or 3)          (no output activation)
```

- Hidden layers set with `--hidden-dims 64,128,64` (default); `--hidden-dim K`
  is a legacy shortcut for a single hidden layer.
- Loss: `SmoothL1Loss`. Default seed: **123**.

**Visibility variants** (`--variant`):

| Variant | Extra input | UVIndoorLoc encoding (LoS / Partial / Full) | Feng encoding |
|---|---|---|---|
| `without_visibility` | none | — | — |
| `with_visibility` | `nlos*` | 0 / 0.5 / 1 (ternary) | 0 / 1 |
| `visibility_full_nlos` | `nlos*` | 0 / 0 / 1 | 0 / 1 |
| `visibility_any_nlos` | `nlos*` | 0 / 1 / 1 | 0 / 1 |
| `visibility_probabilities` | `prob_<ap>_<label>` of the visibility classifier | 3 probabilities per AP | 2 probabilities per AP |
| `both` (default) | — | runs `without_visibility` and `with_visibility` | |

For Feng the three `nlos*` encodings are identical. `visibility_probabilities`
exists only as an estimate, so it needs a `predicted` visibility source both in
training and at test time.

**Where visibility comes from at test time** (`--visibility-source`):

| Value | Meaning | `visibility_source` column in predictions |
|---|---|---|
| `predicted` (default) | Reads `v1..vN` from visibility-regressor predictions in `--visibility-predictions-dir` (default `out/visibility_regressor/predictions`). Realistic deployment setting. | `predicted` |
| `predicted` + `--discretize-predicted-visibility` | Same, but thresholds `v` first (Feng 0.5; UV 0.35/0.65 → 0/0.5/1). | `predicted_discretized` |
| `ground_truth` | Uses the true `nlos*` labels. **Oracle** — used by RQ1. | `ground_truth` |

For `visibility_probabilities`, `predicted` reads the `prob_*` columns of
visibility-classifier prediction files instead of `v1..vN`.

**Where visibility comes from in training** (`--train-visibility-source`):
`ground_truth` (default) uses the true `nlos*`; `predicted` reads the per-device
`train_predictions.csv` from `--visibility-predictions-dir`, which must hold
out-of-fold estimates (`--oof` of the visibility models). The source is stored
as `train_visibility_source` in the model metadata.

**Device grouping** (`--uv-device-mode`, UVIndoorLoc only): `combined` (default,
one model on all phones, `device_group=all`) or `per-device` (one model per
phone, `device_group=<device>`). Feng always uses `all`.

```bash
python3 positioning.py --train --dataset feng1 --scenario office
python3 positioning.py --test  --dataset feng1 --scenario office --visibility-source ground_truth
python3 positioning.py --train --test --dataset uvindoorloc --scenario s02 \
        --include-z --uv-device-mode per-device --variant visibility_any_nlos \
        --visibility-source ground_truth
```

Outputs:

```text
models/positioning/<variant>/<dataset>/<scenario>/<xy|xyz>/<device_group>/model.pt
models/positioning/<variant>/<dataset>/<scenario>/<xy|xyz>/<device_group>/metadata.json
out/positioning/metrics.csv
out/positioning/test_metrics.csv
out/positioning/predictions/<variant>/<dataset>/<scenario>/<xy|xyz>/<device_group>/<device>/<split>_predictions.csv
```

`metadata.json` stores dataset, scenario, device group, variant, target mode,
feature and target names, normalization parameters, train/validation points,
seed and training metrics. Prediction CSVs contain `pred_x, pred_y[, pred_z]`,
the true coordinates, `visibility_source`, `error_2d` and (for `xyz`) `error_3d`.

### Orientation regressor

[orientation_regressor.py](orientation_regressor.py) — details in
[doc/orientation_regressor.md](doc/orientation_regressor.md). Auxiliary
experiment, not part of RQ1/RQ2.

Predicts, for each AP, the **AP-relative device orientation** θ_j (the
`ori_ap*` columns), not the absolute `ori`. Each angle is encoded as
`(sin θ_j, cos θ_j)` to avoid the 359°→0° discontinuity, so the output size is 2N.

```text
Linear(in, 64) → ReLU → Dropout(0.10) → Linear(64, 64) → ReLU → Linear(64, 2N) → Tanh
```

- UVIndoorLoc only (`--scenario` ∈ `s01`, `s02`, `s03`); default seed **32**.
- Predicted angles: `atan2(sin, cos)` mapped to `[0, 360)`; error is the
  circular difference `min(|Δ|, 360 − |Δ|)`.
- `--test` also discretizes angles into **Facing** (`[0°, 60°] ∪ [300°, 360°)`),
  **Side** (`(60°, 120°) ∪ (240°, 300°)`) and **Back** (`[120°, 240°]`) and
  writes confusion matrices.
- Auxiliary experiment: it is not used in the paper and no experiment runner
  calls it.

Outputs: `models/orientation_regressor/`, `out/orientation_regressor/`
(`metrics.csv`, `test_metrics_by_file.csv`, `test_metrics.csv`, `predictions/`,
`orientation_confusion_matrices/`, `orientation_confusion_summary.csv`) and
`figures/orientation_regressor/orientation_confusion_matrices/`.

---

## Experiment runners

All four runners read the seeds from [seeds.csv](seeds.csv) through
[experiment_seeds.py](experiment_seeds.py) and store every seed in its own
`seed_NNN` directory, so seeds never overwrite each other. Order of execution:
RQ1, RQ2 and the training on estimates in any order, then RQ3.

### RQ1 — oracle visibility for positioning

[run_experiments_rq1.py](run_experiments_rq1.py) — details in
[doc/run_experiments_rq1.md](doc/run_experiments_rq1.md).

For each seed it calls [positioning.py](positioning.py) once per
(job, variant) for training and once for testing, always appending
`--seed <seed> --visibility-source ground_truth` **last**, so `--extra-arg`
cannot override them.

**Job matrix (16 launches per seed):**

| # | Dataset | Scenario | Target | UV device mode | Variants |
|---:|---|---|---|---|---|
| 1–3 | feng1 | apartment, building_floor, office | xy | — | without, with |
| 4 | feng2 | office | xy | — | without, with |
| 5–8 | uvindoorloc | s01 | xy, xyz | combined, per-device | without, with, full_nlos, any_nlos |
| 9–12 | uvindoorloc | s02 | xy, xyz | combined, per-device | without, with, full_nlos, any_nlos |
| 13–16 | uvindoorloc | s03 | xy, xyz | combined, per-device | without, with, any_nlos |

Per seed this produces 96 models, 272 prediction CSVs, 40 result groups and (unless
`--skip-figures`) 160 figures; over 10 seeds: 960 models, 2,720 prediction CSVs
and 1,600 figures.

**Pipeline per seed:**

1. Train all jobs/variants (skipped with `--skip`).
2. Delete stale `predictions/`, `test_figures.csv`, `visibility_wilcoxon.csv`
   and the seed's figure folder.
3. Run test inference for all jobs/variants.
4. Generate figures per result group (unless `--skip-figures`):
   `error_{2d,3d}_cdf.png`, `_boxplot.png`, `_metrics.png` (mean, median, RMSE,
   P95) and `_visibility_improvement.png`.
5. Sample-level one-sided Wilcoxon signed-rank test per result group on
   `error_without − error_with` (alternative: visibility reduces error) →
   `visibility_wilcoxon.csv`.

**After all seeds:**

6. For every result group and variant, compute the sample-weighted mean test
   error per seed (2D for `xy`, 2D and 3D for `xyz`).
7. Write `out/positioning/seed_summary.csv`: mean, sample std, mean Δ versus
   `without_visibility`, relative improvement %, and a **two-sided paired
   Wilcoxon test over the 10 per-seed means** (the seeds, not individual
   samples, are the replicates).
8. Write the LaTeX tables `tex/feng_oracle_visibility_results.tex` (2D, Feng)
   and `tex/uvindoorloc_oracle_visibility_results.tex` (3D, combined-device
   UVIndoorLoc XYZ).

Options:

| Option | Effect |
|---|---|
| `--skip` / `--skip-training` | Reuse existing per-seed models; run inference + aggregation only. |
| `--skip-figures` | Do not draw the per-seed figures; statistics and tables are still produced. |
| `--dry-run` | Print the commands only. |
| `--extra-arg ARG` | Forward `ARG` to every `positioning.py` call (repeatable). |
| `--out-dir`, `--models-dir`, `--figures-dir`, `--tex-dir` | Override output roots. |

### RQ2 — estimating visibility

[run_experiments_rq2.py](run_experiments_rq2.py).

For each seed it runs `visibility_regressor.py` and `visibility_classifier.py`
with `--train --test` (or `--test` only with `--skip-training`), writing to:

```text
out/<model>/seeds/seed_NNN/
models/<model>/seeds/seed_NNN/
figures/<model>/seeds/seed_NNN/
```

where `<model>` is `visibility_regressor` or `visibility_classifier`.

After all seeds, the runner compares the two ways of obtaining **classes**: the
classifier (`argmax`) and the regressor's continuous output discretized with
the 0.5 (Feng) or 0.35/0.65 (UVIndoorLoc) thresholds. Accuracy and weighted F1
are read from each seed's `confusion_summary.csv` (`test_accuracy` /
`test_weighted_f1` for the classifier, `accuracy` / `weighted_f1` for the
regressor's discretized predictions). It then writes:

| Output | Content |
|---|---|
| `out/rq2/classifier_vs_discretized_regressor_wilcoxon.csv` | Per scenario: mean accuracy and weighted F1 of both models and the p-value of a two-sided paired Wilcoxon test over the 10 seeds. |
| `tex/rq2_visibility_classification_comparison.tex` | Side-by-side table (classifier vs. discretized regressor). The higher mean per metric is bold; ✓ on the bold value when the difference is significant (p < 0.05). |
| `tex/rq2_visibility_classifier_results.tex` | Classifier only: accuracy and weighted F1, mean ± sample std. |
| `tex/rq2_visibility_regressor_discretized_results.tex` | Discretized regressor only; ✓ = significantly different from the classifier. |
| `tex/rq2_visibility_regressor_results.tex` | Continuous regressor: MAE and RMSE, mean ± sample std. Per-file results are pooled per scenario, weighted by row count (RMSE pooled in squared space). |
| `out/rq2/classifier_expected_vs_regressor_wilcoxon.csv` | Per scenario: mean MAE and RMSE of the classifier expected visibility and of the continuous regressor, and the p-value of a two-sided paired Wilcoxon test over the 10 seeds. |
| `tex/rq2_visibility_continuous_comparison.tex` | Side-by-side continuous table (classifier expected visibility vs. regressor). The classifier estimate is `Σ_c p_c · c/(C − 1)`, i.e. `p(NLoS)` for Feng and `0.5·p(Partial) + p(Full)` for UVIndoorLoc, computed from the `prob_*` columns of the classifier test predictions and pooled over all test sample–AP pairs. The lower mean per metric is bold; ✓ on the bold value when the difference is significant (p < 0.05). |
| `figures/<model>/confusion_mean/<dataset>/<scenario>_confusion_mean.png` | For **both** models: row-normalized confusion matrices averaged over seeds, with per-cell std and per-class support, drawn at their size in the paper. |

The captions of the two tables involving the discretized regressor reference
`Section~\ref{sec:visibility_regressor}`, so they compile only inside a document
that defines that label (the manuscript does, in its methods section).

Options:

| Option | Effect |
|---|---|
| `--skip-training` | Reuse existing per-seed models; test only. |
| `--summarize-only` | Do not run any model; only regenerate tables and mean figures. |
| `--dry-run` | Print the commands only (no tables/figures). |
| `--out-root`, `--models-root`, `--figures-root`, `--tex-dir` | Override output roots. |
| any unknown option | Forwarded verbatim to both child scripts (e.g. `--epochs 5`, `--hidden-dim 128`). |

### Training on estimated visibility (for RQ3)

[run_experiments_estimate_training.py](run_experiments_estimate_training.py).

Trains the two RQ3 positioning models that receive estimated visibility already
in training: `with_visibility` on the continuous regressor output and
`visibility_probabilities` on the classifier probabilities. It needs only the
processed data and the seeds, not the RQ1 or RQ2 outputs.

**Why out of fold.** If the training rows received estimates from visibility
models trained on those same rows, the estimates would be in-sample and much
more accurate than at test time, and the positioning model would again learn
to over-trust visibility. The training rows are therefore estimated out of
fold: the physical points are split into 5 folds, each grid cell of the
spatial split in a single fold, and each fold is estimated by a model trained
on the other folds. The grid cells are small (1.2–6.4 points on average, at
most 17 in `feng1/building_floor`), so a held-out area keeps nearby points in
training, as the test points do (test points are new locations, with a median
distance of 0.7–1.35 m from the nearest training point). At test time (RQ3)
the RQ2 models trained on the whole training set are used, as in the other
estimated configurations.

**Pipeline per seed:**

1. Run `visibility_regressor.py --oof` and `visibility_classifier.py --oof`
   with the seed → `out/estimate_training/seeds/seed_NNN/<model>/`
   (`oof_predictions/…`, `oof_metrics.csv`).
2. For every job of the RQ1 matrix (16 launches) and both configurations, run
   `positioning.py --train --train-visibility-source predicted` on those
   out-of-fold estimates → `models/estimate_training/seeds/seed_NNN/<variant>/…`
   (training metrics in `out/estimate_training/seeds/seed_NNN/positioning/`).

Options:

| Option | Effect |
|---|---|
| `--oof-folds K` | Number of out-of-fold folds (default: the visibility models' default, 5). |
| `--estimator-extra-arg=ARG` | Forward `ARG` to every visibility-model call (repeatable). Use the same hyperparameters as RQ2, so that the training estimates have the error of the test estimates. |
| `--extra-arg=ARG` | Forward `ARG` to every `positioning.py` call (repeatable). Use the same hyperparameters as RQ1. |
| `--dry-run` | Print the commands only. |
| `--out-dir`, `--models-dir` | Override output roots (defaults `out/estimate_training`, `models/estimate_training`). |

Write the forwarded options with `=` (e.g. `--extra-arg=--epochs
--extra-arg=5`): argparse does not accept a separate value that starts with
`--`.

### RQ3 — estimated visibility for positioning

[run_experiments_rq3.py](run_experiments_rq3.py).

RQ3 **trains nothing**. For every seed it evaluates eight visibility
configurations. The first six use the RQ1 positioning models of that seed
(`models/positioning/seeds/seed_NNN/`, trained with ground-truth visibility);
the last two use the models trained on estimated visibility by
[run_experiments_estimate_training.py](run_experiments_estimate_training.py)
(`models/estimate_training/seeds/seed_NNN/`):

| Configuration | `positioning.py` variant | Visibility in training | Visibility given at test time |
|---|---|---|---|
| `without_visibility` | `without_visibility` | none | none — conventional fingerprinting baseline |
| `oracle` | `with_visibility` | ground truth | ground-truth `nlos*` (same as RQ1) |
| `regressor` | `with_visibility` | ground truth | continuous `v1..vN` of the RQ2 regressor of the same seed |
| `regressor_discretized` | `with_visibility` | ground truth | the same values thresholded to 0/1 (Feng) or 0/0.5/1 (UVIndoorLoc) via `--discretize-predicted-visibility` |
| `classifier` | `with_visibility` | ground truth | the class predicted by the RQ2 classifier of the same seed, mapped to `c / (C − 1)` (Feng 0/1, UVIndoorLoc 0/0.5/1) |
| `classifier_expected` | `with_visibility` | ground truth | the expected visibility under the class probabilities of the same classifier, `Σ_c p_c · c/(C − 1)`: the continuous counterpart of `classifier`, as `regressor` is of `regressor_discretized` |
| `regressor_estimate_trained` | `with_visibility` | out-of-fold regressor `v1..vN` | continuous `v1..vN` of the RQ2 regressor of the same seed |
| `classifier_estimate_trained` | `visibility_probabilities` | out-of-fold classifier probabilities | class probabilities of the RQ2 classifier of the same seed (2 per AP for Feng, 3 for UVIndoorLoc) |

Only the ternary `with_visibility` encoding is evaluated among the `nlos*`
encodings: the binary `visibility_full_nlos`/`visibility_any_nlos` encodings
threshold exact label values and are not defined for continuous estimates. The
job matrix (16 launches, xy/xyz, combined/per-device) is the same as RQ1.

**Pipeline per seed:**

1. Check that `models/positioning/seeds/seed_NNN/` and
   `models/estimate_training/seeds/seed_NNN/` exist (otherwise stop and ask to
   run RQ1 or the training on estimates first).
2. Delete the seed's previous RQ3 outputs (`out/rq3/seeds/seed_NNN/` and
   `figures/rq3/seeds/seed_NNN/`), because `positioning.py` merges into
   existing metrics files.
3. Locate the RQ2 regressor predictions
   (`out/visibility_regressor/seeds/seed_NNN/predictions/`) and convert the
   classifier predictions (`out/visibility_classifier/seeds/seed_NNN/predictions/`)
   into `v1..vN` files under `out/rq3/seeds/seed_NNN/classifier_visibility/`
   (predicted class) and `out/rq3/seeds/seed_NNN/classifier_expected_visibility/`
   (expected value); the `classifier_estimate_trained` configuration reads the
   original probability files.
4. Run `positioning.py --test` for every job × configuration. Each configuration
   writes to its own folder `out/rq3/seeds/seed_NNN/<configuration>/`, with the
   same layout, so the per-sample errors can be paired.
5. Unless `--skip-figures`: `error_{2d,3d}_cdf.png` and `_boxplot.png` with all
   configurations per result group, in `figures/rq3/seeds/seed_NNN/…`.
6. Sample-level one-sided Wilcoxon tests → `visibility_wilcoxon.csv`: every
   configuration against `without_visibility`, every estimated configuration
   against `oracle`, and every estimate-trained configuration against its
   ground-truth-trained counterpart (`regressor`, `classifier`).

**After all seeds:**

7. `out/rq3/seed_summary.csv`: per result group and configuration, mean and std
   of the per-seed mean errors, Δ and relative improvement versus
   `without_visibility`, two-sided paired Wilcoxon p-value across seeds versus
   `without_visibility`; for estimated configurations also the mean gap to the
   oracle, the **recovered oracle gain**
   `(ē_without − ē_config) / (ē_without − ē_oracle) × 100` (only when the oracle
   improves on the baseline) and a paired Wilcoxon test against the oracle; for
   estimate-trained configurations also the mean Δ and a paired Wilcoxon test
   against the counterpart (`counterpart`, `mean_counterpart_delta`,
   `counterpart_wilcoxon_pvalue`).
8. LaTeX tables `tex/rq3_feng_estimated_visibility_results.tex` (2D, Feng) and
   `tex/rq3_uvindoorloc_estimated_visibility_results.tex` (3D, combined-device
   UVIndoorLoc XYZ), with the columns grouped into models trained with
   ground-truth and with estimated visibility. ✓ = significant against
   `without_visibility`; bold = lowest mean error among the configurations that
   use no oracle information.

Options:

| Option | Effect |
|---|---|
| `--summarize-only` | Skip inference; rebuild `seed_summary.csv` and the tables from existing per-seed outputs. |
| `--configurations NAME …` | Run inference only for these configurations: only their `out/rq3/seeds/seed_NNN/<configuration>/` folders are deleted and rewritten, the others are kept. Figures, Wilcoxon tests, summary and tables are then rebuilt with all configurations, so every configuration must already have per-seed outputs. E.g. `--configurations classifier_expected` adds the new configuration to an existing RQ3 run (160 `positioning.py` calls instead of 1280). The models trained on estimates are required only if a selected configuration uses them. |
| `--skip-figures` | Do not draw the per-seed figures. |
| `--dry-run` | Print the commands only (no files are deleted, no tables). |
| `--extra-arg ARG` | Forward `ARG` to every `positioning.py` call (repeatable). `--seed` and, where a configuration needs them, `--visibility-source` / `--train-visibility-source` / `--visibility-predictions-dir` are appended after it and cannot be overridden. Do not forward `--discretize-predicted-visibility`: it would also apply to the `regressor` and `classifier` configurations. |
| `--models-dir` | Root of the RQ1 models (default `models/positioning`). |
| `--estimate-trained-models-dir` | Root of the models trained on estimates (default `models/estimate_training`). |
| `--visibility-out-root` | Root of the RQ2 outputs (default `out`). |
| `--out-dir`, `--figures-dir`, `--tex-dir` | Override output roots (defaults `out/rq3`, `figures/rq3`, `tex`). |

### Error CDFs aggregated over the seeds

[plot_seed_cdfs.py](plot_seed_cdfs.py).

The RQ1 and RQ3 runners draw one error CDF per seed. This script combines the
10 seeds without running any model: it reads the per-sample errors from the
per-seed prediction CSVs (`out/positioning/seeds/seed_NNN/predictions/` and
`out/rq3/seeds/seed_NNN/<configuration>/predictions/`) and, for every result
group (dataset, scenario, xy/xyz, device group, 2D/3D error) and every RQ1
variant or RQ3 configuration, plots the **mean of the per-seed empirical CDFs**
with a **min–max band** across seeds. All seeds evaluate the same test samples,
so the mean curve is also the CDF of the errors of all seeds pooled. A curve
is drawn only if it exists in every seed with the same number of samples. Each
model keeps the same color in every figure (RQ1 `with_visibility` and the RQ3
oracle share a color); the RQ3 oracle is dashed and the classifier expected
value dash-dotted. Curve names follow the manuscript tables.

| Output | Content |
|---|---|
| `figures/seed_cdfs/{rq1,rq3}/<dataset>/<scenario>/<xy\|xyz>/<device_group>/error_{2d,3d}_cdf.png` | One figure per result group. |
| `figures/seed_cdfs/paper/{rq1,rq3}_cdf_grid.{pdf,png}` | Manuscript figures: the seven study scenarios of the tables (2D error for Feng, 3D error of the combined-device XYZ models for UVIndoorLoc) in a 2×4 grid sized for a two-column page, with a shared legend. RQ1 shows the models without and with visibility (binary for Feng, ternary for UVIndoorLoc); RQ3 shows `without_visibility`, `oracle`, `regressor` and `classifier_expected` by default. Each panel zooms, in its empty lower-right corner, on the CDF band 0.80–0.90 around the mean pooled 85th percentile of the curves, wide enough to show each curve from its 80th to its 90th percentile; a rectangle marks the zoomed region. With more than two curves the min–max bands are lighter. |
| `tex/rq1_error_distribution_results.tex` | RQ1 table of the median, RMSE and 95th-percentile error without and with visibility for the seven study scenarios, with the notation of the RQ1 tables: mean ± std across seeds, lower mean in bold, ✓ = significant two-sided paired Wilcoxon test across seeds (p < 0.05). |
| `out/seed_cdfs/error_distribution_summary.csv` | Per group and curve: mean, median, RMSE and 95th percentile of the positioning error, each as mean, sample std and per-seed values (`<metric>_seed_values`), plus the p-value of a two-sided paired Wilcoxon test across seeds against `without_visibility` (`<metric>_wilcoxon_pvalue`). |

Options:

| Option | Effect |
|---|---|
| `--experiments rq1 rq3` | Which experiments to plot (default both). |
| `--rq3-configurations NAME …` | Plot only these RQ3 configurations in the per-group figures (the summary CSV keeps all). |
| `--rq3-paper-configurations NAME …` | RQ3 configurations of the manuscript grid figure. |
| `--tex-dir DIR` | Where the RQ1 table is written (default `tex`). |
| `--x-quantile Q` | The x axis ends at the largest pooled `Q` quantile of the errors among the curves of a figure (default 0.99: the error distributions have long tails, e.g. a maximum above 40 m in UVIndoorLoc S01 against a 99th percentile below 5 m). `1` shows the full range. |
| `--formats png pdf` | Formats of the per-group figures (default `png`; the grid figures are always written as PDF and PNG). |
| `--no-title` | Omit the titles of the per-group figures. |
| `--no-inset` | Omit the zooms of the grid figure panels. |
| `--rq1-out-dir`, `--rq3-out-dir`, `--figures-dir`, `--summary-path` | Override input and output paths. |

A full run takes a few minutes, mostly to read the prediction CSVs.

---

## Output directory reference

```text
out/
├── positioning/
│   ├── seeds/seed_NNN/
│   │   ├── metrics.csv               training/validation metrics
│   │   ├── test_metrics.csv          one row per test file/variant/group
│   │   ├── predictions/…             per-sample predictions and errors
│   │   ├── test_figures.csv          index of figures for this seed
│   │   └── visibility_wilcoxon.csv   sample-level Wilcoxon tests
│   └── seed_summary.csv              10-seed aggregation used for the tables
├── visibility_regressor/[seeds/seed_NNN/]…
├── visibility_classifier/[seeds/seed_NNN/]…
├── rq2/
│   ├── classifier_vs_discretized_regressor_wilcoxon.csv
│   └── classifier_expected_vs_regressor_wilcoxon.csv
├── estimate_training/seeds/seed_NNN/
│   ├── visibility_regressor/         oof_predictions/…, oof_metrics.csv
│   ├── visibility_classifier/        oof_predictions/…, oof_metrics.csv
│   └── positioning/metrics.csv       training of the estimate-trained models
├── rq3/
│   ├── seeds/seed_NNN/
│   │   ├── classifier_visibility/…   classifier classes exported as v1..vN
│   │   ├── classifier_expected_visibility/…  classifier expected value as v1..vN
│   │   ├── <configuration>/          without_visibility, oracle, regressor,
│   │   │   ├── test_metrics.csv      regressor_discretized, classifier,
│   │   │   └── predictions/…         classifier_expected,
│   │   │                             regressor_estimate_trained,
│   │   │                             classifier_estimate_trained
│   │   ├── test_figures.csv
│   │   └── visibility_wilcoxon.csv
│   └── seed_summary.csv
├── seed_cdfs/
│   └── error_distribution_summary.csv
└── orientation_regressor/…

models/
├── positioning/seeds/seed_NNN/<variant>/<dataset>/<scenario>/<xy|xyz>/<group>/
├── estimate_training/seeds/seed_NNN/<variant>/<dataset>/<scenario>/<xy|xyz>/<group>/
├── visibility_regressor/[seeds/seed_NNN/]<dataset>/<scenario>/
├── visibility_classifier/[seeds/seed_NNN/]<dataset>/<scenario>/
└── orientation_regressor/…

figures/
├── positioning/seeds/seed_NNN/<dataset>/<scenario>/<xy|xyz>/<group>/error_*.png
├── visibility_regressor/[seeds/seed_NNN/]confusion_matrices/
├── visibility_classifier/[seeds/seed_NNN/]confusion_matrices/
├── visibility_regressor/confusion_mean/         (RQ2 multi-seed means, discretized)
├── visibility_classifier/confusion_mean/        (RQ2 multi-seed means)
├── rq3/seeds/seed_NNN/<dataset>/<scenario>/<xy|xyz>/<group>/error_*_{cdf,boxplot}.png
├── seed_cdfs/{rq1,rq3}/…/error_{2d,3d}_cdf.png  (CDFs aggregated over the seeds)
├── seed_cdfs/paper/{rq1,rq3}_cdf_grid.{pdf,png}
└── orientation_regressor/orientation_confusion_matrices/

tex/
├── feng_oracle_visibility_results.tex                   (RQ1)
├── uvindoorloc_oracle_visibility_results.tex            (RQ1)
├── rq1_error_distribution_results.tex                   (RQ1, plot_seed_cdfs.py)
├── rq2_visibility_classification_comparison.tex         (RQ2)
├── rq2_visibility_continuous_comparison.tex             (RQ2)
├── rq2_visibility_classifier_results.tex                (RQ2)
├── rq2_visibility_regressor_discretized_results.tex     (RQ2)
├── rq2_visibility_regressor_results.tex                 (RQ2)
├── rq3_feng_estimated_visibility_results.tex            (RQ3)
└── rq3_uvindoorloc_estimated_visibility_results.tex     (RQ3)
```

Paths without `seeds/seed_NNN` are produced when a model script is run directly
with its default directories.

---

## Metric definitions

Notation: M samples (CSV rows), N APs, i indexes samples, j indexes APs.

**Positioning.** With prediction `p̂_i` and truth `p_i`:

- 2D error `e_i = ‖(x̂_i, ŷ_i) − (x_i, y_i)‖₂`; 3D error uses `(x, y, z)`.
- Reported: mean, median, RMSE `sqrt(mean(e_i²))`, P95, plus per-coordinate MAE/RMSE.
- Relative improvement `I_rel = (ē_without − ē_variant) / ē_without × 100`.
- `Δe = ē_variant − ē_without` (negative = better).

**Visibility regression.** Over all M·N sample–AP pairs:

- `MAE = (1/MN) Σ_i Σ_j |y_ij − ŷ_ij|`
- `RMSE = sqrt((1/MN) Σ_i Σ_j (y_ij − ŷ_ij)²)`

**Visibility classification.** Over all sample–AP pairs:

- Accuracy, per-class precision / recall / F1.
- Macro F1 = unweighted mean of per-class F1.
- Weighted F1 = Σ_c w_c · F1_c with `w_c` = share of true pairs in class c.
- For `feng1/building_floor` (heavily NLoS-dominated) macro F1 is the more
  informative number.

**Orientation.** Circular error `e_ij = min(|θ̂_ij − θ_ij|, 360 − |θ̂_ij − θ_ij|)`;
angular MAE and RMSE averaged over all M·N pairs, in degrees.

**Statistical tests.** In every table ✓ means p < 0.05 for a **two-sided
paired Wilcoxon signed-rank test across the 10 seeds** (the seeds, not the
individual test samples, are the replicates).

| RQ | Table test (across seeds) | Additional sample-level test (per seed, one-sided, zero differences discarded) |
|---|---|---|
| RQ1 | each variant vs. `without_visibility`, on per-seed mean errors | `error_without − error_with` > 0 |
| RQ2 | discretized regressor vs. classifier, on per-seed accuracy and weighted F1; regressor vs. classifier expected value, on per-seed MAE and RMSE | — |
| RQ3 | each configuration vs. `without_visibility`, on per-seed mean errors (in `seed_summary.csv` also estimated vs. `oracle`, and estimate-trained vs. its ground-truth-trained counterpart) | every configuration vs. `without_visibility`, `oracle` vs. every estimated configuration, and each ground-truth-trained counterpart vs. its estimate-trained configuration |

**Recovered oracle gain (RQ3).**
`(ē_without − ē_config) / (ē_without − ē_oracle) × 100`: the share of the
oracle improvement kept when using estimated visibility. Not defined when the
oracle does not improve on the baseline.

---

## Reproducibility

- **Seeds.** [seeds.csv](seeds.csv) holds `13, 23, 32, 42, 53, 67, 79, 97, 109, 123`.
  [experiment_seeds.py](experiment_seeds.py) validates the file (a `seed`
  column, non-negative integers, no duplicates, not empty). Editing the file
  changes all four runners; RQ3 pairs RQ1 models, RQ2 predictions and the
  models trained on estimates **of the same seed**, so after changing the seeds
  RQ1, RQ2 and the training on estimates must be re-run before RQ3.
- **What a seed controls.** Python `random`, NumPy, PyTorch (CPU and CUDA)
  initialization, the spatial train/validation split and the DataLoader shuffle
  order.
- **Determinism.** `cudnn.benchmark = False`, `cudnn.deterministic = True` and
  `torch.use_deterministic_algorithms(True, warn_only=True)` are set. Results
  should be bit-reproducible on the same hardware/software stack; small
  differences across PyTorch versions or CPU/GPU are possible.
- **Default seeds when scripts are run directly:** `positioning.py` → 123;
  `visibility_regressor.py`, `visibility_classifier.py`,
  `orientation_regressor.py` → 32.
- **Processed data** is committed, so experiments do not depend on re-running
  the generator.

---

## Caveats and gotchas

- **Run from the repository root.** All default paths are relative.
- **Metrics CSVs are overwritten by the visibility and orientation scripts.**
  Their `metrics.csv` / `test_metrics.csv` are rewritten on each call, so a run
  filtered with `--dataset`/`--scenario` replaces rows from earlier, broader
  runs. `positioning.py` instead **merges** rows into its CSVs keyed by
  dataset/scenario/target/group/variant (and device/split for test metrics).
- **Predicted visibility for positioning.** `positioning.py
  --visibility-source predicted` (the default!) reads
  `out/visibility_regressor/predictions/…`, i.e. the output of a *direct*
  `visibility_regressor.py --test` run. The RQ2 runner writes to
  `out/visibility_regressor/seeds/seed_NNN/…` instead, so point
  `--visibility-predictions-dir` there if you want per-seed predictions (the
  RQ3 runner does this automatically). When testing a visibility variant
  without that file, the script stops with a `FileNotFoundError`; use
  `--visibility-source ground_truth` for oracle runs.
- **Classifier classes are not directly usable by `positioning.py`**: the
  `nlos*` variants read continuous `v*` columns. The RQ3 runner converts them
  first (`classifier_visibility/`); do the same if you call `positioning.py` by
  hand. Only `visibility_probabilities` reads the classifier files directly.
- **Train on out-of-fold estimates only.** `--train-visibility-source predicted`
  reads `train_predictions.csv`, which only `--oof` of the visibility models
  writes. Do not point it at in-sample estimates of the training rows.
- **RQ3 deletes its previous per-seed outputs** at the start of each seed. Use
  `--summarize-only` to rebuild tables without touching them; it needs per-seed
  outputs of all eight configurations, so outputs from before the
  estimate-trained configurations require a new run.
- **Scenario exclusions differ between scripts.** The visibility models skip
  `feng2/corridor`, `feng2/lecture_theatre`, `uvindoorloc/s01a`, `s01b`.
  `positioning.py` has no exclusion list: without `--dataset`/`--scenario` it
  trains on every processed scenario. Only the RQ1 runner restricts it to the
  study matrix.
- **`--dry-run` in RQ2** prints commands and exits without producing tables;
  use `--summarize-only` to rebuild tables from existing results.
- **RQ1 `--skip`** still deletes and regenerates the per-seed predictions,
  figures and Wilcoxon files before inference.

---

## Further documentation

| Document | Topic |
|---|---|
| [doc/generate_data.md](doc/generate_data.md) | Dataset normalization, column conventions, Feng2 corridor fix |
| [doc/visibility_regressor.md](doc/visibility_regressor.md) | Visibility regressor, metrics, confusion matrices |
| [doc/visibility_classifier.md](doc/visibility_classifier.md) | Visibility classifier |
| [doc/positioning.md](doc/positioning.md) | Positioning model, variants, CLI |
| [doc/orientation_regressor.md](doc/orientation_regressor.md) | Orientation target and metrics (auxiliary, not used in the paper) |
| [doc/run_experiments_rq1.md](doc/run_experiments_rq1.md) | RQ1 runner, experiment matrix, figure index |
| [tex/README.md](tex/README.md) | Generated LaTeX tables |
| [data/raw/uvindoorloc/README.md](data/raw/uvindoorloc/README.md) | Original UVIndoorLoc documentation |
| [data/raw/feng1/README.md](data/raw/feng1/README.md) | Original Feng1 documentation |
| [data/raw/feng2/README.md](data/raw/feng2/README.md) | Original Feng2 documentation |

---

## License

The code and documentation of this repository are released under the
[MIT License](LICENSE). The datasets in [data/](data/) are not covered by it:
they remain under their original licenses, listed below.

---

## Dataset licenses and attribution

The raw datasets are redistributed here unchanged. All three are published by
their authors on Zenodo under the Creative Commons Attribution 4.0
International license (CC BY 4.0):

| Dataset | Zenodo record | Reference |
|---|---|---|
| UVIndoorLoc-RTT&RSSI | [10.5281/zenodo.20051265](https://doi.org/10.5281/zenodo.20051265) | M. Matey-Sanz et al., "UVIndoorLoc-RTT&RSSI: A New Multi-Scenario Dataset for Wi-Fi Fine Time Measurements Indoor Localization Problems", 2026. |
| Feng1 | [10.5281/zenodo.11558192](https://doi.org/10.5281/zenodo.11558192) | X. Feng, K. A. Nguyen, Z. Luo, "WiFi round-trip time (RTT) fingerprinting: An analysis of the properties and the performance in non-line-of-sight environments", *Journal of Location Based Services*, 17(4):307–339, 2023. |
| Feng2 | [10.5281/zenodo.11558792](https://doi.org/10.5281/zenodo.11558792) | X. Feng, K. A. Nguyen, Z. Luo, "A Wi-Fi RSS-RTT indoor positioning model based on dynamic model switching algorithm", *IEEE Journal of Indoor and Seamless Positioning and Navigation*, 2:151–165, 2024. |

The Feng files in this repository come from the authors' GitHub repositories
(`Fx386483710/WiFi-RTT-RSS-dataset` and `Fx386483710/WiFi-dataset`); each
folder keeps the original README, and Feng2 also its
[LICENSE](data/raw/feng2/LICENSE) file (MIT). If you use these datasets, please
cite the original authors.

---

## Citation

If you use this code, please cite:

> G. Lombardi, A. Martínez-Martínez, P. Barsocchi, F. Furfari, A. Crivello,
> M. Matey-Sanz, A. Pérez-Navarro, J. Torres-Sospedra, R. Montoliu,
> "Exploiting Propagation Visibility to Improve Wi-Fi RTT/RSSI Indoor
> Fingerprinting", manuscript submitted for publication, 2026.

```bibtex
@unpublished{lombardi2026visibility,
  title  = {Exploiting Propagation Visibility to Improve {Wi-Fi} {RTT/RSSI} Indoor Fingerprinting},
  author = {Lombardi, Giuseppe and Mart{\'\i}nez-Mart{\'\i}nez, Alex and Barsocchi, Paolo and
            Furfari, Francesco and Crivello, Antonino and Matey-Sanz, Miguel and
            P{\'e}rez-Navarro, Antoni and Torres-Sospedra, Joaqu{\'\i}n and Montoliu, Ra{\'u}l},
  note   = {Manuscript submitted for publication},
  year   = {2026}
}
```
