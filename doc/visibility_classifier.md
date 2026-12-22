# Visibility Classifier

`visibility_classifier.py` trains one multi-output visibility classifier per
`dataset/scenario`. It predicts one categorical visibility value per AP.

Classes are read directly from the processed `nlos1..nlosN` targets:

| Dataset | Value | Class |
|---|---:|---|
| Feng | 0 | LoS |
| Feng | 1 | NLoS |
| UVIndoorLoc | 0 | LoS |
| UVIndoorLoc | 1 | Partial NLoS |
| UVIndoorLoc | 2 | Full NLoS |

## Model

The input features (`d*`, `rssi*`, `std*`, `n*`, `mask*`), scenario exclusions
(`feng2/corridor`, `feng2/lecture_theatre`, `uvindoorloc/s01a`,
`uvindoorloc/s01b`), spatial train/validation split, out-of-fold folds and
masked normalization are imported from `visibility_regressor.py`; see the
[visibility regressor](visibility_regressor.md). The MLP has the same hidden
layers as the regressor:

```text
Input layer
  -> Linear(input_dim, 64)
  -> ReLU
  -> Dropout(p = 0.10)
  -> Linear(64, 64)
  -> ReLU
  -> Linear(64, N_AP * N_classes)
```

The `N_AP * N_classes` logits are reshaped to:

```text
(batch size, number of APs, number of classes)
```

Training uses `CrossEntropyLoss` over every sample/AP pair, `AdamW` (learning
rate `1e-3`, weight decay `1e-4`), mini-batches of `128`, at most `250` epochs,
and early stopping with patience `40` on the validation loss (the best weights
are restored). At inference, a softmax over the classes gives the per-AP class
probabilities and the predicted class is their argmax. No sigmoid or
classification thresholds are used.

The default seed is `32` (`DEFAULT_SEED` of `visibility_regressor.py`). The
paper experiments pass every seed of `seeds.csv` with `--seed` through
`run_experiments_rq2.py` and `run_experiments_estimate_training.py`.

## Commands

Train all scenarios:

```bash
python3 visibility_classifier.py --train
```

Train one scenario:

```bash
python3 visibility_classifier.py --train --dataset uvindoorloc --scenario s01
```

Evaluate its test splits:

```bash
python3 visibility_classifier.py --test --dataset uvindoorloc --scenario s01
```

Write out-of-fold class probabilities for the training rows (used by RQ3; same
grid-cell folds as the [visibility regressor](visibility_regressor.md)):

```bash
python3 visibility_classifier.py --oof --seed 13
```

Training is the default when none of `--train`, `--test`, or `--oof` is given.
The options and their defaults are the same as for the visibility regressor
(`--dataset`, `--scenario`, `--data-dir`, `--val-fraction 0.20`,
`--grid-bins` automatic, `--hidden-dim 64`, `--epochs 250`, `--batch-size 128`,
`--learning-rate 1e-3`, `--oof-folds 5`, `--seed 32`), except that the output
directories default to `out/visibility_classifier`,
`models/visibility_classifier`, and `figures/visibility_classifier`.

## Outputs

| Artifact | Path |
|---|---|
| Models (`model.pt`, `metadata.json`) | `models/visibility_classifier/<dataset>/<scenario>/` |
| Validation metrics | `out/visibility_classifier/metrics.csv` |
| Test predictions and probabilities | `out/visibility_classifier/predictions/<dataset>/<scenario>/<device>/<split>_predictions.csv` |
| Test metrics (one row per test file) | `out/visibility_classifier/test_metrics.csv` |
| Confusion matrices | `out/visibility_classifier/confusion_matrices/<dataset>/<scenario>_confusion.csv` |
| Confusion summary | `out/visibility_classifier/confusion_summary.csv` |
| Confusion figures | `figures/visibility_classifier/confusion_matrices/<dataset>/<scenario>_confusion.png` |
| Out-of-fold training probabilities (`--oof`) | `out/visibility_classifier/oof_predictions/<dataset>/<scenario>/<device>/train_predictions.csv` |
| Out-of-fold metrics (`--oof`) | `out/visibility_classifier/oof_metrics.csv` |

Prediction files contain, per AP `j`, the predicted class index `class<j>`, its
label `label<j>`, one probability column `prob_<j>_<label>` per class (labels
`LoS`, `NLoS` for Feng; `LoS`, `Partial_NLoS`, `Full_NLoS` for UVIndoorLoc),
and, when the CSV has targets, `target<j>`, `target_label<j>`, and `correct<j>`.
`positioning.py` reads the `prob_*` columns for its `visibility_probabilities`
variant.

The reported metrics include accuracy, per-class precision/recall/F1, macro
precision/recall/F1 and weighted F1. Metrics aggregate all sample/AP pairs;
macro and weighted averages include only the classes present in the ground
truth (support `> 0`), as in the visibility regressor.

This page reports no numeric results. The paper results are the 10-seed tables
`tex/rq2_visibility_classifier_results.tex`,
`tex/rq2_visibility_classification_comparison.tex`, and
`tex/rq2_visibility_continuous_comparison.tex`, produced by
`run_experiments_rq2.py`.
