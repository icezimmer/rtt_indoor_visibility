# Generated LaTeX tables

Every table in this folder is written by a script of the repository from the
ten-seed experiments (seeds in [../seeds.csv](../seeds.csv)). Do not edit them
by hand: re-running the script overwrites them.

| File | Content | Written by |
|---|---|---|
| `feng_oracle_visibility_results.tex` | RQ1, Feng: 2D positioning error without and with ground-truth visibility | `run_experiments_rq1.py` |
| `uvindoorloc_oracle_visibility_results.tex` | RQ1, UVIndoorLoc: 3D positioning error of the combined-device XYZ models, three visibility encodings | `run_experiments_rq1.py` |
| `rq1_error_distribution_results.tex` | RQ1: median, RMSE and 95th-percentile error without and with visibility | `plot_seed_cdfs.py` |
| `rq2_visibility_classification_comparison.tex` | RQ2: accuracy and weighted F1, classifier vs. discretized regressor | `run_experiments_rq2.py` |
| `rq2_visibility_continuous_comparison.tex` | RQ2: MAE and RMSE, classifier expected value vs. regressor | `run_experiments_rq2.py` |
| `rq2_visibility_classifier_results.tex` | RQ2: classifier only | `run_experiments_rq2.py` |
| `rq2_visibility_regressor_discretized_results.tex` | RQ2: discretized regressor only | `run_experiments_rq2.py` |
| `rq2_visibility_regressor_results.tex` | RQ2: continuous regressor only (MAE, RMSE) | `run_experiments_rq2.py` |
| `rq3_feng_estimated_visibility_results.tex` | RQ3, Feng: 2D positioning error with oracle and estimated visibility | `run_experiments_rq3.py` |
| `rq3_uvindoorloc_estimated_visibility_results.tex` | RQ3, UVIndoorLoc: 3D positioning error with oracle and estimated visibility | `run_experiments_rq3.py` |

Regenerate all of them from the repository root with:

```bash
python3 run_experiments.py
```

which runs, in this order (RQ3 needs the outputs of the first three steps,
`plot_seed_cdfs.py` those of RQ1 and RQ3):

```bash
python3 run_experiments_rq2.py
python3 run_experiments_rq1.py
python3 run_experiments_estimate_training.py
python3 run_experiments_rq3.py
python3 plot_seed_cdfs.py
```

The tables use `booktabs` (`\toprule`, `\midrule`, `\bottomrule`) and
`graphicx` (`\resizebox`). The captions of
`rq2_visibility_classification_comparison.tex` and
`rq2_visibility_regressor_discretized_results.tex` reference
`Section~\ref{sec:visibility_regressor}`, which must be defined by the
including document.

See the [main README](../README.md#experiment-runners) for the notation
(bold, check marks, `Δe`, `I_rel`).
