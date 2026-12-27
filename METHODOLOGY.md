# Methodology

Status: **not frozen**. All 2025 numbers are exploratory. The 2026 evaluation has not been run.

## Task

At minute 5 of a recorded flood that is still active, estimate the probability that the same recorded event lasts more than 65 minutes (`duration_mins > 65`).

**Eligibility** (unchanged from the pilot): duration over 5 minutes; at least 3 readings with 0 < t <= 300 s; the last at or after 235 s; every retained depth positive. This gives 687 training events (2020-2024) and 517 validation events (2025), 158 of them at 86 sensors with no eligible training event.

Duration is used only to confirm the event is still active and to define the label. Peak depth, onset time, drain time and end time are never read by the feature code. A test corrupts every reading after minute 5 and confirms that no feature changes.

## Splits and leakage controls

| Risk | Control |
|---|---|
| Same event in two splits | Unique event IDs, tested |
| Same storm in two splits | Storm = events separated by network-wide gaps of at most 12 h between starts. No storm crosses train and validation, tested (also true for gaps of 3, 6 and 24 h) |
| Same storm across CV folds | Forward-chaining folds cut only at storm boundaries, tested |
| Preprocessing leakage | Imputer and scaler live inside each model pipeline and are fitted on training rows only |
| Same sensor in both splits | Allowed by design; reported separately as seen and unseen, and tested directly by holding sensors out |
| 2026 outcomes | Rows are dropped on load. `final_evaluation.py` refuses to run until the config is frozen |
| Device shortcuts | Sampling features are excluded from the primary set (see below) |

**Prior exposure to 2026.** Some 2026 examples were inspected during the original exploratory analysis (events 1353 and 1673 are used as illustrations in README.txt). This audit also printed 2026 yearly aggregates before the lock existed: 1,921 events, 287 sensors, median duration 90 min, 59.2% over 65 min across all events, eligible or not. No 2026 predictions or feature-outcome relationships were computed. The paper should disclose both.

## Features

Let (t_i, d_i), i = 1..n, be the readings in the window, with t in minutes since onset and d in inches, and v_i = (d_i - d_{i-1}) / (t_i - t_{i-1}). The t = 0 row is the onset marker and is excluded, as in the pilot. The full list of 25 definitions is `DEFINITIONS` in `src/feature_engineering.py`.

| Group | Features |
|---|---|
| Level | current depth d_n |
| Velocity | least-squares slope; last velocity v_n |
| Acceleration | (v_n - v_{n-1}) / ((t_n - t_{n-2}) / 2) |
| Statistics | first, mean, max, min, SD, coefficient of variation, area under the curve |
| Dynamics | max rise and fall rates, drainage rate, net / last / absolute change, direction changes, trend consistency, drop from peak, time of peak |
| Sampling (excluded from the primary set) | reading count, interval mean and SD, last reading time |

Sampling features describe the device. 78% of training events have 4 readings in the window, while 59% of 2025 events have 5, so a model could learn hardware or era instead of water behaviour. They appear only as an ablation.

Undefined features (for example acceleration with two readings) are missing and imputed with training medians. Logistic regression receives sign(x) ln(1+|x|), plus the square of log current depth, then standardization. With depth alone this is exactly the pilot baseline.

## Models and tuning

Constant, depth-only LR, pilot early-history LR, multivariate LR, Random Forest, XGBoost, LightGBM and CatBoost. Tree predictions average 5 seeds. No class weighting, because probability quality is a primary outcome. No CNN or GRU: 3-5 readings per event and 140 negative training events do not support one.

Tuning: Optuna TPE, 40 trials per model, pooled log loss over 4 forward-chaining folds, training data only. Search spaces are in `src/models/`; chosen values in `configs/tuned_params.json`. Total tuning time was about 30 s on an Apple M5 (10 cores, 24 GB, CPU only).

**Model selection rule:** lowest training CV log loss. This selects **XGBoost** (0.4775; Random Forest 0.4793). Random Forest has the highest 2025 ROC-AUC, but choosing it for that reason would be selecting on the validation set, and the gap is well within noise.

## Uncertainty

95% percentile intervals from 2,000 bootstrap samples of whole storms, conditional on the fitted models. Paired differences use the same resamples; sensor-resampled intervals are also saved. Intervals are not adjusted for multiple comparisons. One storm-chain and a few busy sensors carry much of the data, so percentile intervals can be asymmetric around the estimate.

Threshold metrics are given at 0.5 and at a threshold chosen on training out-of-fold predictions (`cvthr_` columns). PR-AUC treats persistence as positive; `pr_auc_short` treats short floods as positive.

## Observation windows

Windows of 1, 3, 5, 10 and 15 minutes with the same endpoint (duration over 65 min) and, separately, the same horizon (another 60 min). Cutoffs are 64, 193, 321, 642 and 963 s because many sensors report every 61-64 s. Minimum readings are 1, 2, 3, 3, 3 and the last must fall at or after 78% of the nominal window. The matched cohort has the same 940 events (531 training, 409 validation) at every window. It contains only floods that lasted past 16 minutes, so its scores are not comparable with the main table. Hyperparameters are those tuned at 5 minutes.

## Adding the coauthor's files

Set `data.splits_csv` (columns `event_no`, `split`, optional `storm_id`) and, if needed, `data.clean_events_csv` in `configs/experiment_config.yaml`, then run `sh scripts/run_all.sh`. The test that checks agreement with the pilot is expected to fail once the data changes.

## Decisions needed before freezing

1. Final splits and storm definition (coauthor).
2. Whether site history enters the final model or stays a comparison baseline.
3. Whether the primary window stays at 5 minutes.
4. Whether the final model is trained on 2020-2024 or 2020-2025.
