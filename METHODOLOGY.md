# Methodology

Features, search spaces, folds, seeds and the full disclosure of 2025 use are in `docs/MODEL_DOCUMENTATION.md`. **All further selection uses training folds only (`results/cv_folds.csv`, column `cv_fold`), never 2025 scores.**

Status: **not frozen**. All 2025 numbers are exploratory. The 2026 evaluation has not been run.

## Task

At minute 5 of a recorded flood that is still active, estimate the probability that the same recorded event lasts more than 65 minutes (`duration_mins > 65`).

**Eligibility** (unchanged from the pilot): duration over 5 minutes; at least 3 readings with 0 < t <= 300 s; the last at or after 235 s; every retained depth positive. On the final split this gives 688 training events (2020-2024) and 517 validation events (2025), 157 of them at sensors with no eligible training event.

**Pilot baseline.** The pilot used 687 training events because its date rule stopped at 28 December 2024. The full calendar year adds event 2607 (30 December 2024, a non-tidal Staten Island sensor, target 1). That sensor also has one 2025 event, so unseen-sensor events fall from 158 to 157. The original protocol is kept as `protocol: pilot`, `reproduce.py` still gives the published numbers, and a test checks both.

Duration is used only to confirm the event is still active and to define the label. Peak depth, onset time, drain time and end time are never read by the feature code. A test corrupts every reading after minute 5 and confirms that no feature changes.

## Splits and leakage controls

| Risk | Control |
|---|---|
| Same event in two splits | Unique event IDs, tested |
| Same storm in two splits | Coauthor's storm groups: a group ends after 6 h with no active flood anywhere. No group crosses a split, tested |
| Same storm across CV folds | Forward-chaining folds cut only at storm boundaries, tested |
| Preprocessing leakage | Imputer and scaler live inside each model pipeline and are fitted on training rows only |
| Same sensor in both splits | Allowed by design; reported separately as seen and unseen, and tested directly by holding sensors out |
| 2026 outcomes | Rows are dropped on load. `final_evaluation.py` refuses to run until the config is frozen |
| Device shortcuts | Sampling features are excluded from the primary set (see below) |

**Prior exposure to 2026.** The coauthor's data card separately discloses 2026 persistence rates by sensor type seen before the lock. Those rates (77% tidal, 40% non-tidal) partly reveal how the tidal flag will do on 2026, so that baseline is not fully blind. No forecast has been scored on 2026 by either of us. Some 2026 examples were inspected during the original exploratory analysis (events 1353 and 1673 are used as illustrations in README.txt). This audit also printed 2026 yearly aggregates before the lock existed: 1,921 events, 287 sensors, median duration 90 min, 59.2% over 65 min across all events, eligible or not. No 2026 predictions or feature-outcome relationships were computed. The paper should disclose both.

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

## Is each input available at minute 5?

| Input | Verdict |
|---|---|
| Water features | Yes. Tested by corrupting every later reading |
| `tidal_sensor` (city flag) | **Probably, but not proven.** It is one fixed value per location and describes geography, not an event. However, NYC Open Data defines it as whether levels "being recorded at the sensor" are affected by tides, the metadata table was created on 18 December 2025 and first published in February 2026, and it carries no assignment date. It could have been set or revised after 2025 floods were seen. FloodNet was not contacted; we state this as a limitation |
| `ctx_tide_ft`, `ctx_tide_change_1h_ft`, `ctx_rain_prev3h_in` | Known at onset, using completed hours only. A live system would also face reporting delay and would use preliminary, not verified, tide levels |
| Site history | Yes. Training events see only earlier events that had already ended; 2025 events see training events only |
| `event_cause` (coauthor) | **Never a feature.** It uses tide and rain after minute 5. The loader renames it `posthoc_cause` |

## Models and tuning

Constant, depth-only LR, pilot early-history LR, multivariate LR, Random Forest, XGBoost, LightGBM and CatBoost. Tree predictions average 5 seeds. No class weighting, because probability quality is a primary outcome. No CNN or GRU: 3-5 readings per event and 140 negative training events do not support one.

Tuning: Optuna TPE, 40 trials per model, pooled log loss over 4 forward-chaining folds, training data only. Search spaces are in `src/models/`; chosen values in `configs/tuned_params.json`. That tuning used the pilot split and water inputs only. One final round, with rules pushed in advance (`docs/TUNING_PLAN.md`), retuned every model with and without the tidal flag on the final split. The existing Random Forest with water + flag stayed first, so its settings are unchanged. Total tuning time was about 30 s on an Apple M5 (10 cores, 24 GB, CPU only).

**Model selection rule:** lowest training CV log loss. Among water-only models this gives XGBoost (0.478) and Random Forest (0.479), effectively tied. With tidal inputs allowed it gives **Random Forest on water features plus the tidal flag** (0.418, against 0.455 for the flag alone). That is the candidate for the final test. The tidal inputs were proposed after 2025 results were seen, so the idea is not independent of 2025 even though the ranking is.

## Uncertainty

AUC, Brier score, calibration, reference forecasts and the storm bootstrap come from the coauthor's `pipeline/evaluate.py`. `export_predictions.py` runs that script on our predictions and checks that both sides agree.

- **Storm intervals:** 2,000 resamples of whole storm groups. Used in Experiments A-F.
- **Two-way intervals:** storms and sensors are resampled independently and each event is weighted by the product of its two counts, which allows for shared storms and repeated sensors together. Used in Experiments G-I. They are conservative and noticeably wider.

All are 95% percentile intervals, conditional on the fitted models and not adjusted for multiple comparisons.

Threshold metrics are given at 0.5 and at a threshold chosen on training out-of-fold predictions (`cvthr_` columns). PR-AUC treats persistence as positive; `pr_auc_short` treats short floods as positive.

## Observation windows

Windows of 1, 3, 5, 10 and 15 minutes with the same endpoint (duration over 65 min) and, separately, the same horizon (another 60 min). Cutoffs are 64, 193, 321, 642 and 963 s because many sensors report every 61-64 s. Minimum readings are 1, 2, 3, 3, 3 and the last must fall at or after 78% of the nominal window. The matched cohort has the same 940 events (531 training, 409 validation) at every window. It contains only floods that lasted past 16 minutes, so its scores are not comparable with the main table. Hyperparameters are those tuned at 5 minutes.

## Tidal analysis (Experiment G)

Inputs: water only; water + flag; tide and rain at onset; combinations; and site history. Specialists are trained on one sensor type only. Within a sensor type the flag is constant, so its ROC-AUC is exactly 0.5 and any model above 0.5 is adding information. Overall ROC-AUC is also split into pairs within tidal, within non-tidal and between types.

## Eligibility, coverage and missing data (Experiments H and I)

Rules require 1, 2 or 3 positive readings in (0, 300] s, with or without a last reading at 235 s or later. Coverage is eligible events divided by all events still active at minute 5 (1,226 in training, 681 in 2025). Nothing after 300 s is read and missing early readings are never reconstructed; features that cannot be computed receive training medians. Performance is reported on eligible events, on the same 517 pilot events, on newly added events, and on **all** active events, where ineligible ones receive the training rate of their sensor type.

## Data flow with the coauthor's files

| File | Used for |
|---|---|
| `data/processed/events_audit.csv` | Splits, storm groups, tidal flag |
| `data/processed/events_model.csv` | Context columns; cross-check of eligibility, targets and reading counts |
| `pipeline/evaluate.py` | Metrics, references and storm bootstrap |

His `cv_storm_fold` and `cv_sensor_fold` include 2025 events and are not ordered in time, so tuning stays on our training-only forward-chaining folds.

**2026 lock.** Our loader drops 2026 rows on read. `pipeline/build_dataset.py` computes 2026 targets in memory from the raw file but writes them as blank. `pipeline/evaluate.py --final` and `experiments/final_evaluation.py` both refuse to run until the config is frozen.

## 2026 test (agreed by both authors, not yet frozen)

Written on 26 December 2026, before any 2026 forecast was scored, and agreed as written by both authors. **2026 stays locked until the method is frozen.**

**Main claim.** The first five minutes of water readings carry information about flood persistence at non-tidal sensors, where the tidal flag is constant and cannot rank floods.

| | Test |
|---|---|
| Model | `random_forest_water_tidal`, existing settings, trained on the 688 events of 2020-2024, seeds 0-4 |
| Events | The 684 eligible 2026 floods at non-tidal sensors, 3-reading rule |
| Primary measure | ROC-AUC within those floods |
| Interval | 95% percentile, two-way storm x sensor bootstrap, 2,000 draws, seed 20261226 |
| Supported if | The lower limit is above 0.5 |

**Secondary, reported but not used to decide the main claim:**
1. Brier score minus `tidal_only` at non-tidal sensors, same interval. A good ranking with poor probabilities would show here.
2. AUC and Brier score minus `tidal_only` over all 1,526 eligible 2026 floods.

**Rules.** 2026 is run once. The result is reported whether or not it supports the claim. No model, feature, threshold or event rule changes afterward. Anything else computed on 2026 is labeled exploratory.

**Evidence so far is thin.** Within non-tidal floods the model's AUC is 0.577 on the training folds (64 floods) and 0.663 [0.519, 0.894] on 2025 (166 floods, 82 of them from one storm). The claim was chosen after seeing 2025, so 2025 cannot confirm it. The coauthor has also seen that about 40% of 2026 non-tidal floods persisted; that does not reveal how well the model ranks them.

## Decisions needed before freezing

Settled: the final model (Random Forest, water + tidal flag, existing settings), the primary test above, and training on 2020-2024.

Still open:
1. **Tidal flag.** FloodNet was not contacted. The coauthor proposes to proceed and state the unknown assignment date as a limitation; this needs agreement from both authors. 11 of the 67 tidal sensors have no event in the dataset, so the flag was not derived from recorded floods alone, but its assignment dates are unknown.
2. **Eligibility.** The coauthor favors keeping the 3-reading rule, which the test above uses. Experiment H found that conclusions do not depend on it.

To freeze, both authors confirm, then set `final.methodology_frozen: true` and `final.selected_model: random_forest` in the config.
