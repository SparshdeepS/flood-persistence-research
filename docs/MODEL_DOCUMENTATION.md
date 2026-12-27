# Model documentation

For independent verification of the 2025 predictions. Methods and reasons are in `METHODOLOGY.md`; findings are in `RESEARCH_LOG.md`.

## 1. Prediction file

`results/predictions_2025_main.csv`: 517 rows, one per eligible 2025 event, keyed by `event_no`. Every other column is P(recorded duration > 65 min), rounded to 6 significant digits. Outcomes are not included; take `target` from `data/processed/events_model.csv`.

| Column | Water inputs | `tidal_sensor` | Model |
|---|---|---|---|
| `tidal_only` | none | yes | Training persistence rate of the sensor's type. Same as `ref_tidal_flag` in `pipeline/evaluate.py` |
| `depth_only` / `depth_only_tidal` | current depth | no / yes | Logistic regression, C = 1 |
| `pilot_early` / `pilot_early_tidal` | 5 pilot features | no / yes | Logistic regression, C = 1 |
| `logistic_water` / `logistic_water_tidal` | 21 | no / yes | Logistic regression, tuned |
| `random_forest_water` / `random_forest_water_tidal` | 21 | no / yes | Random Forest, tuned |
| `xgboost_water` / `xgboost_water_tidal` | 21 | no / yes | XGBoost, tuned |
| `lightgbm_water` / `lightgbm_water_tidal` | 21 | no / yes | LightGBM, tuned |
| `catboost_water` / `catboost_water_tidal` | 21 | no / yes | CatBoost, tuned |

Within each pair the model, settings, seeds and training events are identical; only `tidal_sensor` is added. Settings were tuned on the water-only version, so the tidal version of each pair is, if anything, disadvantaged.

    python pipeline/evaluate.py results/predictions_2025_main.csv

Other files: `predictions_2025_all_models.csv` (adds untuned models and tide, rain and history variants; there the suffix `_flag` means `_tidal`), `predictions_2025_specialists.csv` (trained on one sensor type, blank for the other), and the ablation, window and eligibility files. Window and eligibility files cover different event sets by design.

## 2. Features

All models were trained on the 688 eligible 2020-2024 events. Readings are those with 0 < t <= 300 s.

**21 water features** (formulas in `src/feature_engineering.py`): `depth_last`, `slope`, `velocity_last`, `acceleration_last`, `depth_first`, `depth_mean`, `depth_max`, `depth_min`, `depth_sd`, `depth_cv`, `depth_area`, `max_rise_rate`, `max_fall_rate`, `drainage_rate`, `net_change`, `last_change`, `abs_change`, `n_direction_changes`, `trend_consistency`, `drop_from_peak`, `peak_time_frac`.

**5 pilot features**, on u = ln(1 + depth): last u, its square, slope per minute, population SD, last change.

**`tidal_sensor`**: 1 or 0. Its availability before 2025 is likely but unconfirmed (see METHODOLOGY.md).

**Preprocessing**, fitted on training rows only: median imputation for all models. Logistic models are also standardized. `depth_only` and `logistic_water` first apply sign(x) ln(1 + |x|) to every input and add the square of log current depth.

**Not used as inputs:** duration, end time, final peak depth, onset or drain time, `event_cause`, sensor ID, number or spacing of readings.

## 3. Tuning

- Optuna 5.0.0, TPE sampler, sampler seed 20261226, 40 trials per model, one model seed (0) during tuning.
- Objective: log loss pooled over validation folds 1-4 (`tuning_fold`), training events only.
- Inputs: 21 water features. The final round (section 5b) later tuned both input sets on the final split.
- Every trial is in `results/tuning_trials.csv`; selected values are in `configs/tuned_params.json`.

| Model | Parameter | Search space | Selected |
|---|---|---|---|
| Logistic | C | 0.0001 to 100, log | 0.013725 |
| Random Forest | max_depth | 2 to 12 | 2 |
| | min_samples_leaf | 1 to 60, log | 14 |
| | max_features | 0.1 to 1.0 | 0.82444 |
| | n_estimators | fixed | 300 |
| XGBoost | n_estimators | 20 to 300, log | 23 |
| | learning_rate | 0.01 to 0.3, log | 0.071353 |
| | max_depth | 1 to 6 | 2 |
| | min_child_weight | 1 to 30, log | 2.2101 |
| | subsample | 0.5 to 1.0 | 0.51420 |
| | colsample_bytree | 0.3 to 1.0 | 0.62720 |
| | reg_lambda | 0.1 to 100, log | 0.10001 |
| LightGBM | n_estimators | 20 to 300, log | 61 |
| | learning_rate | 0.01 to 0.3, log | 0.028923 |
| | num_leaves | 2 to 31, log | 4 |
| | min_child_samples | 5 to 80, log | 16 |
| | subsample (every iteration) | 0.5 to 1.0 | 0.72540 |
| | colsample_bytree | 0.3 to 1.0 | 0.62998 |
| | reg_lambda | 0.1 to 100, log | 0.77976 |
| CatBoost | iterations | 30 to 300, log | 46 |
| | learning_rate | 0.01 to 0.3, log | 0.090693 |
| | depth | 1 to 6 | 4 |
| | l2_leaf_reg | 1 to 100, log | 39.535 |

Unlisted settings are the library defaults or are fixed in `src/models/`. XGBoost's `reg_lambda` and Random Forest's `max_depth` were selected at the edge of their search ranges.

## 4. Cross-validation folds

`results/cv_folds.csv` lists all 688 training events with two columns:

| Column | Used for | Split and storm rule |
|---|---|---|
| `tuning_fold` | The 40-trial tuning above | Pilot split: 687 events, 12 h between flood starts. Blank for event 2607 |
| `cv_fold` | Training-only comparison of variants (`tidal_training_cv.csv`), and **required for any further tuning** | Final split: coauthor's `storm_group` |

Folds go forward in time. Fold 0 is only trained on. To validate on fold k, train on all folds below k.

| `cv_fold` | Events | Short floods | Non-tidal | Storm groups | First start (UTC) | Last start (UTC) |
|---|---|---|---|---|---|---|
| 0 | 139 | 30 | 27 | 72 | 2021-07-25 | 2023-08-30 |
| 1 | 136 | 26 | 22 | 39 | 2023-08-30 | 2024-01-26 |
| 2 | 145 | 14 | 4 | 46 | 2024-01-27 | 2024-04-12 |
| 3 | 130 | 51 | 36 | 50 | 2024-04-13 | 2024-08-23 |
| 4 | 138 | 19 | 2 | 33 | 2024-08-24 | 2024-12-30 |

The two columns differ for 10 events near fold boundaries. In both, no coauthor storm group crosses a fold, and every earlier flood had ended before the next fold began. Folds 2 and 4 contain only 4 and 2 non-tidal events, so training CV says little about non-tidal performance.

## 5. Training-only ranking

Pooled log loss on `cv_fold` 1-4 (lower is better):

| Model | Water only | Water + tidal_sensor |
|---|---|---|
| depth_only | 0.5256 | 0.4545 |
| pilot_early | 0.5131 | 0.4481 |
| logistic | 0.5092 | 0.4676 |
| random_forest | 0.4786 | 0.4181 |
| xgboost | 0.4780 | 0.4329 |
| lightgbm | 0.4825 | 0.4332 |
| catboost | 0.4866 | 0.4231 |
| tidal_only | - | 0.4552 |

The rule is lowest training log loss. Among these matched variants it gives `random_forest_water_tidal`.

The final tuning round below uses the same folds and confirms this choice.

## 5b. Final tuning round

Followed `docs/TUNING_PLAN.md`, which was pushed (commit `1da846f`) before the round ran. Every model was tuned again on `cv_fold`, separately for each input set.

| Model | Water only | Water + tidal_sensor |
|---|---|---|
| Logistic, retuned | 0.5092 | 0.4529 |
| Random Forest, retuned | 0.4781 | 0.4185 |
| XGBoost, retuned | 0.4794 | 0.4216 |
| LightGBM, retuned | 0.4813 | 0.4294 |
| CatBoost, retuned | 0.4852 | 0.4232 |
| Current proposal, existing settings | - | **0.4181** |
| tidal_only | - | 0.4552 |

**Result: the current proposal, `random_forest_water_tidal` with its existing settings, won and is unchanged.** Its predictions are the column of that name in `predictions_2025_main.csv`. The margin over the retuned Random Forest is only 0.0004, and over XGBoost 0.0035, so the top models are practically tied.

It beats `tidal_only` in three of the four folds, but not in fold 3 (0.641 against 0.637). Fold 3 has the most short floods and the most non-tidal events.

- `results/predictions_2025_retuned.csv`: 2025 probabilities from the ten retuned models, with column names ending in `_retuned`. **Preliminary.** They were not scored in this round.
- `results/final_tuning_cv.csv`: scores by fold. `results/tuning_trials_final.csv`: all 400 trials. `configs/tuned_params_final.json`: retuned settings.

## 6. How 2025 has been used

**2025 is not an untouched test set.** Please treat every 2025 score as exploratory.

- The original pilot reported 2025 scores before this work began.
- Every experiment in RESEARCH_LOG.md (A to I) was scored on 2025, often in several subgroups. This covers dozens of forecasts.
- No hyperparameter, seed, threshold or fold was chosen with 2025 outcomes.
- **2025 results did influence which ideas were tried.** The tuned depth baseline, site history, `tidal_sensor`, and tide and rain inputs were all added after 2025 scores were seen.
- The proposed final model ranks first on training folds, but it includes an input that was proposed because of 2025 results. The interest in non-tidal sensors also comes from 2025.

**Rule from now on:** model, feature and hyperparameter choices use `cv_fold` on 2020-2024 only. 2025 is for reporting and for the coauthor's independent analysis. Any new variant must be justified by training CV before it is scored on 2025.

**2026 is locked.** No forecast has been scored on it. Summary rates, including rates by sensor type, were seen earlier (METHODOLOGY.md).

## 7. Reproduce

| Item | Value |
|---|---|
| Model seeds | 0, 1, 2, 3, 4 (tree predictions are averaged; logistic regression is deterministic) |
| Tuning and bootstrap seed | 20261226 (the coauthor's evaluator uses 20261227) |
| Python | 3.9.6, versions pinned in `requirements.txt` |
| Hardware | Apple M5, macOS, CPU, one thread per model |
| Source data | SHA-256 checked by `reproduce.py` and `pipeline/build_dataset.py` |

    sh scripts/setup_env.sh
    sh scripts/run_all.sh

The first command creates the environment. The second rebuilds every result except the 2026 evaluation, then runs all tests. To rebuild only the prediction file, using the environment's `python`:

    python experiments/train_models.py
    python experiments/tidal_analysis.py
    python experiments/export_predictions.py
    python -m pytest tests/test_deliverables.py

The final tuning round follows `docs/TUNING_PLAN.md`: `python experiments/final_tuning.py`. It uses `cv_fold` and writes to separate files. Tiny numerical differences are possible on other hardware.
