# Research log

All results use 2020-2024 for training and 2025 for validation, and are **exploratory**. Brackets are 95% storm-bootstrap intervals. Methods are in METHODOLOGY.md.

## Answers so far

| Question | Current answer |
|---|---|
| 1. Do dynamics beat depth alone? | Mixed. Better probabilities than every depth-only model tested. Better ranking than the pilot baseline, but not better than the simple rule "shallower lasts longer" in 2025 |
| 2. Minimum useful window? | No clear minimum below 15 min. On matched events, 15 min is clearly better than 5; 5 is better than 1 |
| 3. Which features matter? | Recent velocity and depth level. Acceleration adds nothing measurable |
| 4. Does it generalize to new sensors? | Ranking is uncertain and probabilities are far too high |
| 5. Do complex models win? | Only slightly. Tuned trees are very shallow, and their ROC-AUC gain over the 5-feature pilot model is not distinguishable from zero |

## 1. Pilot reproduction (2026-12-26)

`reproduce.py` returned every published figure and matched all 1,204 saved scores within 1e-9. The new pipeline independently rebuilds the same events, labels and both models' scores (tolerance 1e-5, tested).

## 2. Data audit

- 3,829 events, 325 sensors, 495,163 readings; zip and CSV agree. No duplicate events, no null or negative depths, no length mismatches.
- One profile has non-increasing timestamps. 60 profiles do not start at t = 0. 13 events overlap the previous event at the same sensor. For the coauthor to review.
- `onset_time_mins` has an impossible maximum (1.68 million minutes). It is not used.
- Sampling is mostly every 60-64 s, but about 5% of gaps exceed 2 minutes. Sampling changed from about 63 s to 60 s between training and 2025.
- 700 events before 2025-12-29 fail eligibility, 595 of them for having fewer than 3 readings. 86% of those lasted over 65 min, so eligibility is not random.
- **Base-rate shift:** 79.6% of training events last over 65 min, 73.8% of 2025 events at seen sensors, 40.5% at unseen sensors.
- **Zero depth inside events:** 32% of eligible training events and 35% of 2025 events touch zero before their recorded end. Ending the flood at the first zero would flip 1.6% and 4.1% of labels.
- Only 140 training events are short floods, spread over 61 sensors. One sensor supplies 150 of 687 training events.
- The catalogue contains verified floods with a retrospectively assigned onset. A live system would also face false alarms and onset delay.

## 3. Experiment A: models (2025, n = 517)

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Constant | 0.500 | 0.636 | 0.257 |
| Depth-only LR | 0.542 [0.482, 0.612] | 0.649 | 0.249 |
| Pilot early-history LR | 0.619 [0.537, 0.664] | 0.689 | 0.235 |
| Multivariate LR, tuned | 0.599 [0.522, 0.646] | 0.670 | 0.241 |
| Random Forest, tuned | 0.645 [0.592, 0.692] | 0.726 | 0.226 |
| XGBoost, tuned (CV choice) | 0.628 [0.580, 0.673] | 0.718 | 0.228 |
| LightGBM, tuned | 0.635 [0.587, 0.679] | 0.722 | 0.228 |
| CatBoost, tuned | 0.610 [0.558, 0.655] | 0.715 | 0.232 |

- XGBoost minus depth-only LR: ROC-AUC +0.087 [0.019, 0.133], Brier -0.022 [-0.036, -0.004].
- Random Forest minus the pilot model: ROC-AUC +0.026 [-0.023, 0.092], Brier -0.009 [-0.017, -0.003].
- Untuned XGBoost and LightGBM overfit: Brier 0.309 and 0.299, worse than the constant model.
- Accuracy is uninformative: always answering "yes" gets 63.6%, and the tuned models get 64-65%. Balanced accuracy at 0.5 is 0.51-0.53.

## 4. Is the depth baseline fair? (added after seeing A)

| Model | Training CV, mean fold ROC-AUC | 2025 ROC-AUC | 2025 Brier |
|---|---|---|---|
| Rank by shallower depth, no training | 0.388 | 0.649 | - |
| Depth-only LR, C = 1 (pilot) | 0.428 | 0.542 | 0.249 |
| Depth-only LR, tuned | 0.388 | 0.649 | 0.257 |
| Depth-only Random Forest, tuned | 0.630 | 0.541 | 0.244 |
| Depth-only XGBoost, tuned | 0.613 | 0.568 | 0.247 |
| All-feature Random Forest, tuned | 0.681 | 0.645 | 0.226 |
| All-feature XGBoost, tuned | 0.685 | 0.628 | 0.228 |

Depth-only LR changes from 0.53 to 0.65 with the regularization setting. Heavy regularization leaves only "shallower lasts longer", which was wrong more often than right in training folds but works in 2025. The depth relationship is therefore **unstable over time**. Last velocity shifts too: its own ROC-AUC is 0.648 in 2024 and 0.474 in 2025.

What holds up: all-feature trees have better Brier scores than all depth-only models (Random Forest: every interval excludes zero) and are the only models above 0.6 in both periods. The claim "dynamics beat depth" must not rest on 0.619 against 0.542 alone.

## 5. Experiment B: observation window (matched, 409 validation events)

| Window | Depth-only LR | Multivariate LR | Random Forest | XGBoost |
|---|---|---|---|---|
| 1 min | 0.402 | 0.389 | 0.437 | 0.438 |
| 3 min | 0.413 | 0.478 | 0.530 | 0.526 |
| 5 min | 0.377 | 0.473 | 0.566 | 0.552 |
| 10 min | 0.403 | 0.575 | 0.583 | 0.590 |
| 15 min | 0.507 | 0.690 | 0.699 | 0.707 |

XGBoost change from 5 min: 1 min -0.114 [-0.179, -0.006]; 3 min -0.027 [-0.078, 0.023]; 10 min +0.038 [-0.022, 0.122]; 15 min +0.155 [0.102, 0.227]. The interval for tree models at 5 min includes 0.5 on this cohort. Results for the "another 60 minutes" endpoint are in the CSV.

## 6. Experiment C: ablation

- Random Forest: depth 0.545, + velocity 0.646, + acceleration 0.620, all features 0.645. Two velocity features capture the whole gain.
- XGBoost: depth 0.566, + velocity 0.550, all 0.628. It needs the wider set.
- The step from depth to depth + velocity is consistent in training CV (Random Forest 0.562 to 0.646; XGBoost 0.540 to 0.606).
- Removing any single group changes ROC-AUC by less than 0.02: the groups are redundant.
- Sampling features alone score 0.55-0.57 with trees. Device metadata carries some signal, which supports excluding it.

## 7. Experiment D: seen and unseen sensors

- The pilot's surprise (0.626 unseen, 0.550 seen) is not statistically clear: difference +0.076 [-0.051, 0.260]. Trees show the reverse sign, also unclear.
- Unseen sensors have only 90 within-sensor positive-negative pairs, so most of their score compares different sites.
- **Calibration fails at new sites.** Random Forest predicts 67% on average where 40.5% occur; XGBoost 68%. Brier is about 0.31 against 0.19 at seen sensors.
- Controlled test on the same 359 events: having a sensor's own events in training adds 0.035 ROC-AUC [0.012, 0.064] for Random Forest and 0.016 [-0.001, 0.034] for XGBoost. Memorizing sites is a small part of performance.

### Site history (follow-up, post hoc)

At seen sensors, a sensor's past rate of long floods, with **no water data**, gives ROC-AUC 0.695 [0.622, 0.758]. Random Forest on water data gives 0.614. Adding water features to history changes ROC-AUC by -0.009 [-0.042, 0.025] for Random Forest and -0.035 [-0.080, 0.007] for XGBoost. At seen sensors we have no evidence that the first five minutes add to knowing the site. History cannot rank events at new sensors, which is where early dynamics could matter. The "all" history score (about 0.74) partly reflects separating seen from unseen sensors and should not be the headline.

## 8. Experiment E: robustness (trained clean, tested corrupted)

- Trees tolerate depth noise: Random Forest 0.645 to 0.617 at SD 0.5 in. Multivariate LR falls from 0.599 to 0.548 at SD 0.1 in.
- Losing readings hurts more: Random Forest 0.603 at 25% loss, 0.551 at 50%.
- The latest readings matter most: without the last one 0.570, without the last two 0.530.
- Clock jitter up to 30 s SD has little effect.

## 9. Experiment F: explainability

- SHAP ranks last velocity first in both tree models (35% and 24% of total). Higher velocity pushes toward persistence; higher mean depth pushes away.
- Permutation on 2025 disagrees: shuffling last velocity costs Random Forest 0.016 and XGBoost nothing, while mean depth costs 0.043 and 0.031. The models rely on velocity, but that reliance did not pay off in 2025, consistent with the drift in section 4.
- Features are strongly correlated. Shuffling the ten-feature depth and rise cluster together costs 0.13-0.15.
- These are associations, not causes.

## Mistakes and failed attempts

- The first window experiment allowed only 5% extra time. Sensors on a 64 s cycle fell just outside the 3-minute limit, cutting training events to 397. The allowance is now 7% and the matched cohort grew from 664 to 940 events. The first results were discarded.
- LightGBM and XGBoost could not load without Homebrew's OpenMP; `scripts/setup_env.sh` links scikit-learn's copy inside the virtual environment.
- NumPy 2.0.2 prints false overflow warnings in matrix products on this Mac. Outputs are checked to be finite and match the pilot.

## Limitations

- 2025 was used by the pilot and for every comparison here, so its results are optimistic to an unknown degree. The baseline check and site history were added after seeing results.
- Tidal and rain floods are pooled. Tide and rainfall data are not used and may explain both the site effect and the drift; this is a hypothesis, not a finding.
- Few negative events and a few dominant sensors make all intervals wide.
- Bootstrap intervals do not include training-sample or tuning variability.

## Suggested next steps

1. Coauthor: label sites as tidal or rain-driven, then repeat section 7 within each type.
2. Agree the freeze decisions listed in METHODOLOGY.md.
3. Run `final_evaluation.py` on 2026 once.

## Reproduce

    sh scripts/setup_env.sh
    sh scripts/run_all.sh
