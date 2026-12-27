# Research log

All results train on 2020-2024 and evaluate on 2025, and are **exploratory**. 2026 has not been scored. Methods are in METHODOLOGY.md. Sections 3-9 use the final split (688 training events) and storm intervals; sections 10-12 use two-way storm and sensor intervals.

## Answers so far

| Question | Current answer |
|---|---|
| 1. Do dynamics beat depth alone? | Mixed. Better probabilities, but no clear ranking gain over "shallower lasts longer". More importantly, **both pilot models lose to the tidal flag**, which uses no water data |
| 2. Minimum useful window? | No clear minimum below 15 min. 15 min is clearly better than 5 |
| 3. Which features matter? | Sensor type first. Among water features, recent rise rate and depth level. Acceleration adds nothing measurable |
| 4. Does it generalize to new sensors? | Water-only models are badly miscalibrated there. Adding the tidal flag fixes most of that |
| 5. Do complex models win? | Slightly among water-only models. Once the flag is included, Random Forest uses it better than logistic regression |
| 6. Is performance driven by tidal floods? | Largely by telling tidal from non-tidal sites apart |
| 7. Where do the first five minutes help? | The best evidence is at **non-tidal** sensors, but it rests on few storms |

## 0. Merge with the coauthor's branch (2026-12-26)

| Item | Ours before | Coauthor | Resolution |
|---|---|---|---|
| Training events | 687 | 688 | 688; pilot kept as an option |
| Unseen-sensor events in 2025 | 158 | 157 | 157, same cause |
| Storm groups | 12 h between starts | 6 h with no active flood | Coauthor's (240 training, 141 validation) |
| Site-history prior | Overall rate | Rate of the sensor's tidal class | Coauthor's, which is stronger |
| Tuning folds | Forward in time, training only | Random groups including 2025 | Ours |
| Metric code | Own copy | `pipeline/evaluate.py` | Coauthor's, imported |
| Tidal flag at prediction time | - | "Fixed and safe" | Used, with a caveat (METHODOLOGY.md) |

Event IDs, labels, eligibility, reading counts, last depths and both pilot models' scores agree. Our earlier site-history follow-up is replaced by his reference forecast; its conclusion is revised in section 10.

### Paper draft check (2026-12-26)

Merged the coauthor's draft and checked `paper/sections/methods.tex` against code and results. All counts and percentages were correct. Corrected: the tidal flag was called known before any flood; tuning folds; the 2026 exposure statement; how station rainfall is combined; the interval description; and the blanket claim that nothing after 300 s is used, which is untrue of the 10 and 15 min window experiments. Added predictors, models, tuning and sensitivity analyses. `paper/draft.pdf` predates these edits and must be rebuilt.

### Final tuning round (2026-12-26)

Plan pushed first (`docs/TUNING_PLAN.md`), then 400 trials on 2020-2024 folds only. No 2025 score was computed. The existing Random Forest with water + tidal_sensor kept first place (log loss 0.4181; retuned Random Forest 0.4185, XGBoost 0.4216, tidal_only 0.4552). **Retuning brought no improvement to the best model.** The proposal is unchanged and not frozen. Details: `docs/MODEL_DOCUMENTATION.md`, section 5b.

## Final 2026 result (run once, 2026-12-26, after freeze commit `6ba34ce`)

**The main claim was not supported.** At non-tidal sensors the frozen model's AUC was 0.498 [0.363, 0.638] on 684 floods. The criterion was a lower limit above 0.5. The 2025 result (0.663) did not hold up.

| Agreed measure (two-way 95% interval) | 2026 | Reading |
|---|---|---|
| **Primary: AUC, non-tidal** | **0.498 [0.363, 0.638]** | Not supported |
| Brier minus tidal flag, non-tidal | +0.014 [-0.017, 0.048] | No improvement shown |
| AUC minus tidal flag, all 1,526 floods | +0.029 [-0.015, 0.081] | Not established (0.736 against 0.707) |
| Brier minus tidal flag, all | -0.002 [-0.021, 0.016] | No difference shown |

The interval is wide, so this shows no evidence of skill; it does not prove that none exists.

**Exploratory, not a replacement for the main claim.** Within tidal sensors the model's AUC was 0.630 [0.512, 0.745] on 842 floods; it was 0.560 [0.390, 0.709] in 2025. Within non-tidal sensors no model's interval excluded 0.5. The tidal flag alone reached AUC 0.707, close to its 0.695 in 2025. At a 0.5 threshold the model was 66.5% accurate and the flag 71.0%.

**Checks.** Rebuilding the model with the coauthor's separate feature code gave the same 1,526 forecasts (largest difference 1e-16). Event counts and outcomes match the splits. Files: `results/final_2026.json`, `results/final_2026_predictions.csv`.

**Restarted floods joined (sensitivity analysis, `pipeline/verify_2026.py`).** Joining changes 12 eligible outcomes. Non-tidal AUC is 0.492 [0.357, 0.633] with restarts kept as events and 0.502 [0.365, 0.644] with the 50 restarts removed. The conclusion does not change. All values are in `results/independent_check_2026.csv`.

## 1. Pilot reproduction (2026-12-26)

`reproduce.py` returned every published figure and matched all 1,204 saved scores within 1e-9. The new pipeline independently rebuilds the same events, labels and both models' scores (tolerance 1e-5, tested).

## 2. Data audit

- 3,829 events, 325 sensors, 495,163 readings; zip and CSV agree. No duplicate events, no null or negative depths, no length mismatches.
- One profile has non-increasing timestamps. 60 profiles do not start at t = 0. 13 events overlap the previous event at the same sensor. For the coauthor to review.
- `onset_time_mins` has an impossible maximum (1.68 million minutes). It is not used.
- Sampling is mostly every 60-64 s, but about 5% of gaps exceed 2 minutes. Sampling changed from about 63 s to 60 s between training and 2025.
- Eligibility removes 44% of active training floods and 24% in 2025, and not at random. See sections 11 and 12.
- **Base-rate shift:** 79.6% of training events last over 65 min, 73.6% of 2025 events at seen sensors, 40.8% at unseen sensors.
- **Zero depth inside events:** 32% of eligible training events and 35% of 2025 events touch zero before their recorded end. Ending the flood at the first zero would flip 1.6% and 4.1% of labels.
- Only 140 training events are short floods, spread over 62 sensors. One sensor supplies 150 of 688 training events.
- The catalogue contains verified floods with a retrospectively assigned onset. A live system would also face false alarms and onset delay.

## 3. Experiment A: models (2025, n = 517)

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Constant | 0.500 | 0.636 | 0.257 |
| Depth-only LR | 0.545 [0.492, 0.614] | 0.658 | 0.249 |
| Pilot early-history LR | 0.619 [0.533, 0.661] | 0.689 | 0.235 |
| Multivariate LR, tuned | 0.599 [0.516, 0.642] | 0.670 | 0.241 |
| Random Forest, tuned | 0.643 [0.587, 0.689] | 0.731 | 0.226 |
| XGBoost, tuned | 0.631 [0.577, 0.670] | 0.713 | 0.228 |
| LightGBM, tuned | 0.635 [0.584, 0.677] | 0.724 | 0.228 |
| CatBoost, tuned | 0.615 [0.561, 0.658] | 0.712 | 0.231 |

- XGBoost minus depth-only LR: ROC-AUC +0.086 [0.006, 0.133], Brier -0.022 [-0.035, -0.003].
- Random Forest minus the pilot model: ROC-AUC +0.024 [-0.021, 0.089], Brier -0.009 [-0.016, -0.002].
- Untuned XGBoost and LightGBM overfit: Brier 0.303 each, worse than the constant model.
- Accuracy is uninformative: always answering "yes" gets 63.6%, and the tuned models get 64-66%. Balanced accuracy at 0.5 is 0.51-0.54.

## 4. Is the depth baseline fair? (added after seeing A)

| Model | Training CV, mean fold ROC-AUC | 2025 ROC-AUC | 2025 Brier |
|---|---|---|---|
| Rank by shallower depth, no training | 0.395 | 0.649 | - |
| Depth-only LR, C = 1 (pilot) | 0.408 | 0.545 | 0.249 |
| Depth-only LR, tuned | 0.395 | 0.649 | 0.257 |
| Depth-only Random Forest, tuned | 0.616 | 0.543 | 0.244 |
| Depth-only XGBoost, tuned | 0.620 | 0.542 | 0.246 |
| All-feature Random Forest, tuned | 0.682 | 0.643 | 0.226 |
| All-feature XGBoost, tuned | 0.677 | 0.631 | 0.228 |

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

XGBoost change from 5 min: 1 min -0.114 [-0.180, -0.002]; 3 min -0.027 [-0.077, 0.029]; 10 min +0.038 [-0.019, 0.122]; 15 min +0.155 [0.108, 0.226]. The interval for tree models at 5 min includes 0.5 on this cohort. Results for the "another 60 minutes" endpoint are in the CSV.

## 6. Experiment C: ablation

- Random Forest: depth 0.544, + velocity 0.645, + acceleration 0.622, all features 0.643. Two velocity features capture the whole gain.
- XGBoost: depth 0.560, + velocity 0.562, all 0.631. It needs the wider set.
- The step from depth to depth + velocity is consistent in training CV (Random Forest 0.548 to 0.633; XGBoost 0.532 to 0.594).
- Removing any single group changes ROC-AUC by less than 0.02: the groups are redundant.
- Sampling features alone score 0.55-0.57 with trees. Device metadata carries some signal, which supports excluding it.

## 7. Experiment D: seen and unseen sensors

- The pilot's surprise (0.621 unseen, 0.554 seen on the final split) is not statistically clear: difference +0.067 [-0.058, 0.267]. Trees show the reverse sign, also unclear.
- Unseen sensors have only about 90 within-sensor positive-negative pairs, so most of their score compares different sites.
- **Calibration fails at new sites.** Random Forest predicts 67% on average where 41% occur; XGBoost 68%. Brier is about 0.31 against 0.19 at seen sensors.
- Controlled test on the same 360 events: having a sensor's own events in training adds 0.021 ROC-AUC [0.006, 0.038] for Random Forest and 0.011 [-0.006, 0.027] for XGBoost. Memorizing sites is a small part of performance.

## 8. Experiment E: robustness (trained clean, tested corrupted)

- Trees tolerate depth noise: Random Forest 0.643 to 0.617 at SD 0.5 in. Multivariate LR falls from 0.599 to 0.548 at SD 0.1 in.
- Losing readings hurts more: Random Forest 0.602 at 25% loss, 0.549 at 50%.
- The latest readings matter most: without the last one 0.570, without the last two 0.531.
- Clock jitter up to 30 s SD has little effect.

## 9. Experiment F: explainability

- SHAP ranks last velocity first in both tree models (35% and 24% of total). Higher velocity pushes toward persistence; higher mean depth pushes away.
- Permutation on 2025 disagrees: shuffling last velocity costs Random Forest 0.015 and XGBoost under 0.012, while mean depth costs 0.038 in both. The models rely on velocity, but that reliance did not pay off in 2025, consistent with the drift in section 4.
- Features are strongly correlated. Shuffling the ten-feature depth and rise cluster together costs about 0.14.
- These are associations, not causes.

## 10. Experiment G: tidal and non-tidal sensors

Only 91 of 688 training floods (35 of them long) are at non-tidal sensors, against 166 of 517 in 2025. Long floods: 86% tidal and 38% non-tidal in training; 77% and 36% in 2025.

ROC-AUC on 2025 with two-way intervals, and Brier score:

| Forecast | All | Tidal (351) | Non-tidal (166) |
|---|---|---|---|
| Tidal flag only | 0.695 [0.57, 0.78], 0.200 | 0.5 by construction, 0.186 | 0.5 by construction, 0.230 |
| Site history | 0.750 [0.61, 0.83], 0.196 | 0.643 [0.44, 0.79], 0.181 | 0.543 [0.37, 0.64], 0.227 |
| Depth-only LR | 0.545 [0.44, 0.66], 0.249 | 0.607 [0.46, 0.74], 0.176 | 0.417 [0.25, 0.61], 0.403 |
| Pilot early history | 0.619 [0.49, 0.71], 0.235 | 0.534 [0.38, 0.68], 0.179 | 0.597 [0.46, 0.81], 0.353 |
| RF, water only | 0.643 [0.53, 0.74], 0.226 | 0.619 [0.47, 0.76], 0.173 | 0.514 [0.40, 0.77], 0.339 |
| RF, water + flag | 0.733 [0.60, 0.83], 0.191 | 0.560 [0.39, 0.71], 0.180 | 0.663 [0.52, 0.89], 0.214 |
| RF, trained on that type only | - | 0.597 [0.42, 0.73], 0.179 | 0.667 [0.53, 0.89], 0.220 |
| XGBoost, tide + rain + flag, **no water** | 0.775 [0.65, 0.86], 0.201 | 0.684 [0.56, 0.81], 0.173 | 0.639 [0.47, 0.83], 0.262 |

- **The coauthor's finding is confirmed.** The flag alone beats both pilot models and every water-only model on overall point estimates. With two-way intervals the pilot's deficit is -0.076 [-0.181, 0.035]; his storm-only interval excluded zero.
- **Yes, tidal structure drives the headline score.** 54% of all positive-negative pairs compare a tidal with a non-tidal flood. The water-only Random Forest gets 0.683 on those and 0.514 within non-tidal sensors.
- **Water-only models give non-tidal sites tidal-looking probabilities:** Random Forest predicts 67% on average where 36% occur, and is worse than the flag on Brier (+0.109 [0.003, 0.231]).
- **Does water data add to the flag overall? Not established.** RF water + flag minus the flag: ROC-AUC +0.038 [-0.021, 0.110], Brier -0.009 [-0.027, 0.006]. In training CV, Brier -0.011 [-0.029, 0.003].
- **At non-tidal sensors there is a promising signal.** RF water + flag 0.663 [0.52, 0.89]; two specialists 0.67. Not all models agree: XGBoost water + flag is 0.606 [0.47, 0.82], and logistic regression with the flag 0.530. The Brier gain over the flag is not clear (-0.016 [-0.055, 0.007]).
- **That signal is fragile in one respect.** One storm (30 October 2025) supplies 82 of the 166 events. Removing it raises Random Forest to 0.761, and removing any of the five busiest sensors leaves 0.64-0.66, so it is not created by one storm or site, but the effective sample is small. Training CV has only 64 non-tidal events: 0.577.
- **Tide and rain at onset are strong inputs.** With the flag and no water readings, XGBoost has the best overall ROC-AUC (0.775; +0.080 [0.030, 0.147] over the flag), though not a better Brier score. Adding water features to them does not raise it (0.765).
- About 30 forecasts were compared in several strata without adjustment. Treat single intervals that exclude zero as leads, not proof.
- The training CV ROC-AUC gain over the flag (+0.151) should not be quoted. The flag's forecast moves with each fold's base rate, which lowers its pooled ROC-AUC. Use the Brier difference.

**Matched pairs completed later.** LightGBM and CatBoost were added with the flag, without retuning. In training CV log loss CatBoost gives 0.423 and LightGBM 0.433, both behind Random Forest (0.418), so the proposed model did not change. Within every one of the five full-feature pairs, adding the flag lowered training log loss.

## 11. Experiment H: minimum readings and coverage

| Rule (last reading at 235 s or later) | Training coverage | 2025 coverage | RF + flag, same 517 events | RF + flag, all 681 active floods |
|---|---|---|---|---|
| 3 readings (pilot) | 56% | 76% | 0.733, Brier 0.191 | 0.747, Brier 0.183 |
| 2 readings | 61% | 81% | 0.732, Brier 0.189 | 0.744, Brier 0.182 |
| 1 reading | 65% | 84% | 0.735, Brier 0.189 | 0.743, Brier 0.183 |

- Dropping the freshness condition as well reaches 88% coverage with one reading (75% in training), again with nearly unchanged scores (0.734 and 0.742).
- **Conclusions do not depend on the 3-reading rule.** A looser rule gains coverage at almost no cost.
- That is partly because the added events are carried by the flag. On the 53 floods added by the 1-reading rule, water-only Random Forest scores 0.522 [0.18, 0.78] and the flag 0.664. We have no evidence that one or two readings carry useful signal by themselves.
- On all 681 active floods the flag alone scores 0.72, Brier 0.190, so the overall gain from water data stays small.

## 12. Experiment I: who is excluded, and why

- **Coverage rises every year:** 14% in 2021, 43%, 50%, 66%, and 76% in 2025. Sensor reporting changed, so training and evaluation differ in data quality as well as in floods.
- **One sensor explains most of the training loss.** Beach 84 St (Q-beach-84-st-0me680, tidal, reports about every 3 minutes) accounts for 322 of 538 excluded training floods. Only 7% of its floods qualify, and 95% last over 65 minutes. Without it, training coverage is 76%, the same as 2025, and persistence is 80% included against 82% excluded.
- Excluded floods persist more: 90% against 80% in training, 70% against 64% in 2025. The gap shrinks as we hold more fixed:

| Excluded minus included | Training | 2025 |
|---|---|---|
| Raw | +0.101 [-0.043, 0.216] | +0.059 [-0.119, 0.211] |
| Same sensor type | +0.075 [-0.018, 0.161] | +0.052 [-0.099, 0.178] |
| Same sensor | +0.027 [-0.070, 0.111] | +0.001 [-0.159, 0.137] |

- So the selection is mostly about **which sensors** report often enough. The intervals are wide and do not rule out remaining bias.
- Reasons in training: 283 no reading, 98 one, 101 two, 28 last reading too early, 28 zero depth. In 2025: 42, 29, 45, 8 and 40.
- Consequence: results describe floods at sensors that report about once a minute.

## Mistakes and failed attempts

- The first window experiment allowed only 5% extra time. Sensors on a 64 s cycle fell just outside the 3-minute limit, cutting training events to 397. The allowance is now 7% and the matched cohort grew from 664 to 940 events. The first results were discarded.
- We first reported that site history beats all models without noticing how much of it was tidal type. With the coauthor's flag, the simpler explanation is mostly sensor type.
- LightGBM and XGBoost could not load without Homebrew's OpenMP; `scripts/setup_env.sh` links scikit-learn's copy inside the virtual environment.
- NumPy 2.0.2 prints false overflow warnings in matrix products on this Mac. Outputs are checked to be finite and match the pilot.

## Limitations

- 2025 was used by the pilot and for every comparison here, so its results are optimistic to an unknown degree. The baseline check and site history were added after seeing results.
- The tidal flag has no documented assignment date, so its availability before 2025 is not proven.
- Non-tidal results rest on 91 training floods and on 36 storms in 2025, one of which is half the sample.
- 44% of active training floods and 24% in 2025 are excluded, mostly by sensor reporting rate.
- Hyperparameters were not retuned for the tidal inputs.
- Few negative events and a few dominant sensors make all intervals wide.
- Bootstrap intervals do not include training-sample or tuning variability.

## Suggested next steps

1. State the unknown assignment date of `tidally_influenced` as a limitation (FloodNet was not contacted).
2. Agree the freeze decisions in METHODOLOGY.md, including one primary claim.
3. Run `final_evaluation.py` once. The coauthor's table lists 1,526 eligible 2026 floods, many at unseen sensors, so the non-tidal question can be tested with far more data.

## Reproduce

    sh scripts/setup_env.sh
    sh scripts/run_all.sh

To check individual forecasts with the coauthor's evaluator:

    python pipeline/evaluate.py results/predictions_2025_main.csv

| File in `results/` | Contents |
|---|---|
| predictions_2025_main.csv | tidal_only and 7 matched pairs with and without tidal_sensor, one row per 2025 event |
| predictions_2025_all_models.csv | Every 5-minute model that covers all events |
| predictions_2025_specialists.csv | Models trained on one sensor type, blank for the other |
| predictions_2025_retuned.csv | The ten models of the final tuning round. Preliminary, not scored by us |
| cv_folds.csv | Exact fold of every training event |
| predictions_2025_ablation.csv | Feature-set variants (`model__feature_set`) |
| predictions_2025_windows.csv | Observation windows, long format |
| predictions_2025_eligibility.csv | Minimum-reading rules, long format |
| shared_evaluation/ | Output of the coauthor's evaluator on the main file |
