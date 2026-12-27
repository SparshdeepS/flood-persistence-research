# Final tuning round: plan

Written and pushed before the round was run. The Git history shows the order. Results go in a separate section of `docs/MODEL_DOCUMENTATION.md`; this file is not edited afterward.

**Why.** The current settings were tuned on water-only inputs and the older pilot split. The water + tidal models borrow them. This round tunes each version on its own inputs, using the coauthor's storm groups.

| Item | Decision |
|---|---|
| Data | The 688 eligible training events, 2020-2024. No 2025 or 2026 outcome is used |
| Folds | `cv_fold` in `results/cv_folds.csv`: four forward-in-time folds, no storm crossing a fold |
| Models | Logistic regression, Random Forest, XGBoost, LightGBM, CatBoost |
| Inputs | (a) the 21 water features; (b) the same 21 plus `tidal_sensor`. No new features |
| Search spaces | Unchanged from section 3 of `docs/MODEL_DOCUMENTATION.md` |
| Trials | 40 per model and input set, 10 searches in all, TPE sampler, seed 20261226, model seed 0 |
| Objective | Log loss pooled over folds 1-4 |

## Selection rule

1. Rescore each tuned model on the same folds with the average of model seeds 0-4, which is how predictions are made.
2. Candidates for the final model are the five retuned water + tidal models and the current proposal, `random_forest_water_tidal` with its existing settings.
3. The lowest pooled log loss wins. An exact tie keeps the current proposal.
4. Report `tidal_only` on the same folds. If the winner does not beat it, say so.

Water-only models are tuned for the matched comparison and are not candidates.

## After selection

- Fit on all 688 training events and export 2025 probabilities to `results/predictions_2025_retuned.csv`. The existing prediction files do not change.
- **The 2025 predictions will not be scored as part of this round.** They cannot affect the choice. The coauthor scores them independently.
- This is the last tuning round. The result is a proposal until both authors freeze the method. 2026 stays locked.

## Known limits

- The winning CV score is optimistic, because the same folds choose the settings and measure them. It ranks models; it does not estimate future performance.
- Folds 2 and 4 hold only 4 and 2 non-tidal events, so this round says little about non-tidal sensors.
- The tidal input was itself proposed after seeing 2025 results.
