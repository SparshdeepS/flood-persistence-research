# Script and output index

Seed 20261226; model seeds 0-4. Interpretation is in RESEARCH_LOG.md.

| Script (`experiments/`) | Results (`results/`) | Figures (`figures/`) |
|---|---|---|
| optimize_models.py | tuning_trials.csv, configs/tuned_params.json | |
| train_models.py | model_comparison.csv, paired_differences.csv, training_cv.csv, validation_predictions.csv, trained_models/ | model_comparison, roc_curves, precision_recall_curves, calibration_curves |
| baseline_sensitivity.py | baseline_sensitivity.csv, univariate_by_year.csv | baseline_stability |
| observation_windows.py | observation_window_results.csv, observation_window_paired.csv | observation_window_comparison |
| feature_ablation.py | feature_ablation.csv | feature_ablation |
| spatial_generalization.py | spatial_generalization.csv, sensor_holdout_test.csv, sensor_influence.csv | spatial_generalization |
| robustness.py | robustness.csv | robustness |
| explainability.py | feature_importance.csv, shap_values_*.csv | feature_importance |
| tidal_analysis.py (G) | tidal_analysis.csv, tidal_auc_decomposition.csv, tidal_training_cv.csv, tidal_training_cv_paired.csv, nontidal_influence.csv, predictions_2025_tidal.csv | tidal_stratification |
| eligibility_sensitivity.py (H) | eligibility_sensitivity.csv, predictions_2025_eligibility.csv | |
| missing_data.py (I) | missing_data_patterns.csv, missing_data_by_sensor.csv, included_vs_excluded.csv, exclusion_persistence_gap.csv | data_coverage |
| final_tuning.py | final_tuning_cv.csv, tuning_trials_final.csv, predictions_2025_retuned.csv, configs/tuned_params_final.json | |
| export_folds.py | cv_folds.csv | |
| export_predictions.py | predictions_2025_main.csv, predictions_2025_all_models.csv, predictions_2025_specialists.csv, shared_evaluation/ | |
| final_evaluation.py | final_2026.json (**not run**) | |
