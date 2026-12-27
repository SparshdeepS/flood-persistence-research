"""Model registry. Each module exposes build(seed, **params) and suggest(trial)."""
import numpy as np

from src.models import catboost_model, lightgbm_model, logistic_regression, random_forest, xgboost_model

TUNABLE = {"logistic": logistic_regression, "random_forest": random_forest, "xgboost": xgboost_model,
           "lightgbm": lightgbm_model, "catboost": catboost_model}
LABELS = {"constant": "Constant", "depth_only": "Depth-only LR", "pilot_early": "Pilot early-history LR",
          "logistic": "Multivariate LR", "random_forest": "Random Forest", "xgboost": "XGBoost",
          "lightgbm": "LightGBM", "catboost": "CatBoost"}


def fit_models(name, X, y, params=None, seeds=(0,)):
    """Fit one model per seed (one only for deterministic logistic regression)."""
    seeds = seeds[:1] if name == "logistic" else seeds
    return [TUNABLE[name].build(s, **(params or {})).fit(X, y) for s in seeds]


def predict_mean(models, X):
    return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)


def fit_predict(name, Xtr, ytr, Xev, params=None, seeds=(0,)):
    return predict_mean(fit_models(name, Xtr, ytr, params, seeds), Xev)
