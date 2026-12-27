from xgboost import XGBClassifier

from src.preprocessing import tree_pipeline


def build(seed=0, **params):
    return tree_pipeline(XGBClassifier(**{"n_estimators": 100, "tree_method": "hist", "eval_metric": "logloss",
                                          "random_state": seed, "n_jobs": 1, **params}))


def suggest(trial):
    return {"n_estimators": trial.suggest_int("n_estimators", 20, 300, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 1, 6),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 30, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 100, log=True)}
