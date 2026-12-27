from lightgbm import LGBMClassifier

from src.preprocessing import tree_pipeline


def build(seed=0, **params):
    pipe = tree_pipeline(LGBMClassifier(**{"n_estimators": 100, "random_state": seed, "n_jobs": 1, "verbose": -1,
                                           "deterministic": True, "force_col_wise": True, **params}))
    return pipe.set_output(transform="pandas")


def suggest(trial):
    return {"n_estimators": trial.suggest_int("n_estimators", 20, 300, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 2, 31, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 80, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0), "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 100, log=True)}
