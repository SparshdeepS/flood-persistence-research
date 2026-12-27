from sklearn.ensemble import RandomForestClassifier

from src.preprocessing import tree_pipeline


def build(seed=0, **params):
    return tree_pipeline(RandomForestClassifier(**{"n_estimators": 300, "random_state": seed, "n_jobs": 1, **params}))


def suggest(trial):
    return {"max_depth": trial.suggest_int("max_depth", 2, 12),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 60, log=True),
            "max_features": trial.suggest_float("max_features", 0.1, 1.0)}
