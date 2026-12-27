from catboost import CatBoostClassifier

from src.preprocessing import tree_pipeline


def build(seed=0, **params):
    return tree_pipeline(CatBoostClassifier(**{"iterations": 200, "random_seed": seed, "thread_count": 1,
                                               "verbose": False, "allow_writing_files": False, **params}))


def suggest(trial):
    return {"iterations": trial.suggest_int("iterations", 30, 300, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "depth": trial.suggest_int("depth", 1, 6),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 100, log=True)}
