"""L2 logistic regression on signed-log, standardized inputs."""
from sklearn.linear_model import LogisticRegression

from src.preprocessing import linear_pipeline


def build(seed=0, log=True, **params):
    return linear_pipeline(LogisticRegression(**{"C": 1.0, "max_iter": 5000, "tol": 1e-8, **params}), log=log)


def suggest(trial):
    return {"C": trial.suggest_float("C", 1e-4, 100, log=True)}
