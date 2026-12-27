"""Preprocessing that is always fitted inside a model pipeline, so only on training rows."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class SignedLog(BaseEstimator, TransformerMixin):
    """sign(x) ln(1 + |x|); also appends the square of log current depth when present.

    With depth_last alone this gives exactly the pilot's depth-only inputs.
    """
    def fit(self, X, y=None):
        self.depth_col_ = list(X.columns).index("depth_last") if "depth_last" in X.columns else None
        return self

    def transform(self, X):
        z = np.asarray(X, float)
        z = np.sign(z) * np.log1p(np.abs(z))
        return z if self.depth_col_ is None else np.c_[z, z[:, self.depth_col_] ** 2]


def linear_pipeline(estimator, log=True):
    steps = [("log", SignedLog())] if log else []
    return Pipeline(steps + [("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                             ("scale", StandardScaler()), ("model", estimator)])


def tree_pipeline(estimator):
    return Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)), ("model", estimator)])


def chronological_folds(meta, n_folds):
    """Forward-chaining folds over training events; a storm never crosses a fold boundary.

    Returns (train_idx, valid_idx) pairs. Block 0 is only ever used for training.
    """
    order = meta.sort_values("start").index.to_numpy()
    storms = meta.loc[order, "storm_id"].to_numpy()
    cuts = [0]
    for k in range(1, n_folds + 1):
        c = round(k * len(order) / (n_folds + 1))
        while c < len(order) and storms[c] == storms[c - 1]:
            c += 1
        cuts.append(c)
    cuts.append(len(order))
    return [(order[:a], order[a:b]) for a, b in zip(cuts[1:-1], cuts[2:]) if b > a]
