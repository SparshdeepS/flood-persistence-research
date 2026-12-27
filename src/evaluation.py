"""Metrics and cluster-bootstrap uncertainty.

AUC, Brier score, calibration, reference forecasts and the storm bootstrap come
from the coauthor's pipeline/evaluate.py so there is one definition of each.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, log_loss, precision_score, recall_score)


sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[1] / "pipeline"),
                            str(Path(__file__).resolve().parents[1])) if p not in sys.path]
import evaluate as shared  # noqa: E402

add_references, calibration = shared.add_references, shared.calibration


def auc(y, p):
    return shared.auc(np.asarray(y), np.asarray(p))


def brier(y, p):
    return shared.brier(np.asarray(y), np.asarray(p))


FAST = {"roc_auc": auc, "pr_auc": average_precision_score, "brier": brier}


def all_metrics(y, p, threshold=0.5):
    """PR-AUC treats persistence (y=1) as positive; pr_auc_short treats short floods as positive."""
    y, p = np.asarray(y), np.asarray(p)
    h = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, h, labels=[0, 1]).ravel()
    return dict(n=len(y), prevalence=y.mean(), roc_auc=auc(y, p), pr_auc=average_precision_score(y, p),
                pr_auc_short=average_precision_score(1 - y, 1 - p), brier=brier(y, p),
                log_loss=log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]), threshold=threshold,
                accuracy=accuracy_score(y, h), balanced_accuracy=balanced_accuracy_score(y, h),
                precision=precision_score(y, h, zero_division=0), recall=recall_score(y, h, zero_division=0),
                f1=f1_score(y, h, zero_division=0), tn=tn, fp=fp, fn=fn, tp=tp)


def cluster_draws(groups, reps, seed):
    """Row indices for bootstrap samples that resample whole clusters (storms or sensors)."""
    return list(shared.cluster_draws(np.asarray(groups), reps, seed))


def twoway_draws(storms, sensors, reps, seed):
    """Resample storms and sensors independently; an event's count is the product of the two.

    Allows for repeated sensors and shared storms at the same time (pigeonhole
    bootstrap). It is conservative, so intervals are wider than for storms alone.
    """
    _, a = np.unique(np.asarray(storms), return_inverse=True)
    _, b = np.unique(np.asarray(sensors), return_inverse=True)
    rng, rows = np.random.default_rng(seed), np.arange(len(a))
    out = []
    for _ in range(reps):
        wa = np.bincount(rng.integers(a.max() + 1, size=a.max() + 1), minlength=a.max() + 1)
        wb = np.bincount(rng.integers(b.max() + 1, size=b.max() + 1), minlength=b.max() + 1)
        out.append(np.repeat(rows, wa[a] * wb[b]))
    return out


def ci(values):
    v = np.asarray(values, float)
    return tuple(np.nanpercentile(v, [2.5, 97.5]))


def boot(stat, draws):
    """95% percentile interval of stat(index_array)."""
    return ci([stat(i) for i in draws])


def within_group_auc(y, p, g):
    """AUC over positive-negative pairs from the same group. Also returns the number of pairs."""
    y, p, g = map(np.asarray, (y, p, g))
    num = pairs = 0
    for k in np.unique(g):
        a, b = p[(g == k) & (y == 1)], p[(g == k) & (y == 0)]
        if len(a) and len(b):
            num += np.sum((a[:, None] > b) + 0.5 * (a[:, None] == b))
            pairs += len(a) * len(b)
    return (num / pairs if pairs else np.nan), pairs
