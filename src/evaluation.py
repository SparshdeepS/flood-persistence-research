"""Metrics and cluster-bootstrap uncertainty."""
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, log_loss, precision_score, recall_score)


def auc(y, p):
    y = np.asarray(y)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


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
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(inv.max() + 1)]
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[k] for k in rng.integers(len(members), size=len(members))]) for _ in range(reps)]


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
