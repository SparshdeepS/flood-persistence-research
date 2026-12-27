"""Experiment A: all models on identical events. Training CV plus 2025 validation."""
import time

import common as c
import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed


def best_threshold(y, p):
    """Balanced-accuracy threshold chosen on training out-of-fold predictions only."""
    ts = np.unique(p)
    ba = [((p >= t)[y == 1].mean() + (p < t)[y == 0].mean()) / 2 for t in ts]
    return float(ts[int(np.argmax(ba))])


def job(name, variant, params, X, P, y, tr, va, folds, seeds):
    start = time.time()
    p_va = c.predict_named(name, X.iloc[tr], y[tr], X.iloc[va], params, seeds, P.iloc[tr], P.iloc[va])
    seconds = time.time() - start
    oof = np.concatenate([c.predict_named(name, X.iloc[tr[a]], y[tr[a]], X.iloc[tr[b]], params, seeds,
                                          P.iloc[tr[a]], P.iloc[tr[b]]) for a, b in folds])
    return name, variant, p_va, oof, seconds


def summarize(result, yv, y_oof, refs, subsets, draws):
    """Metrics, storm-bootstrap intervals, and paired differences from each reference model."""
    name, variant, p, oof, sec = result
    th = best_threshold(y_oof, oof)
    table, diffs = [], []
    for subset, m in subsets.items():
        row = dict(model=name, variant=variant, subset=subset, fit_seconds=round(sec, 2), **c.all_metrics(yv[m], p[m]))
        t = c.all_metrics(yv[m], p[m], th)
        row.update({f"cvthr_{k}": t[k] for k in ("threshold", "accuracy", "balanced_accuracy", "precision", "recall",
                                                 "f1", "tn", "fp", "fn", "tp")})
        for metric, f in c.FAST.items():
            def stat(i, q):
                i = i[m[i]]
                return f(yv[i], q[i])
            row[f"{metric}_lo"], row[f"{metric}_hi"] = c.boot(lambda i: stat(i, p), draws["storm"])
            for ref, q in refs.items():
                if ref == name:
                    continue
                d = dict(model=name, variant=variant, reference=ref, subset=subset, metric=metric,
                         difference=f(yv[m], p[m]) - f(yv[m], q[m]))
                for k, dr in draws.items():
                    d[f"{k}_lo"], d[f"{k}_hi"] = c.boot(lambda i: stat(i, p) - stat(i, q), dr)
                diffs.append(d)
        table.append(row)
    return table, diffs, dict(model=name, variant=variant, **c.all_metrics(y_oof, oof, th))


def main():
    cfg = c.load_config()
    meta, X = c.pilot_dataset(cfg)
    P, y, seeds = c.pilot_frame(meta), meta.y.to_numpy(), cfg["model_seeds"]
    tr, va = (np.flatnonzero(meta.split == s) for s in ("train", "validation"))
    folds = c.chronological_folds(meta.iloc[tr].reset_index(drop=True), cfg["tuning"]["folds"])
    y_oof = np.concatenate([y[tr[b]] for _, b in folds])
    tuned = c.tuned_params()
    jobs = [(n, "fixed", None) for n in ("constant", "depth_only", "pilot_early")]
    jobs += [(n, "default", None) for n in c.TUNABLE] + [(n, "tuned", tuned[n]) for n in c.TUNABLE]
    out = Parallel(n_jobs=8)(delayed(job)(n, v, q, X, P, y, tr, va, folds, seeds) for n, v, q in jobs)

    V = meta.iloc[va].reset_index(drop=True)
    yv, seen = V.y.to_numpy(), V.sensor_in_train.to_numpy()
    draws = {k: c.cluster_draws(V[g], cfg["bootstrap_reps"], cfg["seed"])
             for k, g in (("storm", "storm_id"), ("sensor", "sensor_id"))}
    refs = {n: p for n, _, p, *_ in out if n in ("depth_only", "pilot_early")}
    subsets = {"all": np.ones(len(V), bool), "seen": seen, "unseen": ~seen}
    preds = V[["event_no", "sensor_id", "start", "storm_id", "sensor_in_train", "y"]].copy()
    table, diffs, cv = [], [], []
    summaries = Parallel(n_jobs=8)(delayed(summarize)(o, yv, y_oof, refs, subsets, draws) for o in out)
    for (name, variant, p, *_), (rows, dif, cvrow) in zip(out, summaries):
        table += rows
        diffs += dif
        cv.append(cvrow)
        preds[f"{name}_{variant}"] = p
        if name in c.TUNABLE:
            c.MODELS.mkdir(exist_ok=True)
            joblib.dump(dict(models=c.fit_models(name, X.iloc[tr][c.PRIMARY], y[tr], tuned[name] if variant == "tuned"
                                                 else None, seeds), features=c.PRIMARY, trained_on="2020-2024"),
                        c.MODELS / f"{name}_{variant}.joblib", compress=3)
    c.save(pd.DataFrame(table), "model_comparison.csv")
    c.save(pd.DataFrame(diffs), "paired_differences.csv")
    c.save(pd.DataFrame(cv), "training_cv.csv")
    c.save(preds, "validation_predictions.csv")


if __name__ == "__main__":
    main()
