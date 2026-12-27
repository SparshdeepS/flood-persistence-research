"""Experiment B: how much observation is needed?

Two targets: 'fixed65' = duration > 65 min for every window (same endpoint);
'next60' = event lasts more than W + 60 min (same horizon after prediction).
Two cohorts: 'own' = every event eligible at that window; 'matched' = events
eligible at all windows, so rows differ only in how much history is used.
Windows allow 7% extra time (64, 193, 321, 642 and 963 s) because many sensors
report every 61-64 s; a tighter limit silently removes those devices. The cutoff
is the same for every sensor within a window.
"""
import common as c
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

MODELS = ["depth_only", "logistic", "random_forest", "xgboost"]


def job(W, cohort, target, model, meta, X, reps, seed, seeds, params):
    tr, va = (meta.split == s for s in ("train", "validation"))
    ytr, y = meta.y[tr].to_numpy(), meta.y[va].to_numpy()
    p = c.predict_named(model, X[tr], ytr, X[va], params, seeds)
    base = c.predict_named("depth_only", X[tr], ytr, X[va])
    dr = c.cluster_draws(meta.storm_id[va], reps, seed)
    row = dict(window_min=W, cohort=cohort, target=target, model=model, n_train=int(tr.sum()), n_eval=int(va.sum()),
               train_rate=ytr.mean(), eval_rate=y.mean(), roc_auc=c.auc(y, p), brier=c.brier(y, p),
               pr_auc=c.FAST["pr_auc"](y, p), auc_minus_depth=c.auc(y, p) - c.auc(y, base))
    row["roc_auc_lo"], row["roc_auc_hi"] = c.boot(lambda i: c.auc(y[i], p[i]), dr)
    row["brier_lo"], row["brier_hi"] = c.boot(lambda i: c.brier(y[i], p[i]), dr)
    row["auc_minus_depth_lo"], row["auc_minus_depth_hi"] = c.boot(lambda i: c.auc(y[i], p[i]) - c.auc(y[i], base[i]), dr)
    return row, (W, cohort, target, model, meta.event_no[va].to_numpy(), y, p, meta.storm_id[va].to_numpy())


def main():
    cfg = c.load_config()
    ev, Ws, tuned = c.load_events(cfg), cfg["observation_windows"], c.tuned_params()
    sets = {}
    for W in Ws:
        need = {1: 1, 3: 2}.get(W, 3)
        for target, m in (("fixed65", 65), ("next60", W + 60)):
            sets[W, target] = c.build_dataset(ev, W * 60 * 1.07, need, W * 60 * 0.78, m)
    common_ids = set.intersection(*(set(sets[W, "fixed65"][0].event_no) for W in Ws))
    print("matched events:", len(common_ids))
    jobs = []
    for (W, target), (meta, X) in sets.items():
        for cohort in ("own", "matched"):
            k = meta.event_no.isin(common_ids) if cohort == "matched" else pd.Series(True, meta.index)
            for m in MODELS:
                jobs.append((W, cohort, target, m, meta[k], X[k], cfg["bootstrap_reps"], cfg["seed"], cfg["model_seeds"],
                             tuned.get(m)))
    out = Parallel(n_jobs=4)(delayed(job)(*j) for j in jobs)
    c.save(pd.DataFrame([r for r, _ in out]), "observation_window_results.csv")
    c.save(pd.concat([pd.DataFrame(dict(event_no=ids, y=y, window_min=W, cohort=co, target=t, model=m, prediction=p))
                      for _, (W, co, t, m, ids, y, p, _) in out]), "predictions_2025_windows.csv")
    # Paired change from the 5-minute window on the matched cohort, common endpoint
    P = {(W, m): v for _, (W, co, t, m, *v) in out if co == "matched" and t == "fixed65"}
    rows = []
    for (W, m), (ids, y, p, st) in P.items():
        if W == 5:
            continue
        ids5, y5, p5, _ = P[5, m]
        assert (ids == ids5).all() and (y == y5).all()
        dr = c.cluster_draws(st, cfg["bootstrap_reps"], cfg["seed"])
        lo, hi = c.boot(lambda i: c.auc(y[i], p[i]) - c.auc(y[i], p5[i]), dr)
        rows.append(dict(model=m, window_min=W, auc_minus_5min=c.auc(y, p) - c.auc(y, p5), lo=lo, hi=hi, n=len(y)))
    c.save(pd.DataFrame(rows), "observation_window_paired.csv")


if __name__ == "__main__":
    main()
