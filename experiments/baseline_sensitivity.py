"""Is the gain over depth real, or an artefact of an untuned depth baseline?

Depth-only versions of each model get the same Optuna budget and folds as the
full models. Also reports the untrained ranking by -depth and a sweep of C.
"""
import common as c
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from optimize_models import tune


def main():
    cfg = c.load_config()
    meta, X = c.pilot_dataset(cfg)
    y, seeds, full = meta.y.to_numpy(), cfg["model_seeds"], c.tuned_params()
    tr, va = (np.flatnonzero(meta.split == s) for s in ("train", "validation"))
    folds = c.chronological_folds(meta.iloc[tr].reset_index(drop=True), cfg["tuning"]["folds"])
    V = meta.iloc[va]
    yv, seen = V.y.to_numpy(), V.sensor_in_train.to_numpy()
    draws = c.cluster_draws(V.storm_id, cfg["bootstrap_reps"], cfg["seed"])
    D, families = X[["depth_last"]], ["logistic", "random_forest", "xgboost"]
    best = {n: r["params"] for n, r, _ in Parallel(n_jobs=3)(
        delayed(tune)(m, D.iloc[tr].reset_index(drop=True), y[tr], folds, cfg["tuning"]["trials"], cfg["seed"])
        for m in families)}

    def run(m, F, params):
        p = c.fit_predict(m, F.iloc[tr], y[tr], F.iloc[va], params, seeds)
        oof = [c.fit_predict(m, F.iloc[tr[a]], y[tr[a]], F.iloc[tr[b]], params, seeds) for a, b in folds]
        yo = [y[tr[b]] for _, b in folds]
        return p, dict(cv_brier=c.brier(np.concatenate(yo), np.concatenate(oof)),
                       cv_mean_fold_auc=np.mean([c.auc(q, w) for q, w in zip(yo, oof)]), params=str(params))
    F = X[c.PRIMARY]
    specs = ([(f"{m} | depth, tuned", m, D, best[m]) for m in families]
             + [(f"{m} | all features, tuned", m, F, full[m]) for m in families]
             + [(f"logistic | depth, C={C:g}", "logistic", D, {"C": C}) for C in (1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100)])
    res = Parallel(n_jobs=3)(delayed(run)(m, Z, q) for _, m, Z, q in specs)
    preds = {k: r for (k, *_), r in zip(specs, res)}
    d_tr = D.depth_last.to_numpy()[tr]
    preds["untrained ranking by -depth"] = (-D.depth_last.to_numpy()[va], dict(
        cv_mean_fold_auc=np.mean([c.auc(y[tr[b]], -d_tr[b]) for _, b in folds])))
    rf = preds["random_forest | all features, tuned"][0]
    rows = []
    for k, (p, extra) in preds.items():
        r = dict(model=k, roc_auc=c.auc(yv, p), seen_auc=c.auc(yv[seen], p[seen]), unseen_auc=c.auc(yv[~seen], p[~seen]),
                 rf_all_minus_this_auc=c.auc(yv, rf) - c.auc(yv, p), **extra)
        r["roc_auc_lo"], r["roc_auc_hi"] = c.boot(lambda i: c.auc(yv[i], p[i]), draws)
        r["auc_diff_lo"], r["auc_diff_hi"] = c.boot(lambda i: c.auc(yv[i], rf[i]) - c.auc(yv[i], p[i]), draws)
        if "untrained" not in k:
            r["brier"], r["rf_all_minus_this_brier"] = c.brier(yv, p), c.brier(yv, rf) - c.brier(yv, p)
            r["brier_diff_lo"], r["brier_diff_hi"] = c.boot(lambda i: c.brier(yv[i], rf[i]) - c.brier(yv[i], p[i]), draws)
        rows.append(r)
    c.save(pd.DataFrame(rows), "baseline_sensitivity.csv")
    yr = meta.start.dt.year
    c.save(pd.DataFrame([dict(year=k, n=len(g), rate=g.y.mean(), auc_minus_depth=c.auc(g.y, -X.depth_last[g.index]),
                              auc_velocity=c.auc(g.y, X.velocity_last[g.index])) for k, g in meta.groupby(yr)]),
           "univariate_by_year.csv")


if __name__ == "__main__":
    main()
