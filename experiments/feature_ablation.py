"""Experiment C: which feature groups add information? 2025 validation and training CV."""
import common as c
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

G = c.GROUPS
SETS = {
    "depth": G["level"],
    "depth+velocity": G["level"] + G["velocity"],
    "depth+velocity+acceleration": G["level"] + G["velocity"] + G["acceleration"],
    "depth+statistics": G["level"] + G["statistics"],
    "depth+dynamics": G["level"] + G["dynamics"],
    "all": c.PRIMARY,
    "all+sampling": c.ALL_WITH_SAMPLING,
    "sampling_only": G["sampling"],
    "all_but_depth_magnitude": [f for f in c.PRIMARY if f not in
                                ("depth_last", "depth_first", "depth_mean", "depth_max", "depth_min", "depth_area")],
}
SETS.update({f"all-{g}": [f for f in c.PRIMARY if f not in G[g]] for g in G if g != "sampling"})


def job(model, label, cols, X, y, tr, va, folds, params, seeds, draws, base):
    p = c.fit_predict(model, X.iloc[tr][cols], y[tr], X.iloc[va][cols], params, seeds)
    oof = np.concatenate([c.fit_predict(model, X.iloc[tr[a]][cols], y[tr[a]], X.iloc[tr[b]][cols], params, seeds)
                          for a, b in folds])
    yo, yv = np.concatenate([y[tr[b]] for _, b in folds]), y[va]
    row = dict(model=model, feature_set=label, n_features=len(cols), cv_roc_auc=c.auc(yo, oof), cv_brier=c.brier(yo, oof),
               roc_auc=c.auc(yv, p), brier=c.brier(yv, p), pr_auc=c.FAST["pr_auc"](yv, p))
    row["roc_auc_lo"], row["roc_auc_hi"] = c.boot(lambda i: c.auc(yv[i], p[i]), draws)
    row["auc_minus_depth_lr"] = c.auc(yv, p) - c.auc(yv, base)
    row["diff_lo"], row["diff_hi"] = c.boot(lambda i: c.auc(yv[i], p[i]) - c.auc(yv[i], base[i]), draws)
    return row, (f"{model}__{label}", p)


def main():
    cfg = c.load_config()
    meta, X = c.pilot_dataset(cfg)
    y, tuned = meta.y.to_numpy(), c.tuned_params()
    tr, va = (np.flatnonzero(meta.split == s) for s in ("train", "validation"))
    folds = c.chronological_folds(meta.iloc[tr].reset_index(drop=True), cfg["tuning"]["folds"])
    draws = c.cluster_draws(meta.storm_id.iloc[va], cfg["bootstrap_reps"], cfg["seed"])
    base = c.predict_named("depth_only", X.iloc[tr], y[tr], X.iloc[va])
    out = Parallel(n_jobs=4)(delayed(job)(m, k, v, X, y, tr, va, folds, tuned[m], cfg["model_seeds"], draws, base)
                              for m in ("logistic", "random_forest", "xgboost") for k, v in SETS.items())
    c.save(pd.DataFrame([r for r, _ in out]), "feature_ablation.csv")
    c.save(pd.DataFrame({"event_no": meta.event_no.iloc[va].to_numpy(), **dict(p for _, p in out)}), "predictions_2025_ablation.csv")


if __name__ == "__main__":
    main()
