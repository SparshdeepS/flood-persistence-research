"""Experiment F: SHAP and permutation importance. Associations only, not causes."""
import common as c
import numpy as np
import pandas as pd
import shap
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def main(reps=100):
    cfg = c.load_config()
    meta, X = c.pilot_dataset(cfg)
    tr, va = (meta.split == s for s in ("train", "validation"))
    Xtr, Xva, ytr, y = X.loc[tr, c.PRIMARY], X.loc[va, c.PRIMARY], meta.y[tr].to_numpy(), meta.y[va].to_numpy()
    tuned, rng = c.tuned_params(), np.random.default_rng(cfg["seed"])
    # Correlated features share information, so they are also permuted together (|Spearman| >= 0.8).
    rho = Xtr.corr("spearman").abs().fillna(0).to_numpy().copy()
    np.fill_diagonal(rho, 1)
    cl = fcluster(linkage(squareform(1 - rho, checks=False), "average"), 0.2, "distance")
    groups = {f: [f] for f in c.PRIMARY}
    clusters = {"cluster: " + ", ".join(np.array(c.PRIMARY)[cl == k]): list(np.array(c.PRIMARY)[cl == k]) for k in set(cl)
                if (cl == k).sum() > 1}
    rows = []
    for m in ("logistic", "random_forest", "xgboost"):
        fits = c.fit_models(m, Xtr, ytr, tuned[m], cfg["model_seeds"])
        p0 = c.predict_mean(fits, Xva)
        sv = None
        if m != "logistic":
            vals = []
            for f in fits:
                v = shap.TreeExplainer(f[-1]).shap_values(f[:-1].transform(Xva))
                vals.append(v[..., 1] if np.ndim(v) == 3 else v)
            sv = np.mean(vals, axis=0)
            pd.DataFrame(sv, columns=c.PRIMARY).assign(event_no=meta.event_no[va].to_numpy()).to_csv(
                c.RESULTS / f"shap_values_{m}.csv", index=False, float_format="%.5g")
        for name, cols in {**groups, **clusters}.items():
            da, db = [], []
            for _ in range(reps // len(fits) if m == "random_forest" else reps):
                Z = Xva.copy()
                Z[cols] = Z[cols].to_numpy()[rng.permutation(len(Z))]
                p = c.predict_mean(fits, Z)
                da.append(c.auc(y, p0) - c.auc(y, p))
                db.append(c.brier(y, p) - c.brier(y, p0))
            r = dict(model=m, feature=name, auc_drop=np.mean(da), auc_drop_sd=np.std(da), brier_rise=np.mean(db),
                     brier_rise_sd=np.std(db), mean_abs_shap=np.nan, shap_direction=np.nan)
            if sv is not None:
                j = [c.PRIMARY.index(f) for f in cols]
                r["mean_abs_shap"] = np.abs(sv[:, j].sum(1)).mean()
                if len(j) == 1 and np.ptp(sv[:, j[0]]) > 0:
                    r["shap_direction"] = pd.Series(sv[:, j[0]]).corr(pd.Series(Xva[cols[0]].to_numpy()), "spearman")
            rows.append(r)
    c.save(pd.DataFrame(rows), "feature_importance.csv")


if __name__ == "__main__":
    main()
