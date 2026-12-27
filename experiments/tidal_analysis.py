"""Experiment G: is performance driven by tidal flooding, and does water data add to the tidal flag?

Inputs compared: water readings only, + tidal flag, tide and rain at onset
(coauthor's ctx_ columns, known at onset), and all of them with site history.
Also trains specialists on one sensor type. Hyperparameters are not retuned.
Intervals: storm bootstrap (coauthor's) and two-way storm x sensor bootstrap.
"""
import common as c
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from src.data_loader import add_context
from src.evaluation import add_references, calibration, twoway_draws
from src.site_history import causal_history

REFS = ["ref_train_rate", "ref_tidal_flag", "ref_sensor_history"]


def references(meta, tr, va):
    t = meta.rename(columns={"y": "target"})
    return add_references(t.iloc[tr], t.iloc[va])[REFS].reset_index(drop=True)


def pair_shares(y, p, g):
    """Split the overall AUC into within-tidal, within-non-tidal and between-type pairs."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    win = (p[pos][:, None] > p[neg]) + 0.5 * (p[pos][:, None] == p[neg])
    a, b = g[pos][:, None], g[neg]
    return [dict(pairs=k, share=m.mean(), auc=win[m].mean()) for k, m in
            (("within tidal", (a == 1) & (b == 1)), ("within non-tidal", (a == 0) & (b == 0)), ("between types", a != b))]


def summarize(name, p, refs, own, y, strata, storm, two):
    rows = []
    for s, m in strata.items():
        ok = m & np.isfinite(p)
        if ok.sum() < m.sum():
            continue                                    # specialist outside its own sensor type
        slope, icpt = calibration(y[m], p[m])
        r = dict(model=name, stratum=s, n=int(m.sum()), rate=y[m].mean(), mean_prediction=p[m].mean(),
                 roc_auc=c.auc(y[m], p[m]), pr_auc=c.FAST["pr_auc"](y[m], p[m]), brier=c.brier(y[m], p[m]),
                 cal_slope=slope, cal_intercept=icpt)
        comps = {"flag": refs["ref_tidal_flag"].to_numpy(), "history": refs["ref_sensor_history"].to_numpy()}
        if own is not None:
            comps["water"] = own
        for metric, f in (("roc_auc", c.auc), ("brier", c.brier)):
            for tag, dr in (("storm", storm), ("twoway", two)):
                idx = [i[m[i]] for i in dr]
                r[f"{metric}_{tag}_lo"], r[f"{metric}_{tag}_hi"] = c.boot(lambda i: f(y[i], p[i]), idx)
                for k, q in comps.items():
                    r[f"{metric}_minus_{k}"] = f(y[m], p[m]) - f(y[m], q[m])
                    r[f"{metric}_minus_{k}_{tag}_lo"], r[f"{metric}_minus_{k}_{tag}_hi"] = c.boot(
                        lambda i: f(y[i], p[i]) - f(y[i], q[i]), idx)
        rows.append(r)
    return rows


def main():
    cfg = c.load_config()
    meta, X = c.pilot_dataset(cfg)
    y, tuned, seeds = meta.y.to_numpy(), c.tuned_params(), cfg["model_seeds"]
    tr, va = (np.flatnonzero(meta.split == s) for s in ("train", "validation"))
    P, flag, ctx, hist = c.pilot_frame(meta), meta[["tidal_sensor"]].astype(float), add_context(cfg, meta), causal_history(meta)
    W = X[c.PRIMARY]
    j = lambda *f: pd.concat(f, axis=1)  # noqa: E731
    raw = {"log": False}
    specs = {"depth_only": ("logistic", X[["depth_last"]], None, tr), "pilot_early": ("logistic", P, raw, tr),
             "depth_flag": ("logistic", j(X[["depth_last"]], flag), None, tr),
             "pilot_early_flag": ("logistic", j(P, flag), raw, tr)}
    for m in ("logistic", "random_forest", "xgboost"):
        for k, F in {"water": W, "water_flag": j(W, flag), "context": ctx, "context_flag": j(ctx, flag),
                     "water_context": j(W, ctx), "water_flag_context": j(W, flag, ctx),
                     "water_flag_history": j(W, flag, hist)}.items():
            specs[f"{m}_{k}"] = (m, F, tuned[m], tr)
    for m in ("lightgbm", "catboost"):                  # matched pair only
        specs[f"{m}_water"], specs[f"{m}_water_flag"] = (m, W, tuned[m], tr), (m, j(W, flag), tuned[m], tr)
    tidal = meta.tidal_sensor.to_numpy() == 1
    for t, sel in (("tidal", tidal), ("nontidal", ~tidal)):
        a = tr[sel[tr]]
        specs[f"depth_only_train_{t}"] = ("logistic", X[["depth_last"]], None, a)
        specs[f"pilot_early_train_{t}"] = ("logistic", P, raw, a)
        for m in ("logistic", "random_forest", "xgboost"):
            specs[f"{m}_water_train_{t}"] = (m, W, tuned[m], a)

    out = Parallel(n_jobs=8)(delayed(c.fit_predict)(m, F.iloc[a], y[a], F.iloc[va], q, seeds) for m, F, q, a in specs.values())
    pred = dict(zip(specs, out))
    tv = tidal[va]
    for k in pred:
        if "_train_" in k:
            pred[k] = np.where(tv if k.endswith("_tidal") else ~tv, pred[k], np.nan)
    V, refs, yv = meta.iloc[va].reset_index(drop=True), references(meta, tr, va), y[va]
    seen = V.sensor_in_train.to_numpy()
    strata = {"all": np.ones(len(V), bool), "tidal": tv, "non-tidal": ~tv, "seen": seen, "unseen": ~seen,
              "non-tidal unseen": ~tv & ~seen}
    storm = c.cluster_draws(V.storm_id, cfg["bootstrap_reps"], cfg["seed"])
    two = twoway_draws(V.storm_id, V.sensor_id, cfg["bootstrap_reps"], cfg["seed"])
    every = {**{r: refs[r].to_numpy() for r in REFS}, **pred}

    def own(k):
        base = k.split("_water_")[0] + "_water" if "_water_" in k else {"depth_flag": "depth_only", "pilot_early_flag": "pilot_early"}.get(k)
        return pred.get(base) if base else None
    rows = Parallel(n_jobs=8)(delayed(summarize)(k, p, refs, own(k), yv, strata, storm, two) for k, p in every.items())
    c.save(pd.DataFrame([r for x in rows for r in x]), "tidal_analysis.csv")
    c.save(pd.DataFrame([dict(model=k, **r) for k, p in every.items() if np.isfinite(p).all()
                         for r in pair_shares(yv, p, tv.astype(int))]), "tidal_auc_decomposition.csv")
    c.save(pd.concat([V[["event_no"]], refs, pd.DataFrame(pred)], axis=1), "predictions_2025_tidal.csv")

    # Training-only comparison, so that model choice need not rest on 2025.
    M = meta.iloc[tr].reset_index(drop=True)
    folds = c.chronological_folds(M, cfg["tuning"]["folds"])
    yo = np.concatenate([y[tr[b]] for _, b in folds])
    to = np.concatenate([tidal[tr[b]] for _, b in folds])
    full = {k: v for k, v in specs.items() if "_train_" not in k}
    flat = Parallel(n_jobs=8)(delayed(c.fit_predict)(m, F.iloc[tr[a]], y[tr[a]], F.iloc[tr[b]], q, seeds)
                              for m, F, q, _ in full.values() for a, b in folds)
    oof = {k: np.concatenate(flat[i * len(folds):(i + 1) * len(folds)]) for i, k in enumerate(full)}
    refs_cv = [references(meta, tr[a], tr[b]) for a, b in folds]
    oof.update({r: np.concatenate([x[r].to_numpy() for x in refs_cv]) for r in REFS})
    so, eo = (np.concatenate([M[g].to_numpy()[b] for _, b in folds]) for g in ("storm_id", "sensor_id"))
    cv2 = twoway_draws(so, eo, cfg["bootstrap_reps"], cfg["seed"])
    rf = oof["random_forest_water_flag"]
    rows = []
    for ref in ("ref_tidal_flag", "ref_sensor_history", "random_forest_water"):
        for g, m in (("all", to | True), ("tidal", to), ("non-tidal", ~to)):
            for name, h in (("roc_auc", c.auc), ("brier", c.brier)):
                d = lambda i: h(yo[i], rf[i]) - h(yo[i], oof[ref][i])  # noqa: E731
                lo, hi = c.boot(d, [i[m[i]] for i in cv2])
                rows.append(dict(model="random_forest_water_flag", versus=ref, stratum=g, metric=name, n=int(m.sum()),
                                 difference=d(np.flatnonzero(m)), twoway_lo=lo, twoway_hi=hi))
    c.save(pd.DataFrame(rows), "tidal_training_cv_paired.csv")
    c.save(pd.DataFrame([dict(model=k, cv_log_loss=c.all_metrics(yo, p)["log_loss"], cv_brier=c.brier(yo, p), cv_roc_auc=c.auc(yo, p),
                              cv_auc_tidal=c.auc(yo[to], p[to]), cv_auc_nontidal=c.auc(yo[~to], p[~to]), n_nontidal=int((~to).sum()))
                         for k, p in oof.items()]).sort_values("cv_log_loss"), "tidal_training_cv.csv")

    # Does the non-tidal result depend on one storm or one sensor?
    keys = ["random_forest_water_flag", "xgboost_water_flag", "random_forest_water_train_nontidal", "xgboost_water_train_nontidal",
            "logistic_water_train_nontidal", "pilot_early_train_nontidal"]
    rows = []
    for unit in ("storm_id", "sensor_id"):
        for u, n in V.loc[~tv, unit].value_counts().head(5).items():
            k = ~tv & (V[unit] != u).to_numpy()
            rows.append(dict(removed=f"{unit} {u}", first_date=str(V.start[V[unit] == u].min())[:10], n_removed=n, n_left=int(k.sum()),
                             **{m: c.auc(yv[k], pred[m][k]) for m in keys}))
    c.save(pd.DataFrame(rows), "nontidal_influence.csv")


if __name__ == "__main__":
    main()
