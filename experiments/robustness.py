"""Experiment E: models trained on clean data, evaluated on corrupted 2025 sequences."""
import common as c
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from src.feature_engineering import compute_features

MODELS = ["depth_only", "logistic", "random_forest", "xgboost"]
CONDITIONS = ([("clean", 0)] + [("noise_sd_in", s) for s in (0.05, 0.1, 0.25, 0.5)]
              + [("drop_probability", p) for p in (0.1, 0.25, 0.5)] + [("time_jitter_sd_s", s) for s in (5, 15, 30)]
              + [("missing_last_readings", k) for k in (1, 2)] + [("first_and_last_only", 1)])


def corrupt(t, d, kind, v, rng):
    if kind == "noise_sd_in":
        return t, np.maximum(0.01, d + rng.normal(0, v, len(d)))
    if kind == "drop_probability":           # at least one reading is always kept
        k = rng.random(len(t)) >= v
        k[rng.integers(len(t))] |= not k.any()
        return t[k], d[k]
    if kind == "time_jitter_sd_s":           # recorded clock error, order preserved, never beyond minute 5
        s = np.sort(np.clip(t + rng.normal(0, v, len(t)), 1, 300))
        for i in range(len(s) - 2, -1, -1):
            s[i] = min(s[i], s[i + 1] - 1)
        return s, d
    if kind == "missing_last_readings":
        return t[:-v], d[:-v]
    if kind == "first_and_last_only":
        return t[[0, -1]], d[[0, -1]]
    return t, d


def evaluate(kind, v, rep, seed, meta, models, y, clean):
    rng = np.random.default_rng([seed, rep, CONDITIONS.index((kind, v))])
    X = pd.DataFrame([compute_features(*corrupt(t, d, kind, v, rng)) for t, d in zip(meta.t, meta.d)])
    out = []
    for m, (fits, cols) in models.items():
        p = c.predict_mean(fits, X[cols])
        out.append(dict(condition=kind, level=v, rep=rep, model=m, roc_auc=c.auc(y, p), brier=c.brier(y, p),
                        mean_abs_change=np.abs(p - clean[m]).mean() if clean else 0.0))
    return out


def main(reps=20):
    cfg = c.load_config()
    meta, X = c.pilot_dataset(cfg)
    tr, va = (meta.split == s for s in ("train", "validation"))
    ytr, V, tuned = meta.y[tr].to_numpy(), meta[va], c.tuned_params()
    models = {"depth_only": (c.fit_models("logistic", X.loc[tr, ["depth_last"]], ytr), ["depth_last"])}
    models.update({m: (c.fit_models(m, X.loc[tr, c.PRIMARY], ytr, tuned[m], cfg["model_seeds"]), c.PRIMARY)
                   for m in MODELS[1:]})
    clean = {m: c.predict_mean(f, X.loc[va, cols]) for m, (f, cols) in models.items()}
    random = ("noise_sd_in", "drop_probability", "time_jitter_sd_s")
    out = Parallel(n_jobs=4)(delayed(evaluate)(k, v, r, cfg["seed"], V, models, V.y.to_numpy(), clean)
                             for k, v in CONDITIONS for r in range(reps if k in random else 1))
    raw = pd.DataFrame([x for o in out for x in o])
    s = raw.groupby(["condition", "level", "model"], sort=False).agg(
        roc_auc=("roc_auc", "mean"), roc_auc_sd=("roc_auc", "std"), brier=("brier", "mean"), brier_sd=("brier", "std"),
        mean_abs_change=("mean_abs_change", "mean"), reps=("rep", "size")).reset_index()
    c.save(s, "robustness.csv")


if __name__ == "__main__":
    main()
