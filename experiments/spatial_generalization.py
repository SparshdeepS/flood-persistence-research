"""Experiment D: seen versus unseen sensors, and what the seen advantage is made of."""
import common as c
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from src.evaluation import within_group_auc

MODELS = ["depth_only", "pilot_early", "logistic", "random_forest", "xgboost"]


def predict(m, X, P, y, a, b, params, seeds):
    return c.predict_named(m, X.iloc[a], y[a], X.iloc[b], params, seeds, P.iloc[a], P.iloc[b])


def main():
    cfg = c.load_config()
    meta, X = c.pilot_dataset(cfg)
    P, y, tuned, seeds = c.pilot_frame(meta), meta.y.to_numpy(), c.tuned_params(), cfg["model_seeds"]
    tr, va = (np.flatnonzero(meta.split == s) for s in ("train", "validation"))
    V = meta.iloc[va].reset_index(drop=True)
    yv, seen, sid = V.y.to_numpy(), V.sensor_in_train.to_numpy(), V.sensor_id.to_numpy()
    draws = c.cluster_draws(V.storm_id, cfg["bootstrap_reps"], cfg["seed"])
    sdraws = c.cluster_draws(V.sensor_id, cfg["bootstrap_reps"], cfg["seed"])
    pred = dict(zip(MODELS, Parallel(n_jobs=3)(delayed(predict)(m, X, P, y, tr, va, tuned.get(m), seeds) for m in MODELS)))

    # Site-history baseline: smoothed training rate of each sensor, no water data at all.
    g = meta.iloc[tr].groupby("sensor_id").y.agg(["sum", "size"])
    prior, k = y[tr].mean(), 5
    rate = ((g["sum"] + k * prior) / (g["size"] + k))
    pred["site_history"] = V.sensor_id.map(rate).fillna(prior).to_numpy()

    rows = []
    for m, p in pred.items():
        for name, s in (("all", np.ones(len(V), bool)), ("seen", seen), ("unseen", ~seen)):
            w, pairs = within_group_auc(yv[s], p[s], sid[s])
            lo, hi = c.boot(lambda i: c.auc(yv[i[s[i]]], p[i[s[i]]]), draws)
            rows.append(dict(model=m, subset=name, n=int(s.sum()), n_sensors=len(set(sid[s])), rate=yv[s].mean(),
                             mean_prediction=p[s].mean(), roc_auc=c.auc(yv[s], p[s]), lo=lo, hi=hi,
                             within_sensor_auc=w, within_pairs=pairs, brier=c.brier(yv[s], p[s])))
        gap = lambda i: c.auc(yv[i[~seen[i]]], p[i[~seen[i]]]) - c.auc(yv[i[seen[i]]], p[i[seen[i]]])  # noqa: E731
        r = dict(model=m, subset="unseen_minus_seen", roc_auc=gap(np.arange(len(V))))
        r["lo"], r["hi"] = c.boot(gap, draws)
        r["sensor_lo"], r["sensor_hi"] = c.boot(gap, sdraws)
        rows.append(r)
    c.save(pd.DataFrame(rows), "spatial_generalization.csv")

    # Controlled test: same seen-sensor 2025 events, with and without that sensor's own training events.
    sensors = np.array(sorted(set(sid[seen])))
    fold = dict(zip(np.random.default_rng(cfg["seed"]).permutation(sensors), np.arange(len(sensors)) % 10))
    f = np.array([fold.get(s, -1) for s in sid])
    train_sid = meta.sensor_id.to_numpy()[tr]

    def held(m, q):
        a = tr[[fold.get(s, -1) != q for s in train_sid]]
        return m, q, predict(m, X, P, y, a, va[f == q], tuned.get(m), seeds)
    hold = {m: np.full(len(V), np.nan) for m in MODELS}
    for m, q, p in Parallel(n_jobs=3)(delayed(held)(m, q) for m in MODELS for q in range(10)):
        hold[m][f == q] = p
    rows = []
    for m in MODELS:
        d = lambda i: c.auc(yv[i[seen[i]]], pred[m][i[seen[i]]]) - c.auc(yv[i[seen[i]]], hold[m][i[seen[i]]])  # noqa: E731
        lo, hi = c.boot(d, draws)
        rows.append(dict(model=m, n=int(seen.sum()), auc_sensor_included=c.auc(yv[seen], pred[m][seen]),
                         auc_sensor_held_out=c.auc(yv[seen], hold[m][seen]), gain=d(np.arange(len(V))), lo=lo, hi=hi,
                         brier_included=c.brier(yv[seen], pred[m][seen]), brier_held_out=c.brier(yv[seen], hold[m][seen])))
    c.save(pd.DataFrame(rows), "sensor_holdout_test.csv")

    # How much a few sensors drive the result
    rows = []
    for s, n in V.sensor_id.value_counts().head(8).items():
        k = sid != s
        rows.append(dict(sensor_removed=s, n_removed=n, removed_rate=yv[~k].mean(), seen=bool(seen[~k][0]),
                         **{f"{m}_auc": c.auc(yv[k], pred[m][k]) for m in MODELS}))
    c.save(pd.DataFrame(rows), "sensor_influence.csv")


if __name__ == "__main__":
    main()
