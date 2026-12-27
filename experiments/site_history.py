"""Follow-up to Experiment D (added after seeing 2025 results, so exploratory).

Does early water behaviour add to knowing the site's past record? History for a
training event uses only events at that sensor that ended before it started.
For 2025 events it is frozen at the end of training. Rates are shrunk toward the
overall rate with weight K, so unseen sensors receive that overall rate.
"""
import common as c
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

K = 5


def history(meta, ends):
    tr = meta[meta.split == "train"]
    te, prior_all = ends[tr.index], tr.y.mean()
    rate, count = [], []
    for e in meta.itertuples():
        past = tr[te < e.start]
        s = past.y[past.sensor_id == e.sensor_id]
        prior = past.y.mean() if len(past) >= 20 else prior_all if e.split != "train" else 0.5
        rate.append((s.sum() + K * prior) / (len(s) + K))
        count.append(len(s))
    return pd.DataFrame({"site_rate": rate, "site_events": count}, index=meta.index)


def main():
    cfg = c.load_config()
    ev = c.load_events(cfg)
    meta, X = c.pilot_dataset(cfg, ev)
    end = ev.set_index("event_no")
    ends = meta.event_no.map(end.start + pd.to_timedelta(end.duration_mins, unit="min"))
    H = history(meta, ends)
    y, tuned, seeds = meta.y.to_numpy(), c.tuned_params(), cfg["model_seeds"]
    tr, va = (np.flatnonzero(meta.split == s) for s in ("train", "validation"))
    V = meta.iloc[va]
    yv, seen = V.y.to_numpy(), V.sensor_in_train.to_numpy()
    draws = {k: c.cluster_draws(V[g], cfg["bootstrap_reps"], cfg["seed"]) for k, g in
             (("storm", "storm_id"), ("sensor", "sensor_id"))}
    sets = {"history only": H, "water only": X[c.PRIMARY], "water + history": pd.concat([X[c.PRIMARY], H], axis=1)}
    specs = [(m, k) for m in ("logistic", "random_forest", "xgboost") for k in sets]
    P = dict(zip(specs, Parallel(n_jobs=3)(delayed(c.fit_predict)(m, sets[k].iloc[tr], y[tr], sets[k].iloc[va], tuned[m],
                                                                  seeds) for m, k in specs)))
    P["shrunken rate", "history only"] = H.site_rate.to_numpy()[va]
    rows = []
    for (m, k), p in P.items():
        for sub, s in (("all", np.ones(len(V), bool)), ("seen", seen), ("unseen", ~seen)):
            r = dict(model=m, inputs=k, subset=sub, roc_auc=c.auc(yv[s], p[s]), brier=c.brier(yv[s], p[s]))
            r["lo"], r["hi"] = c.boot(lambda i: c.auc(yv[i[s[i]]], p[i[s[i]]]), draws["storm"])
            if k == "water + history":
                for ref in ("history only", "water only"):
                    q, tag = P[m, ref], ref.split()[0]
                    d = lambda i: c.auc(yv[i[s[i]]], p[i[s[i]]]) - c.auc(yv[i[s[i]]], q[i[s[i]]])  # noqa: E731
                    r[f"gain_over_{tag}"] = d(np.arange(len(V)))
                    for g, dr in draws.items():
                        r[f"gain_over_{tag}_{g}_lo"], r[f"gain_over_{tag}_{g}_hi"] = c.boot(d, dr)
            rows.append(r)
    c.save(pd.DataFrame(rows), "site_history.csv")


if __name__ == "__main__":
    main()
