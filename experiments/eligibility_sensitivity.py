"""Experiment H: minimum readings, coverage and performance.

Rules need k = 1, 2 or 3 positive readings in (0, 300] s, with or without the
pilot's freshness condition (last reading at 235 s or later). Nothing after
300 s is read, and missing early readings are never reconstructed: features
that cannot be computed are imputed with training medians.
Coverage = eligible events / all events still active at minute 5.
'complete' scores every active event: the model where eligible, otherwise the
training rate of that sensor type.
"""
import common as c
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from src.evaluation import twoway_draws

MODELS = ["tidal_flag", "depth_only", "logistic", "random_forest", "xgboost", "random_forest_flag", "xgboost_flag"]


def predict(name, meta, X, tuned, seeds):
    tr, va = (meta.split == s for s in ("train", "validation"))
    y = meta.y[tr].to_numpy()
    if name == "tidal_flag":
        return meta.tidal_sensor[va].map(meta[tr].groupby("tidal_sensor").y.mean()).to_numpy()
    if name == "depth_only":
        return c.predict_named(name, X[tr], y, X[va])
    F = X[c.PRIMARY].assign(**({"tidal_sensor": meta.tidal_sensor} if name.endswith("_flag") else {}))
    m = name.replace("_flag", "")
    return c.fit_predict(m, F[tr], y, F[va], tuned[m], seeds)


def score(tag, y, p, st, se, cfg):
    r = dict(tag, n=len(y), rate=y.mean(), roc_auc=c.auc(y, p), brier=c.brier(y, p))
    for k, dr in (("storm", c.cluster_draws(st, cfg["bootstrap_reps"], cfg["seed"])),
                  ("twoway", twoway_draws(st, se, cfg["bootstrap_reps"], cfg["seed"]))):
        r[f"auc_{k}_lo"], r[f"auc_{k}_hi"] = c.boot(lambda i: c.auc(y[i], p[i]), dr)
        r[f"brier_{k}_lo"], r[f"brier_{k}_hi"] = c.boot(lambda i: c.brier(y[i], p[i]), dr)
    return r


def main():
    cfg = c.load_config()
    ev, tuned, seeds = c.load_events(cfg), c.tuned_params(), cfg["model_seeds"]
    risk = ev[ev.duration_mins > 5].assign(y=lambda d: (d.duration_mins > cfg["target_minutes"]).astype(int))
    rt, rv = risk[risk.split == "train"], risk[risk.split == "validation"].set_index("event_no")
    fallback = rv.tidal_sensor.map(rt.groupby("tidal_sensor").y.mean())
    rules = {(k, f): c.build_dataset(ev, 300, k, 235 if f else 0, cfg["target_minutes"]) for k in (1, 2, 3) for f in (True, False)}
    pilot = set(rules[3, True][0].event_no)
    jobs = [(k, f, m) for (k, f) in rules for m in MODELS]
    preds = Parallel(n_jobs=8)(delayed(predict)(m, *rules[k, f], tuned, seeds) for k, f, m in jobs)
    todo, long = [], []
    for (k, f, m), p in zip(jobs, preds):
        meta = rules[k, f][0]
        V = meta[meta.split == "validation"].reset_index(drop=True)
        tag = dict(min_readings=k, fresh_last_reading=f, model=m, n_train=int((meta.split == "train").sum()),
                   coverage_train=(meta.split == "train").sum() / len(rt), coverage=len(V) / len(rv))
        long.append(V[["event_no", "y"]].assign(min_readings=k, fresh_last_reading=f, model=m, prediction=p))
        for co, s in (("eligible", np.ones(len(V), bool)), ("pilot events", V.event_no.isin(pilot).to_numpy()),
                      ("added events", ~V.event_no.isin(pilot).to_numpy()), ("eligible tidal", (V.tidal_sensor == 1).to_numpy()),
                      ("eligible non-tidal", (V.tidal_sensor == 0).to_numpy())):
            if s.sum() >= 20 and 0 < V.y[s].sum() < s.sum():
                todo.append((dict(tag, cohort=co), V.y[s].to_numpy(), p[s], V.storm_id[s].to_numpy(), V.sensor_id[s].to_numpy()))
        q = fallback.copy()
        q.loc[V.event_no] = p
        todo.append((dict(tag, cohort="complete"), rv.y.to_numpy(), q.to_numpy(), rv.storm_id.to_numpy(), rv.sensor_id.to_numpy()))
    c.save(pd.DataFrame(Parallel(n_jobs=8)(delayed(score)(*t, cfg) for t in todo)), "eligibility_sensitivity.csv")
    c.save(pd.concat(long), "predictions_2025_eligibility.csv")


if __name__ == "__main__":
    main()
