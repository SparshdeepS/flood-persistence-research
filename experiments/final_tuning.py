"""Final tuning round, following docs/TUNING_PLAN.md. Training events (2020-2024) only.

2025 water readings are used only to export predictions after the choice is saved.
This script never reads a 2025 outcome into a score.
"""
import json

import common as c
import numpy as np
from joblib import Parallel, delayed
from optimize_models import tune
from sklearn.metrics import log_loss

OUT = c.ROOT / "configs/tuned_params_final.json"
INCUMBENT = "random_forest_water_tidal (existing settings)"


def oof(m, F, y, folds, p, seeds):
    return np.concatenate([c.fit_predict(m, F.iloc[a], y[a], F.iloc[b], p, seeds) for a, b in folds])


def main():
    cfg = c.load_config()
    meta, X = c.pilot_dataset(cfg, protocol="final")
    tr, va = (np.flatnonzero(meta.split == s) for s in ("train", "validation"))
    M, y = meta.iloc[tr].reset_index(drop=True), meta.y.to_numpy()[tr]
    assert len(M) == 688 and M.start.max().year == 2024
    folds, seeds = c.chronological_folds(M, cfg["tuning"]["folds"]), cfg["model_seeds"]
    W = X[c.PRIMARY]
    inputs = {"water": W, "water_tidal": W.assign(tidal_sensor=meta.tidal_sensor.astype(float))}
    train = {k: F.iloc[tr].reset_index(drop=True) for k, F in inputs.items()}
    jobs = [(m, k) for m in ("random_forest", "catboost", "lightgbm", "xgboost", "logistic") for k in inputs]

    out = Parallel(n_jobs=6)(delayed(tune)(m, train[k], y, folds, cfg["tuning"]["trials"], cfg["seed"]) for m, k in jobs)
    found = {f"{m}_{k}": dict(model=m, inputs=k, **r) for (m, k), (_, r, _) in zip(jobs, out)}
    c.save(c.pd.DataFrame([dict(row, model=f"{m}_{k}") for (m, k), (*_, log) in zip(jobs, out) for row in log]), "tuning_trials_final.csv")

    specs = {n: (r["model"], r["inputs"], r["params"]) for n, r in found.items()}
    specs[INCUMBENT] = ("random_forest", "water_tidal", c.tuned_params()["random_forest"])
    preds = Parallel(n_jobs=6)(delayed(oof)(m, train[k], y, folds, p, seeds) for m, k, p in specs.values())
    flag = M.tidal_sensor.to_numpy()
    preds.append(np.concatenate([np.where(flag[b] == 1, y[a][flag[a] == 1].mean(), y[a][flag[a] == 0].mean()) for a, b in folds]))
    yo, parts = np.concatenate([y[b] for _, b in folds]), np.cumsum([len(b) for _, b in folds])[:-1]
    rows = []
    for n, p in zip([*specs, "tidal_only"], preds):
        per = [log_loss(u, v, labels=[0, 1]) for u, v in zip(np.split(yo, parts), np.split(p, parts))]
        rows.append(dict(model=n, candidate=n == INCUMBENT or n.endswith("_water_tidal"), cv_log_loss=log_loss(yo, p),
                         cv_brier=c.brier(yo, p), cv_roc_auc=c.auc(yo, p), **{f"log_loss_fold{i}": v for i, v in enumerate(per, 1)}))
    t = c.pd.DataFrame(rows).sort_values("cv_log_loss")
    c.save(t, "final_tuning_cv.csv")
    best = t[t.candidate & (t.cv_log_loss == t.cv_log_loss[t.candidate].min())].model.tolist()
    winner = INCUMBENT if INCUMBENT in best else best[0]
    OUT.write_text(json.dumps({"selected": winner, "status": "proposal, not frozen", "models": found}, indent=2) + "\n")
    print(t.round(4).to_string(index=False), "\nselected:", winner)

    p25 = Parallel(n_jobs=6)(delayed(c.fit_predict)(r["model"], train[r["inputs"]], y, inputs[r["inputs"]].iloc[va], r["params"], seeds)
                             for r in found.values())
    f25 = meta.tidal_sensor.to_numpy()[va]
    e = c.pd.DataFrame({"event_no": meta.event_no.to_numpy()[va], "tidal_only": np.where(f25 == 1, y[flag == 1].mean(), y[flag == 0].mean())})
    for n, p in sorted(zip(found, p25)):
        e[n] = p
    c.save(e, "predictions_2025_retuned.csv")


if __name__ == "__main__":
    main()
