"""Tune each model with Optuna. Uses training rows (2020-2024) only.

Objective: pooled log loss over forward-chaining, storm-disjoint folds.
Every model gets the same number of trials. The committed values come from the
pilot split (687 events). Any further tuning must use --protocol final, which
follows the coauthor's storm groups and writes to a separate file.
"""
import argparse
import json
import platform
import time

import common as c
import optuna
from joblib import Parallel, delayed
from sklearn.metrics import log_loss


def tune(name, X, y, folds, trials, seed):
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def params_of(trial):
        return c.TUNABLE[name].suggest(trial)

    def objective(trial):
        p = params_of(trial)
        ps = []
        for a, b in folds:
            ps.append(c.fit_predict(name, X.iloc[a], y[a], X.iloc[b], p))
        return log_loss(c.np.concatenate([y[b] for _, b in folds]), c.np.clip(c.np.concatenate(ps), 1e-6, 1 - 1e-6))

    start = time.time()
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    best = params_of(optuna.trial.FixedTrial(study.best_params))
    log = [dict(model=name, trial=t.number, cv_log_loss=t.value, params=json.dumps(t.params)) for t in study.trials]
    return name, dict(params=best, cv_log_loss=study.best_value, trials=trials, sampler_seed=seed,
                      seconds=round(time.time() - start, 1)), log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["pilot", "final"], default="pilot")
    protocol = ap.parse_args().protocol
    tag = "" if protocol == "pilot" else "_final"
    cfg = c.load_config()
    meta, X = c.pilot_dataset(cfg, protocol=protocol)
    tr = meta.split == "train"
    meta, X = meta[tr].reset_index(drop=True), X.loc[tr, c.PRIMARY].reset_index(drop=True)
    y, folds = meta.y.to_numpy(), c.chronological_folds(meta, cfg["tuning"]["folds"])
    for a, b in folds:
        print(f"fold: train {len(a)} valid {len(b)} (short floods {int((y[b] == 0).sum())})")
    out = Parallel(n_jobs=5)(delayed(tune)(m, X, y, folds, cfg["tuning"]["trials"], cfg["seed"]) for m in c.TUNABLE)
    c.TUNED_PATH.with_name(f"tuned_params{tag}.json").write_text(json.dumps({n: r for n, r, _ in out}, indent=2) + "\n")
    c.save(c.pd.DataFrame([row for *_, log in out for row in log]), f"tuning_trials{tag}.csv")
    for n, r, _ in out:
        print(n, r)
    print(platform.platform(), platform.processor(), "single-threaded models, 5 processes, CPU only")


if __name__ == "__main__":
    main()
