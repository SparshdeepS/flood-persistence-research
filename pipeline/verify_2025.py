"""Independent check of the 2025 claim: do five minutes of water readings add to the tidal flag?

Rebuilds the proposed Random Forest from build_dataset.py with separately written features, compares it with the exported
forecasts, and measures the gain over the tidal flag under several kinds of resampling. Never scores 2026.

    python pipeline/verify_2025.py --out results
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier

import build_dataset
import evaluate as ev

ROOT = build_dataset.ROOT
MODEL = "random_forest_water_tidal"
PARAMS = dict(n_estimators=300, max_depth=2, min_samples_leaf=14, max_features=0.82444, n_jobs=1)
REPS, REFITS, SEED = 2000, 200, 20261227


def features(points):
    """The 21 documented water features, written from docs/MODEL_DOCUMENTATION.md rather than src/."""
    t = np.array([p[0] for p in points], float) / 60
    d = np.array([p[1] for p in points], float)
    step, gap = np.diff(d), np.diff(t)
    v, span = step / gap, t[-1] - t[0]
    moves = [np.sign(x) for x in step if x != 0]
    return [d[-1], np.polyfit(t, d, 1)[0], v[-1], 2 * (v[-1] - v[-2]) / (t[-1] - t[-3]), d[0], d.mean(), d.max(), d.min(),
            d.std(), d.std() / d.mean(), sum((a + b) / 2 * g for a, b, g in zip(d, d[1:], gap)), max(0, *v), max(0, *(-v)),
            sum(-x for x in step if x < 0) / span, d[-1] - d[0], step[-1], np.abs(step).sum(),
            sum(a != b for a, b in zip(moves, moves[1:])), np.sign(step).mean(), d.max() - d[-1],
            (t[np.flatnonzero(d == d.max())[0]] - t[0]) / span]


def forest(X, y, Xe, seeds):
    return np.mean([RandomForestClassifier(random_state=s, **PARAMS).fit(X, y).predict_proba(Xe)[:, 1] for s in seeds], axis=0)


def within_auc(y, p, g):
    """AUC over pairs from the same sensor type only, so separating the two types earns nothing."""
    num = den = 0
    for k in (0, 1):
        n1 = y[g == k].sum(); n = n1 * ((g == k).sum() - n1)
        if n:
            num += n * ev.auc(y[g == k], p[g == k]); den += n
    return num / den if den else np.nan


def draws(storm, sensor, kind, rng):
    _, a = np.unique(storm, return_inverse=True)
    _, b = np.unique(sensor, return_inverse=True)
    pick = lambda k: np.bincount(rng.integers(k.max() + 1, size=k.max() + 1), minlength=k.max() + 1)[k]
    for _ in range(REPS):
        w = (pick(a) if kind != "sensors" else 1) * (pick(b) if kind != "storms" else 1)
        yield np.repeat(np.arange(len(a)), w)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    d = build_dataset.build()
    d = d[d.eligible & (d.split != "test")].reset_index(drop=True)      # 2026 is dropped here
    X = np.c_[[features(p) for p in d.points], d.tidal_sensor]
    tr, va = d.split.to_numpy() == "train", d.split.to_numpy() == "val"
    y, V = d.target.to_numpy(), ev.add_references(d[tr], d[va]).reset_index(drop=True)
    yv, g, flag = y[va], V.tidal_sensor.to_numpy(), V.ref_tidal_flag.to_numpy()

    out = pd.read_csv(ROOT / "results" / "predictions_2025_main.csv").set_index("event_no").loc[V.event_no]
    p = out[MODEL].to_numpy()
    mine = forest(X[tr], y[tr], X[va], range(5))
    print(f"1. Rebuilt forecasts differ from the exported ones by at most {np.abs(mine - p).max():.2g}")
    print(f"   Tidal-only column matches our reference: {np.allclose(out.tidal_only, flag, atol=1e-5)}")
    print(f"   AUC {ev.auc(yv, p):.4f} against {ev.auc(yv, flag):.4f}; Brier {ev.brier(yv, p):.4f} against {ev.brier(yv, flag):.4f}")

    stats = {"AUC gain": lambda i: ev.auc(yv[i], p[i]) - ev.auc(yv[i], flag[i]),
             "Brier change": lambda i: ev.brier(yv[i], p[i]) - ev.brier(yv[i], flag[i]),
             "Within-type AUC": lambda i: within_auc(yv[i], p[i], g[i]),
             "Tidal AUC": lambda i: ev.auc(yv[i][g[i] == 1], p[i][g[i] == 1]),
             "Non-tidal AUC": lambda i: ev.auc(yv[i][g[i] == 0], p[i][g[i] == 0]),
             "Non-tidal Brier change": lambda i: ev.brier(yv[i][g[i] == 0], p[i][g[i] == 0]) - ev.brier(yv[i][g[i] == 0], flag[i][g[i] == 0])}
    rows = []
    for kind in ("storms", "sensors", "storms and sensors"):
        rng = np.random.default_rng(SEED)
        b = np.array([[f(i) for f in stats.values()] for i in draws(V.storm_group, V.sensor_id, kind, rng)])
        for j, (k, f) in enumerate(stats.items()):
            lo, hi = np.nanpercentile(b[:, j], [2.5, 97.5])
            rows.append(dict(statistic=k, resampled=kind, value=f(np.arange(len(yv))), lo=lo, hi=hi))

    def refit(s):
        rng = np.random.default_rng([SEED, s])
        storms = d.storm_group[tr].to_numpy(); ids = np.unique(storms); at = np.flatnonzero(tr)
        i = np.concatenate([at[storms == k] for k in rng.choice(ids, len(ids))])
        q = forest(X[i], y[i], X[va], [s])
        r = np.where(g == 1, y[i][X[i, -1] == 1].mean(), y[i][X[i, -1] == 0].mean())
        return [ev.auc(yv, q) - ev.auc(yv, r), ev.brier(yv, q) - ev.brier(yv, r), within_auc(yv, q, g)]
    R = np.array(Parallel(n_jobs=4)(delayed(refit)(s) for s in range(REFITS)))
    for j, k in enumerate(["AUC gain", "Brier change", "Within-type AUC"]):
        rows.append(dict(statistic=k, resampled="training storms (model refitted)", value=stats[k](np.arange(len(yv))),
                         lo=np.percentile(R[:, j], 2.5), hi=np.percentile(R[:, j], 97.5)))
    T = pd.DataFrame(rows)
    print("\n2. Gain over the tidal flag, 95% intervals\n" + T.round(3).to_string(index=False))

    f = pd.read_csv(ROOT / "results" / "cv_folds.csv").set_index("event_no").cv_fold.reindex(d.event_no).to_numpy()
    P, Q, Y = [], [], []
    for k in range(1, 5):
        A, B = tr & (f < k), tr & (f == k)
        P.append(forest(X[A], y[A], X[B], range(5))); Y.append(y[B])
        Q.append(np.where(d.tidal_sensor[B] == 1, y[A & (d.tidal_sensor == 1)].mean(), y[A & (d.tidal_sensor == 0)].mean()))
    ll = lambda y_, p_: -np.mean(np.where(y_ == 1, np.log(p_), np.log(1 - p_)))
    print(f"\n3. Training folds, pooled log loss: model {ll(np.concatenate(Y), np.concatenate(P)):.4f}, "
          f"tidal flag {ll(np.concatenate(Y), np.concatenate(Q)):.4f}")
    if a.out:
        T.round(4).to_csv(a.out / "independent_check_2025.csv", index=False)


if __name__ == "__main__":
    main()
