"""Score forecasts of P(duration > 65 min) with storm-clustered uncertainty.

    python pipeline/evaluate.py preds.csv                 # 2025 validation events
    python pipeline/evaluate.py a.csv b.csv --out results # several files, and save tables
    python pipeline/evaluate.py preds.csv --final         # 2026 test events, once, after models are frozen

preds.csv needs event_no plus one probability column per model (any names). Every eligible event in the
split must have a forecast. Three reference forecasts that use no water readings are scored alongside.
"""
import argparse, re, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_dataset

REPS, SEED = 2000, 20261227
REFS = ["ref_train_rate", "ref_tidal_flag", "ref_sensor_history"]


def auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def calibration(y, p):
    """Slope and intercept of the outcome on logit(p). Ideal values are 1 and 0."""
    if len(np.unique(p)) < 3 or len(np.unique(y)) < 2:
        return np.nan, np.nan
    q = np.clip(p, 1e-6, 1 - 1e-6)
    x = np.c_[np.ones(len(q)), np.log(q / (1 - q))]
    w = np.zeros(2)
    for _ in range(100):  # Newton steps for unpenalised logistic regression
        f = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        step = np.linalg.lstsq((x * (f * (1 - f))[:, None]).T @ x, x.T @ (y - f), rcond=None)[0]
        w += np.clip(step, -5, 5)
        if np.abs(step).max() < 1e-8:
            return float(w[1]), float(w[0])
    return np.nan, np.nan


def add_references(train, ev):
    """Forecasts learned from training outcomes only."""
    ev = ev.copy()
    rate = train.target.mean()
    by_flag = train.groupby("tidal_sensor").target.mean()
    ev["ref_train_rate"] = rate
    ev["ref_tidal_flag"] = ev.tidal_sensor.map(by_flag)
    g = train.groupby("sensor_id").target.agg(["sum", "count"])
    k = 5  # prior weight: shrink each sensor's rate toward its tidal-flag rate
    prior = ev.tidal_sensor.map(by_flag)
    n = ev.sensor_id.map(g["count"]).fillna(0); s = ev.sensor_id.map(g["sum"]).fillna(0)
    ev["ref_sensor_history"] = (s + k * prior) / (n + k)
    return ev


def cluster_draws(groups, reps=REPS, seed=SEED):
    """Row indices for bootstrap resamples of whole storm groups."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    for _ in range(reps):
        yield np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])


def strata(ev):
    yield "all", np.ones(len(ev), bool)
    yield "tidal sensors", (ev.tidal_sensor == 1).to_numpy()
    yield "non-tidal sensors", (ev.tidal_sensor == 0).to_numpy()
    yield "seen sensors", (ev.sensor_seen_in_train == 1).to_numpy()
    yield "unseen sensors", (ev.sensor_seen_in_train == 0).to_numpy()


def score(ev, models, reps=REPS):
    y_all, storms = ev.target.to_numpy(int), ev.storm_group.to_numpy()
    rows, diffs = [], []
    for name, mask in strata(ev):
        y = y_all[mask]
        if len(y) == 0:
            continue
        P = {m: ev[m].to_numpy(float)[mask] for m in models}
        draws = list(cluster_draws(storms[mask], reps))
        ref = brier(y, P["ref_tidal_flag"])
        boot = {m: np.array([(auc(y[i], p[i]), brier(y[i], p[i])) for i in draws]) for m, p in P.items()}
        for m, p in P.items():
            (al, bl), (ah, bh) = np.nanpercentile(boot[m], [2.5, 97.5], axis=0)
            slope, icpt = calibration(y, p)
            rows.append(dict(stratum=name, model=m, n=len(y), storms=len(np.unique(storms[mask])), rate=y.mean(),
                             auc=auc(y, p), auc_lo=al, auc_hi=ah, brier=brier(y, p), brier_lo=bl, brier_hi=bh,
                             skill_vs_tidal_flag=1 - brier(y, p) / ref, cal_slope=slope, cal_intercept=icpt))
        for m in (x for x in models if x not in REFS):
            for r in ("ref_tidal_flag", "ref_sensor_history"):
                d = boot[m] - boot[r]
                (al, bl), (ah, bh) = np.nanpercentile(d, [2.5, 97.5], axis=0)
                diffs.append(dict(stratum=name, model=m, versus=r, d_auc=auc(y, P[m]) - auc(y, P[r]), d_auc_lo=al,
                                  d_auc_hi=ah, d_brier=brier(y, P[m]) - brier(y, P[r]), d_brier_lo=bl, d_brier_hi=bh))
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def load_split(split):
    d = build_dataset.build()
    d = d[d.eligible]
    return add_references(d[d.split == "train"], d[d.split == split]).reset_index(drop=True)


def attach(ev, preds):
    names = [c for c in preds.columns if c != "event_no"]
    if set(names) & set(ev.columns):
        raise SystemExit(f"Rename these prediction columns: {sorted(set(names) & set(ev.columns))}")
    if preds.event_no.duplicated().any():
        raise SystemExit("Duplicate event_no in predictions.")
    ev = ev.merge(preds, on="event_no", how="left")
    missing = ev[names].isna().any(axis=1).sum()
    if missing:
        raise SystemExit(f"{missing} of {len(ev)} events have no forecast. Score every eligible event.")
    if ((ev[names] < 0) | (ev[names] > 1)).any().any():
        raise SystemExit("Forecasts must be probabilities in [0, 1].")
    return ev, names


def require_freeze(path=build_dataset.ROOT / "configs" / "experiment_config.yaml"):
    """Refuse to score 2026 until the team has set final.methodology_frozen to true."""
    text = path.read_text() if path.exists() else ""
    if not re.search(r"^\s+methodology_frozen:\s*true\b", text, re.M):
        raise SystemExit("2026 is locked. Freeze the methodology in configs/experiment_config.yaml first.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", type=Path, nargs="+", help="one or more prediction files")
    ap.add_argument("--final", action="store_true", help="score the locked 2026 test split")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.final:
        require_freeze()
    split = "test" if a.final else "val"
    ev, names = load_split(split), []
    for path in a.preds:
        ev, new = attach(ev, pd.read_csv(path))
        names += new
    table, diffs = score(ev, REFS + names)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(f"Split: {split}\n{table.round(3).to_string(index=False)}\n\nDifference from reference "
          f"(d_auc > 0 and d_brier < 0 favour the model)\n{diffs.round(3).to_string(index=False)}")
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        table.round(4).to_csv(a.out / f"{split}_metrics.csv", index=False)
        diffs.round(4).to_csv(a.out / f"{split}_differences.csv", index=False)


if __name__ == "__main__":
    main()
