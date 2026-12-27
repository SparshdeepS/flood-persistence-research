"""Refit and verify both pilot models. Requires NumPy. Does not overwrite the saved models."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from predict import FEATURES, HERE, load_models, predict, window

SOURCE = HERE / "floodnet_events.csv"
DIGEST = "074bc3991b3188773dd2d627a5a951e113abec49468bf50bb82907044c4e0eec"


def collect():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Use the original floodnet_events.csv from this bundle.")
    with SOURCE.open(encoding="utf-8", newline="") as f:
        for event_no, row in enumerate(csv.DictReader(f), 1):
            day = row["flood_start_time"][:10]
            if day < "2024-12-29":
                split = "train"
            elif "2025-01-01" <= day < "2025-12-29":
                split = "test"
            else:
                continue
            duration = float(row["duration_mins"])
            if duration <= 5:
                continue
            seconds = json.loads(row["flood_profile_time_secs"])
            depths = json.loads(row["flood_profile_depth_inches"])
            try:
                points = window(seconds, depths)
            except ValueError:
                continue
            times, values = np.array(points, dtype=float).T
            u = np.log1p(values)
            slope = np.polyfit(times / 60, u, 1)[0]
            x = [u[-1], u[-1]**2, slope, np.std(u), u[-1]-u[-2]]
            yield event_no, split, row["sensor_id"], x, int(duration > 65), seconds, depths


def fit(x, y, train):
    mean = x[train].mean(axis=0)
    scale = np.maximum(1e-5, x[train].std(axis=0))
    design = np.c_[np.ones(len(y)), (x-mean)/scale]
    xt, yt = design[train], y[train]
    w = np.zeros(design.shape[1])
    # L2 penalty of 1 on standardized predictors. The intercept is unpenalized.
    penalty = np.eye(len(w))
    penalty[0, 0] = 0
    def probability(a):
        s = np.einsum("ij,j->i", a, w)
        return 1/(1+np.exp(-np.clip(s, -40, 40)))
    for _ in range(50):
        p = probability(xt)
        h = np.einsum("ij,ik,i->jk", xt, xt, p*(1-p)) + penalty
        g = np.einsum("ij,i->j", xt, yt-p) - np.einsum("ij,j->i", penalty, w)
        delta = np.linalg.solve(h, g)
        w += delta
        if np.max(np.abs(delta)) < 1e-9:
            break
    else:
        raise ArithmeticError("Logistic regression did not converge.")
    model = {"intercept":float(w[0]), "terms":[
        {"feature":name, "mean":float(m), "scale":float(s), "weight":float(b)}
        for name, m, s, b in zip(FEATURES, mean, scale, w[1:])]}
    return model, probability(design)


def run():
    rows = list(collect())
    event_no, split, sensor, x, y, _, _ = zip(*rows)
    train = np.array(split) == "train"
    test = ~train
    ids, x, y = np.array(sensor), np.array(x), np.array(y)
    seen = np.isin(ids, ids[train])
    assert (train.sum(), test.sum(), (test & ~seen).sum()) == (687, 517, 158)
    bundle = {
        "version":1,
        "purpose":"Research pilot. Estimate P(duration_mins > 65) at minute 5 of an ongoing recorded event.",
        "source":"https://data.cityofnewyork.us/d/aq7i-eu5q",
        "source_sha256":DIGEST,
        "training_rows":int(train.sum()),
        "fit":"L2 logistic regression. Training means and scales below. Intercept is unpenalized.",
        "inputs":"Seconds in (0,300] after onset and corresponding depth in inches. At least 3 positive readings, last at 235 seconds or later. See predict.py.",
        "transform":"u = ln(1 + depth in inches). Use last u, its square, least-squares slope of u per minute, population SD of u and last u minus previous u.",
        "inference":"Apply sigmoid to intercept + sum(weight * (feature - mean) / scale).",
        "models":{}
    }
    estimates = {}
    for name, dim in [("depth_only",2), ("early_history",5)]:
        bundle["models"][name], estimates[name] = fit(x[:, :dim], y, train)
        for category, mask in [("2025", test), ("unseen sensors", test & ~seen), ("seen sensors", test & seen)]:
            p = estimates[name]
            a, b = p[mask & (y==1)], p[mask & (y==0)]
            auc = np.mean((a[:,None] > b) + 0.5*(a[:,None] == b))
            brier = np.mean((p[mask]-y[mask])**2)
            print(f"{name:14s} {category:16s} n={mask.sum():3d}  AUC={auc:.6f}  Brier={brier:.6f}")
    return rows, bundle, estimates


if __name__ == "__main__":
    rows, bundle, estimates = run()
    output = HERE / "refitted_models.json"
    output.write_text(json.dumps(bundle, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    saved = load_models()
    for i, row in enumerate(rows):
        forecasts = predict(row[5], row[6], saved)
        for name, vals in estimates.items():
            if not abs(forecasts[name] - vals[i]) < 1e-9:
                raise ValueError(f"Score mismatch for event {row[0]}")
    print(f"Verified both saved models on {len(rows)} events. Refitted parameters saved in {output.name}.")
