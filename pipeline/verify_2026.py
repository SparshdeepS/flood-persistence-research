"""Independent check of the single 2026 evaluation, plus the restarted-floods sensitivity analysis.

Rebuilds the frozen Random Forest from build_dataset.py with separately written features (verify_2025.py) and compares it
with results/final_2026_predictions.csv. Nothing is tuned or selected here. Run only after the freeze.

    python pipeline/verify_2026.py --out results
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import build_dataset
import evaluate as ev
from verify_2025 import ROOT, SEED, draws, features, forest

MODEL = "random_forest_water_flag"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    ev.require_freeze()
    d = build_dataset.build()
    d = d[d.eligible & (d.split != "val")].reset_index(drop=True)
    X = np.c_[[features(p) for p in d.points], d.tidal_sensor]
    tr, te = d.split.to_numpy() == "train", d.split.to_numpy() == "test"
    T = d[te].reset_index(drop=True)
    y, g = d.target.to_numpy(), T.tidal_sensor.to_numpy()
    flag = np.where(g == 1, y[tr][X[tr, -1] == 1].mean(), y[tr][X[tr, -1] == 0].mean())
    out = pd.read_csv(ROOT / "results" / "final_2026_predictions.csv")
    assert set(out.event_no) == set(T.event_no) and len(out) == len(T)
    out = out.set_index("event_no").loc[T.event_no]
    p = out[MODEL].to_numpy()
    print(f"Events {len(T)} ({(g == 0).sum()} non-tidal); lasting over 65 min {100 * y[te].mean():.2f}%")
    print(f"Rebuilt forecasts differ by at most {np.abs(forest(X[tr], y[tr], X[te], range(5)) - p).max():.2g}; "
          f"flag by {np.abs(out.ref_tidal_flag - flag).max():.2g}")

    def stats(yy, i):
        n = i[g[i] == 0]; t = i[g[i] == 1]
        return {"Non-tidal AUC": ev.auc(yy[n], p[n]), "Non-tidal Brier change": ev.brier(yy[n], p[n]) - ev.brier(yy[n], flag[n]),
                "AUC gain": ev.auc(yy[i], p[i]) - ev.auc(yy[i], flag[i]),
                "Brier change": ev.brier(yy[i], p[i]) - ev.brier(yy[i], flag[i]),
                "Model AUC": ev.auc(yy[i], p[i]), "Flag AUC": ev.auc(yy[i], flag[i]), "Tidal AUC": ev.auc(yy[t], p[t])}

    joined, fresh = T.target_episode.to_numpy(), ~T.flag_continuation.to_numpy(bool)
    everyone = np.ones(len(T), bool)
    ch = joined != T.target.to_numpy()
    print(f"Joining restarts changes {ch.sum()} outcomes ({(ch & (g == 0)).sum()} non-tidal) and absorbs {(~fresh).sum()} "
          f"restarts ({(~fresh & (g == 0)).sum()} non-tidal); training outcomes changed: {(d.target != d.target_episode)[tr].sum()}, "
          f"training restarts: {d.flag_continuation[tr].sum()}")
    rows = []
    for name, yy, keep in (("as evaluated", T.target.to_numpy(), everyone), ("joined outcome, all events", joined, everyone),
                           ("joined outcome, restarts removed", joined, fresh)):
        k = np.flatnonzero(keep)
        B = pd.DataFrame([stats(yy, k[i]) for i in draws(T.storm_group.to_numpy()[k], T.sensor_id.to_numpy()[k],
                                                         "storms and sensors", np.random.default_rng(SEED))])
        for s, v in stats(yy, k).items():
            lo, hi = np.nanpercentile(B[s], [2.5, 97.5])
            rows.append(dict(analysis=name, statistic=s, n=len(k), n_nontidal=int((g[k] == 0).sum()), value=v, lo=lo, hi=hi))
    R = pd.DataFrame(rows)
    print(R.round(3).to_string(index=False))
    rep = json.loads((ROOT / "results" / "final_2026.json").read_text())["primary"]
    print("Reported primary:", {k: rep[k] for k in ("n", "roc_auc", "twoway", "supported")})
    if a.out:
        R.round(4).to_csv(a.out / "independent_check_2026.csv", index=False)


if __name__ == "__main__":
    main()
