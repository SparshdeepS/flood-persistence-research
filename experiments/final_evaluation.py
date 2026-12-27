"""Locked final evaluation on 2026. Run once on 26 December 2026, after the freeze (commit 6ba34ce).

Refuses to touch 2026 unless configs/experiment_config.yaml has
final.methodology_frozen: true and a selected_model, and --unlock-2026 is given.
Use --dry-run to check the code path with 2025 as a stand-in.
"""
import argparse
import datetime
import json

import common as c
import numpy as np
import pandas as pd
from src.evaluation import add_references, twoway_draws


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--unlock-2026", action="store_true")
    a.add_argument("--dry-run", action="store_true")
    a = a.parse_args()
    cfg = c.load_config()
    f = cfg["final"]
    out = c.RESULTS / "final_2026.json"
    if not a.dry_run:
        if not (a.unlock_2026 and f["methodology_frozen"] and f["selected_model"]):
            raise SystemExit("2026 is locked. Freeze the methodology and select a model in the config first.")
        if out.exists():
            raise SystemExit("The final evaluation has already been run. It is run once.")
    model, target = f["selected_model"] or "random_forest", "validation" if a.dry_run else "test"
    splits = ["train"] if a.dry_run else f["train_splits"]
    meta, X = c.pilot_dataset(cfg, c.load_events(cfg, unlock_test=not a.dry_run))
    P, y = c.pilot_frame(meta), meta.y.to_numpy()
    tr, te = np.flatnonzero(meta.split.isin(splits)), np.flatnonzero(meta.split == target)
    T = meta.rename(columns={"y": "target"})
    refs = add_references(T.iloc[tr], T.iloc[te])
    tidal, seen = meta.tidal_sensor.to_numpy()[te] == 1, meta.sensor_id.iloc[te].isin(set(meta.sensor_id.iloc[tr])).to_numpy()
    yt = y[te]
    draws = {"storm": c.cluster_draws(meta.storm_id.iloc[te], cfg["bootstrap_reps"], cfg["seed"]),
             "twoway": twoway_draws(meta.storm_id.iloc[te], meta.sensor_id.iloc[te], cfg["bootstrap_reps"], cfg["seed"])}
    preds = {k: refs[k].to_numpy() for k in ("ref_train_rate", "ref_tidal_flag", "ref_sensor_history")}
    for m in ("depth_only", "pilot_early"):
        preds[m] = c.predict_named(m, X.iloc[tr], y[tr], X.iloc[te], None, cfg["model_seeds"], P.iloc[tr], P.iloc[te])
    F, q = X[c.PRIMARY], c.tuned_params()[model]
    preds[f"{model}_water"] = c.fit_predict(model, F.iloc[tr], y[tr], F.iloc[te], q, cfg["model_seeds"])
    F = F.assign(tidal_sensor=meta.tidal_sensor.astype(float))
    preds[f"{model}_water_flag"] = c.fit_predict(model, F.iloc[tr], y[tr], F.iloc[te], q, cfg["model_seeds"])
    report = dict(target=target, trained_on=splits, time=datetime.datetime.now().isoformat(timespec="seconds"), models={})
    strata = {"all": seen | True, "tidal": tidal, "non-tidal": ~tidal, "seen": seen, "unseen": ~seen}
    for m, p in preds.items():
        r = {k: c.all_metrics(yt[s], p[s]) for k, s in strata.items()}
        r["intervals"] = {f"{k}_{g}_{n}": c.boot(lambda i: h(yt[i[s[i]]], p[i[s[i]]]), dr) for k, s in strata.items()
                          for n, dr in draws.items() for g, h in (("roc_auc", c.auc), ("brier", c.brier))}
        q = preds["ref_tidal_flag"]                     # paired difference from the flag, same draws
        r["minus_flag"] = {f"{k}_{g}": dict(difference=h(yt[s], p[s]) - h(yt[s], q[s]),
                                            **{n: c.boot(lambda i: h(yt[i[s[i]]], p[i[s[i]]]) - h(yt[i[s[i]]], q[i[s[i]]]), dr) for n, dr in draws.items()})
                           for k, s in strata.items() for g, h in (("roc_auc", c.auc), ("brier", c.brier))}
        report["models"][m] = r
    main_model = report["models"][f"{model}_water_flag"]    # the proposed tests in METHODOLOGY.md
    lo, hi = main_model["intervals"]["non-tidal_roc_auc_twoway"]
    report["primary"] = dict(model=f"{model}_water_flag", stratum="non-tidal", n=int((~tidal).sum()),
                             roc_auc=main_model["non-tidal"]["roc_auc"], twoway=[lo, hi], supported=bool(lo > 0.5))
    report["secondary"] = {k: main_model["minus_flag"][k] for k in ("non-tidal_brier", "all_roc_auc", "all_brier")}
    print(json.dumps({k: report[k] for k in ("primary", "secondary")}, indent=1, default=lambda v: np.asarray(v).tolist()))
    text = json.dumps(report, indent=2, default=float)
    print({m: round(float(r["all"]["roc_auc"]), 4) for m, r in report["models"].items()})
    if not a.dry_run:
        out.write_text(text + "\n")
        pd.DataFrame({"event_no": meta.event_no.iloc[te].to_numpy(), **preds}).to_csv(c.RESULTS / "final_2026_predictions.csv", index=False)


if __name__ == "__main__":
    main()
