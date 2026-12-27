"""Locked final evaluation on 2026. NOT YET RUN.

Refuses to touch 2026 unless configs/experiment_config.yaml has
final.methodology_frozen: true and a selected_model, and --unlock-2026 is given.
Use --dry-run to check the code path with 2025 as a stand-in.
"""
import argparse
import datetime
import json

import common as c
import numpy as np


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
    model, target = f["selected_model"] or "xgboost", "validation" if a.dry_run else "test"
    splits = ["train"] if a.dry_run else f["train_splits"]
    meta, X = c.pilot_dataset(cfg, c.load_events(cfg, unlock_test=not a.dry_run))
    P, y = c.pilot_frame(meta), meta.y.to_numpy()
    tr, te = np.flatnonzero(meta.split.isin(splits)), np.flatnonzero(meta.split == target)
    seen = meta.sensor_id.iloc[te].isin(set(meta.sensor_id.iloc[tr])).to_numpy()
    yt, draws = y[te], c.cluster_draws(meta.storm_id.iloc[te], cfg["bootstrap_reps"], cfg["seed"])
    report = dict(target=target, trained_on=splits, time=datetime.datetime.now().isoformat(timespec="seconds"), models={})
    for m in dict.fromkeys(["constant", "depth_only", "pilot_early", model]):
        p = c.predict_named(m, X.iloc[tr], y[tr], X.iloc[te], c.tuned_params().get(m), cfg["model_seeds"], P.iloc[tr],
                            P.iloc[te])
        r = {k: c.all_metrics(yt[s], p[s]) for k, s in (("all", seen | True), ("seen", seen), ("unseen", ~seen))}
        r["storm_ci"] = {k: c.boot(lambda i: g(yt[i], p[i]), draws) for k, g in c.FAST.items()}
        report["models"][m] = r
    text = json.dumps(report, indent=2, default=float)
    print({m: round(float(r["all"]["roc_auc"]), 4) for m, r in report["models"].items()})
    if not a.dry_run:
        out.write_text(text + "\n")


if __name__ == "__main__":
    main()
