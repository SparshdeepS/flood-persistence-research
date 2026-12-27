"""Write the exact cross-validation fold of every training event.

tuning_fold: folds used by optimize_models.py (pilot split, 687 events, 12 h storm gaps).
cv_fold:     folds used for all training-only comparisons since the merge, and required
             for any further tuning (final split, 688 events, coauthor's storm groups).
Fold 0 is only ever trained on. To validate on fold k, train on every fold below k.
"""
import common as c
import pandas as pd


def fold_of(meta, n):
    fold = pd.Series(0, index=meta.index)
    for k, (_, b) in enumerate(c.chronological_folds(meta, n), 1):
        fold[b] = k
    return fold


def main():
    cfg, out = c.load_config(), None
    for protocol, name in (("final", "cv_fold"), ("pilot", "tuning_fold")):
        meta, _ = c.pilot_dataset(cfg, protocol=protocol)
        m = meta[meta.split == "train"].reset_index(drop=True)
        m[name] = fold_of(m, cfg["tuning"]["folds"])
        if out is None:
            out = m[["event_no", "sensor_id", "start", "storm_id", "tidal_sensor", "y", name]].rename(columns={"storm_id": "storm_group"})
        else:
            out = out.merge(m[["event_no", name]], on="event_no", how="left", validate="1:1")
    out["tuning_fold"] = out.tuning_fold.astype("Int64")   # blank for event 2607, which the pilot split excluded
    c.save(out.sort_values(["start", "event_no"]), "cv_folds.csv")


if __name__ == "__main__":
    main()
