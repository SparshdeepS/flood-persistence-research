"""Load events, assign splits and storms, and build eligible modelling tables.

2026 rows are removed immediately after reading unless unlock_test=True, which
only experiments/final_evaluation.py passes.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.feature_engineering import compute_features

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=ROOT / "configs/experiment_config.yaml"):
    return yaml.safe_load(Path(path).read_text())


def assign_storms(start, gap_hours):
    """Network-wide storm ID: a new storm begins after gap_hours without any event start."""
    s = pd.to_datetime(start).sort_values()
    ids = (s.diff().dt.total_seconds() / 3600 > gap_hours).cumsum()
    return ids.reindex(start.index).astype(int)


def load_events(cfg, unlock_test=False):
    d = cfg["data"]
    df = pd.read_csv(ROOT / (d.get("clean_events_csv") or d["events_csv"]))
    if "event_no" not in df:
        df.insert(0, "event_no", np.arange(1, len(df) + 1))
    df["start"] = pd.to_datetime(df["flood_start_time"])
    df["split"] = None
    if d.get("splits_csv"):
        sp = pd.read_csv(ROOT / d["splits_csv"])
        if sp.event_no.duplicated().any():
            raise ValueError("An event appears more than once in splits_csv.")
        df = df.drop(columns="split").merge(sp, on="event_no", how="inner", validate="1:1")
    else:
        for name, (lo, hi) in cfg["split"].items():
            df.loc[(df.start >= lo) & (df.start < hi), "split"] = name
    if not unlock_test:
        # Drop both the test split and anything dated in the locked period.
        df = df[(df.split != "test") & (df.start < cfg["split"]["test"][0])]
    df = df[df.split.notna()].reset_index(drop=True)
    if "storm_id" not in df:
        df["storm_id"] = assign_storms(df.start, cfg["storm_gap_hours"])
    df["t"] = df.flood_profile_time_secs.map(lambda s: np.array(json.loads(s), float))
    df["d"] = df.flood_profile_depth_inches.map(lambda s: np.array(json.loads(s), float))
    return df


def clip_window(t, d, end_s):
    """Observations with 0 < t <= end_s. The t = 0 row is the onset marker, not a measurement in the window."""
    keep = (t > 0) & (t <= end_s) & np.isfinite(d)
    return t[keep], d[keep]


def eligible(t, d, min_readings, min_last_s):
    return (len(t) >= min_readings and t[-1] >= min_last_s
            and bool(np.all(d > 0)) and bool(np.all(np.diff(t) > 0)))


def build_dataset(events, end_s=300, min_readings=3, min_last_s=235, target_min=65):
    """One row per eligible event: metadata, y, clipped sequence and features.

    Duration is used only for the at-risk condition (still active at the
    prediction time) and the label. It is never returned as a feature.
    """
    rows, feats = [], []
    for e in events.itertuples():
        if e.duration_mins * 60 <= end_s:
            continue
        t, d = clip_window(e.t, e.d, end_s)
        if not eligible(t, d, min_readings, min_last_s):
            continue
        rows.append(dict(event_no=e.event_no, sensor_id=e.sensor_id, start=e.start, split=e.split,
                         storm_id=e.storm_id, y=int(e.duration_mins > target_min), t=t, d=d))
        feats.append(compute_features(t, d))
    meta = pd.DataFrame(rows)
    seen = set(meta.loc[meta.split == "train", "sensor_id"])
    meta["sensor_in_train"] = meta.sensor_id.isin(seen)
    return meta, pd.DataFrame(feats)


def pilot_dataset(cfg, events=None):
    events = load_events(cfg) if events is None else events
    w = cfg["window"]
    return build_dataset(events, w["minutes"] * 60, w["min_readings"], w["min_last_seconds"], cfg["target_minutes"])
