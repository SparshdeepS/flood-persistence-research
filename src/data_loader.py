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


CONTEXT = ["ctx_tide_ft", "ctx_tide_change_1h_ft", "ctx_rain_prev3h_in"]


def load_events(cfg, unlock_test=False, protocol=None):
    """All events with splits and storms. protocol: 'final' (coauthor's splits) or 'pilot'."""
    d = cfg["data"]
    df = pd.read_csv(ROOT / d["events_csv"])
    df.insert(0, "event_no", np.arange(1, len(df) + 1))
    df["start"] = pd.to_datetime(df["flood_start_time"])
    audit = pd.read_csv(ROOT / d["audit_csv"])
    if audit.event_no.duplicated().any():
        raise ValueError("An event appears more than once in audit_csv.")
    # event_cause uses tide and rain after minute five: kept for stratified analysis, never a feature.
    audit = audit[["event_no", "sensor_id", "split", "storm_group", "tidal_sensor", "event_cause", "borough"]].rename(
        columns={"storm_group": "storm_id", "event_cause": "posthoc_cause", "sensor_id": "audit_sensor"})
    df = df.merge(audit, on="event_no", how="inner", validate="1:1")
    if (df.audit_sensor != df.sensor_id).any():
        raise ValueError("event_no refers to different events in the two files.")
    df["split"] = df.split.replace({"val": "validation"})
    pilot = (protocol or cfg["protocol"]) == "pilot"
    if pilot:
        df["split"] = None
        for name, (lo, hi) in cfg["pilot_split"].items():
            df.loc[(df.start >= lo) & (df.start < hi), "split"] = name
    if not unlock_test:
        # Drop both the test split and anything dated in the locked period.
        df = df[(df.split != "test") & (df.start < cfg["test_start"])]
    df = df[df.split.notna()].reset_index(drop=True)
    if pilot:
        df["storm_id"] = assign_storms(df.start, cfg["pilot_storm_gap_hours"])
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
                         storm_id=e.storm_id, tidal_sensor=e.tidal_sensor, posthoc_cause=e.posthoc_cause,
                         duration_mins=e.duration_mins, y=int(e.duration_mins > target_min), t=t, d=d))
        feats.append(compute_features(t, d))
    meta = pd.DataFrame(rows)
    seen = set(meta.loc[meta.split == "train", "sensor_id"])
    meta["sensor_in_train"] = meta.sensor_id.isin(seen)
    return meta, pd.DataFrame(feats)


def pilot_dataset(cfg, events=None, protocol=None):
    """Pilot eligibility rule and features, on either split protocol."""
    events = load_events(cfg, protocol=protocol) if events is None else events
    w = cfg["window"]
    return build_dataset(events, w["minutes"] * 60, w["min_readings"], w["min_last_seconds"], cfg["target_minutes"])


def add_context(cfg, meta):
    """Tide and rain known at onset, from the coauthor's table. Eligible events only."""
    m = pd.read_csv(ROOT / cfg["data"]["model_csv"], usecols=["event_no"] + CONTEXT).set_index("event_no")
    return m.reindex(meta.event_no).set_index(meta.index)
