"""Clean events, label tidal and rain floods, and write leakage-aware splits.

Reads floodnet_events.csv (never modified) and data/external. Writes data/processed.
Rules and reasons are in docs/DATA_CARD.md.
"""
import hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from predict import window  # the pilot's own eligibility rule, so both sides use one definition
from reproduce import DIGEST

EXT, OUT = ROOT / "data" / "external", ROOT / "data" / "processed"
TARGET_MIN = 65
STORM_GAP_H = 6        # citywide quiet time that separates two storm groups
MERGE_GAP_MIN = 10     # a flood restarting at the same sensor this soon is one episode
TIDE_HIGH_FT = 0.0     # Battery water level relative to mean higher high water
RAIN_WET_IN = 0.05     # wettest-airport hourly rain, summed from 3 h before to 1 h after onset
SEED = 20261227


def load():
    src = ROOT / "floodnet_events.csv"
    if hashlib.sha256(src.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("floodnet_events.csv is not the pinned snapshot.")
    d = pd.read_csv(src)
    d.insert(0, "event_no", range(1, len(d) + 1))
    d["start"], d["end"] = pd.to_datetime(d.flood_start_time), pd.to_datetime(d.flood_end_time)
    d["secs"] = d.flood_profile_time_secs.map(json.loads)
    d["depths"] = d.flood_profile_depth_inches.map(json.loads)
    meta = pd.read_csv(EXT / "sensors.csv").drop(columns="sensor_name")
    d = d.merge(meta, on="sensor_id", how="left", validate="m:1").sort_values("event_no")
    if d.latitude.isna().any():
        raise ValueError("Event sensor missing from sensor metadata.")
    return d.reset_index(drop=True)


def add_flags(d):
    """Flag anomalies. Nothing is deleted or repaired."""
    prev_end = d.sort_values(["sensor_id", "start"]).groupby("sensor_id").end.shift()
    gap = (d.start - prev_end).dt.total_seconds() / 60
    d["flag_bad_onset_field"] = (d.onset_time_mins > d.duration_mins) | d.drain_time_mins.isna()
    d["flag_time_not_increasing"] = [bool((np.diff(t) <= 0).any()) for t in d.secs]
    d["flag_peak_mismatch"] = [abs(max(x) - m) > .02 for x, m in zip(d.depths, d.max_depth_inches)]
    d["flag_starts_wet"] = [x[0] > 0 for x in d.depths]
    d["flag_before_install"] = d.start < pd.to_datetime(d.date_installed)
    d["flag_over_72h"] = d.duration_mins > 72 * 60
    d["flag_overlaps_previous"] = gap < 0
    d["flag_continuation"] = gap < MERGE_GAP_MIN   # onset is probably not a fresh onset
    return d


def merged_duration(d):
    """Minutes from this event's start to the end of its episode, joining restarts within MERGE_GAP_MIN."""
    out = pd.Series(index=d.index, dtype=float)
    for _, g in d.sort_values("start").groupby("sensor_id"):
        s, e, idx = g.start.tolist(), g.end.tolist(), g.index
        for i in range(len(g)):
            stop, j = e[i], i + 1
            while j < len(g) and (s[j] - stop).total_seconds() < MERGE_GAP_MIN * 60:
                stop, j = max(stop, e[j]), j + 1
            out[idx[i]] = (stop - s[i]).total_seconds() / 60
    return out


def add_context(d):
    hour = pd.Timedelta("1h")
    tide = pd.read_csv(EXT / "tide_battery_hourly.csv", parse_dates=["hour_utc"], index_col=0).iloc[:, 0]
    rain = pd.read_csv(EXT / "rain_airports_hourly.csv", parse_dates=["hour_utc"], index_col=0).max(axis=1)
    h = d.start.dt.floor("h")
    # Known by minute five: safe as predictors.
    d["ctx_tide_ft"] = tide.reindex(h).to_numpy()
    d["ctx_tide_change_1h_ft"] = d.ctx_tide_ft - tide.reindex(h - hour).to_numpy()
    d["ctx_rain_prev3h_in"] = [rain[t - 3 * hour:t - hour].sum() for t in h]
    # Look past minute five: for labels and stratified analysis only.
    d["post_tide_max_ft"] = [tide[t - hour:t + 3 * hour].max() for t in h]
    d["post_rain_in"] = [rain[t - 3 * hour:t + hour].sum() for t in h]
    return d


def add_cause(d):
    d["tidal_sensor"] = (d.tidally_influenced == "Yes").astype(int)
    tidal = (d.tidal_sensor == 1) & (d.post_tide_max_ft >= TIDE_HIGH_FT)
    wet = d.post_rain_in >= RAIN_WET_IN
    d["event_cause"] = np.select([tidal & wet, tidal, wet], ["compound", "tidal", "rain"], "undetermined")
    return d


def add_splits(d):
    o = d.sort_values("start")
    new = (o.start - o.end.cummax().shift()).dt.total_seconds() > STORM_GAP_H * 3600
    d["storm_group"] = new.cumsum().reindex(d.index).astype(int)
    d["split"] = d.start.dt.year.map(lambda y: "train" if y <= 2024 else "val" if y == 2025 else "test")
    return d


def balanced_folds(groups, k=5):
    """Greedy, seeded: put the largest remaining group in the emptiest fold."""
    sizes = groups.value_counts().sample(frac=1, random_state=SEED).sort_values(ascending=False, kind="stable")
    load_, fold = [0] * k, {}
    for g, n in sizes.items():
        i = int(np.argmin(load_)); fold[g] = i; load_[i] += n
    return groups.map(fold)


def eligible(row):
    if row.duration_mins <= 5:
        return None
    try:
        return window(row.secs, row.depths)
    except ValueError:
        return None


def build():
    d = add_splits(add_cause(add_context(add_flags(load()))))
    d["episode_mins"] = merged_duration(d)
    d["target"] = (d.duration_mins > TARGET_MIN).astype(int)
    d["target_episode"] = (d.episode_mins > TARGET_MIN).astype(int)
    points = [eligible(r) for r in d.itertuples()]
    d["eligible"] = [p is not None for p in points]
    d["points"] = points
    trained = set(d.sensor_id[d.eligible & (d.split == "train")])
    d["sensor_seen_in_train"] = d.sensor_id.isin(trained).astype(int)
    dev = d.eligible & (d.split != "test")
    d["cv_sensor_fold"] = balanced_folds(d.sensor_id[dev]).reindex(d.index)
    d["cv_storm_fold"] = balanced_folds(d.storm_group[dev]).reindex(d.index)
    return d


def main():
    d = build()
    OUT.mkdir(parents=True, exist_ok=True)
    flags = [c for c in d if c.startswith("flag_")]
    d["start_utc"] = d.start.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    base = ["event_no", "sensor_id", "start_utc", "split", "storm_group", "tidal_sensor", "borough", "latitude", "longitude"]
    d[base + ["eligible", "event_cause"] + flags].to_csv(OUT / "events_audit.csv", index=False)

    e = d[d.eligible].copy()
    e["n_readings"] = e.points.map(len)
    ctx = [c for c in e if c.startswith("ctx_")]
    folds = ["cv_sensor_fold", "cv_storm_fold"]
    e[folds] = e[folds].astype("Int64")
    hide = e.split == "test"
    for c in ("target", "target_episode"):
        e[c] = e[c].astype("Int64").mask(hide)          # 2026 outcomes stay out of the modelling table
    cols = base + ["sensor_seen_in_train"] + folds + ["lowest_point_height_delta_inches", "n_readings",
           "flag_continuation"] + ctx + ["target", "target_episode"]
    e[cols].round(4).to_csv(OUT / "events_model.csv", index=False)
    rows = [(n, s, x) for n, p in zip(e.event_no, e.points) for s, x in p]
    pd.DataFrame(rows, columns=["event_no", "seconds", "depth_inches"]).to_csv(OUT / "first5_readings.csv", index=False)

    summary = {
        "events": len(d), "eligible": int(d.eligible.sum()), "storm_groups": int(d.storm_group.nunique()),
        "flags": {c: int(d[c].sum()) for c in flags},
        "splits": {s: {"events": int((d.split == s).sum()), "eligible": int((e.split == s).sum()),
                       "sensors": int(e.sensor_id[e.split == s].nunique()),
                       "storm_groups": int(e.storm_group[e.split == s].nunique()),
                       "from_unseen_sensors": int(((e.split == s) & (e.sensor_seen_in_train == 0)).sum()),
                       "tidal_sensor_events": int(e.tidal_sensor[e.split == s].sum()),
                       "persistence_rate": None if s == "test" else round(float(e.target[e.split == s].mean()), 4),
                       "target_changed_by_merging": None if s == "test" else
                           int((e.target != e.target_episode)[e.split == s].sum())}
                   for s in ("train", "val", "test")},
        "cause_by_sensor_type": {("tidal" if k else "non_tidal") + "_sensor": g.event_cause.value_counts().to_dict()
                                 for k, g in d.groupby("tidal_sensor")}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
