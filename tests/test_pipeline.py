import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "pipeline")]
import build_dataset as b
import evaluate as ev


@pytest.fixture(scope="module")
def d():
    return b.build()


@pytest.fixture(scope="module")
def table():
    return pd.read_csv(b.OUT / "events_model.csv")


def test_no_event_dropped_and_sensors_matched(d):
    assert len(d) == 3829 and d.event_no.is_unique and d.tidal_sensor.isin([0, 1]).all()


def test_storms_never_cross_splits(d):
    assert (d.groupby("storm_group").split.nunique() == 1).all()


def test_splits_are_ordered_in_time(d):
    t = d.groupby("split").start.agg(["min", "max"])
    assert t.loc["train", "max"] < t.loc["val", "min"] and t.loc["val", "max"] < t.loc["test", "min"]
    assert d.end[d.split == "train"].max() < t.loc["val", "min"]


def test_cv_folds_keep_groups_whole(d):
    dev = d[d.eligible & (d.split != "test")]
    assert (dev.groupby("sensor_id").cv_sensor_fold.nunique() == 1).all()
    assert (dev.groupby("storm_group").cv_storm_fold.nunique() == 1).all()
    assert d.cv_sensor_fold[d.split == "test"].isna().all()


def test_matches_pilot_events_and_labels(d):
    p = pd.read_csv(ROOT / "pilot_events.csv").merge(d, on="event_no", suffixes=("_pilot", ""))
    assert len(p) == 1204 and p.eligible.all() and (p.duration_over_65_min == p.target).all()
    assert set(p.event_no[p.split_pilot == "test"]) == set(d.event_no[d.eligible & (d.split == "val")])


def test_published_table_hides_test_outcomes_and_future_columns(table):
    assert table.target[table.split == "test"].isna().all() and table.target_episode[table.split == "test"].isna().all()
    assert table.target[table.split != "test"].notna().all()
    assert not [c for c in table if c.startswith("post_") or c in ("event_cause", "duration_mins", "episode_mins")]


def test_first5_has_nothing_after_minute_five(table):
    r = pd.read_csv(b.OUT / "first5_readings.csv")
    assert r.seconds.between(1, 300).all() and set(r.event_no) == set(table.event_no)


def test_context_uses_only_completed_hours(d):
    rain = pd.read_csv(b.EXT / "rain_airports_hourly.csv", parse_dates=["hour_utc"], index_col=0).max(axis=1)
    for r in d.sample(50, random_state=0).itertuples():
        h = r.start.floor("h")
        seen = rain[(rain.index >= h - pd.Timedelta("3h")) & (rain.index < h)]
        assert r.ctx_rain_prev3h_in == pytest.approx(seen.sum())


def test_merged_duration_joins_close_restarts():
    t = pd.Timestamp("2024-01-01")
    m = pd.Timedelta(minutes=1)
    x = pd.DataFrame({"sensor_id": ["a", "a", "a", "b"], "start": [t, t + 45 * m, t + 200 * m, t + 42 * m],
                      "end": [t + 40 * m, t + 80 * m, t + 210 * m, t + 50 * m]})
    assert b.merged_duration(x).tolist() == [80, 35, 10, 8]


def test_metrics_reproduce_pilot_and_known_cases():
    assert ev.auc(np.array([0, 0, 1, 1]), np.array([.1, .4, .35, .8])) == pytest.approx(.75)
    assert ev.auc(np.array([0, 1]), np.array([.5, .5])) == .5
    e, _ = ev.attach(ev.load_split("val"), pd.read_csv(ROOT / "results" / "pilot_val_predictions.csv"))
    y = e.target.to_numpy()
    assert ev.auc(y, e.pilot_early_history.to_numpy()) == pytest.approx(.619188, abs=1e-6)
    assert ev.brier(y, e.pilot_depth_only) == pytest.approx(.249188, abs=1e-6)


def test_calibration_recovers_truth():
    rng = np.random.default_rng(0)
    p = rng.uniform(.05, .95, 40000)
    assert ev.calibration((rng.random(40000) < p).astype(int), p) == pytest.approx((1, 0), abs=.05)


def test_final_scoring_is_locked_until_frozen(tmp_path):
    f = tmp_path / "c.yaml"
    for text, ok in (("final:\n  methodology_frozen: false\n", False), ("", False), ("final:\n  methodology_frozen: true  # agreed\n", True)):
        f.write_text(text)
        if ok:
            ev.require_freeze(f)
        else:
            with pytest.raises(SystemExit):
                ev.require_freeze(f)
    with pytest.raises(SystemExit):
        ev.require_freeze(tmp_path / "missing.yaml")


def test_incomplete_predictions_are_refused():
    with pytest.raises(SystemExit):
        ev.attach(ev.load_split("val"), pd.DataFrame({"event_no": [1922], "m": [.5]}))
