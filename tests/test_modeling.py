import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.data_loader import build_dataset, load_config, load_events, pilot_dataset  # noqa: E402
from src.evaluation import auc, cluster_draws, twoway_draws, within_group_auc  # noqa: E402
from src.feature_engineering import (ALL_WITH_SAMPLING, DEFINITIONS, PRIMARY, compute_features,  # noqa: E402
                                     pilot_features)
from src.models import TUNABLE, fit_predict  # noqa: E402
from src.preprocessing import chronological_folds  # noqa: E402


@pytest.fixture(scope="module")
def data():
    cfg = load_config()
    ev = load_events(cfg, protocol="pilot")
    return cfg, ev, *pilot_dataset(cfg, ev)


def test_matches_pilot_rows_labels_and_scores(data):
    _, _, meta, X = data
    p = pd.read_csv(ROOT / "pilot_events.csv").set_index("event_no")
    m = meta.set_index("event_no")
    assert set(p.index) == set(m.index)
    p = p.loc[m.index]
    assert (p.duration_over_65_min == m.y).all()
    assert (p.sensor_in_train.astype(bool) == m.sensor_in_train).all()
    tr = (meta.split == "train").to_numpy()
    y = meta.y.to_numpy()
    q = fit_predict("logistic", X.loc[tr, ["depth_last"]], y[tr], X[["depth_last"]])
    assert np.abs(q - p.p_depth_only.to_numpy()).max() < 1e-5
    P = pd.DataFrame([pilot_features(t, d) for t, d in zip(meta.t, meta.d)])
    q = fit_predict("logistic", P[tr], y[tr], P, {"log": False})
    assert np.abs(q - p.p_early_history.to_numpy()).max() < 1e-5


def test_2026_is_locked(data):
    cfg, ev, meta, _ = data
    assert ev.start.max() < pd.Timestamp("2026-01-01")
    assert set(meta.split) == {"train", "validation"}


def test_future_readings_cannot_change_features(data):
    _, ev, meta, X = data
    e2 = ev[ev.event_no.isin(meta.event_no.head(200))].copy()
    e2["d"] = [np.where(t > 300, 999.0, d) for t, d in zip(e2.t, e2.d)]
    e2[["max_depth_inches", "onset_time_mins", "drain_time_mins"]] = -1
    _, X2 = build_dataset(e2)
    pd.testing.assert_frame_equal(X2, X.head(200), check_dtype=False)


def test_no_event_or_storm_crosses_splits(data):
    _, _, meta, _ = data
    assert meta.event_no.is_unique
    assert meta.groupby("storm_id").split.nunique().max() == 1


def test_folds_are_chronological_and_storm_disjoint(data):
    _, _, meta, _ = data
    tr = meta[meta.split == "train"]
    folds = chronological_folds(tr, 4)
    assert len(folds) == 4
    for a, b in folds:
        assert tr.start[a].max() < tr.start[b].min()
        assert not set(tr.storm_id[a]) & set(tr.storm_id[b])


def test_feature_values_by_hand():
    f = compute_features([60, 120, 240], [1.0, 2.0, 1.0])
    assert f["velocity_last"] == pytest.approx(-0.5)
    assert f["acceleration_last"] == pytest.approx(-1.5 / 1.5)
    assert f["depth_area"] == pytest.approx(1.5 + 3.0)
    assert f["n_direction_changes"] == 1 and f["trend_consistency"] == 0
    assert f["drainage_rate"] == pytest.approx(1 / 3)
    assert f["drop_from_peak"] == 1 and f["peak_time_frac"] == pytest.approx(1 / 3)
    assert f["slope"] == pytest.approx(np.polyfit([1, 2, 4], [1, 2, 1], 1)[0])


def test_short_sequences_and_names():
    assert set(DEFINITIONS) == set(ALL_WITH_SAMPLING)
    assert np.isnan(compute_features([], [])["depth_last"])
    one = compute_features([60], [0.5])
    assert one["depth_last"] == 0.5 and np.isnan(one["slope"])
    assert np.isnan(compute_features([60, 120], [1, 2])["acceleration_last"])


def test_metrics():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 2, 200), np.round(rng.random(200), 1)
    assert auc(y, p) == pytest.approx(roc_auc_score(y, p))
    assert within_group_auc(y, p, np.zeros(200))[0] == pytest.approx(auc(y, p))
    g = np.repeat(np.arange(50), 4)
    for i in cluster_draws(g, 5, 0):
        assert len(i) == 200 and (np.bincount(g[i]) % 4 == 0).all()


@pytest.mark.parametrize("name", list(TUNABLE))
def test_models_are_deterministic_and_handle_missing(data, name):
    _, _, meta, X = data
    tr = (meta.split == "train").to_numpy()
    Xe = X.loc[~tr, PRIMARY].copy()
    Xe.iloc[:5, 1:] = np.nan
    a = fit_predict(name, X.loc[tr, PRIMARY], meta.y[tr], Xe)
    b = fit_predict(name, X.loc[tr, PRIMARY], meta.y[tr], Xe)
    assert np.isfinite(a).all() and np.allclose(a, b)


def test_final_split_matches_coauthor_table():
    cfg = load_config()
    meta, X = pilot_dataset(cfg, protocol="final")
    t = pd.read_csv(ROOT / cfg["data"]["model_csv"])
    t = t[t.split != "test"].set_index("event_no").loc[meta.event_no]
    assert len(meta) == (pd.read_csv(ROOT / cfg["data"]["model_csv"], usecols=["split"]).split != "test").sum() == 1205
    assert (t.target.to_numpy() == meta.y).all() and (t.storm_group.to_numpy() == meta.storm_id).all()
    assert (t.sensor_seen_in_train.to_numpy() == meta.sensor_in_train).all()
    assert (t.n_readings.to_numpy() == X.n_readings).all() and (t.tidal_sensor.to_numpy() == meta.tidal_sensor).all()
    r = pd.read_csv(ROOT / "data/processed/first5_readings.csv").groupby("event_no")
    assert np.allclose(r.depth_inches.last().loc[meta.event_no], X.depth_last)
    assert meta.start.max() < pd.Timestamp("2026-01-01")


def test_final_folds_are_storm_disjoint():
    meta, _ = pilot_dataset(load_config(), protocol="final")
    tr = meta[meta.split == "train"].reset_index(drop=True)
    for a, b in chronological_folds(tr, 4):
        assert not set(tr.storm_id[a]) & set(tr.storm_id[b])


def test_twoway_bootstrap_counts_are_products():
    st, se = np.repeat(np.arange(6), 4), np.tile(np.arange(4), 6)
    for i in twoway_draws(st, se, 20, 0):
        w = np.bincount(i, minlength=24).reshape(6, 4)
        assert np.linalg.matrix_rank(w) <= 1
