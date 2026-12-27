"""Checks the files handed to the coauthor against the agreed requirements."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
R = ROOT / "results"
import export_folds  # noqa: E402
from src.data_loader import load_config, pilot_dataset  # noqa: E402

TABLE = pd.read_csv(ROOT / "data/processed/events_model.csv", usecols=["event_no", "split", "storm_group", "sensor_id", "tidal_sensor"])


@pytest.mark.parametrize("name", ["predictions_2025_main.csv", "predictions_2025_all_models.csv", "predictions_2025_ablation.csv", "predictions_2025_retuned.csv"])
def test_every_eligible_2025_event_once_with_probabilities(name):
    p = pd.read_csv(R / name)
    assert p.event_no.is_unique and len(p) == 517
    assert set(p.event_no) == set(TABLE.event_no[TABLE.split == "val"])
    q = p.drop(columns="event_no")
    assert q.notna().all().all() and ((q > 0) & (q < 1)).all().all()
    assert not q.isin([0, 1]).any().any()


def test_main_file_has_matched_variants_and_tidal_baseline():
    p = pd.read_csv(R / "predictions_2025_main.csv")
    models = ["depth_only", "pilot_early"] + [f"{m}_water" for m in ("logistic", "random_forest", "xgboost", "lightgbm", "catboost")]
    assert set(p.columns) == {"event_no", "tidal_only", *models, *(f"{m}_tidal" for m in models)}
    t = p.merge(TABLE, on="event_no")
    assert (t.groupby("tidal_sensor").tidal_only.nunique() == 1).all() and t.tidal_only.nunique() == 2
    for m in models:
        assert (p[m] - p[f"{m}_tidal"]).abs().max() > 0.01, m


def test_no_2026_event_in_any_result_file():
    locked = set(TABLE.event_no[TABLE.split == "test"])
    audit = pd.read_csv(ROOT / "data/processed/events_audit.csv", usecols=["event_no", "split"])
    locked |= set(audit.event_no[audit.split == "test"])
    for f in R.rglob("*.csv"):
        if f.name == "final_2026_predictions.csv":      # the single final run, after the freeze
            continue
        d = pd.read_csv(f)
        assert "event_no" not in d or not locked & set(d.event_no), f.name
    assert not list(R.glob("final_2026*")) or load_config()["final"]["methodology_frozen"]


def test_folds_are_training_only_ordered_and_storm_disjoint():
    f = pd.read_csv(R / "cv_folds.csv", parse_dates=["start"]).merge(TABLE[["event_no", "split", "storm_group"]], on="event_no", suffixes=("", "_his"))
    assert len(f) == 688 and (f.split == "train").all() and (f.storm_group == f.storm_group_his).all()
    assert f.start.max() < pd.Timestamp("2025-01-01") and f.cv_fold.notna().all()
    for k in ("cv_fold", "tuning_fold"):
        g = f.dropna(subset=[k])
        assert (g.groupby("storm_group")[k].nunique() == 1).all()
        assert all(g.start[g[k] < j].max() < g.start[g[k] == j].min() for j in range(1, 5))
    assert f.tuning_fold.isna().sum() == 1


def test_fold_file_matches_the_folds_used_in_code():
    cfg = load_config()
    f = pd.read_csv(R / "cv_folds.csv").set_index("event_no")
    for protocol, k in (("final", "cv_fold"), ("pilot", "tuning_fold")):
        meta, _ = pilot_dataset(cfg, protocol=protocol)
        m = meta[meta.split == "train"].reset_index(drop=True)
        assert np.array_equal(export_folds.fold_of(m, cfg["tuning"]["folds"]), f[k].loc[m.event_no])


def test_final_tuning_followed_the_written_rule():
    t = pd.read_csv(R / "final_tuning_cv.csv")
    chosen = json.loads((ROOT / "configs/tuned_params_final.json").read_text())["selected"]
    assert t.candidate.sum() == 6 and chosen == t[t.candidate].sort_values("cv_log_loss").model.iloc[0]
    trials = pd.read_csv(R / "tuning_trials_final.csv").groupby("model").size()
    assert len(trials) == 10 and (trials == 40).all()


def test_retuned_columns_do_not_clash_with_main_file():
    a, b = (set(pd.read_csv(R / f"predictions_2025_{k}.csv", nrows=1)) for k in ("main", "retuned"))
    assert a & b == {"event_no"} and len(b) == 11
