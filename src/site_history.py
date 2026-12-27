"""Leakage-safe site history as a model input, matching the coauthor's reference forecast.

A training event sees only events at its sensor that ENDED before it started.
2025 events see the full training period, frozen. Rates are shrunk (weight 5)
toward the rate of the same tidal class, as in pipeline/evaluate.py.
"""
import numpy as np
import pandas as pd

K = 5


def causal_history(meta):
    tr = meta[meta.split == "train"]
    ends = tr.start + pd.to_timedelta(tr.duration_mins, unit="min")
    rate, count = np.empty(len(meta)), np.empty(len(meta))
    for i, e in enumerate(meta.itertuples()):
        past = tr[(ends < e.start).to_numpy()]
        kin = past.y[past.tidal_sensor == e.tidal_sensor]
        prior = (kin.sum() + 1) / (len(kin) + 2)      # defined even when nothing has happened yet
        s = past.y[past.sensor_id == e.sensor_id]
        rate[i], count[i] = (s.sum() + K * prior) / (len(s) + K), len(s)
    return pd.DataFrame({"site_rate": rate, "site_events": count}, index=meta.index)
