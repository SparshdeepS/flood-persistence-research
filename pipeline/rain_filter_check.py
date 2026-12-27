"""Estimate how many reviewed floods a rainfall-only filter would exclude.

OTTER-NYC keeps a flood only if rain above zero fell in the 3 hours before its peak. This approximates that rule with
hourly rain at three airports (OTTER-NYC interpolates five stations), for floods starting through August 2025.
"""
import numpy as np
import pandas as pd

import build_dataset as b

d = b.build()
d = d[d.start < "2025-09-01"]
rain = pd.read_csv(b.EXT / "rain_airports_hourly.csv", parse_dates=["hour_utc"], index_col=0).max(axis=1)
peak = [(s + pd.Timedelta(seconds=t[int(np.argmax(x))])).floor("h") for s, t, x in zip(d.start, d.secs, d.depths)]
d["no_rain"] = [rain[p - pd.Timedelta("3h"):p].max() == 0 for p in peak]
out = d.groupby("tidal_sensor").no_rain.agg(["size", "sum", "mean"])
out.loc["all"] = [len(d), d.no_rain.sum(), d.no_rain.mean()]
print(out.round(3).to_string())
