"""Experiment I: who is excluded, when and where. 2020-2025 only; describes outcomes, fits no model."""
import common as c
import numpy as np
import pandas as pd
from src.data_loader import clip_window
from src.evaluation import twoway_draws


def reason(t, d):
    """First failed condition, in the order the pilot rule applies them."""
    if (d <= 0).any():
        return "zero depth in window"
    if len(t) == 0:
        return "no reading"
    if len(t) < 3:
        return f"{len(t)} reading{'s' * (len(t) > 1)}"
    return "last reading before 235 s" if t[-1] < 235 else "included"


def main():
    cfg = c.load_config()
    e = c.load_events(cfg)
    e = e[e.duration_mins > 5].reset_index(drop=True)
    w = [clip_window(t, d, 300) for t, d in zip(e.t, e.d)]
    e["reason"] = [reason(*x) for x in w]
    e["n_readings"] = [len(x[0]) for x in w]
    e["included"] = e.reason.eq("included").astype(int)
    e["y"] = (e.duration_mins > cfg["target_minutes"]).astype(int)
    e["year"], e["hour"] = e.start.dt.year, e.start.dt.hour
    e["interval_s"] = [np.median(np.diff(t)) for t in e.t]
    e["summer"] = e.start.dt.month.isin([6, 7, 8, 9]).astype(int)
    assert e.included.sum() == len(c.pilot_dataset(cfg)[0])

    keys = [("year", e.year.astype(str)), ("split", e.split), ("sensor type", e.tidal_sensor.map({1: "tidal", 0: "non-tidal"})),
            ("split x type", e.split + " " + e.tidal_sensor.map({1: "tidal", 0: "non-tidal"}))]
    rows = []
    for k, g in keys:
        for v, d in e.groupby(g):
            rows.append(dict(grouping=k, value=v, events=len(d), sensors=d.sensor_id.nunique(), coverage=d.included.mean(),
                             rate_included=d.y[d.included == 1].mean(), rate_excluded=d.y[d.included == 0].mean(),
                             median_interval_s=d.interval_s.median(), mean_readings=d.n_readings.mean(),
                             **{f"n_{r.replace(' ', '_')}": int((d.reason == r).sum()) for r in sorted(e.reason.unique())}))
    c.save(pd.DataFrame(rows), "missing_data_patterns.csv")

    s = e.groupby("sensor_id").agg(events=("y", "size"), tidal_sensor=("tidal_sensor", "first"), first=("start", "min"), last=("start", "max"),
                                   coverage=("included", "mean"), rate=("y", "mean"), median_interval_s=("interval_s", "median")).reset_index()
    t = e[e.split == "train"].groupby("sensor_id").agg(train_events=("y", "size"), train_excluded=("included", lambda v: int((v == 0).sum())))
    s = s.merge(t.reset_index(), on="sensor_id", how="left").fillna({"train_events": 0, "train_excluded": 0})
    c.save(s.sort_values("events", ascending=False), "missing_data_by_sensor.csv")

    rows = []
    for sp, d in [("train", e[e.split == "train"]), ("validation", e[e.split == "validation"])]:
        for f in ("y", "duration_mins", "max_depth_inches", "tidal_sensor", "summer", "interval_s", "n_readings"):
            a, b = d.loc[d.included == 1, f], d.loc[d.included == 0, f]
            sd = np.sqrt((a.var() + b.var()) / 2)
            rows.append(dict(split=sp, variable=f, n_included=len(a), n_excluded=len(b), mean_included=a.mean(), mean_excluded=b.mean(),
                             median_included=a.median(), median_excluded=b.median(), standardized_difference=(b.mean() - a.mean()) / sd))
    c.save(pd.DataFrame(rows), "included_vs_excluded.csv")
    top = s.sort_values("train_excluded").sensor_id.iloc[-1]
    k = e[(e.split == "train") & (e.sensor_id != top)]
    print(f"{top}: {int(s.train_excluded.max())} of {int(s.train_excluded.sum())} excluded training events. Without it, "
          f"coverage {k.included.mean():.3f}, persistence included {k.y[k.included == 1].mean():.3f} excluded {k.y[k.included == 0].mean():.3f}")

    # Is exclusion still linked to persistence after holding type, or sensor, fixed?
    def gap(d, by):
        g = d.assign(k=d[by].astype(str) if by else "all").groupby(["k", "included"]).y.agg(["sum", "size"]).unstack(fill_value=0)
        n1, n0 = g["size"].get(1, 0), g["size"].get(0, 0)
        ok = (n1 > 0) & (n0 > 0)
        wt = (n1 * n0 / (n1 + n0))[ok]                  # Mantel-Haenszel weights
        return float(((g["sum"][0] / n0 - g["sum"][1] / n1)[ok] * wt).sum() / wt.sum()), int(ok.sum())
    rows = []
    for sp, d in [("train", e[e.split == "train"].reset_index(drop=True)), ("validation", e[e.split == "validation"].reset_index(drop=True))]:
        dr = twoway_draws(d.storm_id, d.sensor_id, 500, cfg["seed"])
        for by in (None, "tidal_sensor", "sensor_id"):
            v, k = gap(d, by)
            lo, hi = c.boot(lambda i: gap(d.iloc[i], by)[0], dr)
            rows.append(dict(split=sp, held_fixed=by or "nothing", strata_used=k, excluded_minus_included_rate=v, lo=lo, hi=hi))
    c.save(pd.DataFrame(rows), "exclusion_persistence_gap.csv")


if __name__ == "__main__":
    main()
