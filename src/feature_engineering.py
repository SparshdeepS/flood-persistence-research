"""Prediction-time features from one clipped depth sequence.

t: elapsed seconds since recorded onset (strictly increasing, > 0).
d: depth in inches. All rates are per minute of actual elapsed time.
Features needing more readings than are available are NaN and are imputed with
training medians inside the model pipeline.
"""
import numpy as np

GROUPS = {
    "level": ["depth_last"],
    "velocity": ["slope", "velocity_last"],
    "acceleration": ["acceleration_last"],
    "statistics": ["depth_first", "depth_mean", "depth_max", "depth_min", "depth_sd", "depth_cv", "depth_area"],
    "dynamics": ["max_rise_rate", "max_fall_rate", "drainage_rate", "net_change", "last_change", "abs_change",
                 "n_direction_changes", "trend_consistency", "drop_from_peak", "peak_time_frac"],
    # Describe the device and telemetry, not the water. Kept out of the primary set.
    "sampling": ["n_readings", "interval_mean", "interval_sd", "last_reading_min"],
}
PRIMARY = [f for g in ("level", "velocity", "acceleration", "statistics", "dynamics") for f in GROUPS[g]]
ALL_WITH_SAMPLING = PRIMARY + GROUPS["sampling"]

DEFINITIONS = {
    "depth_last": "d_n (in)",
    "slope": "least-squares slope of d on t (in/min)",
    "velocity_last": "v_n = (d_n - d_{n-1}) / (t_n - t_{n-1}) (in/min)",
    "acceleration_last": "(v_n - v_{n-1}) / ((t_n - t_{n-2}) / 2) (in/min^2)",
    "depth_first": "d_1, first reading after onset (in)",
    "depth_mean": "mean(d) (in)",
    "depth_max": "max(d) within the window only (in)",
    "depth_min": "min(d) (in)",
    "depth_sd": "population SD of d (in)",
    "depth_cv": "depth_sd / depth_mean",
    "depth_area": "trapezoidal integral of d from t_1 to t_n (in min)",
    "max_rise_rate": "max(0, max v_i) (in/min)",
    "max_fall_rate": "max(0, max -v_i) (in/min)",
    "drainage_rate": "sum of max(0, d_{i-1} - d_i) / (t_n - t_1) (in/min)",
    "net_change": "d_n - d_1 (in)",
    "last_change": "d_n - d_{n-1} (in)",
    "abs_change": "sum |d_i - d_{i-1}| (in)",
    "n_direction_changes": "sign changes between successive non-zero steps",
    "trend_consistency": "(rising steps - falling steps) / steps, in [-1, 1]",
    "drop_from_peak": "depth_max - d_n (in)",
    "peak_time_frac": "(time of first in-window maximum - t_1) / (t_n - t_1)",
    "n_readings": "n",
    "interval_mean": "mean(t_i - t_{i-1}) (min)",
    "interval_sd": "population SD of t_i - t_{i-1} (min)",
    "last_reading_min": "t_n (min)",
}


def compute_features(t, d):
    t, d = np.asarray(t, float) / 60, np.asarray(d, float)
    f = {k: np.nan for k in ALL_WITH_SAMPLING}
    n = len(t)
    f["n_readings"] = n
    if n == 0:
        return f
    f.update(depth_last=d[-1], depth_first=d[0], depth_mean=d.mean(), depth_max=d.max(), depth_min=d.min(),
             last_reading_min=t[-1])
    if n < 2:
        return f
    dt, dd = np.diff(t), np.diff(d)
    v, span = dd / dt, t[-1] - t[0]
    tc = t - t.mean()
    sign = np.sign(dd[dd != 0])
    f.update(
        slope=float(tc @ (d - d.mean()) / (tc @ tc)), velocity_last=v[-1],
        depth_sd=d.std(), depth_cv=d.std() / max(d.mean(), 1e-6),
        depth_area=float(np.sum((d[1:] + d[:-1]) / 2 * dt)),
        max_rise_rate=max(0.0, v.max()), max_fall_rate=max(0.0, (-v).max()),
        drainage_rate=float(np.maximum(0, -dd).sum() / span),
        net_change=d[-1] - d[0], last_change=dd[-1], abs_change=float(np.abs(dd).sum()),
        n_direction_changes=int(np.sum(sign[1:] != sign[:-1])),
        trend_consistency=float(np.sign(dd).mean()), drop_from_peak=d.max() - d[-1],
        peak_time_frac=(t[int(d.argmax())] - t[0]) / span,
        interval_mean=dt.mean(), interval_sd=dt.std())
    if n >= 3:
        f["acceleration_last"] = (v[-1] - v[-2]) / ((dt[-1] + dt[-2]) / 2)
    return f


def pilot_features(t, d):
    """The five log-scale pilot inputs, in the order used by predict.py."""
    u, m = np.log1p(np.asarray(d, float)), np.asarray(t, float) / 60
    mc = m - m.mean()
    return dict(p_log_depth=u[-1], p_log_depth_squared=u[-1] ** 2, p_slope=float(mc @ (u - u.mean()) / (mc @ mc)),
                p_variation=u.std(), p_last_change=u[-1] - u[-2])
