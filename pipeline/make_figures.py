"""Draw the maps and evaluation figures. Outcomes shown are 2020-2025 only; 2026 stays locked."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import build_dataset as b

FIG = b.ROOT / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
TIDAL, OTHER, THIRD = "#257de0", "#f47230", "#00b894"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlelocation": "left"})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def basemap(title):
    fig, ax = plt.subplots(figsize=(7, 7))
    for ring in json.loads((b.EXT / "borough_outlines.json").read_text()):
        ax.fill(*np.array(ring).T, facecolor="#f3f3f3", edgecolor="#c8c8c8", lw=.6, zorder=1)
    ax.set_aspect(1 / np.cos(np.radians(40.7))); ax.axis("off")
    ax.set_title(title, loc="left")
    return fig, ax


def map_sensors(d):
    s = d[d.split != "test"].groupby("sensor_id").agg(n=("event_no", "size"), lat=("latitude", "first"),
                                                       lon=("longitude", "first"), tidal=("tidal_sensor", "first"))
    fig, ax = basemap("Tidal sensors ring Jamaica Bay and the coast")
    for t, c, lab in ((0, OTHER, "Non-tidal"), (1, TIDAL, "Tidally influenced")):
        q = s[s.tidal == t].sort_values("n", ascending=False)
        ax.scatter(q.lon, q.lat, s=18 + 5 * q.n.clip(upper=100), c=c, ec="white", lw=1, alpha=.9, zorder=3 - t * .5,
                   label=f"{lab} ({len(q)} sensors, {q.n.sum():,} events)")
    ax.set_ylim(top=ax.get_ylim()[1] + .045)
    leg = ax.legend(loc="upper left", frameon=False)
    for h in leg.legend_handles:
        h.set_sizes([60])
    ax.text(0, -.02, "Marker area grows with recorded events, 2020-2025, capped at 100.", transform=ax.transAxes, color=MUTED, fontsize=9)
    save(fig, "map_sensors")


def map_persistence(e, least=3):
    s = e.groupby("sensor_id").agg(n=("target", "size"), rate=("target", "mean"), lat=("latitude", "first"), lon=("longitude", "first"))
    s = s[s.n >= least].sort_values("rate")
    fig, ax = basemap("Long floods cluster along the coast")
    m = ax.scatter(s.lon, s.lat, c=s.rate, cmap=BLUES, vmin=0, vmax=1, s=80, ec=INK, lw=.5, zorder=3)
    cb = fig.colorbar(m, ax=ax, shrink=.45, pad=.01); cb.outline.set_visible(False)
    cb.set_label("Share of floods lasting over 65 min")
    ax.text(0, -.02, f"{len(s)} sensors with at least {least} eligible events, 2020-2025.", transform=ax.transAxes, color=MUTED, fontsize=9)
    save(fig, "map_persistence")


def durations(e):
    fig, ax = plt.subplots(figsize=(7, 4))
    for t, c, lab, dy in ((1, TIDAL, "Tidal sensors", -.08), (0, OTHER, "Non-tidal sensors", .05)):
        x = np.sort(e.duration_mins[e.tidal_sensor == t])
        y = 1 - np.arange(1, len(x) + 1) / len(x)
        ax.step(x, y, where="post", c=c, lw=2, label=f"{lab} (n={len(x):,})")
        at = (x > 65).mean()
        ax.plot(65, at, "o", c=c, ms=8, mec="white")
        ax.annotate(f"{at:.0%}", (65, at), xytext=(8, 5), textcoords="offset points", color=INK)
    ax.axvline(65, c=MUTED, lw=1, ls=":"); ax.set_xscale("log"); ax.set_xlim(5, 3000); ax.set_ylim(0, 1)
    ax.set_xticks([5, 15, 65, 180, 600, 1800], ["5", "15", "65", "180", "600", "1,800"]); ax.minorticks_off()
    ax.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Minutes since onset"); ax.set_ylabel("Floods still recorded"); ax.grid(axis="y", c=GRID, lw=.7)
    ax.legend(frameon=False); ax.set_title("Most tidal floods pass minute 65; most others do not")
    save(fig, "duration_by_sensor_type")


def scoreboard():
    t = pd.read_csv(b.ROOT / "results" / "shared_evaluation" / "val_metrics.csv")
    models = [("pilot_early", "Pilot: early history", OTHER), ("random_forest_water", "Forest: water only", OTHER),
              ("random_forest_water_tidal", "Forest: water + tidal flag", OTHER),
              ("ref_tidal_flag", "Reference: tidal flag only", TIDAL), ("ref_sensor_history", "Reference: sensor history", TIDAL)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    for ax, st in zip(axes, ["all", "tidal sensors", "non-tidal sensors"]):
        q = t[t.stratum == st].set_index("model")
        for i, (m, _, c) in enumerate(models[::-1]):
            r = q.loc[m]
            ax.plot([r.brier_lo, r.brier_hi], [i, i], c=c, lw=2); ax.plot(r.brier, i, "o", c=c, ms=8, mec="white")
            ax.annotate(f"{r.brier:.3f}", (r.brier, i), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5)
        ax.set_title(f"{st.capitalize()} (n={int(q.n.iloc[0])})", fontsize=10); ax.set_ylim(-.5, 4.7)
        ax.grid(axis="x", c=GRID, lw=.7); ax.set_xlim(.13, .43); ax.set_xlabel("Brier score (lower is better)")
    axes[0].set_yticks(range(5), [x[1] for x in models[::-1]])
    fig.suptitle("Forecast error on 2025 floods, with 95% storm-bootstrap intervals", x=.01, ha="left", weight="bold", y=1.03)
    fig.tight_layout(); save(fig, "validation_scoreboard")


def gain():
    t = pd.read_csv(b.ROOT / "results" / "independent_check_2025.csv")
    kinds = [("storms", "Storms"), ("sensors", "Sensors"), ("storms and sensors", "Storms and sensors"),
             ("training storms (model refitted)", "Training storms, refitted")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.7), sharey=True)
    for ax, st, lab in zip(axes, ("AUC gain", "Brier change"), ("Change in AUC (above 0 is better)", "Change in Brier score (below 0 is better)")):
        for i, (k, _) in enumerate(kinds[::-1]):
            r = t[(t.statistic == st) & (t.resampled == k)].iloc[0]
            ax.plot([r.lo, r.hi], [i, i], c=TIDAL, lw=2); ax.plot(r.value, i, "o", c=TIDAL, ms=8, mec="white")
        ax.axvline(0, c=MUTED, lw=1, ls=":"); ax.set_xlabel(lab); ax.set_ylim(-.5, 3.5); ax.grid(axis="x", c=GRID, lw=.7)
    axes[0].set_yticks(range(4), [x[1] for x in kinds[::-1]]); axes[0].set_ylabel("What is resampled")
    fig.suptitle("Adding five minutes of water data to the tidal flag: promising, not proven", x=.01, ha="left", weight="bold", y=1.03)
    fig.tight_layout(); save(fig, "gain_over_tidal_flag")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    d = b.build()
    e = d[d.eligible & (d.split != "test")]
    map_sensors(d); map_persistence(e); durations(e); scoreboard(); gain()
