"""Draw every figure from the saved CSV files. No model is fitted here."""
import common as c
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve
from src.visualization import GRID, MUTED, STYLE, plt, save

R = lambda n: pd.read_csv(c.RESULTS / f"{n}.csv")  # noqa: E731
L = {**c.LABELS, "site_history": "Site history only", "tidal_flag": "Tidal flag only"}
MAIN = ["depth_only", "logistic", "random_forest", "xgboost"]
COL = {"depth_only": "depth_only_fixed", **{m: f"{m}_tuned" for m in MAIN[1:]}}


def interval(ax, x, y, lo, hi, style, **k):
    color, _, marker = style
    ax.plot([lo, hi], [y, y], color=color, lw=1.2)
    ax.plot(x, y, marker, color=color, mec="white", mew=0.6, ms=6, **k)


def model_comparison():
    t = R("model_comparison").query("subset == 'all' and variant != 'default'").iloc[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.7), sharey=True)
    for ax, m, name in zip(axes, ("roc_auc", "pr_auc", "brier"),
                           ("ROC-AUC (higher is better)", "PR-AUC (higher is better)", "Brier score (lower is better)")):
        for i, r in enumerate(t.itertuples()):
            base = r.model in ("constant", "depth_only", "pilot_early")
            interval(ax, getattr(r, m), i, getattr(r, m + "_lo"), getattr(r, m + "_hi"),
                     (MUTED, "", "s") if base else (STYLE["logistic"][0], "", "o"))
        ax.set_xlabel(name)
        ax.grid(axis="y", visible=False)
    axes[0].axvline(0.5, color=MUTED, lw=0.8, ls=":")
    axes[1].axvline(t.prevalence.iloc[0], color=MUTED, lw=0.8, ls=":")
    axes[0].set_yticks(range(len(t)), [L[m] for m in t.model])
    fig.tight_layout()
    save(fig, "model_comparison")


def curves(kind):
    v = R("validation_predictions")
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.75), sharey=True)
    seen = v.sensor_in_train.astype(bool)
    for ax, (name, s) in zip(axes, (("All 2025 events", seen | True), ("Sensors in training", seen),
                                    ("Unseen sensors", ~seen))):
        y = v.y[s].to_numpy()
        for m in MAIN:
            p = v.loc[s, COL[m]].to_numpy()
            color, ls, _ = STYLE[m]
            if kind == "roc":
                a, b, _ = roc_curve(y, p)
                lab = f"{L[m]} ({c.auc(y, p):.2f})"
            else:
                b, a, _ = precision_recall_curve(y, p)
                a, b = a[:-1], b[:-1]     # omit the conventional (0, 1) endpoint, which is not an operating point
                lab = f"{L[m]} ({c.FAST['pr_auc'](y, p):.2f})"
            ax.plot(a, b, color=color, ls=ls, label=lab)
        if kind == "roc":
            ax.plot([0, 1], [0, 1], color=MUTED, lw=0.7, ls=":")
            ax.set(xlabel="False positive rate", aspect="equal")
        else:
            ax.axhline(y.mean(), color=MUTED, lw=0.7, ls=":")
            ax.set(xlabel="Recall")
        ax.set(title=f"{name} (n = {len(y)})", xlim=(0, 1), ylim=(0, 1.01))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24 if kind == "roc" else -0.32), handlelength=2.6)
    axes[0].set_ylabel("True positive rate" if kind == "roc" else "Precision (flood lasts > 65 min)")
    fig.tight_layout()
    save(fig, "roc_curves" if kind == "roc" else "precision_recall_curves")


def calibration():
    v = R("validation_predictions")
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.9), sharey=True)
    seen = v.sensor_in_train.astype(bool)
    for ax, (name, s, bins) in zip(axes, (("Sensors in training", seen, 6), ("Unseen sensors", ~seen, 4))):
        for j, m in enumerate(MAIN):
            d = pd.DataFrame({"y": v.y[s], "p": v.loc[s, COL[m]]})
            g = d.groupby(pd.qcut(d.p.rank(method="first"), bins), observed=True)
            x, y, n = g.p.mean(), g.y.mean(), g.y.size()
            z = 1.96                                    # Wilson 95% interval; ignores clustering
            mid = (y + z * z / (2 * n)) / (1 + z * z / n)
            h = z * np.sqrt(y * (1 - y) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            color, ls, mk = STYLE[m]
            ax.vlines(x + (j - 1.5) * 0.004, mid - h, mid + h, color=color, lw=0.8, alpha=0.6)
            ax.plot(x + (j - 1.5) * 0.004, y, color=color, ls=ls, marker=mk, mec="white", mew=0.5, label=L[m])
        ax.plot([0, 1], [0, 1], color=MUTED, lw=0.7, ls=":")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability", aspect="equal",
               title=f"{name} (n = {s.sum()}, {bins} equal-count bins)")
    axes[0].set_ylabel("Observed fraction lasting > 65 min")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    save(fig, "calibration_curves")


def importance():
    t = R("feature_importance")
    t = t[~t.feature.str.startswith("cluster")]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.5), sharey=True)
    order = t[t.model != "logistic"].assign(s=lambda d: d.mean_abs_shap / d.groupby("model").mean_abs_shap.transform("sum"))
    share = order.pivot(index="feature", columns="model", values="s")
    top = share.mean(axis=1).sort_values().tail(12).index
    for m, off in (("random_forest", 0.17), ("xgboost", -0.17)):
        d = t[t.model == m].set_index("feature").loc[top]
        yy = np.arange(len(top)) + off
        color, _, mk = STYLE[m]
        axes[0].barh(yy, share.loc[top, m] * 100, height=0.3, color=color, label=L[m])
        axes[1].hlines(yy, d.auc_drop - d.auc_drop_sd, d.auc_drop + d.auc_drop_sd, color=color, lw=1)
        axes[1].plot(d.auc_drop, yy, mk, color=color, mec="white", mew=0.5, ms=5.5, label=L[m])
    axes[0].set_yticks(range(len(top)), [f.replace("_", " ") for f in top])
    axes[0].set_xlabel("Share of total mean |SHAP| (%)")
    axes[1].set_xlabel("Drop in 2025 ROC-AUC when shuffled (mean, SD)")
    axes[1].axvline(0, color=MUTED, lw=0.7)
    axes[0].legend(loc="lower right")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "feature_importance")


def windows():
    t = R("observation_window_results").query("target == 'fixed65'")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9), sharey=True)
    for ax, co, title in zip(axes, ("matched", "own"), ("Same events at every window", "All events eligible at each window")):
        for j, m in enumerate(MAIN):
            d = t[(t.cohort == co) & (t.model == m)]
            color, ls, mk = STYLE[m]
            x = np.arange(len(d)) + (j - 1.5) * 0.09
            ax.vlines(x, d.roc_auc_lo, d.roc_auc_hi, color=color, lw=0.9)
            ax.plot(x, d.roc_auc, color=color, ls=ls, marker=mk, mec="white", mew=0.5, ms=5, label=L[m])
        n = d.n_eval.astype(int).tolist()
        ax.set_xticks(range(len(d)), [f"{w}\n(n = {k})" for w, k in zip(d.window_min, n)])
        ax.axhline(0.5, color=MUTED, lw=0.7, ls=":")
        ax.set(xlabel="Observation window (min)", title=title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("2025 ROC-AUC, duration > 65 min")
    axes[1].legend(loc="lower right", ncol=2)
    fig.tight_layout()
    save(fig, "observation_window_comparison")


def spatial():
    t = R("spatial_generalization").query("subset in ['seen', 'unseen']")
    ms = MAIN + ["tidal_flag", "site_history"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.5), sharey=True)
    for ax, s, title in zip(axes, ("seen", "unseen"), ("Sensors in training", "Unseen sensors")):
        for i, m in enumerate(ms[::-1]):
            r = t[(t.subset == s) & (t.model == m)].iloc[0]
            if m == "site_history" and s == "unseen":
                ax.annotate("no history: equals tidal flag", (0.51, i), va="center", fontsize=7, color=MUTED)
                continue
            interval(ax, r.roc_auc, i, r.lo, r.hi, STYLE[m])
        ax.axvline(0.5, color=MUTED, lw=0.7, ls=":")
        ax.set(xlabel="2025 ROC-AUC", title=f"{title} (n = {int(r.n)}, {r.rate:.0%} last > 65 min)", xlim=(0.3, 0.85))
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(ms)), [L[m] for m in ms[::-1]])
    fig.tight_layout()
    save(fig, "spatial_generalization")


def baseline():
    t = R("baseline_sensitivity").set_index("model")
    rows = [("untrained ranking by -depth", "Shallower lasts longer (untrained)"), ("logistic | depth, C=1", "Depth-only LR, C = 1 (pilot)"),
            ("random_forest | depth, tuned", "Depth-only RF, tuned"), ("xgboost | depth, tuned", "Depth-only XGBoost, tuned"),
            ("logistic | all features, tuned", "All-feature LR, tuned"), ("random_forest | all features, tuned", "All-feature RF, tuned"),
            ("xgboost | all features, tuned", "All-feature XGBoost, tuned")][::-1]
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    for i, (k, lab) in enumerate(rows):
        a, b = t.cv_mean_fold_auc[k], t.roc_auc[k]
        ax.plot([a, b], [i, i], color=GRID, lw=2, zorder=1)
        ax.plot(a, i, "o", mfc="white", mec=STYLE["logistic"][0], ms=6, label="Training CV, mean of folds" if i == 0 else None)
        ax.plot(b, i, "o", color=STYLE["logistic"][0], ms=6, label="2025 validation" if i == 0 else None)
    ax.axvline(0.5, color=MUTED, lw=0.7, ls=":")
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    ax.set_xlabel("ROC-AUC")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2)
    save(fig, "baseline_stability")


def ablation():
    t = R("feature_ablation")
    sets = ["depth", "depth+velocity", "depth+velocity+acceleration", "depth+statistics", "depth+dynamics", "all",
            "all+sampling", "sampling_only"][::-1]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.6), sharey=True, sharex=True)
    for ax, m in zip(axes, MAIN[1:]):
        for i, s in enumerate(sets):
            r = t[(t.model == m) & (t.feature_set == s)].iloc[0]
            interval(ax, r.roc_auc, i, r.roc_auc_lo, r.roc_auc_hi, STYLE[m])
        ax.axvline(0.5, color=MUTED, lw=0.7, ls=":")
        ax.set(title=L[m], xlabel="2025 ROC-AUC")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(sets)), [s.replace("+", " + ").replace("_", " ") for s in sets])
    fig.tight_layout()
    save(fig, "feature_ablation")


def robustness():
    t = R("robustness")
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.6), sharey=True)
    for ax, k, lab in zip(axes, ("noise_sd_in", "drop_probability", "missing_last_readings"),
                          ("Added depth noise, SD (in)", "Probability each reading is lost", "Latest readings missing")):
        for m in MAIN:
            d = t[(t.model == m) & t.condition.isin(["clean", k])]
            color, ls, mk = STYLE[m]
            sd = d.roc_auc_sd.fillna(0)
            ax.fill_between(d.level, d.roc_auc - sd, d.roc_auc + sd, color=color, alpha=0.13, lw=0)
            ax.plot(d.level, d.roc_auc, color=color, ls=ls, marker=mk, mec="white", mew=0.5, label=L[m])
        ax.axhline(0.5, color=MUTED, lw=0.7, ls=":")
        ax.set_xlabel(lab)
    axes[2].set_xticks([0, 1, 2])
    axes[0].set_ylabel("2025 ROC-AUC (mean, SD of repeats)")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.7, -0.22), ncol=4)
    fig.tight_layout()
    save(fig, "robustness")


def tidal():
    t = R("tidal_analysis")
    rows = [("ref_tidal_flag", "Tidal flag only", MUTED, "s"), ("ref_sensor_history", "Site history", MUTED, "s"),
            ("depth_only", "Depth-only LR", STYLE["logistic"][0], "o"), ("pilot_early", "Pilot early-history LR", STYLE["logistic"][0], "o"),
            ("random_forest_water", "RF, water only", STYLE["logistic"][0], "o"),
            ("random_forest_water_flag", "RF, water + tidal flag", STYLE["random_forest"][0], "^"),
            ("random_forest_water_flag_context", "RF, water + flag + tide, rain", STYLE["random_forest"][0], "^")][::-1]
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.4), sharey=True, sharex="row")
    for k, (s, title) in enumerate((("all", "All sensors"), ("tidal", "Tidal sensors"), ("non-tidal", "Non-tidal sensors"))):
        for a, metric in enumerate(("roc_auc", "brier")):
            ax = axes[a, k]
            for i, (m, _, color, mk) in enumerate(rows):
                r = t[(t.model == m) & (t.stratum == s)].iloc[0]
                interval(ax, r[metric], i, r[metric + "_twoway_lo"], r[metric + "_twoway_hi"], (color, "", mk))
            ax.grid(axis="y", visible=False)
            ax.set_xlabel("ROC-AUC (higher is better)" if a == 0 else "Brier score (lower is better)")
            if a == 0:
                ax.axvline(0.5, color=MUTED, lw=0.7, ls=":")
                ax.set_title(f"{title}\nn = {int(r.n)}, {r.rate:.0%} last > 65 min")
    for a in (0, 1):
        axes[a, 0].set_yticks(range(len(rows)), [r[1] for r in rows])
    fig.tight_layout()
    save(fig, "tidal_stratification")


def coverage():
    p, s = R("missing_data_patterns"), R("missing_data_by_sensor")
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5))
    d = p[(p.grouping == "year") & (p.value.astype(str) != "2020")]
    axes[0].bar(d.value.astype(str), d.coverage * 100, width=0.6, color=STYLE["logistic"][0])
    for i, r in enumerate(d.itertuples()):
        axes[0].text(i, r.coverage * 100 + 2, f"{r.coverage:.0%}", ha="center", fontsize=7)
    axes[0].set(ylim=(0, 100), ylabel="Active floods meeting the pilot rule (%)", xlabel="Year")
    d = p[p.grouping == "split x type"].set_index("value")
    names = ["train tidal", "validation tidal", "train non-tidal", "validation non-tidal"]
    for i, n in enumerate(names):
        a, b = d.rate_included[n] * 100, d.rate_excluded[n] * 100
        axes[1].plot([a, b], [i, i], color=GRID, lw=2, zorder=1)
        axes[1].plot(a, i, "o", color=STYLE["logistic"][0], ms=6, label="Included" if i == 0 else None)
        axes[1].plot(b, i, "^", color=STYLE["random_forest"][0], ms=6, label="Excluded" if i == 0 else None)
    axes[1].set_yticks(range(4), ["Tidal, training", "Tidal, 2025", "Non-tidal, training", "Non-tidal, 2025"])
    axes[1].set(xlim=(0, 100), xlabel="Floods lasting > 65 min (%)", ylim=(-0.5, 4.3))
    axes[1].legend(loc="upper left", ncol=2, handletextpad=0.1)
    for v, lab, st in ((1, "Tidal", STYLE["logistic"]), (0, "Non-tidal", STYLE["random_forest"])):
        q = s[(s.tidal_sensor == v)]
        axes[2].plot(q.events, q.coverage * 100, st[2], color=st[0], mec="white", mew=0.4, ms=4.5, alpha=0.85, label=lab, ls="")
    top = s.sort_values("events").iloc[-1]
    axes[2].annotate("Beach 84 St", (top.events, top.coverage * 100), xytext=(-4, 7), textcoords="offset points", ha="right", fontsize=7)
    axes[2].set(xscale="log", ylim=(-4, 104), xlabel="Floods per sensor, 2020-2025", ylabel="Coverage at sensor (%)")
    axes[2].legend(loc="center right", bbox_to_anchor=(1.0, 0.36), handletextpad=0.1)
    for ax in axes[:2]:
        ax.grid(axis="x" if ax is axes[0] else "y", visible=False)
    fig.tight_layout()
    save(fig, "data_coverage")


if __name__ == "__main__":
    for f in (model_comparison, lambda: curves("roc"), lambda: curves("pr"), calibration, importance, windows, spatial,
              baseline, ablation, robustness, tidal, coverage):
        f()
    print("figures written")
