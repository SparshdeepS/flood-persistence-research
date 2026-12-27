"""Shared setup for all experiment scripts."""
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Spurious floating-point flags from NumPy 2.0 + Apple Accelerate. Outputs are
# checked for finiteness below and against the pilot scores in tests/.
warnings.filterwarnings("ignore", message=".*encountered in matmul")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data_loader import build_dataset, load_config, load_events, pilot_dataset  # noqa: E402,F401
from src.evaluation import FAST, all_metrics, auc, boot, brier, cluster_draws  # noqa: E402,F401
from src.feature_engineering import ALL_WITH_SAMPLING, GROUPS, PRIMARY, pilot_features  # noqa: E402,F401
from src.models import LABELS, TUNABLE, fit_models, fit_predict, predict_mean  # noqa: E402,F401
from src.preprocessing import chronological_folds  # noqa: E402,F401

RESULTS, FIGURES, MODELS = ROOT / "results", ROOT / "figures", ROOT / "trained_models"
TUNED_PATH = ROOT / "configs/tuned_params.json"


def tuned_params():
    return {k: v["params"] for k, v in json.loads(TUNED_PATH.read_text()).items()}


def predict_named(name, Xtr, ytr, Xev, params=None, seeds=(0,), Ptr=None, Pev=None):
    """Predictions for any model, including the fixed baselines."""
    if name == "constant":
        p = np.full(len(Xev), np.mean(ytr))
    elif name == "depth_only":
        p = fit_predict("logistic", Xtr[["depth_last"]], ytr, Xev[["depth_last"]])
    elif name == "pilot_early":
        p = fit_predict("logistic", Ptr, ytr, Pev, {"log": False})
    else:
        p = fit_predict(name, Xtr[PRIMARY], ytr, Xev[PRIMARY], params, seeds)
    if not np.isfinite(p).all():
        raise FloatingPointError(f"Non-finite predictions from {name}")
    return p


def pilot_frame(meta):
    return pd.DataFrame([pilot_features(t, d) for t, d in zip(meta.t, meta.d)], index=meta.index)


def save(df, name):
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / name, index=False, float_format="%.6g")
    print("saved results/" + name)
