"""One 2025 prediction file per event for the coauthor, then score it with the coauthor's own evaluator."""
import subprocess
import sys

import common as c
import pandas as pd

MAIN = ["depth_only", "pilot_early", "pilot_early_flag", "random_forest_water_flag", "xgboost_water_flag", "logistic_water_flag",
        "xgboost_context_flag", "random_forest_water_flag_context", "xgboost_water_flag_context", "random_forest_water_flag_history"]


def main():
    base = pd.read_csv(c.RESULTS / "validation_predictions.csv")
    base = base.drop(columns=["sensor_id", "start", "storm_id", "sensor_in_train", "y"])
    tidal = pd.read_csv(c.RESULTS / "predictions_2025_tidal.csv")
    both = base.merge(tidal, on="event_no", validate="1:1")
    for a, b in (("depth_only_fixed", "depth_only"), ("pilot_early_fixed", "pilot_early"), ("random_forest_tuned", "random_forest_water"),
                 ("xgboost_tuned", "xgboost_water"), ("logistic_tuned", "logistic_water")):
        assert (both[a] - both[b]).abs().max() < 1e-5, (a, b)     # same model reached by two scripts
    c.save(both, "predictions_2025_all_models.csv")
    tuned = [f"{m}_tuned" for m in c.TUNABLE]
    main_file = both[["event_no"] + MAIN + tuned]
    c.save(main_file, "predictions_2025_main.csv")
    subprocess.run([sys.executable, str(c.ROOT / "pipeline/evaluate.py"), str(c.RESULTS / "predictions_2025_main.csv"), "--out",
                    str(c.RESULTS / "shared_evaluation")], check=True, stdout=subprocess.DEVNULL)
    s = pd.read_csv(c.RESULTS / "shared_evaluation/val_metrics.csv")
    mine = pd.read_csv(c.RESULTS / "tidal_analysis.csv")
    k = s.assign(stratum=s.stratum.str.replace(" sensors", "")).merge(mine, on=["model", "stratum"], suffixes=("_his", ""))
    assert len(k) and (k.auc - k.roc_auc).abs().max() < 1e-3 and (k.brier_his - k.brier).abs().max() < 1e-3
    print(f"coauthor's evaluator agrees on {len(k)} model-stratum scores")


if __name__ == "__main__":
    main()
