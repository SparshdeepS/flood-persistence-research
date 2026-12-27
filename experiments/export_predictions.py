"""One 2025 prediction file per event for the coauthor, then score it with the coauthor's own evaluator."""
import subprocess
import sys

import common as c
import pandas as pd

# Matched pairs: identical model and settings, with and without tidal_sensor.
PAIRS = {"depth_only": ("depth_only", "depth_flag"), "pilot_early": ("pilot_early", "pilot_early_flag"),
         **{f"{m}_water": (f"{m}_water", f"{m}_water_flag") for m in c.TUNABLE}}
SOURCE = {"tidal_only": "ref_tidal_flag"}               # exported column -> column in predictions_2025_tidal.csv
for k, (plain, tidal) in PAIRS.items():
    SOURCE.update({k: plain, f"{k}_tidal": tidal})


def main():
    base = pd.read_csv(c.RESULTS / "validation_predictions.csv")
    base = base.drop(columns=["sensor_id", "start", "storm_id", "sensor_in_train", "y"])
    tidal = pd.read_csv(c.RESULTS / "predictions_2025_tidal.csv")
    both = base.merge(tidal, on="event_no", validate="1:1")
    for a, b in (("depth_only_fixed", "depth_only"), ("pilot_early_fixed", "pilot_early"), ("random_forest_tuned", "random_forest_water"),
                 ("xgboost_tuned", "xgboost_water"), ("logistic_tuned", "logistic_water")):
        assert (both[a] - both[b]).abs().max() < 1e-5, (a, b)     # same model reached by two scripts
    special = [k for k in both if "_train_" in k]        # specialists: blank outside their own sensor type
    c.save(both[["event_no"] + special], "predictions_2025_specialists.csv")
    c.save(both.drop(columns=special), "predictions_2025_all_models.csv")
    c.save(pd.DataFrame({"event_no": tidal.event_no, **{k: tidal[v] for k, v in SOURCE.items()}}), "predictions_2025_main.csv")
    subprocess.run([sys.executable, str(c.ROOT / "pipeline/evaluate.py"), str(c.RESULTS / "predictions_2025_main.csv"), "--out",
                    str(c.RESULTS / "shared_evaluation")], check=True, stdout=subprocess.DEVNULL)
    s = pd.read_csv(c.RESULTS / "shared_evaluation/val_metrics.csv")
    mine = pd.read_csv(c.RESULTS / "tidal_analysis.csv")
    k = s[s.model.isin(SOURCE)].assign(stratum=s.stratum.str.replace(" sensors", ""), model=s.model.map(SOURCE)).merge(mine, on=["model", "stratum"], suffixes=("_his", ""))
    assert len(k) == 5 * len(SOURCE) and (k.auc - k.roc_auc).abs().max() < 1e-3 and (k.brier_his - k.brier).abs().max() < 1e-3
    print(f"coauthor's evaluator agrees on {len(k)} model-stratum scores")


if __name__ == "__main__":
    main()
