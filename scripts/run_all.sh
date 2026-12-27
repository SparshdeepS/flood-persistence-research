#!/bin/sh
# Reproduce every result except the locked 2026 evaluation. About 6 minutes on an Apple M5.
# Usage: sh scripts/run_all.sh [venv_dir]
set -e
PY="${1:-$HOME/.venvs/flood-persistence}/bin/python"
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
for s in optimize_models final_tuning train_models observation_windows feature_ablation spatial_generalization \
         baseline_sensitivity robustness explainability tidal_analysis eligibility_sensitivity \
         missing_data export_folds export_predictions make_figures; do
  echo "== $s"; "$PY" "experiments/$s.py"
done
"$PY" -m pytest -q
