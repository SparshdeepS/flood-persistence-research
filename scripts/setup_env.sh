#!/bin/sh
# Create the project environment. Usage: sh scripts/setup_env.sh [venv_dir]
# Default location is outside iCloud Drive so package files are not synced.
set -e
VENV="${1:-$HOME/.venvs/flood-persistence}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -d "$VENV" ] || python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install -q -r "$ROOT/requirements.txt"
# macOS: the LightGBM and XGBoost wheels expect an OpenMP runtime from Homebrew.
# If it is missing, reuse the copy bundled with scikit-learn (this venv only).
if [ "$(uname)" = Darwin ]; then
  SP="$("$VENV/bin/python" -c 'import site; print(site.getsitepackages()[0])')"
  for PKG in lightgbm:lib_lightgbm xgboost:libxgboost; do
    NAME="${PKG%%:*}"; LIB="$SP/$NAME/lib/${PKG##*:}.dylib"
    if ! "$VENV/bin/python" -c "import $NAME" 2>/dev/null; then
      install_name_tool -add_rpath "$SP/sklearn/.dylibs" "$LIB" 2>/dev/null || true
      codesign -f -s - "$LIB" 2>/dev/null
    fi
  done
fi
"$VENV/bin/python" -c "import sklearn, xgboost, lightgbm, catboost, optuna, shap; print('environment OK')"
