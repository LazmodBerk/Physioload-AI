#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$PROJECT_ROOT/.venv"
PYTHON="${PYTHON:-python3.13}"
SKIP_INSTALL=0

if [[ "${1:-}" == "--skip-install" ]]; then
  SKIP_INSTALL=1
fi

for directory in \
  data/raw/fit3d data/raw/human36m data/raw/mpi_inf_3dhp data/raw/other \
  data/metadata/v1 data/interim/v1 data/processed/v1 data/splits/v1 \
  models/checkpoints/v1 models/calibrators/v1 \
  outputs/predictions/v1 outputs/metrics/v1 outputs/figures/v1 outputs/reports/v1 \
  outputs/logs/v1 outputs/figures/v1/reference_review
do
  mkdir -p "$PROJECT_ROOT/$directory"
done

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  "$PYTHON" -m venv "$VENV_DIR"
fi

if [[ "$SKIP_INSTALL" -eq 0 ]]; then
  "$VENV_DIR/bin/python" -m pip install --upgrade pip
  "$VENV_DIR/bin/python" -m pip install -r "$PROJECT_ROOT/requirements.txt"
  "$VENV_DIR/bin/python" -m pip install -e "$PROJECT_ROOT"
  "$VENV_DIR/bin/python" -m ipykernel install --user --name physioload --display-name "Python (physioload)"
fi

echo "PhysioLoad environment is ready."

