#!/usr/bin/env bash
set -euo pipefail
VLA_BUDGET_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$VLA_BUDGET_DIR/activate.sh"
export PYTHONPATH="$VLA_BUDGET_DIR/../lightwheel_rby1_transfer/vla_lab/scripts:$VLA_BUDGET_DIR"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec ./run_python.sh "$VLA_BUDGET_DIR/run_drawer_budget25k_pipeline.py" --resume "$@"
