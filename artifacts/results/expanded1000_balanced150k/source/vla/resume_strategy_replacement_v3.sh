#!/usr/bin/env bash
set -euo pipefail
VLA_STRATEGY_V3_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$VLA_STRATEGY_V3_DIR/activate.sh"
export PYTHONPATH="$VLA_STRATEGY_V3_DIR/../lightwheel_rby1_transfer/vla_lab/scripts:$VLA_STRATEGY_V3_DIR"
exec ./run_python.sh "$VLA_STRATEGY_V3_DIR/run_strategy_replacement_v3.py" --resume "$@"
