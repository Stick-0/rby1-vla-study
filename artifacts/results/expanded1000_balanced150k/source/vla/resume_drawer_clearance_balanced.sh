#!/usr/bin/env bash
set -euo pipefail
VLA_CLEARANCE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$VLA_CLEARANCE_DIR/activate.sh"
export PYTHONPATH="$VLA_CLEARANCE_DIR/../lightwheel_rby1_transfer/vla_lab/scripts:$VLA_CLEARANCE_DIR"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec ./run_python.sh "$VLA_CLEARANCE_DIR/run_drawer_clearance_balanced_pipeline.py" --resume "$@"
