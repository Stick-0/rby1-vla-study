#!/usr/bin/env bash
set -euo pipefail
VLA_ACTION15_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$VLA_ACTION15_DIR/activate.sh"
export PYTHONPATH="$VLA_ACTION15_DIR/../lightwheel_rby1_transfer/vla_lab/scripts:$VLA_ACTION15_DIR"
exec ./run_python.sh "$VLA_ACTION15_DIR/run_joint_delta_action15_pipeline.py" --resume "$@"
