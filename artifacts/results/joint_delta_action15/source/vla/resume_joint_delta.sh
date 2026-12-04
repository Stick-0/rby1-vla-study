#!/usr/bin/env bash
# Resume verified checkpoints and committed evaluation episodes for this experiment.
set -euo pipefail
VLA_DELTA_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$VLA_DELTA_DIR/activate.sh"
export PYTHONPATH="$VLA_DELTA_DIR/../lightwheel_rby1_transfer/vla_lab/scripts:$VLA_DELTA_DIR"
exec ./run_python.sh "$VLA_DELTA_DIR/run_joint_delta_pipeline.py" --resume "$@"
