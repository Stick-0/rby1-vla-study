#!/usr/bin/env bash
set -euo pipefail
VLA_EXPANDED_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$VLA_EXPANDED_DIR/activate.sh"
export PYTHONPATH="$VLA_EXPANDED_DIR/../lightwheel_rby1_transfer/vla_lab/scripts:$VLA_EXPANDED_DIR"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec ./run_python.sh "$VLA_EXPANDED_DIR/run_expanded1000_pipeline.py" --resume "$@"
