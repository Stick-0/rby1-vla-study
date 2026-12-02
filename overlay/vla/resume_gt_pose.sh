#!/usr/bin/env bash
set -eo pipefail
gt_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$gt_script_dir/activate.sh" >/dev/null
export PYTHONPATH="$gt_script_dir"
exec /home/jm/miniforge3/envs/lerobot-vla/bin/python "$gt_script_dir/resume_gt_pose_pipeline.py" --resume "$@"
