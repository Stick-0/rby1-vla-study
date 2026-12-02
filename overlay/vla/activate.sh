#!/usr/bin/env bash
# Usage: source /home/jm/robot_sim/vla/activate.sh
# Select the isolated VLA environment and this machine's repository paths.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo 'Run with source: source /home/jm/robot_sim/vla/activate.sh' >&2
    exit 1
fi
source /home/jm/miniforge3/etc/profile.d/conda.sh
conda activate lerobot-vla || return
export RBY1_REPOS_ROOT=/home/jm/robot_sim
export RBY1_ISAACLAB_ROOT="$RBY1_REPOS_ROOT/vla/runtime/IsaacLab_RS"
export RBY1_SIM_ROOT="$RBY1_REPOS_ROOT/rby1-sim-isaac"
export RBY1_LEROBOT_ROOT="$RBY1_REPOS_ROOT/lerobot"
export RBY1_PYTHON="$CONDA_PREFIX/bin/python"
export RBY1_LIGHTWHEEL_CACHE="$HOME/.cache/lightwheel_sdk"
export RBY1_DATASETS_ROOT="$RBY1_REPOS_ROOT/vla/datasets"
export HF_HOME="$HOME/.cache/huggingface"
# The desktop shell also configures ROS Python 3.10; this lab uses Python 3.11.
unset PYTHONPATH
export PYTHONNOUSERSITE=1
cd "$RBY1_REPOS_ROOT/lightwheel_rby1_transfer" || return
printf 'VLA ready: %s\nPython: %s\n' "$PWD" "$RBY1_PYTHON"
