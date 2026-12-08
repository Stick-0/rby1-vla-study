#!/usr/bin/env python3
"""Compute delta normalization from original parquet columns without rewriting data."""
from __future__ import annotations
import argparse
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

from joint_delta_data import (ROOT, RUN, DATASET, PUBLIC_BASE, PUBLIC_SHA, BASE_REVISION, BASELINE_CONFIG,
                             MANIFEST_NAME, STATS_NAME, REPRESENTATION, require, read, sha, write_json,
                             identity, validate_manifest, cancelled)


def raw_columns():
    files = sorted((DATASET/"data").rglob("*.parquet"))
    require(bool(files), "No source parquet")
    columns = {name: [] for name in ("observation.state", "action", "episode_index", "frame_index", "index")}
    for file in files:
        table = pq.read_table(file, columns=list(columns))
        for name in columns:
            dtype = np.float32 if name in ("observation.state", "action") else np.int64
            columns[name].append(np.asarray(table[name].to_pylist(), dtype=dtype))
    values = {name: np.concatenate(parts) for name, parts in columns.items()}
    require(np.array_equal(values["index"], np.arange(188315)), "Noncontiguous original global rows")
    require(values["action"].shape == values["observation.state"].shape == (188315, 16), "Original dimension mismatch")
    require(np.isfinite(values["action"]).all() and np.isfinite(values["observation.state"]).all(), "Nonfinite source")
    return values


def chunk_statistics(values):
    """Population moments over all real (anchor, future-offset) pairs; no RGB decoding."""
    q, action, episodes = values["observation.state"], values["action"], values["episode_index"]
    total = np.zeros(14, dtype=np.float64); squares = total.copy(); count = 0
    minimum = np.full(14, np.inf); maximum = np.full(14, -np.inf)
    lengths = []
    for ep in range(500):
        indices = np.flatnonzero(episodes == ep)
        require(bool(len(indices)) and np.array_equal(indices, np.arange(indices[0], indices[-1]+1)), "Episode ordering changed")
        require(np.array_equal(values["frame_index"][indices], np.arange(len(indices))), "Local frame ordering changed")
        start, end = indices[0], indices[-1]+1; lengths.append(len(indices))
        for offset in range(min(50, len(indices))):
            # Subtraction has the same float32 rounding as the actual torch data transform.
            delta = (action[start+offset:end, :14] - q[start:end-offset, :14]).astype(np.float64)
            count += len(delta); total += delta.sum(0); squares += np.square(delta).sum(0)
            minimum = np.minimum(minimum, delta.min(0)); maximum = np.maximum(maximum, delta.max(0))
    mean = total/count; variance = np.maximum(squares/count-np.square(mean), 0.); std = np.sqrt(variance)
    require(np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all(), "Invalid derived moments")
    return {"mean": mean.tolist(), "std": std.tolist(), "min": minimum.tolist(), "max": maximum.tolist(),
            "valid_pairs": count, "padded_pairs_excluded": 188315*50-count, "episode_lengths": lengths}


def prepare(run):
    run = Path(run).resolve(); cancelled(run)
    if (run/MANIFEST_NAME).exists():
        value, _ = validate_manifest(run)
        return {"status": "PASS", "existing_verified": True, "manifest": str(run/MANIFEST_NAME),
                "valid_pairs": value["normalization_audit"]["valid_pairs"]}
    require(not (run/STATS_NAME).exists(), "Partial preparation exists; inspect before retrying")
    info = read(DATASET/"meta/info.json")
    require((info["total_episodes"], info["total_frames"], info["fps"]) == (500, 188315, 15), "Original dataset mismatch")
    require(sha(PUBLIC_BASE/"model.safetensors") == PUBLIC_SHA, "Public initialization differs")
    values = raw_columns(); derived = chunk_statistics(values)
    original = read(DATASET/"meta/stats.json"); stats = deepcopy(original)
    # Other action summaries describe absolute targets. Do not advertise stale
    # quantiles/min/max as delta summaries; MEAN_STD only consumes these two keys.
    stats["action"] = {name: derived[name]+original["action"][name][14:] for name in ("mean", "std")}
    dataset_identity = {str(p.relative_to(DATASET)): identity(p) for p in sorted(DATASET.rglob("*")) if p.is_file()}
    base_names = ("model.safetensors", "config.json", "policy_preprocessor.json", "policy_postprocessor.json",
                  "policy_preprocessor_step_5_normalizer_processor.safetensors", "policy_postprocessor_step_0_unnormalizer_processor.safetensors")
    source_names = ("joint_delta_data.py", "prepare_joint_delta_data.py", "train_joint_delta.py", "joint_delta.py")
    sources = {str(ROOT/"vla"/name): sha(ROOT/"vla"/name) for name in source_names}
    write_json(run/STATS_NAME, stats)
    manifest = {"schema": "joint-delta-representation-v1", "status": "PASS",
                "created_at": datetime.now().astimezone().isoformat(),
                "action_representation": REPRESENTATION, "anchor": "raw_observation.state_at_chunk_start",
                "definition": "delta[t,h,:14] = absolute_target[t+h,:14] - measured_q[t,:14]; grip unchanged",
                "arm_indices": list(range(14)), "gripper_indices": [14,15], "state_dim": 16, "action_dim": 16,
                "chunk_size": 50, "n_action_steps": 50, "fps": 15,
                "stats_temporal_padding": "excluded", "training_temporal_padding": "episode_end_clamp_original_loss_unchanged",
                "normalization_audit": derived, "action_statistic_fields": ["mean", "std"],
                "normalization_note": "Arm14 moments use real future pairs; absolute gripper2 and all non-action statistics are original. Unused absolute action quantiles/min/max/count omitted.",
                "stats_sha256": sha(run/STATS_NAME), "dataset_root": str(DATASET),
                "dataset_episodes": 500, "dataset_frames": 188315, "dataset_identity": dataset_identity,
                "training_episode_indices": list(range(500)), "validation_episode_indices": [],
                "initial_policy": str(PUBLIC_BASE), "initial_policy_revision": BASE_REVISION,
                "initial_policy_sha256": PUBLIC_SHA,
                "public_base_identity": {name: identity(PUBLIC_BASE/name) for name in base_names},
                "baseline_train_config_sha256": sha(BASELINE_CONFIG), "source_sha256": sources,
                "base_loss_protocol": "Unmodified LeRobot v0.4.3 SmolVLA.forward including existing padding behavior"}
    write_json(run/MANIFEST_NAME, manifest)
    validate_manifest(run)
    return {"status": "PASS", "manifest": str(run/MANIFEST_NAME), "valid_pairs": derived["valid_pairs"],
            "padded_pairs_excluded_from_stats": derived["padded_pairs_excluded"], "source_dataset_written": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    import json
    print(json.dumps(prepare(args.run), ensure_ascii=False))


if __name__ == "__main__": main()
