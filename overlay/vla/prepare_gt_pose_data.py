#!/usr/bin/env python3
"""Build current-frame privileged pose inputs from original training journals.

This is CPU-only. The original recorder already saved success_state.jsonl at
the same pre-action instant as RGB and q. Replaying physics would introduce
unnecessary drift, so no simulator or replay is used here. Only the explicit
pose-field whitelist in gt_pose_features.extract_features becomes input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from gt_pose_features import FEATURE_NAMES, FEATURE_SCHEMA_SHA256, SUPPORTED_TASKS, extract_features, feature_schema

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "lightwheel_rby1_transfer"
DATASET = ROOT / "vla/datasets/vla_lab/merged/RBY1-T1-T10-Oracle"
RUN = ROOT / "vla/runs/gt_pose_20261202"
TOTAL_FRAMES = 188315
PILOT_FRAMES = 61129


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def source_record(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "sha256": sha256(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def episode_split():
    validation = [task * 50 + local for task in range(10) for local in range(45, 50)]
    training = [episode for episode in range(500) if episode not in set(validation)]
    return training, validation


def validate_alignment(arrays, episode_meta, snapshots, merged_state, merged_action, frame_indices, timestamps):
    """Check the actual raw-to-merged identity and the recorder's frame clocks."""
    sys.path.insert(0, str(REPO / "scripts"))
    import rby1_format
    count = len(merged_state)
    require(len(snapshots) == count == len(arrays["action"]) == len(arrays["observation.state"]),
            "Raw/journal/merged frame count mismatch")
    require(np.array_equal(frame_indices, np.arange(count)), "Merged frame index is not contiguous")
    require(np.array_equal(np.asarray([row["step"] for row in snapshots]), np.arange(count)),
            "GT journal step must exactly equal pre-action frame_index")
    require(np.array_equal(rby1_format.state16(arrays["observation.state"], episode_meta["joint_names"]), merged_state),
            "Original raw state differs from merged state")
    require(np.array_equal(rby1_format.action16(arrays["action"], episode_meta["joint_names"]), merged_action),
            "Original raw action differs from merged action")
    sim = np.asarray(arrays["observation.sim_time"], dtype=float).reshape(count)
    camera = np.asarray(arrays["observation.camera_time"], dtype=float)
    require(camera.shape == (count, 3) and np.isfinite(camera).all() and np.isfinite(sim).all(),
            "Missing/nonfinite camera or simulation timestamps")
    require(count > 1, "Episode too short")
    dt_error = float(np.max(np.abs(np.diff(sim) - 1 / 15)))
    camera_offset = camera[0] - sim[0]
    camera_error = float(np.max(np.abs(camera - sim[:, None] - camera_offset)))
    timestamp_error = float(np.max(np.abs(timestamps - np.arange(count) / 15)))
    require(dt_error < 1e-6 and camera_error < 1e-5 and timestamp_error < 1e-5,
            "Observation timing mismatch")
    return {"raw_state_action_bit_exact": True, "journal_step_equals_frame_index": True,
            "max_sim_dt_error_s": dt_error, "max_camera_clock_drift_s": camera_error,
            "max_merged_timestamp_error_s": timestamp_error}


def prepare(output_dir=RUN):
    import pyarrow.parquet as pq
    started = time.monotonic()
    output_dir = Path(output_dir).resolve()
    require(output_dir.is_relative_to((ROOT / "vla/runs").resolve()), "Output must be a new run artifact directory")
    info_path = DATASET / "meta/info.json"
    info = json.loads(info_path.read_text())
    require((info["total_episodes"], info["total_frames"], info["fps"]) == (500, TOTAL_FRAMES, 15),
            "Original dataset identity mismatch")
    columns = ["index", "episode_index", "frame_index", "task_index", "timestamp", "observation.state", "action"]
    files = sorted((DATASET / "data").rglob("*.parquet"))
    values = {key: [] for key in columns}
    for path in files:
        part = pq.read_table(path, columns=columns).to_pydict()
        for key in values:
            values[key].extend(part[key])
    data = {key: np.asarray(value, dtype=np.float32 if key in ("observation.state", "action") else None)
            for key, value in values.items()}
    del values
    require(np.array_equal(data["index"], np.arange(TOTAL_FRAMES)), "Merged global row order changed")
    require(data["observation.state"].shape == data["action"].shape == (TOTAL_FRAMES, 16), "State/action schema mismatch")
    metadata = {}
    meta_files = sorted((DATASET / "meta/episodes").rglob("*.parquet"))
    for path in meta_files:
        for row in pq.read_table(path).to_pylist():
            metadata[int(row["episode_index"])] = row
    require(set(metadata) == set(range(500)), "Missing/extra original episodes")
    for episode, row in metadata.items():
        begin, end = row["dataset_from_index"], row["dataset_to_index"]
        require(end - begin == row["length"], "Metadata frame range mismatch")
        require(np.all(data["episode_index"][begin:end] == episode)
                and np.all(data["task_index"][begin:end] == episode // 50)
                and np.array_equal(data["frame_index"][begin:end], np.arange(end - begin)),
                "Metadata/global row/task index mismatch")
    source_paths = {info_path, *files, *meta_files, Path(__file__).resolve(), ROOT / "vla/gt_pose_features.py",
                    REPO / "vla_lab/scripts/collect_oracle.py", REPO / "vla_lab/scripts/sim_env.py",
                    REPO / "scripts/keyboard_recorder.py", REPO / "scripts/success_original.py", REPO / "scripts/rby1_format.py"}
    features = np.zeros((TOTAL_FRAMES, len(FEATURE_NAMES)), dtype=np.float32)
    valid = np.zeros(TOTAL_FRAMES, dtype=bool)
    episodes = []
    seed_records = []
    for task_index in range(1, 11):
        task = f"T{task_index}"
        history_path = ROOT / f"vla/datasets/vla_lab/{task}/oracle/meta/keyboard_episodes.json"
        history = json.loads(history_path.read_text())
        source_paths.add(history_path)
        require(len(history) == 50, f"{task}: expected 50 original episodes")
        environment_path = REPO / f"environments/T{task_index:02d}.json"
        environment = json.loads(environment_path.read_text())
        require(environment["Task"] == task, "Environment/task mismatch")
        if task in SUPPORTED_TASKS:
            source_paths.add(environment_path)
            source_paths.add(REPO / environment["usd"])
        for local, history_row in enumerate(history):
            episode = (task_index - 1) * 50 + local
            seed = history_row["initial_layout"]["seed"]
            require(history_row["episode_index"] == local and 0 <= seed <= 9999, "Episode/seed identity mismatch")
            require(history_row["resampled"] is False and history_row["raw_fps"] == 15,
                    "GT extraction requires unchanged original frame sampling")
            seed_records.append({"task": task, "local_episode_index": local, "episode_index": episode, "scene_seed": seed})
            if task not in SUPPORTED_TASKS:
                continue
            row = metadata[episode]
            begin, end = row["dataset_from_index"], row["dataset_to_index"]
            raw = Path(history_row["raw_directory"]).resolve()
            require(raw.is_relative_to((ROOT / f"vla/datasets/vla_lab/{task}/oracle_raw").resolve()),
                    "GT input outside original training recordings")
            trajectory_path, journal_path, episode_path = raw / "trajectory.npz", raw / "success_state.jsonl", raw / "episode.json"
            source_paths.update([trajectory_path, journal_path, episode_path])
            episode_meta = json.loads(episode_path.read_text())
            require(episode_meta["task"] == task and episode_meta["fps"] == 15, "Raw episode task/fps mismatch")
            require(history_row["frames"] == history_row["raw_frames"] == end - begin, "Raw/merged length mismatch")
            with np.load(trajectory_path, allow_pickle=False) as loaded:
                arrays = {key: loaded[key] for key in ("action", "observation.state", "observation.sim_time", "observation.camera_time")}
            snapshots = [json.loads(line) for line in journal_path.read_text().splitlines()]
            alignment = validate_alignment(arrays, episode_meta, snapshots, data["observation.state"][begin:end],
                                           data["action"][begin:end], data["frame_index"][begin:end], data["timestamp"][begin:end])
            for frame, snapshot in enumerate(snapshots):
                value = extract_features(task, snapshot, environment)
                require(value.shape == (len(FEATURE_NAMES),) and value.dtype == np.float32 and np.isfinite(value).all(),
                        "Supported-task feature extraction returned invalid geometry")
                require(value[-1] == 1 and value[-2] == int(task == "T7"), "Feature task flags mismatch")
                features[begin + frame] = value
            valid[begin:end] = True
            episodes.append({"task": task, "local_episode_index": local, "episode_index": episode,
                             "scene_seed": seed, "frames": end - begin, "dataset_from_index": begin,
                             "dataset_to_index": end, "raw_directory": str(raw), "alignment": alignment})
    require(len(episodes) == 150 and int(valid.sum()) == PILOT_FRAMES, "Incomplete pilot GT features")
    require(np.all(features[~valid] == 0), "Unsupported tasks must have exactly zero GT inputs")
    training, validation = episode_split()
    supported_episodes = [row["episode_index"] for row in episodes]
    train_supported = sorted(set(training) & set(supported_episodes))
    val_supported = sorted(set(validation) & set(supported_episodes))
    require(len(training) == 450 and len(validation) == 50 and len(train_supported) == 135 and len(val_supported) == 15,
            "Prespecified training/validation split mismatch")
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_path = output_dir / "gt_pose.npz"
    tmp = feature_path.with_suffix(".npz.tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, features=features, valid=valid, feature_names=np.asarray(FEATURE_NAMES),
                            episode_index=data["episode_index"].astype(np.int64), frame_index=data["frame_index"].astype(np.int64))
    tmp.replace(feature_path)
    schema_path = output_dir / "feature_schema.json"
    write_json(schema_path, feature_schema())
    manifest = {"status": "PASS", "version": 1, "dataset_root": str(DATASET), "features_path": str(feature_path),
                "feature_schema_path": str(schema_path), "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
                "feature_names": FEATURE_NAMES, "shape": list(features.shape), "supported_frames": int(valid.sum()),
                "unsupported_frames": int((~valid).sum()), "supported_tasks": list(SUPPORTED_TASKS),
                "supported_episode_indices": supported_episodes, "train_episode_indices": training,
                "validation_episode_indices": validation, "train_supported_episode_indices": train_supported,
                "validation_supported_episode_indices": val_supported, "scene_seeds": seed_records,
                "episodes": episodes, "sources": [source_record(path) for path in sorted(source_paths)],
                "features_artifact": source_record(feature_path), "schema_artifact": source_record(schema_path),
                "preaction_alignment": {"collector": "collect_oracle.py:120 success.update,121 q,126 capture,127-136 append numeric/RGB/snapshot;142 env.apply",
                                        "recorder": "keyboard_recorder.py:35-55 writes arrays, RGB frame self.count, and one snapshot line before increment",
                                        "camera": "sim_env.capture validates camera clocks without advancing physics",
                                        "result": "Journal step k, RGB frame k, measured state k and target action k are aligned before action k is applied"},
                "normalization": "Fixed physical scaling inside shared extract_features; no fitted statistics or extra state normalization",
                "information_boundary": "Explicit privileged-current-pose experiment; predicate/success flags, contacts, oracle phase, seed and future frames never become policy inputs",
                "unsupported_policy": "Other 7 tasks retain original action training with all 21 features exactly zero; valid=False indicates absent GT extension, not skipped action rows",
                "validation_caveat": "Original 25k baseline saw all 500 action demonstrations. Additional updates use 450, with local episodes45..49 held out in every task.",
                "replay_used": False, "simulator_launched": False, "elapsed_seconds": time.monotonic() - started}
    manifest_path = output_dir / "gt_pose_data_manifest.json"
    write_json(manifest_path, manifest)
    verify_manifest(manifest_path, full_hash=True)
    write_json(output_dir / "prepare_gt_pose_receipt.json", {"status": "PASS", "manifest_path": str(manifest_path),
               "manifest_sha256": sha256(manifest_path), "features_sha256": manifest["features_artifact"]["sha256"],
               "shape": list(features.shape), "supported_episodes": 150, "supported_frames": int(valid.sum()),
               "raw_state_action_exact": True, "source_hashes_verified": True, "serialized_roundtrip_verified": True,
               "preaction_alignment_verified": True, "simulator_launched": False})
    return manifest


def verify_manifest(manifest_path, *, full_hash=False):
    manifest = json.loads(Path(manifest_path).read_text())
    require(manifest["status"] == "PASS" and manifest["dataset_root"] == str(DATASET), "Manifest identity mismatch")
    require(manifest["feature_schema_sha256"] == FEATURE_SCHEMA_SHA256 and manifest["feature_names"] == FEATURE_NAMES,
            "Shared GT feature schema changed")
    for record in [*manifest["sources"], manifest["features_artifact"], manifest["schema_artifact"]]:
        path = Path(record["path"])
        stat = path.stat()
        require(stat.st_size == record["size"] and stat.st_mtime_ns == record["mtime_ns"], f"Source changed: {path}")
        if full_hash or record in (manifest["features_artifact"], manifest["schema_artifact"]):
            require(sha256(path) == record["sha256"], f"SHA mismatch: {path}")
    with np.load(manifest["features_path"], allow_pickle=False) as values:
        require(values["features"].shape == (TOTAL_FRAMES, len(FEATURE_NAMES)) and values["features"].dtype == np.float32,
                "Feature shape/dtype mismatch")
        require(values["valid"].shape == (TOTAL_FRAMES,) and values["valid"].dtype == np.bool_, "Validity shape/dtype mismatch")
        require(values["feature_names"].tolist() == FEATURE_NAMES, "Feature names mismatch")
        require(np.isfinite(values["features"]).all() and np.all(values["features"][~values["valid"]] == 0),
                "Nonfinite feature or nonzero unsupported feature")
        expected_valid = np.isin(values["episode_index"], manifest["supported_episode_indices"])
        require(np.array_equal(values["valid"], expected_valid) and int(expected_valid.sum()) == PILOT_FRAMES,
                "GT validity/episode selection mismatch")
        require(values["episode_index"].dtype == values["frame_index"].dtype == np.int64, "Identity dtype mismatch")
        for row in manifest["episodes"]:
            begin, end = row["dataset_from_index"], row["dataset_to_index"]
            require(np.all(values["episode_index"][begin:end] == row["episode_index"])
                    and np.array_equal(values["frame_index"][begin:end], np.arange(end - begin)),
                    "Serialized feature frame identity mismatch")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RUN)
    parser.add_argument("--verify", type=Path, help="Verify existing manifest; do not prepare data")
    parser.add_argument("--full-hash", action="store_true")
    args = parser.parse_args()
    result = verify_manifest(args.verify, full_hash=args.full_hash) if args.verify else prepare(args.output_dir)
    print(json.dumps({key: result[key] for key in ("status", "shape", "supported_frames", "unsupported_frames", "features_path", "feature_schema_sha256")}, indent=2))


if __name__ == "__main__":
    main()
