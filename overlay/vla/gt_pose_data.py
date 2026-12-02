"""Original RGB/q/action data with a frame-aligned privileged geometry sidecar.

There is no observation history or auxiliary observer. The original state and
action normalizers remain untouched; GT features already use fixed physical
scales and travel through separately named observation fields unchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from gt_pose_features import FEATURE_NAMES, FEATURE_SCHEMA_SHA256
from prepare_gt_pose_data import verify_manifest as verify_gt_manifest

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "vla/runs/gt_pose_20261202"
DATASET = ROOT / "vla/datasets/vla_lab/merged/RBY1-T1-T10-Oracle"
BASELINE = ROOT / "vla/runs/smolvla_t1_t10/checkpoints/025000/pretrained_model"
ORIGINAL_SHA = "8f6df521bb3292dacdbfb41a9260f24f12f353362666b5c550cbce6851f56812"
SIDECAR = RUN / "gt_pose.npz"
MANIFEST = RUN / "gt_pose_data_manifest.json"
# Set before the lazy LeRobot/datasets imports: all derived Arrow caches belong
# to this run, rather than the user's home or a previous observer experiment.
os.environ["HF_DATASETS_CACHE"] = str(RUN / "hf_datasets_cache")
PAYLOAD = {
    "gt_features": "observation.gt_features",
    "gt_episode_index": "observation.gt_episode_index",
    "gt_frame_index": "observation.gt_frame_index",
    "observation_episode_index": "observation.gt_observation_episode_index",
    "observation_frame_index": "observation.gt_observation_frame_index",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def split_episodes():
    validation = [task * 50 + local for task in range(10) for local in range(45, 50)]
    training = [episode for episode in range(500) if episode not in set(validation)]
    return training, validation


def _identity(path):
    stat = Path(path).stat()
    return {"sha256": sha(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def source_manifest(destination=RUN / "source_manifest.json"):
    gt = verify_gt_manifest(MANIFEST, full_hash=True)
    info = read_json(DATASET / "meta/info.json")
    require((info["total_episodes"], info["total_frames"], info["fps"]) == (500, 188315, 15),
            "Original dataset identity mismatch")
    baseline_files = {str(path.relative_to(BASELINE)): _identity(path)
                      for path in sorted(BASELINE.rglob("*")) if path.is_file()}
    require(baseline_files["model.safetensors"]["sha256"] == ORIGINAL_SHA, "Original 25k checkpoint changed")
    dataset_files = {str(path.relative_to(DATASET)): _identity(path)
                     for path in sorted(DATASET.rglob("*")) if path.is_file()}
    sources = {str(path): _identity(path) for path in (Path(__file__).resolve(), ROOT / "vla/gt_pose_features.py",
                                                     ROOT / "vla/prepare_gt_pose_data.py", MANIFEST, SIDECAR)}
    train, validation = split_episodes()
    result = {"status": "PASS", "dataset_root": str(DATASET), "total_episodes": 500,
              "total_frames": 188315, "fps": 15, "files": {key: value["sha256"] for key, value in dataset_files.items()},
              "dataset_identity": dataset_files, "initial_policy": str(BASELINE),
              "initial_policy_sha256": ORIGINAL_SHA, "baseline_identity": baseline_files,
              "gt_sources": sources, "gt_manifest_path": str(MANIFEST),
              "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
              "train_episode_indices": train, "validation_episode_indices": validation,
              "scene_seeds": gt["scene_seeds"], "gt_supported_frames": gt["supported_frames"],
              "split_note": "Original 450 train / 50 held-out split; all action demonstrations unchanged. Original 25k policy already saw all 500 episodes."}
    write_json(destination, result)
    return result


def validate_source_manifest(path, *, full_hash=True):
    manifest = read_json(path)
    require(manifest["status"] == "PASS" and manifest["dataset_root"] == str(DATASET)
            and manifest["initial_policy"] == str(BASELINE)
            and manifest["initial_policy_sha256"] == ORIGINAL_SHA
            and manifest["feature_schema_sha256"] == FEATURE_SCHEMA_SHA256,
            "Source manifest identity mismatch")
    train, validation = split_episodes()
    require(manifest["train_episode_indices"] == train and manifest["validation_episode_indices"] == validation,
            "Training/validation split changed")
    groups = [(DATASET, manifest["dataset_identity"]), (BASELINE, manifest["baseline_identity"]),
              (Path("/"), manifest["gt_sources"])]
    for root, records in groups:
        for name, identity in records.items():
            source = root / name
            stat = source.stat()
            require(stat.st_size == identity["size"] and stat.st_mtime_ns == identity["mtime_ns"],
                    f"Source identity changed: {source}")
            if full_hash:
                require(sha(source) == identity["sha256"], f"Source SHA changed: {source}")
    verify_gt_manifest(manifest["gt_manifest_path"], full_hash=full_hash)
    return manifest


class GTPoseDataset(Dataset):
    def __init__(self, sidecar_path, episodes):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        sidecar_path = Path(sidecar_path).resolve()
        require(sidecar_path == SIDECAR.resolve(), "Only this experiment's original aligned sidecar is allowed")
        self.manifest = verify_gt_manifest(MANIFEST, full_hash=False)
        require(self.manifest["features_path"] == str(sidecar_path), "Sidecar/manifest mismatch")
        self.episodes = list(episodes)
        require(bool(self.episodes) and len(self.episodes) == len(set(self.episodes))
                and all(type(episode) is int and 0 <= episode < 500 for episode in self.episodes),
                "Episodes must be unique original integer episode IDs")
        with np.load(sidecar_path, allow_pickle=False) as data:
            self.features = data["features"]
            self.feature_valid = data["valid"]
            self.feature_episode_index = data["episode_index"]
            self.feature_frame_index = data["frame_index"]
            self.feature_names = data["feature_names"].tolist()
        require(self.feature_names == FEATURE_NAMES and self.features.shape == (188315, 21), "Feature schema mismatch")
        self.base = LeRobotDataset("local/RBY1-T1-T10-Oracle", root=DATASET, episodes=self.episodes,
                                  delta_timestamps={"action": [step / 15 for step in range(50)]},
                                  video_backend="pyav")

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        item = self.base[index]
        global_index = int(item["index"].item())
        observation_episode = int(item["episode_index"].item())
        observation_frame = int(item["frame_index"].item())
        require(0 <= global_index < len(self.features), "Invalid global frame index")
        feature_episode = int(self.feature_episode_index[global_index])
        feature_frame = int(self.feature_frame_index[global_index])
        require(feature_episode == observation_episode and feature_frame == observation_frame,
                "GT features do not correspond to the current RGB/state observation")
        require(observation_episode in self.episodes, "Episode outside this dataset selection")
        expected_supported = observation_episode // 50 in (0, 2, 6)
        require(bool(self.feature_valid[global_index]) == expected_supported,
                "Missing supported-task GT or unexpected GT on unsupported task")
        feature = self.features[global_index]
        require(np.isfinite(feature).all() and (expected_supported or np.all(feature == 0)),
                "Invalid GT feature vector")
        item[PAYLOAD["gt_features"]] = torch.from_numpy(feature.copy())
        item[PAYLOAD["gt_episode_index"]] = torch.tensor(feature_episode, dtype=torch.int64)
        item[PAYLOAD["gt_frame_index"]] = torch.tensor(feature_frame, dtype=torch.int64)
        item[PAYLOAD["observation_episode_index"]] = torch.tensor(observation_episode, dtype=torch.int64)
        item[PAYLOAD["observation_frame_index"]] = torch.tensor(observation_frame, dtype=torch.int64)
        require(item["observation.state"].shape == (16,) and item["action"].shape == (50, 16),
                "Original single-observation/action50 schema changed")
        return item


def make_dataset(episodes, sidecar_path=SIDECAR):
    return GTPoseDataset(sidecar_path, episodes)


def unpack_batch(batch, device=None):
    """Call after the original preprocessor; GT payload must remain unchanged."""
    kwargs = {name: batch[key] for name, key in PAYLOAD.items()}
    if device is not None:
        kwargs = {name: value.to(device) for name, value in kwargs.items()}
    require(kwargs["gt_features"].ndim == 2 and kwargs["gt_features"].shape[-1] == 21,
            "GT batch must be [B,21]")
    require(kwargs["gt_features"].dtype == torch.float32 and bool(torch.isfinite(kwargs["gt_features"]).all()),
            "GT payload must retain finite float32 physical-scale inputs")
    for kind in ("episode", "frame"):
        feature = kwargs[f"gt_{kind}_index"]
        observation = kwargs[f"observation_{kind}_index"]
        require(feature.dtype == observation.dtype == torch.int64 and feature.ndim == observation.ndim == 1
                and torch.equal(feature, observation), f"GT/observation {kind} identity mismatch")
    ordinary = {key: value for key, value in batch.items() if not key.startswith("observation.gt_")}
    require(ordinary["observation.state"].shape[-1] == 16, "Original normalized q16 must remain unchanged")
    return ordinary, kwargs


def worker_init(worker_id):
    torch.set_num_threads(1)
