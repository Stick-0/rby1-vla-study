"""Read-only history windows over the original demonstrations.

Only RGB, measured joints, actions (training targets), and sidecar annotations
are read. No simulator, oracle phase, object pose, evaluation trajectory, or
episode-relative clock is exposed to the observer.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "vla/datasets/vla_lab/merged/RBY1-T1-T10-Oracle"
BASELINE = ROOT / "vla/runs/smolvla_t1_t10/checkpoints/025000/pretrained_model"
RUN = ROOT / "vla/runs/state_observer_20261201"
os.environ.setdefault("HF_DATASETS_CACHE", str(RUN / "cache/hf_datasets"))
CAMERAS = ("observation.images.front", "observation.images.left", "observation.images.right")
LAGS = (-10, -5, 0)
ORIGINAL_SHA = "8f6df521bb3292dacdbfb41a9260f24f12f353362666b5c550cbce6851f56812"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def split_episodes():
    # Scene/episode-level split, fixed before inspecting observer predictions.
    held_out = [task * 50 + episode for task in range(10) for episode in range(45, 50)]
    train = [episode for episode in range(500) if episode not in set(held_out)]
    return train, held_out


def source_manifest(destination):
    info = read_json(DATASET / "meta/info.json")
    assert info["total_episodes"] == 500 and info["total_frames"] == 188315 and info["fps"] == 15
    assert sha(BASELINE / "model.safetensors") == ORIGINAL_SHA
    files = {str(path.relative_to(DATASET)): sha(path)
             for path in sorted(DATASET.rglob("*")) if path.is_file()}
    seed_records = []
    for task in range(1, 11):
        path = ROOT / f"vla/datasets/vla_lab/T{task}/oracle/meta/keyboard_episodes.json"
        history = read_json(path)
        assert len(history) == 50
        for episode, item in enumerate(history):
            seed = item["initial_layout"]["seed"]
            assert 0 <= seed <= 9999 and item["success"]
            seed_records.append({"task": f"T{task}", "episode": episode,
                                 "merged_episode": (task - 1) * 50 + episode, "scene_seed": seed})
    result = {"dataset_root": str(DATASET), "files": files, "total_episodes": 500,
              "total_frames": 188315, "fps": 15, "scene_seeds": seed_records,
              "initial_policy": str(BASELINE), "initial_policy_sha256": ORIGINAL_SHA,
              "train_episode_indices": split_episodes()[0],
              "aux_validation_episode_indices": split_episodes()[1],
              "split_note": "New observer and additional policy updates use 450 episodes; 50 whole episodes are held out. The original 25k policy previously saw all 500 action demonstrations."}
    write_json(destination, result)
    return result


def validate_source_manifest(path):
    manifest = read_json(path)
    assert manifest["dataset_root"] == str(DATASET)
    assert manifest["initial_policy_sha256"] == sha(BASELINE / "model.safetensors") == ORIGINAL_SHA
    for relative, digest in manifest["files"].items():
        assert sha(DATASET / relative) == digest, f"Dataset changed: {relative}"
    return manifest


class HistoryDataset(Dataset):
    """One current full RGB frame plus small causal RGB/joint history per sample."""

    def __init__(self, label_path, episodes, *, frame_stride=1, labelled_only=False):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        self.labels = np.load(label_path, allow_pickle=False)
        self.target_names = self.labels["target_names"].tolist()
        targets = self.labels["targets"]
        valid = self.labels["valid"]
        assert targets.shape == valid.shape == (188315, len(self.target_names))
        assert np.isfinite(targets).all() and np.isin(targets[valid.astype(bool)], [0, 1]).all()
        deltas = {key: [lag / 15 for lag in LAGS] for key in (*CAMERAS, "observation.state")}
        deltas["action"] = [step / 15 for step in range(50)]
        self.base = LeRobotDataset("local/RBY1-T1-T10-Oracle", root=DATASET,
                                  episodes=episodes, delta_timestamps=deltas,
                                  video_backend="pyav")
        self.indices = list(range(0, len(self.base), frame_stride))
        if labelled_only:
            global_indices = np.asarray(self.base.hf_dataset["index"])
            self.indices = [index for index in self.indices
                            if self.labels["valid"][global_indices[index]].any()]
        assert self.indices, "No usable frames in the requested episode split"

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        from state_observer_policy import history_image_tensor
        item = self.base[self.indices[index]]
        frame_index = int(item["frame_index"].item())
        global_index = int(item["index"].item())
        expected_valid = torch.tensor([frame_index + lag >= 0 for lag in LAGS])
        actual_valid = ~item["observation.state_is_pad"].bool()
        assert torch.equal(expected_valid, actual_valid), "History crossed an episode boundary"
        item["observation.observer_images"] = history_image_tensor([item[key] for key in CAMERAS])
        item["observation.observer_valid"] = expected_valid
        item["observation.observer_targets"] = torch.tensor(self.labels["targets"][global_index], dtype=torch.float32)
        item["observation.observer_target_valid"] = torch.tensor(self.labels["valid"][global_index], dtype=torch.bool)
        # Normalizer processes the whole state history with the original 16D statistics.
        for key in CAMERAS:
            item[key] = item[key][-1]
            item.pop(f"{key}_is_pad", None)
        return item


def unpack_batch(batch):
    history_states = batch["observation.state"]
    assert history_states.ndim == 3 and history_states.shape[1:] == (3, 16)
    inputs = {"history_images": batch["observation.observer_images"],
              "history_states": history_states,
              "history_valid": batch["observation.observer_valid"].bool(),
              "aux_targets": batch["observation.observer_targets"],
              "aux_valid": batch["observation.observer_target_valid"].bool()}
    ordinary = {key: value for key, value in batch.items() if not key.startswith("observation.observer_")}
    ordinary["observation.state"] = history_states[:, -1]
    return ordinary, inputs


def worker_init(worker_id):
    # Avoid video decoder/OpenMP thread explosions in the course's ROS shell.
    torch.set_num_threads(1)

