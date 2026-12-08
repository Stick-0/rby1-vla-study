"""Read-only view of original demonstrations as chunk-anchor joint displacements."""
from __future__ import annotations
from copy import copy, deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "vla/runs/joint_delta_20261203"
DATASET = ROOT / "vla/datasets/vla_lab/merged/RBY1-T1-T10-Oracle"
BASE_REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
PUBLIC_BASE = Path.home()/".cache/huggingface/hub/models--lerobot--smolvla_base/snapshots"/BASE_REVISION
PUBLIC_SHA = "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"
BASELINE_CONFIG = ROOT/"vla/runs/smolvla_t1_t10/checkpoints/025000/pretrained_model/train_config.json"
MANIFEST_NAME = "joint_delta_manifest.json"
STATS_NAME = "joint_delta_stats.json"
REPRESENTATION = "chunk_start_joint_delta_v1"
RENAME = {"observation.images.front": "observation.images.camera1",
          "observation.images.left": "observation.images.camera2",
          "observation.images.right": "observation.images.camera3"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def cancelled(run):
    for parent in (Path(run), *Path(run).parents):
        for name in ("CANCELLED_BY_USER", "CANCEL_PIPELINE", "CANCEL_TRAINING"):
            require(not (parent/name).exists(), f"Cancellation marker: {parent/name}")


def configure_cache(run):
    os.environ["HF_DATASETS_CACHE"] = str(Path(run)/"hf_datasets_cache")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def identity(path):
    path = Path(path); stat = path.stat()
    return {"sha256": sha(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def validate_manifest(run=RUN, *, full_hash=True):
    run = Path(run); value = read(run/MANIFEST_NAME)
    require(value["schema"] == "joint-delta-representation-v1" and value["status"] == "PASS"
            and value["action_representation"] == REPRESENTATION, "Wrong delta representation")
    require(value["dataset_root"] == str(DATASET) and value["dataset_episodes"] == 500
            and value["dataset_frames"] == 188315 and value["fps"] == 15, "Wrong original dataset")
    require(value["chunk_size"] == value["n_action_steps"] == 50 and value["state_dim"] == value["action_dim"] == 16,
            "Wrong delta dimensions")
    require(value["initial_policy_sha256"] == PUBLIC_SHA and value["initial_policy_revision"] == BASE_REVISION,
            "Not initialized from the pinned public base")
    require(sha(run/STATS_NAME) == value["stats_sha256"], "Delta normalization changed")
    stats = read(run/STATS_NAME); original = read(DATASET/"meta/stats.json")
    for key in original:
        if key != "action": require(stats[key] == original[key], f"Original {key} statistics changed")
    require(set(stats["action"]) == {"mean", "std"}, "Delta action normalization must only advertise recomputed mean/std")
    for key in ("mean", "std"):
        arr = np.asarray(stats["action"][key])
        require(arr.shape == (16,) and np.isfinite(arr).all(), "Invalid action statistics")
        require(stats["action"][key][14:] == original["action"][key][14:], "Gripper normalization changed")
    require((np.asarray(stats["action"]["std"]) > 0).all(), "Zero/negative action standard deviation")
    for root, files in ((DATASET, value["dataset_identity"]), (PUBLIC_BASE, value["public_base_identity"])):
        for name, expected in files.items():
            path = root/name; stat = path.stat()
            require(stat.st_size == expected["size"] and stat.st_mtime_ns == expected["mtime_ns"], f"Source identity changed: {path}")
            if full_hash: require(sha(path) == expected["sha256"], f"Source hash changed: {path}")
    for name, expected in value["source_sha256"].items():
        require(sha(name) == expected, f"Delta data source changed: {name}")
    return value, stats


def transform_item(item):
    from joint_delta import absolute_to_delta
    state, actions = item["observation.state"], item["action"]
    require(tuple(state.shape) in ((16,), (1, 16)) and tuple(actions.shape) == (50, 16),
            f"Expected raw state16 or state1x16/action50x16; got {tuple(state.shape)}/{tuple(actions.shape)}")
    require(tuple(item["action_is_pad"].shape) == (50,), "Missing original temporal padding")
    # The upstream factory adds observation_delta_indices=[0], including a
    # length-one time axis. Match SmolVLA.prepare_state's latest observation;
    # preserve the original state/RGB tensors and their temporal dimensions.
    anchor = state[-1] if state.ndim == 2 else state
    result = dict(item)
    result["action"] = absolute_to_delta(actions, anchor)
    require(torch.equal(result["action"][:, 14:], actions[:, 14:]), "Gripper action changed")
    return result


class JointDeltaDataset(Dataset):
    """Delegate camera decoding/indexing; change actions only after chunk assembly."""
    def __init__(self, base, stats):
        self.base = base
        self.meta = copy(base.meta)
        # Preserve factory transformations such as ImageNet camera metadata.
        # Only the action representation and its consumed statistics change.
        self.meta.stats = deepcopy(base.meta.stats)
        self.meta.stats["action"] = deepcopy(stats["action"])

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        return transform_item(self.base[index])

    def __getitems__(self, indices):
        return [self[index] for index in indices]

    def __getattr__(self, name):
        if name == "base": raise AttributeError(name)
        return getattr(self.base, name)


def processor_files(folder):
    folder = Path(folder); names = []
    for stem in ("policy_preprocessor", "policy_postprocessor"):
        name = f"{stem}.json"; names.append(name)
        names += [entry["state_file"] for entry in read(folder/name)["steps"] if entry.get("state_file")]
    require(all(Path(name).name == name for name in names), "Processor references must be local filenames")
    return list(dict.fromkeys(names))


def verify_processors(pre, post, stats):
    """Check exact float32 tensors used by both saved pipeline normalizers."""
    for pipeline, class_name in ((pre, "NormalizerProcessorStep"), (post, "UnnormalizerProcessorStep")):
        found = [step for step in pipeline.steps if type(step).__name__ == class_name]
        require(len(found) == 1, f"Expected one {class_name}")
        step = found[0]
        keys = ("action", "observation.state") if class_name == "NormalizerProcessorStep" else ("action",)
        for key in keys:
            for statistic in ("mean", "std"):
                actual = step._tensor_stats[key][statistic].detach().cpu()
                expected = torch.as_tensor(stats[key][statistic], dtype=torch.float32)
                require(torch.equal(actual, expected), f"Processor statistics differ: {class_name}/{key}/{statistic}")
    return {"status": "PASS", "action_mean_std": "chunk-anchor delta14 + original absolute grip2",
            "state_mean_std": "original16", "comparison": "exact float32 tensor equality"}


def verify_saved_processors(folder, stats):
    from safetensors.torch import load_file
    folder = Path(folder)
    for stem, registry in (("policy_preprocessor", "normalizer_processor"), ("policy_postprocessor", "unnormalizer_processor")):
        entries = [item for item in read(folder/f"{stem}.json")["steps"] if item["registry_name"] == registry]
        require(len(entries) == 1, "Missing saved normalizer")
        item = entries[0]
        require(item["config"]["norm_map"]["ACTION"] == "MEAN_STD", "Action normalization mode changed")
        tensors = load_file(str(folder/item["state_file"]), device="cpu")
        keys = ("action", "observation.state") if stem == "policy_preprocessor" else ("action",)
        for key in keys:
            for statistic in ("mean", "std"):
                require(torch.equal(tensors[f"{key}.{statistic}"], torch.tensor(stats[key][statistic], dtype=torch.float32)),
                        f"Saved processor statistics differ: {stem}/{key}/{statistic}")
    return {name: sha(folder/name) for name in processor_files(folder)}
