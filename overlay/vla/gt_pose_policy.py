"""Privileged GT-pose conditioning beside an unchanged SmolVLA implementation.

The caller owns the explicit feature schema and its physical normalization.
Features never pass through the original joint-state normalizer. Their episode
and frame identity must match the current observation, even between replans.
Only the original action loss is used; there is no auxiliary observer or loss.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

import torch
from torch import Tensor, nn


ARCHITECTURE_VERSION = 1
MANIFEST_NAME = "gt_pose_manifest.json"
MARKER_NAME = "REQUIRES_GT_POSE_LOADER"
LOADER_NAME = "gt_pose_policy.load_gt_pose_policy"
STATE_KEY = "observation.state"
FEATURE_SOURCE_PATH = Path(__file__).resolve().with_name("gt_pose_features.py")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


@dataclass
class GTPoseConfig:
    feature_names: list[str]
    feature_schema_sha256: str
    conditioning_gate: int = 1
    feature_schema_version: int = 1
    state_dim: int = 16
    conditioning_dim: int = 16
    architecture_version: int = ARCHITECTURE_VERSION

    def __post_init__(self):
        self.feature_names = list(self.feature_names)
        _require(bool(self.feature_names) and all(isinstance(name, str) and name for name in self.feature_names)
                 and len(set(self.feature_names)) == len(self.feature_names),
                 "Feature names must be nonempty, unique strings in schema order")
        _require(self.feature_names[-1] == "gt_supported_task",
                 "The final GT feature must be the explicit gt_supported_task flag")
        _require(isinstance(self.feature_schema_sha256, str) and len(self.feature_schema_sha256) == 64
                 and all(char in "0123456789abcdef" for char in self.feature_schema_sha256),
                 "An exact lowercase SHA256 of the feature schema is required")
        _require(type(self.conditioning_gate) is int and self.conditioning_gate in (0, 1),
                 "Conditioning gate must be integer zero or one")
        _require(type(self.feature_schema_version) is int and self.feature_schema_version > 0,
                 "Feature schema version must be a positive integer")
        _require(self.state_dim == self.conditioning_dim == 16,
                 "The original 16D normalized joints and 16D condition must form 32D state")
        _require(self.architecture_version == ARCHITECTURE_VERSION, "Unsupported GT-pose architecture")

    @property
    def feature_dim(self):
        return len(self.feature_names)


class GTPosePolicy(nn.Module):
    """Zero-initialized GT feature projection, preserving the original action queue."""

    def __init__(self, base_policy: nn.Module, gt_pose_config: GTPoseConfig):
        super().__init__()
        self.base_policy = base_policy
        self.gt_pose_config = gt_pose_config
        _require(self.config.max_state_dim == 32, "Original policy must accept padded 32D state")
        _require(self.config.chunk_size == self.config.n_action_steps == 50,
                 "This experiment must retain chunk50/action50")
        self.conditioning_projection = nn.Linear(gt_pose_config.feature_dim, gt_pose_config.conditioning_dim)
        nn.init.zeros_(self.conditioning_projection.weight)
        nn.init.zeros_(self.conditioning_projection.bias)
        self.last_gt_pose = None

    @property
    def config(self):
        return self.base_policy.config

    def get_optim_params(self):
        return self.parameters()

    def reset(self):
        self.base_policy.reset()
        self.last_gt_pose = None

    def _check_get_actions_condition(self):
        return self.base_policy._check_get_actions_condition()

    @staticmethod
    def _check_identity(feature, observation, batch_size, label):
        for value in (feature, observation):
            _require(isinstance(value, Tensor) and value.shape == (batch_size,)
                     and value.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8),
                     f"{label} identity must be an integer tensor [batch]")
            _require(bool((value >= 0).all()), f"{label} identity cannot be missing or negative")
        _require(torch.equal(feature, observation.to(feature.device)),
                 f"GT features have stale or mismatched {label} identity")

    def _condition(self, batch, *, gt_features, gt_frame_index, gt_episode_index,
                   observation_frame_index, observation_episode_index):
        current = batch[STATE_KEY]
        _require(isinstance(current, Tensor), "Current normalized state must be a tensor")
        if current.ndim == 3:
            _require(current.shape[1] == 1, "Main policy must keep n_obs_steps=1")
            current = current[:, 0]
        _require(current.ndim == 2 and current.shape[-1] == 16 and current.is_floating_point()
                 and bool(torch.isfinite(current).all()),
                 "Actual preprocessed state must be finite [batch,16], regardless of stale config metadata")
        _require(isinstance(gt_features, Tensor) and gt_features.shape == (len(current), self.gt_pose_config.feature_dim)
                 and gt_features.is_floating_point() and gt_features.device == current.device
                 and bool(torch.isfinite(gt_features).all()),
                 "GT features must be a complete finite floating tensor [batch,feature_dim] on the state device")
        self._check_identity(gt_frame_index, observation_frame_index, len(current), "frame")
        self._check_identity(gt_episode_index, observation_episode_index, len(current), "episode")
        supported = gt_features[:, -1:]
        _require(bool(((supported == 0) | (supported == 1)).all()),
                 "gt_supported_task must be exactly zero or one")
        context = self.conditioning_projection(gt_features.to(self.conditioning_projection.weight.dtype))
        # Keep unsupported tasks exactly baseline-compatible even after the
        # learned projection bias becomes nonzero on supported tasks.
        context = context * self.gt_pose_config.conditioning_gate * supported.to(context.dtype)
        _require(bool(torch.isfinite(context).all()), "Nonfinite GT conditioning state")
        conditioned = dict(batch)
        conditioned[STATE_KEY] = torch.cat((current, context.to(current.dtype)), dim=-1)
        return conditioned, context

    def forward(self, batch, *, gt_features, gt_frame_index, gt_episode_index,
                observation_frame_index, observation_episode_index, noise=None, time=None, reduction="mean"):
        _require(reduction in ("mean", "none"), "Unsupported loss reduction")
        conditioned, context = self._condition(
            batch, gt_features=gt_features, gt_frame_index=gt_frame_index, gt_episode_index=gt_episode_index,
            observation_frame_index=observation_frame_index, observation_episode_index=observation_episode_index)
        loss, base_metrics = self.base_policy.forward(conditioned, noise=noise, time=time, reduction=reduction)
        metrics = dict(base_metrics or {})
        metrics.update(loss=float(loss.detach().mean()), loss_action=float(loss.detach().mean()),
                       conditioning_gate=self.gt_pose_config.conditioning_gate,
                       conditioning_abs_mean=float(context.detach().abs().mean()))
        return loss, metrics

    @torch.no_grad()
    def select_action(self, batch, *, gt_features, gt_frame_index, gt_episode_index,
                      observation_frame_index, observation_episode_index, noise=None, **kwargs):
        self.eval()
        start = time.perf_counter()
        conditioned, context = self._condition(
            batch, gt_features=gt_features, gt_frame_index=gt_frame_index, gt_episode_index=gt_episode_index,
            observation_frame_index=observation_frame_index, observation_episode_index=observation_episode_index)
        # CPU copies include completed conditioning work in the recorded wall time.
        features = gt_features.detach().cpu()
        condition_l2 = context.detach().norm(dim=-1).cpu()
        self.last_gt_pose = {
            "features": features, "condition_l2": condition_l2,
            "conditioning_wall_ms": (time.perf_counter() - start) * 1000,
            "updated": True, "conditioning_gate": self.gt_pose_config.conditioning_gate,
            "feature_frame_index": gt_frame_index.detach().cpu(),
            "feature_episode_index": gt_episode_index.detach().cpu(),
            "feature_schema_sha256": self.gt_pose_config.feature_schema_sha256,
        }
        return self.base_policy.select_action(conditioned, noise=noise, **kwargs)

    def save_pretrained(self, save_directory):
        """Save both model parts. Caller copies the unchanged baseline processors."""
        from safetensors.torch import save_file

        directory = Path(save_directory)
        directory.mkdir(parents=True, exist_ok=True)
        reserved = {"model.safetensors", "config.json", "gt_pose.safetensors", "gt_pose_config.json",
                    MANIFEST_NAME, MARKER_NAME}
        _require(not any((directory / name).exists() for name in reserved), "Refuse to overwrite a policy checkpoint")
        _require(FEATURE_SOURCE_PATH.is_file(), "GT feature implementation is required when saving")
        self.base_policy.save_pretrained(directory)
        save_file({key: value.detach().cpu().contiguous()
                   for key, value in self.conditioning_projection.state_dict().items()},
                  str(directory / "gt_pose.safetensors"))
        _json(directory / "gt_pose_config.json", asdict(self.gt_pose_config))
        (directory / MARKER_NAME).write_text(f"Load with {LOADER_NAME} only. Privileged GT inputs are mandatory.\n")
        files = {name: _sha(directory / name) for name in sorted(reserved - {MANIFEST_NAME})}
        manifest = {"schema_version": 1, "architecture_version": ARCHITECTURE_VERSION,
                    "loader": LOADER_NAME, "required_marker": MARKER_NAME, "file_sha256": files,
                    "base_model_sha256": files["model.safetensors"],
                    "gt_pose_model_sha256": files["gt_pose.safetensors"],
                    "conditioning_gate": self.gt_pose_config.conditioning_gate,
                    "feature_names": self.gt_pose_config.feature_names,
                    "feature_dim": self.gt_pose_config.feature_dim,
                    "feature_schema_sha256": self.gt_pose_config.feature_schema_sha256,
                    "feature_schema_version": self.gt_pose_config.feature_schema_version,
                    "actual_state_dim": 16, "conditioned_state_dim": 32,
                    "input_kind": "privileged_ground_truth", "auxiliary_loss": False,
                    "normalization": "Original base pre/postprocessor for joints/actions; GT schema normalization supplied separately",
                    "base_input_metadata_note": "Original config may declare 6D state; runtime requires actual normalized 16D without changing original metadata",
                    "feature_source_sha256": _sha(FEATURE_SOURCE_PATH),
                    "source_sha256": _sha(Path(__file__).resolve())}
        _json(directory / MANIFEST_NAME, manifest)
        return manifest


def validate_gt_pose_checkpoint(path, *, expected_schema_sha256=None):
    directory = Path(path).expanduser().resolve(strict=True)
    _require((directory / MANIFEST_NAME).is_file() and (directory / MARKER_NAME).is_file(),
             "Not a complete GT-pose checkpoint; its own loader is required")
    manifest = json.loads((directory / MANIFEST_NAME).read_text())
    _require(manifest.get("schema_version") == 1 and manifest.get("architecture_version") == ARCHITECTURE_VERSION
             and manifest.get("loader") == LOADER_NAME and manifest.get("required_marker") == MARKER_NAME,
             "Unknown GT-pose checkpoint format")
    required = {"model.safetensors", "config.json", "gt_pose.safetensors", "gt_pose_config.json", MARKER_NAME}
    _require(set(manifest.get("file_sha256", {})) == required, "GT-pose checkpoint file manifest is incomplete")
    for name, expected in manifest["file_sha256"].items():
        _require((directory / name).is_file() and _sha(directory / name) == expected,
                 f"GT-pose checkpoint hash mismatch: {name}")
    _require(manifest.get("base_model_sha256") == manifest["file_sha256"]["model.safetensors"]
             and manifest.get("gt_pose_model_sha256") == manifest["file_sha256"]["gt_pose.safetensors"],
             "Policy model identity differs from file manifest")
    config = GTPoseConfig(**json.loads((directory / "gt_pose_config.json").read_text()))
    for name in ("conditioning_gate", "feature_names", "feature_dim", "feature_schema_sha256", "feature_schema_version"):
        _require(manifest.get(name) == getattr(config, name), f"GT-pose manifest differs: {name}")
    _require(manifest.get("actual_state_dim") == 16 and manifest.get("conditioned_state_dim") == 32
             and manifest.get("input_kind") == "privileged_ground_truth" and manifest.get("auxiliary_loss") is False,
             "GT-pose input/loss protocol differs")
    if expected_schema_sha256 is not None:
        _require(config.feature_schema_sha256 == expected_schema_sha256, "GT feature schema does not match this checkpoint")
    _require(manifest.get("source_sha256") == _sha(Path(__file__).resolve()),
             "GT-pose implementation differs from the saved checkpoint implementation")
    _require(FEATURE_SOURCE_PATH.is_file() and manifest.get("feature_source_sha256") == _sha(FEATURE_SOURCE_PATH),
             "GT feature implementation differs from the saved checkpoint implementation")
    return manifest, config


def load_gt_pose_policy(path, device="cpu", *, expected_schema_sha256=None):
    """Strictly load both the base and projection; never silently drop GT weights."""
    from safetensors.torch import load_file
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    directory = Path(path).expanduser().resolve(strict=True)
    manifest, gt_config = validate_gt_pose_checkpoint(directory, expected_schema_sha256=expected_schema_sha256)
    base_config = PreTrainedConfig.from_pretrained(directory)
    _require(base_config.type == "smolvla", "GT-pose checkpoint must contain a SmolVLA base")
    base_config.device = str(device)
    base = SmolVLAPolicy.from_pretrained(directory, config=base_config, strict=True, local_files_only=True)
    wrapper = GTPosePolicy(base, gt_config)
    wrapper.conditioning_projection.load_state_dict(load_file(str(directory / "gt_pose.safetensors"), device="cpu"), strict=True)
    wrapper.to(device).eval()
    wrapper.reset()
    return wrapper, manifest
