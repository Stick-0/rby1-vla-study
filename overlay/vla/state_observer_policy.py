"""Separate temporal observer experiment; original SmolVLA sources stay unchanged.

All observation histories are causal and supplied explicitly by the caller. The
observer predicts auxiliary state from RGB and normalized joint histories. Only
its predicted probabilities condition actions; labels are loss targets only.
Use ``load_observer_policy`` for these checkpoints, never the stock policy loader.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


ARCHITECTURE_VERSION = 1
MANIFEST_NAME = "observer_manifest.json"
MARKER_NAME = "REQUIRES_STATE_OBSERVER_LOADER"
STATE_KEY = "observation.state"
CAMERAS = ("camera1", "camera2", "camera3")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


@dataclass
class ObserverConfig:
    target_names: list[str]
    conditioning_gate: int = 1
    aux_loss_weight: float = 0.1
    history_lags: tuple[int, ...] = (-10, -5, 0)
    image_size: int = 96
    visual_dim: int = 32
    hidden_dim: int = 64
    state_dim: int = 16
    conditioning_dim: int = 16
    positive_weights: list[float] | None = None
    architecture_version: int = ARCHITECTURE_VERSION

    def __post_init__(self):
        self.target_names = list(self.target_names)
        self.history_lags = tuple(self.history_lags)
        _require(bool(self.target_names) and all(isinstance(x, str) and x for x in self.target_names)
                 and len(set(self.target_names)) == len(self.target_names), "Target names must be unique nonempty strings")
        _require(self.conditioning_gate in (0, 1), "Conditioning gate must be exactly 0 or 1")
        _require(self.history_lags == (-10, -5, 0), "This experiment fixes causal history lags at [-10,-5,0]")
        _require(self.image_size == 96 and self.state_dim == self.conditioning_dim == 16,
                 "This experiment requires 96px images and 16D state/conditioning")
        _require(self.visual_dim > 0 and self.hidden_dim > 0, "Observer widths must be positive")
        _require(0 <= self.aux_loss_weight < float("inf"), "Auxiliary loss weight must be finite and nonnegative")
        _require(self.architecture_version == ARCHITECTURE_VERSION, "Unsupported observer architecture")
        if self.positive_weights is not None:
            _require(len(self.positive_weights) == len(self.target_names)
                     and all(0 < x < float("inf") for x in self.positive_weights), "Invalid positive label weights")


def history_image_tensor(images: dict[str, Tensor] | list[Tensor] | tuple[Tensor, ...], image_size=96) -> Tensor:
    """Convert three CHW RGB views to one shared aspect-preserving thumbnail format.

    Inputs have shape ``[...,3,H,W]``; leading dimensions may be batch, time,
    or both. Output is ``[...,view=3,RGB=3,96,96]``. Uint8 is divided by 255;
    floating inputs must already be finite in [0,1]. Padding is top/left, zero.
    Training and evaluation must both use this function, before image normalization.
    """
    _require(image_size == 96, "Observer thumbnail size is fixed at 96")
    if isinstance(images, dict):
        keys = CAMERAS if all(key in images for key in CAMERAS) else tuple(f"observation.images.{key}" for key in CAMERAS)
        _require(all(key in images for key in keys), "All three observer camera views are required")
        views = [images[key] for key in keys]
    else:
        views = list(images)
    _require(len(views) == 3, "Exactly three camera views are required")
    output, leading, device = [], None, None
    for view in views:
        view = torch.as_tensor(view)
        _require(view.ndim >= 3 and view.shape[-3] == 3 and view.shape[-2] > 0 and view.shape[-1] > 0,
                 "Images must have shape [...,3,H,W]")
        if leading is None:
            leading, device = tuple(view.shape[:-3]), view.device
        _require(tuple(view.shape[:-3]) == leading and view.device == device, "Camera batch shapes/devices differ")
        if view.dtype == torch.uint8:
            view = view.float() / 255.0
        else:
            _require(view.is_floating_point(), "Images must be uint8 or floating [0,1]")
            view = view.float()
        _require(bool(torch.isfinite(view).all()) and bool((view >= 0).all()) and bool((view <= 1).all()),
                 "Observer RGB must be finite in [0,1]")
        height, width = view.shape[-2:]
        ratio = max(height / image_size, width / image_size)
        resized_h, resized_w = max(1, int(height / ratio)), max(1, int(width / ratio))
        resized = F.interpolate(view.reshape(-1, 3, height, width), size=(resized_h, resized_w),
                                mode="bilinear", align_corners=False)
        padded = F.pad(resized, (image_size - resized_w, 0, image_size - resized_h, 0), value=0)
        output.append(padded.reshape(*leading, 3, image_size, image_size))
    return torch.stack(output, dim=-4)


class TemporalStateObserver(nn.Module):
    def __init__(self, config: ObserverConfig):
        super().__init__()
        self.config = config
        self.visual_encoder = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, config.visual_dim), nn.SiLU(),
        )
        self.temporal_encoder = nn.GRUCell(3 * config.visual_dim + config.state_dim, config.hidden_dim)
        self.auxiliary_head = nn.Linear(config.hidden_dim, len(config.target_names))
        self.condition_projection = nn.Linear(len(config.target_names), config.conditioning_dim)
        # At initialization, both candidates exactly preserve the padded-zero
        # state input of the original policy; all original weights are untouched.
        nn.init.zeros_(self.condition_projection.weight)
        nn.init.zeros_(self.condition_projection.bias)
        weights = config.positive_weights or [1.0] * len(config.target_names)
        self.register_buffer("positive_weights", torch.tensor(weights, dtype=torch.float32))

    def forward(self, images: Tensor, states: Tensor, valid: Tensor) -> dict[str, Tensor]:
        batch, steps = states.shape[:2]
        expected = (batch, len(self.config.history_lags), 3, 3, self.config.image_size, self.config.image_size)
        _require(tuple(images.shape) == expected and tuple(states.shape) == (batch, steps, self.config.state_dim),
                 "Observer history tensor shapes differ from the configured protocol")
        _require(steps == len(self.config.history_lags) and valid.shape == (batch, steps) and valid.dtype == torch.bool,
                 "History valid mask must be bool [batch,3]")
        _require(images.device == states.device == valid.device and images.is_floating_point()
                 and states.is_floating_point(), "Observer histories must share a device and be floating tensors")
        _require(bool(torch.isfinite(images).all()) and bool(torch.isfinite(states).all()), "Nonfinite observer history")
        _require(bool((images >= 0).all()) and bool((images <= 1).all()), "Observer images must remain in [0,1]")
        _require(bool(valid[:, -1].all()), "Current observation must always be valid")
        _require(not bool((valid[:, :-1] & ~valid[:, 1:]).any()), "History validity must be a causal valid suffix")
        dtype = next(self.parameters()).dtype
        visual = self.visual_encoder(images.to(dtype=dtype).reshape(batch * steps * 3, 3,
                                                                   self.config.image_size, self.config.image_size))
        visual = visual.reshape(batch, steps, 3 * self.config.visual_dim)
        features = torch.cat((visual, states.to(dtype=dtype)), dim=-1)
        hidden = features.new_zeros(batch, self.config.hidden_dim)
        for index in range(steps):
            proposal = self.temporal_encoder(features[:, index], hidden)
            hidden = torch.where(valid[:, index, None], proposal, hidden)
        logits = self.auxiliary_head(hidden)
        probabilities = torch.sigmoid(logits)
        context = self.condition_projection(probabilities)
        return {"logits": logits, "probabilities": probabilities, "context": context}


class StateObserverPolicy(nn.Module):
    """SmolVLA plus a separate observer, with the base action queue unchanged."""

    def __init__(self, base_policy: nn.Module, observer_config: ObserverConfig):
        super().__init__()
        self.base_policy = base_policy
        self.observer_config = observer_config
        self.observer = TemporalStateObserver(observer_config)
        self.last_observer: dict[str, Any] | None = None
        _require(self.config.max_state_dim == 32, "The original policy must accept padded 32D state")
        _require(self.config.chunk_size == self.config.n_action_steps == 50, "Keep chunk50/action50 unchanged")

    @property
    def config(self):
        return self.base_policy.config

    def get_optim_params(self):
        return self.parameters()

    def reset(self):
        self.base_policy.reset()
        self.last_observer = None

    def _check_get_actions_condition(self):
        return self.base_policy._check_get_actions_condition()

    def _condition(self, batch, history_images, history_states, history_valid):
        current = batch[STATE_KEY]
        if current.ndim == 3:
            _require(current.shape[1] == 1, "Main policy observation must remain n_obs_steps=1")
            current = current[:, 0]
        _require(current.ndim == 2 and current.shape[-1] == 16 and bool(torch.isfinite(current).all()),
                 "Actual preprocessed state must be finite [batch,16], regardless of stale config shape metadata")
        _require(history_states.shape == (len(current), len(self.observer_config.history_lags), 16),
                 "Normalized state history has the wrong shape")
        _require(torch.allclose(history_states[:, -1], current, rtol=0, atol=1e-6),
                 "Current normalized state differs between policy and observer")
        outputs = self.observer(history_images, history_states, history_valid)
        context = outputs["context"] * self.observer_config.conditioning_gate
        _require(bool(torch.isfinite(context).all()), "Nonfinite predicted conditioning state")
        conditioned = dict(batch)
        # This is AFTER preprocessing. The original 16D mean/std is never applied
        # to these 16 additional coordinates, and labels never enter this tensor.
        conditioned[STATE_KEY] = torch.cat((current, context.to(dtype=current.dtype)), dim=-1)
        return conditioned, outputs, context

    def forward(self, batch, *, history_images, history_states, history_valid,
                aux_targets, aux_valid, noise=None, time=None, reduction="mean"):
        _require(reduction in ("mean", "none"), "Unsupported loss reduction")
        conditioned, outputs, context = self._condition(batch, history_images, history_states, history_valid)
        action_loss, base_metrics = self.base_policy.forward(conditioned, noise=noise, time=time, reduction=reduction)
        logits = outputs["logits"]
        _require(aux_targets.shape == aux_valid.shape == logits.shape and aux_valid.dtype == torch.bool,
                 "Auxiliary labels and valid mask must match [batch,target_count]")
        _require(aux_targets.device == logits.device == aux_valid.device, "Auxiliary label devices differ")
        selected = aux_targets[aux_valid]
        _require(bool(torch.isfinite(selected).all()) and bool(((selected >= 0) & (selected <= 1)).all()),
                 "Valid auxiliary target probabilities must be finite in [0,1]")
        targets = torch.where(aux_valid, aux_targets.to(dtype=logits.dtype), torch.zeros_like(logits))
        elementwise = F.binary_cross_entropy_with_logits(logits, targets, reduction="none",
                                                         pos_weight=self.observer.positive_weights)
        masked = elementwise * aux_valid
        if reduction == "none":
            aux_loss = masked.sum(dim=-1) / aux_valid.sum(dim=-1).clamp_min(1)
        else:
            aux_loss = masked.sum() / aux_valid.sum().clamp_min(1)
        loss = action_loss + self.observer_config.aux_loss_weight * aux_loss
        valid_count = int(aux_valid.sum().detach())
        accurate = ((outputs["probabilities"] >= .5) == (targets >= .5)) & aux_valid
        metrics = dict(base_metrics or {})
        metrics.update(loss=float(loss.detach().mean()), loss_action=float(action_loss.detach().mean()),
                       loss_aux=float(aux_loss.detach().mean()), aux_valid_count=valid_count,
                       aux_accuracy=float(accurate.sum().detach()) / max(valid_count, 1),
                       conditioning_gate=self.observer_config.conditioning_gate,
                       conditioning_abs_mean=float(context.detach().abs().mean()),
                       aux_probability_mean=outputs["probabilities"].detach().mean(dim=0).cpu().tolist())
        return loss, metrics

    @torch.no_grad()
    def select_action(self, batch, *, history_images, history_states, history_valid, noise=None, **kwargs):
        self.eval()
        start = time.perf_counter()
        conditioned, outputs, context = self._condition(batch, history_images, history_states, history_valid)
        # The CPU copies synchronize prediction work, so this wall time includes
        # completed observer inference but excludes action expert inference.
        probabilities = outputs["probabilities"].detach().cpu()
        condition_l2 = context.detach().norm(dim=-1).cpu()
        self.last_observer = {"probabilities": probabilities, "condition_l2": condition_l2,
                              "observer_wall_ms": (time.perf_counter() - start) * 1000,
                              "updated": True, "conditioning_gate": self.observer_config.conditioning_gate}
        return self.base_policy.select_action(conditioned, noise=noise, **kwargs)

    def save_pretrained(self, save_directory):
        """Save original-format base tensors plus strict observer sidecar files."""
        from safetensors.torch import save_file

        directory = Path(save_directory)
        directory.mkdir(parents=True, exist_ok=True)
        reserved = ["model.safetensors", "config.json", "observer.safetensors", "observer_config.json", MANIFEST_NAME, MARKER_NAME]
        _require(not any((directory / name).exists() for name in reserved), "Refuse to overwrite a policy checkpoint")
        self.base_policy.save_pretrained(directory)
        save_file({key: value.detach().cpu().contiguous() for key, value in self.observer.state_dict().items()},
                  str(directory / "observer.safetensors"))
        _json(directory / "observer_config.json", asdict(self.observer_config))
        (directory / MARKER_NAME).write_text("Load with state_observer_policy.load_observer_policy only.\n")
        files = {name: _sha(directory / name) for name in reserved if name != MANIFEST_NAME}
        manifest = {"schema_version": 1, "architecture_version": ARCHITECTURE_VERSION,
                    "loader": "state_observer_policy.load_observer_policy", "required_marker": MARKER_NAME,
                    "file_sha256": files, "base_model_sha256": files["model.safetensors"],
                    "observer_model_sha256": files["observer.safetensors"],
                    "conditioning_gate": self.observer_config.conditioning_gate,
                    "target_names": self.observer_config.target_names,
                    "actual_state_dim": 16, "conditioned_state_dim": 32,
                    "normalization": "Original base pre/postprocessor; observer state history uses the same normalized 16D state",
                    "base_input_metadata_note": "Original config may declare 6D state; actual tensor is checked as 16D without mutating original metadata",
                    "source_sha256": _sha(Path(__file__).resolve())}
        _json(directory / MANIFEST_NAME, manifest)
        return manifest


def validate_observer_checkpoint(path) -> tuple[dict, ObserverConfig]:
    directory = Path(path).expanduser().resolve(strict=True)
    _require((directory / MANIFEST_NAME).is_file() and (directory / MARKER_NAME).is_file(),
             "Not a complete state-observer checkpoint; use its required own loader")
    manifest = json.loads((directory / MANIFEST_NAME).read_text())
    _require(manifest.get("schema_version") == 1 and manifest.get("architecture_version") == ARCHITECTURE_VERSION
             and manifest.get("loader") == "state_observer_policy.load_observer_policy"
             and manifest.get("required_marker") == MARKER_NAME, "Unknown observer checkpoint format")
    required = {"model.safetensors", "config.json", "observer.safetensors", "observer_config.json", MARKER_NAME}
    _require(set(manifest.get("file_sha256", {})) == required, "Observer checkpoint file manifest is incomplete")
    for name, expected in manifest["file_sha256"].items():
        _require((directory / name).is_file() and _sha(directory / name) == expected, f"Observer checkpoint hash mismatch: {name}")
    _require(manifest.get("base_model_sha256") == manifest["file_sha256"]["model.safetensors"]
             and manifest.get("observer_model_sha256") == manifest["file_sha256"]["observer.safetensors"],
             "Policy model identity differs from file manifest")
    config = ObserverConfig(**json.loads((directory / "observer_config.json").read_text()))
    _require(manifest.get("conditioning_gate") == config.conditioning_gate
             and manifest.get("target_names") == config.target_names
             and manifest.get("actual_state_dim") == 16 and manifest.get("conditioned_state_dim") == 32,
             "Observer manifest configuration differs")
    _require(manifest.get("source_sha256") == _sha(Path(__file__).resolve()),
             "Observer implementation differs from the saved checkpoint implementation")
    return manifest, config


def load_observer_policy(path, device="cpu") -> tuple[StateObserverPolicy, dict]:
    """Load base AND observer strictly, rejecting missing heads and altered files."""
    from safetensors.torch import load_file
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    directory = Path(path).expanduser().resolve(strict=True)
    manifest, observer_config = validate_observer_checkpoint(directory)
    base_config = PreTrainedConfig.from_pretrained(directory)
    _require(base_config.type == "smolvla", "Observer checkpoint must contain a SmolVLA base")
    base_config.device = str(device)
    base = SmolVLAPolicy.from_pretrained(directory, config=base_config, strict=True, local_files_only=True)
    wrapper = StateObserverPolicy(base, observer_config)
    state = load_file(str(directory / "observer.safetensors"), device="cpu")
    wrapper.observer.load_state_dict(state, strict=True)
    wrapper.to(device).eval()
    wrapper.reset()
    return wrapper, manifest
