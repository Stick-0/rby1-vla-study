"""Joint targets relative to one physical observation at the start of a chunk.

Only arm coordinates 0:14 are relative. Gripper commands 14:16 retain their
original meaning. Conversion precedes action normalization; decoding follows
action denormalization. Nothing here changes SmolVLA, its loss, or joint limits.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping

import numpy as np
import torch

ACTION_DIM = 16
ARM_DIM = 14
CHUNK_SIZE = 50
REPRESENTATION = "chunk_start_joint_delta_v1"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _floating_finite(value, label):
    if isinstance(value, np.ndarray):
        _require(np.issubdtype(value.dtype, np.floating), f"{label} must be floating point")
        _require(bool(np.isfinite(value).all()), f"{label} must be finite")
    elif isinstance(value, torch.Tensor):
        _require(value.is_floating_point(), f"{label} must be floating point")
        _require(bool(torch.isfinite(value).all()), f"{label} must be finite")
    else:
        raise ValueError(f"{label} must be a NumPy array or torch Tensor")


def _conversion_inputs(actions, anchor):
    _floating_finite(actions, "Actions")
    _floating_finite(anchor, "Physical anchor")
    _require(isinstance(actions, np.ndarray) == isinstance(anchor, np.ndarray),
             "Actions and anchor must use the same backend")
    _require(actions.dtype == anchor.dtype, "Actions and anchor must use the same dtype")
    if isinstance(actions, torch.Tensor):
        _require(actions.device == anchor.device, "Actions and anchor must share a device")
    _require(actions.ndim in (2, 3) and actions.shape[-1] == ACTION_DIM
             and actions.shape[-2] > 0 and all(size > 0 for size in actions.shape),
             "Actions must have shape [H,16] or [B,H,16] with nonempty dimensions")
    _require(anchor.ndim == actions.ndim - 1 and anchor.shape[-1] in (ARM_DIM, ACTION_DIM)
             and anchor.shape[:-1] == actions.shape[:-2],
             "Physical anchor must be [14]/[16] or matching [B,14]/[B,16]")


def absolute_to_delta(actions, anchor_state):
    """Return targets minus one measured q anchor, without modifying either input.

    Inputs are physical units, before normalization. The same anchor is used for
    every horizon slot, including repeated episode-end targets supplied by the
    dataset. This function deliberately does not inspect or change pad masks.
    """
    _conversion_inputs(actions, anchor_state)
    result = actions.copy() if isinstance(actions, np.ndarray) else actions.clone()
    result[..., :ARM_DIM] = actions[..., :ARM_DIM] - anchor_state[..., None, :ARM_DIM]
    _floating_finite(result, "Encoded actions")
    return result


def delta_to_absolute(deltas, anchor_state):
    """Decode physical deltas using the original, unchanged chunk-start anchor."""
    _conversion_inputs(deltas, anchor_state)
    result = deltas.copy() if isinstance(deltas, np.ndarray) else deltas.clone()
    result[..., :ARM_DIM] = deltas[..., :ARM_DIM] + anchor_state[..., None, :ARM_DIM]
    _floating_finite(result, "Decoded actions")
    return result


encode_joint_delta = absolute_to_delta
decode_joint_delta = delta_to_absolute


class DeltaChunkPolicy:
    """Inference adapter with an absolute-target queue; no model parameters.

    ``select_action`` accepts the RAW observation batch and returns physical
    absolute actions [B,16]. Do not preprocess the batch or postprocess its
    output again. New chunks follow raw-q clone -> preprocessor -> base
    predict_action_chunk -> postprocessor -> add anchor once -> absolute deque.

    The current measured q can change while executing the queue. It never
    rebases already predicted targets. ``reset`` must be called per episode.
    Lifetime counters are generation_count/action_count; their episode versions
    reset to zero. Diagnostic tensors are detached copies in physical units.
    """

    def __init__(self, base_policy, preprocessor, postprocessor):
        self.base_policy = base_policy
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        _require(self.config.chunk_size == CHUNK_SIZE and self.config.n_action_steps == CHUNK_SIZE,
                 "This experiment requires chunk_size=50 and n_action_steps=50")
        _require(not getattr(self.config, "adapt_to_pi_aloha", False)
                 and not getattr(self.config, "use_delta_joint_actions_aloha", False),
                 "Aloha adaptations are incompatible with this RB-Y1 representation")
        _require(getattr(self.config, "n_obs_steps", 1) == 1, "Only one current observation is supported")
        self.generation_count = 0
        self.action_count = 0
        self._actions = deque()
        self.reset()

    @property
    def config(self):
        return self.base_policy.config

    def eval(self):
        self.base_policy.eval()
        return self

    def reset(self):
        self.base_policy.reset()
        self._actions.clear()
        self._batch_size = None
        self.episode_generation_count = 0
        self.episode_action_count = 0
        self.last_generation = None
        self.last_delta = None

    def needs_replan(self):
        return len(self._actions) == 0

    def _check_get_actions_condition(self):
        return self.needs_replan()

    @staticmethod
    def _raw_state(raw_batch):
        _require(isinstance(raw_batch, Mapping) and "observation.state" in raw_batch,
                 "Raw observation batch requires observation.state")
        state = raw_batch["observation.state"]
        _require(isinstance(state, torch.Tensor), "Raw observation state must be a torch Tensor")
        _floating_finite(state, "Raw observation state")
        _require(state.ndim == 2 and state.shape[0] > 0 and state.shape[1] == ACTION_DIM,
                 "Raw observation state must have shape [B,16]")
        _require(bool(((state[:, ARM_DIM:] >= 0) & (state[:, ARM_DIM:] <= 1)).all()),
                 "Raw measured gripper openings must be in [0,1]; pass observations before normalization")
        return state

    @torch.inference_mode()
    def _generate(self, raw_batch):
        state = self._raw_state(raw_batch)
        anchor = state[:, :ARM_DIM].detach().clone()
        normalized = self.base_policy.predict_action_chunk(self.preprocessor(raw_batch))
        _require(isinstance(normalized, torch.Tensor), "Base policy must return a Tensor chunk")
        _floating_finite(normalized, "Normalized delta prediction")
        expected = (len(state), CHUNK_SIZE, ACTION_DIM)
        _require(tuple(normalized.shape) == expected, "Base prediction must be [B,50,16]")
        deltas = self.postprocessor(normalized)
        _require(isinstance(deltas, torch.Tensor) and tuple(deltas.shape) == expected,
                 "Postprocessor must preserve the full [B,50,16] chunk")
        _floating_finite(deltas, "Physical delta prediction")
        anchor = anchor.to(device=deltas.device, dtype=deltas.dtype)
        absolute = delta_to_absolute(deltas, anchor)
        self.last_generation = {
            "chunk_anchor": anchor.detach().clone(),
            "delta_actions": deltas.detach().clone(),
            "absolute_actions": absolute.detach().clone(),
            "chunk_index": self.episode_generation_count,
            "generation_index": self.generation_count,
        }
        self.generation_count += 1
        self.episode_generation_count += 1
        return absolute

    @torch.inference_mode()
    def predict_action_chunk(self, raw_batch):
        """Generate a physical absolute chunk without enqueuing or executing it.

        Refuses to discard a partly executed queue. Generation counters advance;
        action counters do not. Normal evaluation should use select_action.
        """
        _require(self.needs_replan(), "Cannot predict a separate chunk while an execution queue remains")
        return self._generate(raw_batch)

    @torch.inference_mode()
    def select_action(self, raw_batch):
        state = self._raw_state(raw_batch)
        _require(self._batch_size is None or len(state) == self._batch_size,
                 "Batch size changed within an episode; reset first")
        if self.needs_replan():
            chunk = self._generate(raw_batch)
            self._batch_size = len(state)
            self._actions.extend((index, action.clone())
                                 for index, action in enumerate(chunk.transpose(0, 1)))
        offset, action = self._actions.popleft()
        self.last_delta = {
            "executed_delta": self.last_generation["delta_actions"][:, offset].clone(),
            "chunk_anchor": self.last_generation["chunk_anchor"].clone(),
            "chunk_index": self.last_generation["chunk_index"],
            "chunk_offset": offset,
            "generation_index": self.last_generation["generation_index"],
            "absolute_target": action.clone(),
        }
        self.action_count += 1
        self.episode_action_count += 1
        return action
