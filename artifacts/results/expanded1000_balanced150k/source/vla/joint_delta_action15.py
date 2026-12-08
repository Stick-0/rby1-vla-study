"""Execute the first 15 predictions of an unchanged 50-action delta model.

Every replan predicts and denormalizes all 50 actions using one new measured-q
anchor. Only offsets 0..14 enter the execution queue; offsets 15..49 are
discarded. No model/config/processor state or simulator controller is changed.
"""
from __future__ import annotations

import torch

from joint_delta import DeltaChunkPolicy, _require

PREDICTION_STEPS = 50
EXECUTION_STEPS = 15
EXECUTION_POLICY = "first15_of_predicted50_reanchor_from_current_raw_state"


class DeltaAction15Policy(DeltaChunkPolicy):
    """Same raw-batch and diagnostic API as DeltaChunkPolicy, with a 15-slot queue.

``config`` remains the actual checkpoint config (50 predicted / 50 configured).
The runtime execution interval is exposed separately as ``execution_steps``.
Inherited generation validates the full 50-action shape and performs inverse
normalization before the single chunk-anchor addition.
"""

    execution_steps = EXECUTION_STEPS
    prediction_steps = PREDICTION_STEPS

    @torch.inference_mode()
    def select_action(self, raw_batch):
        state = self._raw_state(raw_batch)
        _require(self._batch_size is None or len(state) == self._batch_size,
                 "Batch size changed within an episode; reset first")
        if self.needs_replan():
            chunk = self._generate(raw_batch)
            self._batch_size = len(state)
            self._actions.extend((index, action.clone()) for index, action in
                                 enumerate(chunk[:, :EXECUTION_STEPS].transpose(0, 1)))
        offset, action = self._actions.popleft()
        self.last_delta = {
            "executed_delta": self.last_generation["delta_actions"][:, offset].clone(),
            "chunk_anchor": self.last_generation["chunk_anchor"].clone(),
            "chunk_index": self.last_generation["chunk_index"],
            "chunk_offset": offset,
            "generation_index": self.last_generation["generation_index"],
            "absolute_target": action.clone(),
            "predicted_chunk_length": int(self.last_generation["delta_actions"].shape[1]),
            "retained_chunk_length": EXECUTION_STEPS,
        }
        self.action_count += 1
        self.episode_action_count += 1
        return action
