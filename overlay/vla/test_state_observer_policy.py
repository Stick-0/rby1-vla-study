"""CPU-only invariants for the temporal observer wrapper and its checkpoint format."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from state_observer_policy import (
    MANIFEST_NAME, MARKER_NAME, ObserverConfig, StateObserverPolicy,
    history_image_tensor, load_observer_policy, validate_observer_checkpoint,
)


class MockBase(nn.Module):
    """Keep the actual interface/32D padding/action50 queue without loading a VLM."""
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(max_state_dim=32, chunk_size=50, n_action_steps=50,
                                      type="smolvla", device="cpu", input_features={"observation.state": {"shape": [6]}})
        self.proj = nn.Linear(32, 16)
        self.reset()

    def reset(self):
        self.queue = []
        self.inferences = 0

    def _check_get_actions_condition(self):
        return not self.queue

    def _prediction(self, batch):
        state = batch["observation.state"]
        if state.ndim == 3:
            state = state[:, -1]
        return self.proj(F.pad(state, (0, 32 - state.shape[-1])))

    def forward(self, batch, noise=None, time=None, reduction="mean"):
        prediction = self._prediction(batch)
        loss = ((prediction - batch["action"]) ** 2).mean(dim=-1)
        return (loss if reduction == "none" else loss.mean()), {"loss": float(loss.detach().mean())}

    def select_action(self, batch, noise=None, **kwargs):
        if not self.queue:
            self.inferences += 1
            self.queue = [self._prediction(batch) for _ in range(50)]
        return self.queue.pop(0)

    def save_pretrained(self, directory):
        from safetensors.torch import save_file
        directory = Path(directory)
        (directory / "config.json").write_text(json.dumps(vars(self.config)))
        save_file(self.state_dict(), str(directory / "model.safetensors"))

    @classmethod
    def from_pretrained(cls, directory, config=None, strict=False, **kwargs):
        from safetensors.torch import load_file
        if not strict:
            raise AssertionError("The wrapper must request strict base loading")
        result = cls()
        result.config = config
        result.load_state_dict(load_file(str(Path(directory) / "model.safetensors")), strict=True)
        return result


class ObserverPolicyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        torch.set_num_threads(1)
        self.base = MockBase()
        self.current = torch.randn(2, 16)
        self.images = torch.rand(2, 3, 3, 3, 96, 96)
        self.states = torch.randn(2, 3, 16)
        self.states[:, -1] = self.current
        self.valid = torch.tensor([[False, False, True], [True, True, True]])
        self.batch = {"observation.state": self.current, "action": torch.randn(2, 16)}
        self.labels = torch.tensor([[1., 0., .3], [0., 1., .7]])
        self.label_valid = torch.ones(2, 3, dtype=torch.bool)

    def wrapper(self, gate=1):
        return StateObserverPolicy(copy.deepcopy(self.base), ObserverConfig(["grasp", "lift", "progress"], gate))

    def history(self):
        return {"history_images": self.images, "history_states": self.states, "history_valid": self.valid}

    def train_args(self):
        return {**self.history(), "aux_targets": self.labels, "aux_valid": self.label_valid}

    def test_shared_thumbnail_format_and_range(self):
        views = [torch.randint(0, 256, (2, 3, 60, 120), dtype=torch.uint8) for _ in range(3)]
        uint = history_image_tensor(views)
        floating = history_image_tensor({f"camera{i+1}": x.float() / 255 for i, x in enumerate(views)})
        self.assertEqual(tuple(uint.shape), (2, 3, 3, 96, 96))
        self.assertTrue(torch.equal(uint, floating))
        self.assertTrue(torch.equal(uint[..., :48, :], torch.zeros_like(uint[..., :48, :])))
        with self.assertRaises(ValueError):
            history_image_tensor([x.float() for x in views])

    def test_zero_initialized_candidate_exact_baseline_and_no_base_mutation(self):
        wrapper = self.wrapper(1)
        before = {k: v.clone() for k, v in wrapper.base_policy.state_dict().items()}
        action = wrapper.select_action(self.batch, **self.history())
        expected = self.base.select_action(self.batch)
        self.assertTrue(torch.equal(action, expected))
        self.assertEqual(wrapper.config.input_features["observation.state"]["shape"], [6])
        self.assertTrue(torch.equal(self.batch["observation.state"], self.current))
        for key, value in before.items():
            self.assertTrue(torch.equal(value, wrapper.base_policy.state_dict()[key]))

    def test_control_gate_zero_even_with_nonzero_projection(self):
        wrapper = self.wrapper(0)
        nn.init.constant_(wrapper.observer.condition_projection.weight, .3)
        nn.init.constant_(wrapper.observer.condition_projection.bias, .2)
        actual = wrapper.select_action(self.batch, **self.history())
        self.assertTrue(torch.equal(actual, self.base.select_action(self.batch)))
        self.assertTrue(torch.equal(wrapper.last_observer["condition_l2"], torch.zeros(2)))

    def test_candidate_action_gradient_reaches_observer(self):
        wrapper = self.wrapper(1)
        wrapper.observer_config.aux_loss_weight = 0.
        with torch.no_grad():
            wrapper.observer.condition_projection.weight.fill_(.1)
        loss, _ = wrapper.forward(self.batch, **self.train_args())
        loss.backward()
        for module in (wrapper.observer.condition_projection, wrapper.observer.auxiliary_head,
                       wrapper.observer.temporal_encoder, wrapper.observer.visual_encoder):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None), 0)

    def test_zero_projection_initially_learns_and_aux_trains_encoder(self):
        wrapper = self.wrapper(1)
        loss, _ = wrapper.forward(self.batch, **self.train_args())
        loss.backward()
        self.assertGreater(float(wrapper.observer.condition_projection.weight.grad.abs().sum()), 0)
        self.assertGreater(float(wrapper.observer.auxiliary_head.weight.grad.abs().sum()), 0)
        self.assertGreater(float(wrapper.observer.visual_encoder[0].weight.grad.abs().sum()), 0)

    def test_control_has_auxiliary_gradients_but_no_action_condition_gradient(self):
        wrapper = self.wrapper(0)
        loss, metrics = wrapper.forward(self.batch, **self.train_args())
        loss.backward()
        self.assertEqual(float(wrapper.observer.condition_projection.weight.grad.abs().sum()), 0)
        self.assertGreater(float(wrapper.observer.auxiliary_head.weight.grad.abs().sum()), 0)
        self.assertGreater(float(wrapper.observer.visual_encoder[0].weight.grad.abs().sum()), 0)
        self.assertEqual(metrics["conditioning_gate"], 0)

    def test_labels_cannot_change_conditioned_actions(self):
        wrapper = self.wrapper(1)
        with torch.no_grad():
            wrapper.observer.condition_projection.weight.fill_(.2)
        _, first = wrapper.forward(self.batch, **self.train_args())
        altered = self.train_args()
        altered["aux_targets"] = 1 - self.labels
        _, second = wrapper.forward(self.batch, **altered)
        self.assertEqual(first["loss_action"], second["loss_action"])
        self.assertEqual(first["conditioning_abs_mean"], second["conditioning_abs_mean"])

    def test_unknown_labels_are_masked_and_per_sample_loss_is_available(self):
        wrapper = self.wrapper()
        labels = self.labels.clone()
        labels[0] = float("nan")
        mask = self.label_valid.clone()
        mask[0] = False
        loss, metrics = wrapper.forward(self.batch, **self.history(), aux_targets=labels, aux_valid=mask, reduction="none")
        self.assertEqual(tuple(loss.shape), (2,))
        self.assertTrue(torch.isfinite(loss).all())
        self.assertEqual(metrics["aux_valid_count"], 3)
        mask[:] = False
        _, metrics = wrapper.forward(self.batch, **self.history(), aux_targets=labels, aux_valid=mask)
        self.assertEqual(metrics["loss_aux"], 0)

    def test_history_padding_is_ignored_and_current_state_must_match(self):
        wrapper = self.wrapper()
        original = wrapper.observer(self.images, self.states, self.valid)["probabilities"]
        images, states = self.images.clone(), self.states.clone()
        images[0, :2] = 0
        states[0, :2] = 100
        padded = wrapper.observer(images, states, self.valid)["probabilities"]
        self.assertTrue(torch.equal(original, padded))
        states[:, -1] += 1
        with self.assertRaises(ValueError):
            wrapper.select_action(self.batch, history_images=images, history_states=states, history_valid=self.valid)

    def test_queue_reset_and_observer_prediction_do_not_consume_rng(self):
        wrapper = self.wrapper()
        rng = torch.random.get_rng_state().clone()
        for _ in range(51):
            wrapper.select_action(self.batch, **self.history())
        self.assertEqual(wrapper.base_policy.inferences, 2)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertTrue(wrapper.last_observer["updated"])
        self.assertEqual(tuple(wrapper.last_observer["probabilities"].shape), (2, 3))
        wrapper.reset()
        self.assertTrue(wrapper._check_get_actions_condition())
        self.assertIsNone(wrapper.last_observer)

    def test_strict_checkpoint_roundtrip_and_tampering_rejection(self):
        wrapper = self.wrapper()
        with torch.no_grad():
            wrapper.observer.condition_projection.weight.fill_(.2)
        with tempfile.TemporaryDirectory(prefix="observer-checkpoint-cpu-") as temporary:
            directory = Path(temporary)
            wrapper.save_pretrained(directory)
            manifest, config = validate_observer_checkpoint(directory)
            self.assertEqual(config.target_names, ["grasp", "lift", "progress"])
            self.assertEqual(manifest["actual_state_dim"], 16)
            configuration = ModuleType("lerobot.configs.policies")
            configuration.PreTrainedConfig = SimpleNamespace(from_pretrained=lambda p: SimpleNamespace(**json.loads((Path(p) / "config.json").read_text())))
            modeling = ModuleType("lerobot.policies.smolvla.modeling_smolvla")
            modeling.SmolVLAPolicy = MockBase
            with patch.dict(sys.modules, {configuration.__name__: configuration, modeling.__name__: modeling}):
                reloaded, _ = load_observer_policy(directory, "cpu")
            first = wrapper.select_action(self.batch, **self.history())
            second = reloaded.select_action(self.batch, **self.history())
            self.assertTrue(torch.equal(first, second))
            self.assertTrue(torch.equal(wrapper.last_observer["probabilities"], reloaded.last_observer["probabilities"]))
            with self.assertRaises(ValueError):
                wrapper.save_pretrained(directory)
            content = (directory / "observer_config.json").read_text()
            (directory / "observer_config.json").write_text(content + " ")
            with self.assertRaises(ValueError):
                validate_observer_checkpoint(directory)
            (directory / "observer_config.json").write_text(content)
            marker = (directory / MARKER_NAME).read_text()
            (directory / MARKER_NAME).unlink()
            with self.assertRaises(ValueError):
                validate_observer_checkpoint(directory)
            (directory / MARKER_NAME).write_text(marker)
            original = (directory / "model.safetensors").read_bytes()
            (directory / "model.safetensors").write_bytes(original + b"changed")
            with self.assertRaises(ValueError):
                validate_observer_checkpoint(directory)


if __name__ == "__main__":
    unittest.main(verbosity=2)
