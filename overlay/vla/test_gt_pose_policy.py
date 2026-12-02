"""CPU-only interface, gradient, freshness, queue, and strict checkpoint tests."""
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

from gt_pose_policy import (GTPoseConfig, GTPosePolicy, MANIFEST_NAME, MARKER_NAME,
                            load_gt_pose_policy, validate_gt_pose_checkpoint)


class MockBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(max_state_dim=32, chunk_size=50, n_action_steps=50,
                                      type="smolvla", device="cpu",
                                      input_features={"observation.state": {"shape": [6]}})
        self.proj = nn.Linear(32, 16)
        self.reset()

    def reset(self):
        self.queue, self.inferences = [], 0

    def _check_get_actions_condition(self):
        return not self.queue

    def prediction(self, batch):
        state = batch["observation.state"]
        if state.ndim == 3:
            state = state[:, -1]
        return self.proj(F.pad(state, (0, 32 - state.shape[-1])))

    def forward(self, batch, noise=None, time=None, reduction="mean"):
        self.forward_arguments = noise, time, reduction
        loss = ((self.prediction(batch) - batch["action"]) ** 2).mean(-1)
        return (loss if reduction == "none" else loss.mean()), {"original_metric": 123.}

    def select_action(self, batch, noise=None, **kwargs):
        if not self.queue:
            self.inferences += 1
            self.queue = [self.prediction(batch) for _ in range(50)]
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
            raise AssertionError("Base loading must be strict")
        model = cls()
        model.config = config
        model.load_state_dict(load_file(str(Path(directory) / "model.safetensors")), strict=True)
        return model


class GTPoseTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(123)
        self.base = MockBase()
        self.batch = {"observation.state": torch.randn(2, 16), "action": torch.randn(2, 16)}
        self.features = torch.randn(2, 7)
        self.features[:, -1] = 1
        self.frames, self.episodes = torch.tensor([4, 8]), torch.tensor([0, 3])

    def wrapper(self, gate=1):
        return GTPosePolicy(copy.deepcopy(self.base), GTPoseConfig(
            feature_names=[f"pose_{i}" for i in range(6)] + ["gt_supported_task"], feature_schema_sha256="a" * 64,
            conditioning_gate=gate))

    def inputs(self):
        return dict(gt_features=self.features, gt_frame_index=self.frames, gt_episode_index=self.episodes,
                    observation_frame_index=self.frames.clone(), observation_episode_index=self.episodes.clone())

    def test_config_requires_exact_schema_and_supported_protocol(self):
        with self.assertRaises(ValueError):
            GTPoseConfig(["x", "x"], "a" * 64)
        with self.assertRaises(ValueError):
            GTPoseConfig(["x", "gt_supported_task"], "missing")
        with self.assertRaises(ValueError):
            GTPoseConfig(["x", "gt_supported_task"], "a" * 64, conditioning_gate=2)
        with self.assertRaises(ValueError):
            GTPoseConfig(["x"], "a" * 64)
        bad = copy.deepcopy(self.base)
        bad.config.n_action_steps = 10
        with self.assertRaises(ValueError):
            GTPosePolicy(bad, GTPoseConfig(["x", "gt_supported_task"], "a" * 64))

    def test_unsupported_tasks_have_exactly_zero_condition_after_projection_training(self):
        model = self.wrapper(1)
        with torch.no_grad():
            model.conditioning_projection.weight.fill_(.2)
            model.conditioning_projection.bias.fill_(.3)
        inputs = self.inputs()
        inputs["gt_features"] = torch.zeros_like(self.features)
        actual = model.select_action(self.batch, **inputs)
        self.assertTrue(torch.equal(actual, self.base.select_action(self.batch)))
        self.assertTrue(torch.equal(model.last_gt_pose["condition_l2"], torch.zeros(2)))
        loss, _ = model(self.batch, **inputs)
        loss.backward()
        self.assertEqual(float(model.conditioning_projection.weight.grad.abs().sum()), 0)
        self.assertEqual(float(model.conditioning_projection.bias.grad.abs().sum()), 0)
        inputs["gt_features"][:, -1] = .5
        with self.assertRaises(ValueError):
            model.select_action(self.batch, **inputs)

    def test_zero_candidate_is_exact_baseline_and_does_not_mutate_base_or_batch(self):
        model = self.wrapper()
        original = copy.deepcopy(model.base_policy.state_dict())
        current = self.batch["observation.state"].clone()
        actual = model.select_action(self.batch, **self.inputs())
        self.assertTrue(torch.equal(actual, self.base.select_action(self.batch)))
        self.assertTrue(torch.equal(current, self.batch["observation.state"]))
        self.assertEqual(model.config.input_features["observation.state"]["shape"], [6])
        for key, tensor in original.items():
            self.assertTrue(torch.equal(tensor, model.base_policy.state_dict()[key]))

    def test_control_has_exact_baseline_even_with_nonzero_projection_and_zero_gradient(self):
        model = self.wrapper(0)
        with torch.no_grad():
            model.conditioning_projection.weight.fill_(.2)
            model.conditioning_projection.bias.fill_(.3)
        actual = model.select_action(self.batch, **self.inputs())
        self.assertTrue(torch.equal(actual, self.base.select_action(self.batch)))
        self.assertTrue(torch.equal(model.last_gt_pose["condition_l2"], torch.zeros(2)))
        loss, _ = model(self.batch, **self.inputs())
        loss.backward()
        self.assertEqual(float(model.conditioning_projection.weight.grad.abs().sum()), 0)
        self.assertGreater(float(model.base_policy.proj.weight.grad.abs().sum()), 0)

    def test_candidate_action_gradient_reaches_zero_projection_and_changes_action(self):
        model = self.wrapper(1)
        initial = model.select_action(self.batch, **self.inputs())
        loss, _ = model(self.batch, **self.inputs())
        loss.backward()
        self.assertGreater(float(model.conditioning_projection.weight.grad.abs().sum()), 0)
        self.assertGreater(float(model.conditioning_projection.bias.grad.abs().sum()), 0)
        with torch.no_grad():
            model.conditioning_projection.weight.add_(-.01 * model.conditioning_projection.weight.grad)
        model.reset()
        changed = model.select_action(self.batch, **self.inputs())
        self.assertFalse(torch.equal(initial, changed))

    def test_original_action_loss_reduction_noise_and_time_are_preserved(self):
        model = self.wrapper(1)
        noise, time = torch.randn(2, 1), torch.rand(2)
        loss, metrics = model(self.batch, **self.inputs(), noise=noise, time=time, reduction="none")
        expected, _ = self.base(self.batch, noise=noise, time=time, reduction="none")
        self.assertTrue(torch.equal(loss, expected))
        self.assertEqual(metrics["original_metric"], 123.)
        self.assertNotIn("loss_aux", metrics)
        self.assertIs(model.base_policy.forward_arguments[0], noise)
        self.assertIs(model.base_policy.forward_arguments[1], time)
        self.assertEqual(model.base_policy.forward_arguments[2], "none")

    def test_missing_stale_or_cross_episode_features_fail_even_between_replans(self):
        model = self.wrapper(0)
        model.select_action(self.batch, **self.inputs())
        self.assertFalse(model._check_get_actions_condition())
        for key in ("gt_frame_index", "gt_episode_index"):
            bad = self.inputs()
            bad[key] = bad[key] + 1
            with self.assertRaises(ValueError):
                model.select_action(self.batch, **bad)
        bad = self.inputs()
        del bad["gt_frame_index"]
        with self.assertRaises(TypeError):
            model.select_action(self.batch, **bad)
        for value in (torch.tensor([-1, 0]), torch.zeros(2), torch.zeros(2, 1, dtype=torch.int64)):
            bad = self.inputs()
            bad["gt_frame_index"] = value
            with self.assertRaises(ValueError):
                model.select_action(self.batch, **bad)

    def test_incomplete_nonfinite_or_wrong_size_inputs_fail(self):
        model = self.wrapper()
        for features in (None, torch.zeros(2, 6), torch.zeros(2, 7, dtype=torch.long),
                         torch.full((2, 7), float("nan")), torch.full((2, 7), float("inf"))):
            bad = self.inputs()
            bad["gt_features"] = features
            with self.assertRaises(ValueError):
                model(self.batch, **bad)
        for state in (torch.zeros(2, 6), torch.zeros(2, 32), torch.zeros(2, 2, 16)):
            with self.assertRaises(ValueError):
                model({**self.batch, "observation.state": state}, **self.inputs())
        loss, _ = model({**self.batch, "observation.state": self.batch["observation.state"][:, None]}, **self.inputs())
        self.assertTrue(torch.isfinite(loss))

    def test_queue50_reset_per_tick_log_and_no_extra_rng(self):
        model = self.wrapper()
        before = torch.random.get_rng_state().clone()
        for frame in range(51):
            inputs = self.inputs()
            inputs["gt_frame_index"] = inputs["observation_frame_index"] = torch.full((2,), frame)
            model.select_action(self.batch, **inputs)
            self.assertTrue(torch.equal(model.last_gt_pose["feature_frame_index"], torch.full((2,), frame)))
            self.assertTrue(model.last_gt_pose["updated"])
        self.assertEqual(model.base_policy.inferences, 2)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        model.reset()
        self.assertIsNone(model.last_gt_pose)
        self.assertTrue(model._check_get_actions_condition())

    def test_strict_checkpoint_roundtrip_and_schema_tampering_rejection(self):
        model = self.wrapper()
        with torch.no_grad():
            model.conditioning_projection.weight.fill_(.2)
        with tempfile.TemporaryDirectory(prefix="gt-pose-policy-cpu-") as temporary:
            directory = Path(temporary)
            feature_source = directory / "mock_features.py"
            feature_source.write_text("# CPU test feature source\n")
            feature_patch = patch("gt_pose_policy.FEATURE_SOURCE_PATH", feature_source)
            feature_patch.start()
            self.addCleanup(feature_patch.stop)
            manifest = model.save_pretrained(directory)
            self.assertFalse(manifest["auxiliary_loss"])
            validate_gt_pose_checkpoint(directory, expected_schema_sha256="a" * 64)
            with self.assertRaises(ValueError):
                validate_gt_pose_checkpoint(directory, expected_schema_sha256="b" * 64)
            configuration = ModuleType("lerobot.configs.policies")
            configuration.PreTrainedConfig = SimpleNamespace(from_pretrained=lambda p: SimpleNamespace(**json.loads((Path(p) / "config.json").read_text())))
            modeling = ModuleType("lerobot.policies.smolvla.modeling_smolvla")
            modeling.SmolVLAPolicy = MockBase
            with patch.dict(sys.modules, {configuration.__name__: configuration, modeling.__name__: modeling}):
                restored, _ = load_gt_pose_policy(directory, "cpu", expected_schema_sha256="a" * 64)
            self.assertTrue(torch.equal(model.select_action(self.batch, **self.inputs()), restored.select_action(self.batch, **self.inputs())))
            with self.assertRaises(ValueError):
                model.save_pretrained(directory)
            for name in ("model.safetensors", "gt_pose.safetensors", "config.json", "gt_pose_config.json", MARKER_NAME):
                original = (directory / name).read_bytes()
                (directory / name).write_bytes(original + b"changed")
                with self.assertRaises(ValueError):
                    validate_gt_pose_checkpoint(directory)
                (directory / name).write_bytes(original)
            marker = (directory / MARKER_NAME).read_bytes()
            (directory / MARKER_NAME).unlink()
            with self.assertRaises(ValueError):
                validate_gt_pose_checkpoint(directory)
            (directory / MARKER_NAME).write_bytes(marker)
            feature_source.write_text("# changed feature source\n")
            with self.assertRaises(ValueError):
                validate_gt_pose_checkpoint(directory)
            feature_source.write_text("# CPU test feature source\n")
            original_manifest = json.loads((directory / MANIFEST_NAME).read_text())
            for key, value in (("base_model_sha256", "b" * 64), ("source_sha256", "b" * 64),
                               ("feature_names", ["wrong"]), ("auxiliary_loss", True)):
                (directory / MANIFEST_NAME).write_text(json.dumps({**original_manifest, key: value}))
                with self.assertRaises(ValueError):
                    validate_gt_pose_checkpoint(directory)
            (directory / MANIFEST_NAME).write_text(json.dumps(original_manifest))


if __name__ == "__main__":
    unittest.main(verbosity=2)
