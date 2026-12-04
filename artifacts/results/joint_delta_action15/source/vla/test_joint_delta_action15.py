"""CPU-only checks for prediction50 / execution15 and resumable artifacts."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from safetensors.numpy import save_file

from joint_delta_action15 import DeltaAction15Policy, EXECUTION_POLICY

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lightwheel_rby1_transfer/vla_lab/scripts"))
import eval_smolvla_joint_delta_action15 as evaluator


class FakeBase:
    def __init__(self):
        self.config = SimpleNamespace(chunk_size=50, n_action_steps=50, n_obs_steps=1,
                                      adapt_to_pi_aloha=False, use_delta_joint_actions_aloha=False)
        self.calls = 0
        self.resets = 0

    def reset(self):
        self.resets += 1

    def predict_action_chunk(self, batch):
        self.calls += 1
        self.seen = batch["observation.state"].clone()
        result = torch.arange(50, dtype=torch.float32)[None, :, None].expand(len(self.seen), 50, 16).clone()
        result[..., 14] = -.25
        result[..., 15] = .75
        return result


def raw(value, batch=1):
    state = torch.full((batch, 16), float(value), dtype=torch.float32)
    state[:, 14:] = torch.tensor([0., 1.])
    return {"observation.state": state, "task": ["test"] * batch}


def fixture(seed=100000, preflight=False):
    n = 31
    policy = DeltaAction15Policy(FakeBase(), lambda x: x, lambda x: x)
    actions, states, anchors, deltas, chunks, offsets, replans = [], [], [], [], [], [], []
    for index in range(n):
        batch = raw(index / 10.)
        states.append(batch["observation.state"][0].numpy().copy())
        replans.append(policy.needs_replan())
        actions.append(policy.select_action(batch)[0].numpy().copy())
        detail = policy.last_delta
        anchors.append(detail["chunk_anchor"][0].numpy().copy())
        deltas.append(detail["executed_delta"][0].numpy().copy())
        chunks.append(detail["chunk_index"]); offsets.append(detail["chunk_offset"])
    actions = np.asarray(actions)
    limits = np.tile(np.array([-.7, .8], dtype=np.float64), (14, 1))
    metadata = dict(schema="joint-delta-action15-evaluation-v1", task="T1",
                    seeds=[100000] if preflight else list(range(100000, 100025)),
                    policy_path="/tmp/cpu-fixture-only", chunk_size=50, n_action_steps=15,
                    checkpoint_n_action_steps=50, execution_policy=EXECUTION_POLICY,
                    training_mode="official", completed_training_steps=25000,
                    horizon_steps=n, smoke_only=preflight, preflight_only=preflight,
                    smoke_steps=n if preflight else None, preflight_steps=n if preflight else None,
                    evaluation_mode="preflight" if preflight else "official")
    record = dict(task="T1", instruction="cpu fixture", seed=seed, success=False, steps=n,
                  action_count=n, inference_count=3, chunk_size=50, n_action_steps=15,
                  smoke_only=preflight, preflight_only=preflight, execution_policy=EXECUTION_POLICY,
                  action_representation=evaluator.REPRESENTATION, self_contact_frames={},
                  wall_seconds=.1, select_action_wall_seconds=.01)
    diagnostics = [dict(task="T1", control_step=i+1, phase="post_update_pre_action", success_original=False)
                   for i in range(n)]
    terminal = dict(task="T1", control_step=n, phase="post_action_refresh_only", success_original=False)
    arrays = dict(actions=actions, raw_delta_actions=np.asarray(deltas), chunk_anchors=np.asarray(anchors),
                  measured_states=np.asarray(states), applied_arm_targets=np.clip(actions[:, :14].astype(np.float64),
                  limits[:, 0], limits[:, 1]), arm_joint_limits=limits, action_replan=np.asarray(replans),
                  chunk_indices=np.asarray(chunks), chunk_offsets=np.asarray(offsets),
                  predicted_chunk_lengths=np.full(n, 50), retained_chunk_lengths=np.full(n, 15),
                  select_action_wall_ms=np.zeros(n), trace=np.array(["{}"] * n), landmarks="{}", success=False,
                  diagnostics=np.array([json.dumps(d) for d in diagnostics]), terminal_diagnostics=json.dumps(terminal),
                  diagnostic_metadata="{}", joint_delta_metadata=json.dumps(metadata))
    return record, arrays, metadata


def checkpoint_fixture(folder):
    folder.mkdir()
    stats = {key: {"mean": [0.] * 16, "std": [1.] * 16} for key in ("action", "observation.state")}
    config = dict(type="smolvla", chunk_size=50, n_action_steps=50, max_state_dim=32, max_action_dim=32,
                  output_features={"action": {"shape": [16]}}, adapt_to_pi_aloha=False, rtc_config=None)
    evaluator.atomic_json(folder / "config.json", config)
    evaluator.atomic_json(folder / "joint_delta_stats.json", stats)
    evaluator.atomic_json(folder / "train_config.json", {"steps": 25000})
    (folder / "model.safetensors").write_bytes(b"CPU fixture; model never loaded")
    processor_files = []
    for stage, registry, keys in (("pre", "normalizer_processor", ("action", "observation.state")),
                                  ("post", "unnormalizer_processor", ("action",))):
        filename = f"policy_{stage}processor.json"
        tensorfile = f"policy_{stage}processor_stats.safetensors"
        save_file({f"{key}.{stat}": np.asarray(stats[key][stat], np.float32)
                   for key in keys for stat in ("mean", "std")}, str(folder / tensorfile))
        evaluator.atomic_json(folder / filename, {"steps": [{"registry_name": registry, "state_file": tensorfile,
                               "config": {"norm_map": {"STATE": "MEAN_STD", "ACTION": "MEAN_STD"}}}]})
        processor_files.extend((filename, tensorfile))
    manifest = dict(schema="joint-delta-representation-v1", status="PASS", action_representation=evaluator.REPRESENTATION,
                    arm_indices=list(range(14)), gripper_indices=[14, 15], chunk_size=50, n_action_steps=50,
                    fps=15, state_dim=16, action_dim=16, anchor="raw_observation.state_at_chunk_start",
                    stats_temporal_padding="excluded", training_temporal_padding="episode_end_clamp_original_loss_unchanged",
                    initial_policy_sha256=evaluator.INITIAL_SHA, dataset_episodes=500, dataset_frames=188315,
                    training_mode="official", completed_steps=25000,
                    processor_sha256={name: evaluator.sha(folder / name) for name in processor_files},
                    model_sha256=evaluator.sha(folder / "model.safetensors"), config_sha256=evaluator.sha(folder / "config.json"),
                    stats_sha256=evaluator.sha(folder / "joint_delta_stats.json"),
                    training_config_sha256=evaluator.sha(folder / "train_config.json"))
    path = folder / "joint_delta_manifest.json"
    evaluator.atomic_json(path, manifest)
    return path, manifest


class QueueTests(unittest.TestCase):
    def test_31_actions_predict_three_full_chunks_and_refresh_anchor(self):
        base = FakeBase(); seen_shapes = []
        def post(prediction):
            seen_shapes.append(tuple(prediction.shape))
            return prediction
        policy = DeltaAction15Policy(base, lambda x: x, post)
        config_before = vars(base.config).copy()
        for index in range(31):
            self.assertEqual(policy.needs_replan(), index % 15 == 0)
            action = policy.select_action(raw(index * 10))
            anchor = (index // 15) * 150.
            self.assertTrue(torch.equal(action[:, :14], torch.full((1, 14), anchor + index % 15)))
            self.assertTrue(torch.equal(action[:, 14:], torch.tensor([[-.25, .75]])))
            self.assertEqual(policy.last_delta["chunk_offset"], index % 15)
            self.assertEqual(policy.last_delta["chunk_index"], index // 15)
            self.assertEqual(policy.last_delta["predicted_chunk_length"], 50)
            self.assertEqual(policy.last_delta["retained_chunk_length"], 15)
        self.assertEqual(base.calls, 3)
        self.assertEqual(seen_shapes, [(1, 50, 16)] * 3)
        self.assertEqual(vars(base.config), config_before)
        self.assertEqual((policy.action_count, policy.episode_action_count), (31, 31))

    def test_raw_anchor_cloned_before_mutating_preprocessor_and_post_once(self):
        calls = []
        def pre(batch):
            calls.append("pre"); batch["observation.state"].sub_(10.).div_(2.)
            return batch
        def post(prediction):
            calls.append("post"); return prediction * 3. + 4.
        policy = DeltaAction15Policy(FakeBase(), pre, post)
        for index in range(16):
            output = policy.select_action(raw(2. if index < 15 else 8.))
            expected = (2. + 3 * index + 4.) if index < 15 else 12.
            self.assertTrue(torch.equal(output[:, :14], torch.full((1, 14), expected)))
        self.assertEqual(calls, ["pre", "post", "pre", "post"])

    def test_reset_discards_prefix_and_refreshes_anchor(self):
        base = FakeBase(); policy = DeltaAction15Policy(base, lambda x: x, lambda x: x)
        policy.select_action(raw(1.)); policy.reset()
        self.assertEqual((policy.episode_action_count, policy.episode_generation_count), (0, 0))
        output = policy.select_action(raw(7.))
        self.assertTrue(torch.equal(output[:, :14], torch.full((1, 14), 7.)))
        self.assertEqual(policy.last_delta["chunk_index"], 0)
        self.assertEqual((policy.generation_count, policy.action_count), (2, 2))

    def test_reject_changed_checkpoint_config_and_malformed_chunks(self):
        base = FakeBase(); base.config.n_action_steps = 15
        with self.assertRaises(ValueError):
            DeltaAction15Policy(base, lambda x: x, lambda x: x)
        for post in (lambda x: x[:, :15], lambda x: x + float("inf")):
            policy = DeltaAction15Policy(FakeBase(), lambda x: x, post)
            with self.assertRaises(ValueError): policy.select_action(raw(0.))
            self.assertEqual(policy.action_count, 0)

    def test_batch_change_rejected_without_advancing_and_rng_unchanged(self):
        policy = DeltaAction15Policy(FakeBase(), lambda x: x, lambda x: x)
        before = torch.get_rng_state().clone()
        policy.select_action(raw(1.))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        with self.assertRaises(ValueError): policy.select_action(raw(1., batch=2))
        self.assertEqual(policy.action_count, 1)


class ArchiveTests(unittest.TestCase):
    def test_real_wrapper_fixture_commit_resume_and_index_recovery(self):
        record, arrays, metadata = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            evaluator.commit_episode(out, record, arrays, metadata, None)
            archive = out / "episode_seed100000.npz"; original_hash = evaluator.sha(archive)
            rows, kept = evaluator.inspect_commits(out, metadata)
            summary = evaluator.write_indexes(out, rows, kept, metadata)
            self.assertEqual((summary["chunk_size"], summary["n_action_steps"], summary["inference_count"]), (50, 15, 3))
            self.assertFalse(summary["complete"])
            (out / "summary.json").unlink(); evaluator.atomic_json(out / "episodes.json", [])
            rows, kept = evaluator.inspect_commits(out, metadata); evaluator.write_indexes(out, rows, kept, metadata)
            self.assertEqual(evaluator.read(out / "episodes.json"), [record])
            self.assertEqual(evaluator.sha(archive), original_hash)
            with self.assertRaises(ValueError): evaluator.commit_episode(out, record, arrays, metadata, None)
            with self.assertRaises(ValueError): evaluator.inspect_commits(out, {**metadata, "n_action_steps": 50})
            (out / "episode_seed100001.npz.tmp").write_bytes(b"interrupted")
            evaluator.quarantine_uncommitted(out, 100001)
            self.assertEqual(len(list((out / "interrupted").glob("*/episode_seed100001.npz.tmp"))), 1)

    def test_reject_anchor_drift_action50_queue_wrong_lengths_and_gripper_change(self):
        record, arrays, metadata = fixture()
        damaged = []
        for index in (1, 15):
            values = deepcopy(arrays); values["chunk_anchors"][index, 0] += .1; damaged.append(values)
        values = deepcopy(arrays); values["action_replan"] = np.arange(31) % 50 == 0; damaged.append(values)
        values = deepcopy(arrays); values["predicted_chunk_lengths"][:] = 15; damaged.append(values)
        values = deepcopy(arrays); values["retained_chunk_lengths"][:] = 50; damaged.append(values)
        values = deepcopy(arrays); values["actions"][1, 14] += 1.; damaged.append(values)
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "bad.npz"
            for index, values in enumerate(damaged):
                np.savez_compressed(archive, **values)
                with self.subTest(index=index), self.assertRaises(ValueError):
                    evaluator.validate_archive(archive, record, metadata)

    def test_preflight_separate_and_exact_31_action_replans(self):
        record, arrays, metadata = fixture(preflight=True)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp); evaluator.commit_episode(out, record, arrays, metadata, None)
            rows, kept = evaluator.inspect_commits(out, metadata)
            summary = evaluator.write_indexes(out, rows, kept, metadata)
            self.assertTrue(summary["complete"] and summary["preflight_only"] and summary["smoke_only"])
            self.assertEqual(np.flatnonzero(arrays["action_replan"]).tolist(), [0, 15, 30])
            with self.assertRaises(ValueError):
                evaluator.validate_archive(out / "episode_seed100000.npz", record, {**metadata, "preflight_only": False})


class CheckpointTests(unittest.TestCase):
    def test_official_checkpoint_allowed_for_preflight_but_training_smoke_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "model"; path, manifest = checkpoint_fixture(folder)
            self.assertEqual(evaluator.validate_checkpoint(folder, path, smoke=True)["completed_steps"], 25000)
            evaluator.validate_checkpoint(folder, path, smoke=False)
            evaluator.atomic_json(path, {**manifest, "training_mode": "smoke", "completed_steps": 2})
            with self.assertRaises(ValueError): evaluator.validate_checkpoint(folder, path, smoke=True)

    def test_prepare_official_and_preflight_distinct_and_resume_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); folder = root / "model"; path, _ = checkpoint_fixture(folder)
            args = SimpleNamespace(policy_path=folder, delta_manifest=path, task="T1", output=root / "preflight",
                                   episodes=1, seeds_dir=evaluator.PROJECT / "vla_lab/eval_seeds",
                                   horizons=evaluator.PROJECT / "vla_lab/eval_horizons.json", device="cpu",
                                   n_action_steps=15, no_video=True, resume=False, smoke_steps=31)
            out, meta, _, _ = evaluator.prepare(args)
            self.assertEqual(meta["training_mode"], "official")
            self.assertEqual(meta["evaluation_mode"], "preflight")
            args.resume = True; self.assertEqual(evaluator.prepare(args)[1], meta)
            args.smoke_steps = 30
            with self.assertRaises(ValueError): evaluator.prepare(args)
            args.smoke_steps = None; args.episodes = 25; args.output = root / "official"; args.resume = False
            official = evaluator.prepare(args)[1]
            self.assertFalse(official["preflight_only"])
            self.assertEqual(official["model_sha256"], meta["model_sha256"])
            self.assertEqual(official["checkpoint_n_action_steps"], 50)
            args.episodes = 1
            with self.assertRaises(ValueError): evaluator.prepare(args)


if __name__ == "__main__":
    unittest.main(verbosity=2)
