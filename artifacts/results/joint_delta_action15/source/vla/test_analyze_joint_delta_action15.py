#!/usr/bin/env python3
"""CPU fixtures only: no dataset, simulator, model loading, or real report writes."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import analyze_joint_delta_action15 as analysis


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="joint-delta-action15-analysis-")
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def trajectory(self, interval=15):
        count = 31; steps = np.arange(count)
        state = np.repeat((steps*.001).astype(np.float32)[:, None], 16, axis=1)
        state[:, 14:] = .5
        anchor = state[steps//interval*interval, :14].copy()
        delta = np.full((count, 16), .02, dtype=np.float32); delta[:, 14:] = .75
        actions = delta.copy(); actions[:, :14] += anchor
        return {"actions": actions, "raw_delta_actions": delta, "chunk_anchors": anchor,
                "measured_states": state, "applied_arm_targets": actions[:, :14].astype(np.float64),
                "chunk_offsets": steps % interval, "chunk_indices": steps//interval,
                "action_replan": steps % interval == 0, "select_action_wall_ms": np.ones(count),
                "predicted_chunk_lengths": np.full(count, 50), "retained_chunk_lengths": np.full(count, 15),
                "diagnostic_metadata": json.dumps({"capture_errors": []})}

    def episode(self, arrays, interval=15):
        path = self.root / "episode.npz"; np.savez_compressed(path, **arrays)
        return analysis.episode_metrics(path, {"seed": 100000}, interval)

    def test_replans_at_15_and_30_use_new_measured_anchor(self):
        result = self.episode(self.trajectory())
        self.assertEqual(result["inference_count"], 3)
        self.assertEqual(result["actions"], 31)
        self.assertAlmostEqual(result["select_action_seconds"], .031)
        self.assertEqual(result["joint_limit_clipped_steps"], 0)

    def test_original50_metrics_remain_supported(self):
        result = self.episode(self.trajectory(50), interval=50)
        self.assertEqual(result["inference_count"], 1)
        self.assertEqual(result["max_replan_jump_rad"], 0)

    def test_actual_wrapper_and_evaluator_commit_are_analyzer_compatible(self):
        from test_joint_delta_action15 import fixture, evaluator
        row, arrays, metadata = fixture()
        evaluator.commit_episode(self.root, row, arrays, metadata, None)
        committed, _ = evaluator.inspect_commits(self.root, metadata)
        result = analysis.episode_metrics(self.root / "episode_seed100000.npz", committed[0], 15)
        self.assertEqual(result["inference_count"], 3)
        self.assertEqual(result["actions"], 31)
        self.assertGreater(result["joint_limit_clipped_steps"], 0)

    def test_reject_rebased_midchunk_even_if_equation_matches(self):
        values = self.trajectory()
        values["chunk_anchors"][1] = values["measured_states"][1, :14]
        values["actions"][1, :14] = values["raw_delta_actions"][1, :14] + values["chunk_anchors"][1]
        with self.assertRaisesRegex(ValueError, "anchor"):
            self.episode(values)

    def test_reject_wrong_interval_gripper_prediction_and_nonfinite(self):
        for key, mutate in (
            ("chunk_offsets", lambda x: x.__setitem__(15, 15)),
            ("actions", lambda x: x.__setitem__((0, 15), .123)),
            ("predicted_chunk_lengths", lambda x: x.__setitem__(0, 15)),
            ("retained_chunk_lengths", lambda x: x.__setitem__(0, 50)),
            ("select_action_wall_ms", lambda x: x.__setitem__(0, np.nan)),
        ):
            with self.subTest(key=key):
                values = self.trajectory(); mutate(values[key])
                with self.assertRaises(ValueError): self.episode(values)

    def metadata(self):
        shared = self.root / "sim_env.py"; shared.write_text("fixture")
        checkpoint = {"policy_path": "/fixture/025000/pretrained_model", "model_sha256": "model",
                      "config_sha256": "config", "training_config_sha256": "training", "stats_sha256": "stats",
                      "processor_sha256": {"pre": "sha"}, "delta_manifest_sha256": "manifest"}
        current = {"schema": "joint-delta-action15-evaluation-v1", "task": "T1", "seeds": analysis.SEEDS,
                   "chunk_size": 50, "n_action_steps": 15, "checkpoint_n_action_steps": 50,
                   "execution_policy": "first15_of_predicted50_reanchor_from_current_raw_state",
                   "evaluation_mode": "official", "preflight_only": False, "preflight_steps": None,
                   "smoke_only": False, "smoke_steps": None, "fps": 15, "completed_training_steps": 25000,
                   "training_mode": "official", "horizon_steps": 100, "horizons_sha256": "horizon",
                   "seed_file_sha256": "seed", "device": "cuda", "source_sha256": {str(shared): analysis.sha(shared)}}
        current.update({key: value for key, value in checkpoint.items() if key != "config_sha256"})
        current["policy_config_sha256"] = checkpoint["config_sha256"]
        reference = deepcopy(current); reference["n_action_steps"] = 50
        return current, reference, checkpoint

    def test_identical_checkpoint_metadata(self):
        current, reference, checkpoint = self.metadata()
        analysis.validate_metadata(current, reference, checkpoint, "T1")

    def test_reject_model_stats_config_seed_and_preflight_mismatch(self):
        for field, value in (("model_sha256", "different"), ("policy_config_sha256", "different"),
                             ("stats_sha256", "different"), ("preflight_only", True),
                             ("n_action_steps", 50), ("seeds", [0]), ("horizon_steps", 99)):
            with self.subTest(field=field):
                current, reference, checkpoint = self.metadata(); current[field] = value
                with self.assertRaises(ValueError): analysis.validate_metadata(current, reference, checkpoint, "T1")

    def test_reject_modified_shared_source(self):
        current, reference, checkpoint = self.metadata()
        Path(next(iter(current["source_sha256"]))).write_text("changed")
        with self.assertRaisesRegex(ValueError, "source changed"):
            analysis.validate_metadata(current, reference, checkpoint, "T1")

    def publication(self):
        parent, run = self.root / "parent", self.root / "candidate"
        directory = parent / "analysis"; directory.mkdir(parents=True)
        target = self.root / "cumulative.html"
        target.write_text(f'<html><body><section id="{analysis.PARENT_SECTION_ID}">prior result</section></body></html>')
        parent_report = directory / "comparison.json"; parent_report.write_bytes(analysis.encoded({"status": "complete"}))
        receipt = {"status": "APPENDED", "target": str(target), "comparison_sha256": analysis.sha(parent_report),
                   "after_sha256": analysis.sha(target)}
        (directory / "append_report_receipt.json").write_bytes(analysis.encoded(receipt))
        report = {"status": "complete", "created_at": "fixture", "combined": {"episodes": 250}}
        section = f'<section id="{analysis.SECTION_ID}">fixture comparison</section>'
        return run, report, section, parent, target

    def snapshot(self):
        return {str(path.relative_to(self.root)): (path.read_bytes(), path.stat().st_mtime_ns)
                for path in self.root.rglob("*") if path.is_file()}

    def test_hash_linked_append_and_byte_identical_rerun(self):
        args = self.publication(); before = analysis.sha(args[-1])
        analysis.publish_report(*args, append_html=True)
        receipt = analysis.read(args[0] / "analysis/append_report_receipt.json")
        self.assertEqual(receipt["before_sha256"], before)
        self.assertEqual(receipt["after_sha256"], analysis.sha(args[-1]))
        self.assertEqual(receipt["parent_append_receipt_sha256"], analysis.sha(args[3] / "analysis/append_report_receipt.json"))
        snap = self.snapshot(); analysis.publish_report(*args, append_html=True)
        self.assertEqual(snap, self.snapshot())
        self.assertEqual(args[-1].read_text().count(f'id="{analysis.SECTION_ID}"'), 1)

    def test_standalone_then_append_uses_same_immutable_result(self):
        args = self.publication(); before = args[-1].read_bytes()
        analysis.publish_report(*args, append_html=False)
        self.assertEqual(args[-1].read_bytes(), before)
        analysis.publish_report(*args, append_html=True)
        self.assertTrue((args[0] / "analysis/append_report_receipt.json").exists())

    def test_recover_crash_after_html_before_receipt(self):
        args = self.publication(); original = analysis.immutable_bytes
        def crash(path, value):
            if Path(path).name == "append_report_receipt.json": raise OSError("simulated power loss")
            return original(path, value)
        with patch.object(analysis, "immutable_bytes", side_effect=crash):
            with self.assertRaises(OSError): analysis.publish_report(*args, append_html=True)
        after = args[-1].read_bytes()
        analysis.publish_report(*args, append_html=True)
        self.assertEqual(after, args[-1].read_bytes())

    def test_recover_crash_before_html_replace(self):
        args = self.publication(); original = analysis.atomic_bytes
        def crash(path, value):
            if Path(path) == args[-1]: raise OSError("simulated power loss")
            return original(path, value)
        with patch.object(analysis, "atomic_bytes", side_effect=crash):
            with self.assertRaises(OSError): analysis.publish_report(*args, append_html=True)
        analysis.publish_report(*args, append_html=True)
        self.assertTrue((args[0] / "analysis/append_report_receipt.json").exists())

    def test_reject_mutated_complete_result_without_writes(self):
        args = self.publication(); analysis.publish_report(*args, append_html=True)
        snapshot = self.snapshot(); args[1]["new_result"] = "different"
        with self.assertRaises(ValueError): analysis.publish_report(*args, append_html=True)
        self.assertEqual(snapshot, self.snapshot())

    def test_reject_unrelated_html_mutation_without_report_writes(self):
        args = self.publication(); args[-1].write_text(args[-1].read_text() + "external mutation")
        snapshot = self.snapshot()
        with self.assertRaises(ValueError): analysis.publish_report(*args, append_html=True)
        self.assertEqual(snapshot, self.snapshot())
        self.assertFalse(args[0].exists())

    def test_reject_incomplete_report_without_writes(self):
        args = self.publication(); args[1]["combined"]["episodes"] = 249
        snapshot = self.snapshot()
        with self.assertRaises(ValueError): analysis.publish_report(*args, append_html=True)
        self.assertEqual(snapshot, self.snapshot())

    def test_reject_incomplete_parent_before_candidate_outputs(self):
        parent = self.root / "parent"; parent.mkdir()
        (parent / "status.json").write_text('{"status":"running"}')
        snapshot = self.snapshot()
        with self.assertRaisesRegex(ValueError, "not complete"):
            analysis.analyze(self.root / "candidate", parent=parent)
        self.assertEqual(snapshot, self.snapshot())

    def test_paired_direction_and_exact_discordance(self):
        result = analysis.paired([False, True, True, False], [True, False, True, True])
        self.assertEqual(result["baseline_successes"], 2)
        self.assertEqual(result["candidate_successes"], 3)
        self.assertEqual(result["failure_to_success"], 2)
        self.assertEqual(result["success_to_failure"], 1)
        self.assertEqual(result["difference_pp"], 25)


if __name__ == "__main__":
    unittest.main(verbosity=2)
