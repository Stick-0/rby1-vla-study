"""Queue completion gates and preflight checks without GPU or simulator."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import run_joint_delta_action15_pipeline as pipeline


class QueueGates(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def put(self, name, value):
        path = self.path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def completed(self):
        self.put("status.json", dict(status="complete", evaluation=dict(evaluated=250)))
        self.put("stages/analysis.json", dict(status="PASS"))
        self.put("analysis/comparison.json", dict(status="complete", combined=dict(episodes=250)))
        self.put("analysis/append_report_receipt.json", dict(status="APPENDED"))

    def test_active_parent_waits_without_treating_partial_success_as_complete(self):
        self.put("status.json", dict(status="running", supervisor_pid=12, evaluation=dict(evaluated=249)))
        with patch.object(pipeline, "process_identity", return_value={"pid": 12}):
            self.assertFalse(pipeline.parent_ready(self.path)[0])

    def test_dead_parent_and_failed_parent_cannot_launch_evaluation(self):
        self.put("status.json", dict(status="running", supervisor_pid=12))
        with patch.object(pipeline, "process_identity", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "absent"):
                pipeline.parent_ready(self.path)
        self.put("status.json", dict(status="failed", error="bad archive"))
        with self.assertRaisesRegex(RuntimeError, "bad archive"):
            pipeline.parent_ready(self.path)

    def test_parent_requires_complete_analysis_and_html_receipt(self):
        self.completed()
        self.assertTrue(pipeline.parent_ready(self.path)[0])
        self.put("analysis/comparison.json", dict(status="complete", combined=dict(episodes=249)))
        with self.assertRaises(AssertionError):
            pipeline.parent_ready(self.path)
        self.completed()
        self.put("analysis/append_report_receipt.json", dict(status="pending"))
        with self.assertRaises(AssertionError):
            pipeline.parent_ready(self.path)

    def test_progress_is_from_committed_episode_indexes(self):
        self.put("eval/T1/episodes.json", [dict(success=True), dict(success=False)])
        self.put("eval/T10/episodes.json", [dict(success=True)])
        value = pipeline.progress(self.path)
        self.assertEqual((value["evaluated"], value["successes"], value["target"]), (3, 2, 250))
        self.assertEqual(value["tasks"]["T9"]["evaluated"], 0)

    def test_cancel_marker_blocks_queue(self):
        (self.path / "CANCEL_PIPELINE").touch()
        with self.assertRaisesRegex(ValueError, "Cancellation marker"):
            pipeline.should_stop(self.path)

    def test_preflight_reuse_checks_same_checkpoint_and_all_three_replans(self):
        from test_joint_delta_action15 import checkpoint_fixture, fixture, evaluator
        parent = self.path / "parent"
        policy = parent / "train/checkpoints/025000/pretrained_model"
        policy.parent.mkdir(parents=True)
        checkpoint_fixture(policy)
        args = SimpleNamespace(policy_path=policy, delta_manifest=policy / "joint_delta_manifest.json",
               task="T1", seeds_dir=pipeline.PROJECT / "vla_lab/eval_seeds",
               horizons=pipeline.PROJECT / "vla_lab/eval_horizons.json", output=self.path / "preflight_eval",
               smoke_steps=31, n_action_steps=15, episodes=1, device="cuda", no_video=True, resume=True)
        folder, metadata, _, _ = evaluator.prepare(args)
        row, arrays, _ = fixture(preflight=True)
        arrays["joint_delta_metadata"] = json.dumps(metadata)
        evaluator.commit_episode(folder, row, arrays, metadata, None)
        with patch.object(pipeline, "PARENT", parent):
            self.assertEqual(pipeline.validate_preflight(self.path)["replans"], 3)
            self.put("preflight_eval/T1/run_metadata.json", {**metadata, "model_sha256": "wrong"})
            with self.assertRaisesRegex(AssertionError, "checkpoint/protocol"):
                pipeline.validate_preflight(self.path)


if __name__ == "__main__":
    unittest.main()
