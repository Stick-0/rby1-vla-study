#!/usr/bin/env python3
"""CPU-only pipeline contract regressions; all fixture outputs live under /tmp.

Subprocesses are replaced by producers of the real stage JSON contracts. No
collection, export, model load, GPU work, browser, or real report edit is run.
"""
from contextlib import ExitStack
import json
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import run_recovery_pipeline as master


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class Fixture:
    def __init__(self, root):
        self.root = root
        self.paths = {
            "ROOT": root, "VLA": root / "vla", "COLLECTION": root / "collection",
            "DATASET": root / "dataset", "MERGED": root / "dataset/merged/recovery",
            "POSTPROCESS": root / "postprocess", "TRAINING": root / "training",
            "MODEL": root / "model", "EVAL": root / "evaluation",
            "REPORT_DIR": root / "report", "REPORT": root / "report/failure_analysis.html",
            "BASELINE": root / "baseline", "ACTION10": root / "action10",
        }
        self.run = root / "master"
        self.run.mkdir()
        self.paths["VLA"].mkdir()
        self.calls = []
        self.fail_stage = None
        self.bad_eval_validation = False
        self.omit_section = False
        self.frozen = {"fixture": "v1"}
        self.collection()

    def collection(self, status="complete"):
        put(self.paths["COLLECTION"] / "status.json", {
            "status": status, "pid": 12345, "updated_at": "fixture",
            "tasks": {f"T{i}": {"status": "complete", "saved": 50} for i in range(1, 11)}})

    def postprocess(self):
        put(self.paths["MERGED"] / "meta/info.json", {
            "total_episodes": 500, "total_tasks": 10, "total_frames": 200000, "fps": 15,
            "features": {key: {"shape": [16]} for key in ("action", "observation.state")}})
        put(self.paths["POSTPROCESS"] / "status.json", {
            "status": "complete", "merged_output": str(self.paths["MERGED"]),
            "incomplete_archives_excluded": True, "baseline_preserved": True})
        put(self.paths["POSTPROCESS"] / "merged_validation.json", {
            "status": "PASS", "root": str(self.paths["MERGED"]),
            "episodes": 500, "tasks": 10, "frames": 200000})
        put(self.paths["POSTPROCESS"] / "raw_validation.json", {
            "status": "PASS", "episodes": 500, "seeds_per_task": [1000, 1049],
            "tasks": {f"T{i}": {"episodes": 50} for i in range(1, 11)}})

    def produce(self, name):
        self.calls.append(name)
        if name == self.fail_stage:
            if name == "train":
                put(self.paths["TRAINING"] / "status.json", {"status": "failed"})
                self.paths["MODEL"].mkdir()
                (self.paths["MODEL"] / "preserved_partial").write_text("do not delete")
            return 7
        if name == "postprocess":
            self.postprocess()
        elif name == "train":
            put(self.paths["TRAINING"] / "status.json", {"status": "complete"})
            put(self.paths["TRAINING"] / "validation.json", {"status": "PASS"})
        elif name == "evaluate":
            put(self.paths["EVAL"] / "status.json", {"status": "complete"})
            put(self.paths["EVAL"] / "validation.json", {"status": "FAIL" if self.bad_eval_validation else "PASS"})
            put(self.paths["EVAL"] / "results.json", {"episodes": 250})
        elif name == "append_analysis":
            self.paths["REPORT_DIR"].mkdir(exist_ok=True)
            section = "" if self.omit_section else '<section id="recovery-action50-n25"></section>'
            self.paths["REPORT"].write_text("<html>" + section + "</html>")
            put(self.paths["REPORT_DIR"] / "comparison_recovery_action50_n25.json", {"fixture": True})
        elif name == "validate_html":
            put(self.paths["REPORT_DIR"] / "report_validation.json", {"status": "PASS"})
        return 0

    def popen(self, command, **kwargs):
        name = next(name for name, argv in master.commands().items() if argv == command)
        code = self.produce(name)
        class Process:
            pid = 54321
            returncode = code
            def poll(self):
                return self.returncode
        return Process()

    def patch(self):
        stack = ExitStack()
        for key, value in self.paths.items():
            stack.enter_context(patch.object(master, key, value))
        stack.enter_context(patch.object(master, "source_hashes", lambda: self.frozen.copy()))
        stack.enter_context(patch.object(master, "dry_plan", lambda *_: {"ready": True}))
        stack.enter_context(patch.object(master.subprocess, "Popen", self.popen))
        stack.enter_context(patch.object(master.shutil, "disk_usage", lambda _: type("Space", (), {"free": 100 * 1024**3})()))
        return stack

    def execute(self):
        pipeline = master.Pipeline(self.run)
        try:
            pipeline.execute()
        except BaseException as exc:
            pipeline.abort(exc)
            raise
        return json.loads((self.run / "status.json").read_text())


class Contracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="recovery-pipeline-check-")
        self.fixture = Fixture(Path(self.temp.name))
        self.patches = self.fixture.patch()

    def tearDown(self):
        self.patches.close()
        self.temp.cleanup()

    def test_all_stages_and_completed_rerun(self):
        f = self.fixture
        state = f.execute()
        self.assertEqual(state["status"], "complete")
        self.assertEqual(f.calls, list(master.commands()))
        self.assertEqual(state["data_validation"]["episodes"], 500)
        f.calls.clear()
        state = f.execute()
        self.assertEqual(f.calls, ["train", "evaluate", "append_analysis", "validate_html"])
        self.assertEqual(state["steps"]["postprocess"]["status"], "verified_previous_completion")
        self.assertTrue(list(f.run.glob("status_before_resume_*.json")))

    def test_collection_diagnosis_waits_without_launch_then_manual_repair_resumes(self):
        f = self.fixture
        for status in ("needs_diagnosis", "failed"):
            with self.subTest(status=status):
                f.calls.clear()
                f.collection(status)
                observed = []
                def repair_after_wait(seconds):
                    self.assertEqual(seconds, 15)
                    state = json.loads((f.run / "status.json").read_text())
                    self.assertEqual(state["status"], "waiting_for_collection_diagnosis")
                    self.assertTrue(state["collection_attention"])
                    self.assertEqual(f.calls, [])
                    observed.append(status)
                    f.collection("complete")
                with patch.object(master.time, "sleep", repair_after_wait):
                    self.assertEqual(f.execute()["status"], "complete")
                self.assertEqual(observed, [status])

    def test_dead_collector_waits_without_launch_then_manual_repair_resumes(self):
        f = self.fixture
        f.collection("collection")
        observed = []
        def repair_after_wait(seconds):
            state = json.loads((f.run / "status.json").read_text())
            self.assertEqual(state["status"], "waiting_for_collection_diagnosis")
            self.assertIn("stopped", state["collection_attention"])
            self.assertEqual(f.calls, [])
            observed.append(True)
            f.collection("complete")
        with patch.object(master.os, "kill", side_effect=ProcessLookupError), patch.object(master.time, "sleep", repair_after_wait):
            self.assertEqual(f.execute()["status"], "complete")
        self.assertEqual(observed, [True])

    def test_false_collection_completion_is_blocked(self):
        with patch.object(master, "dry_plan", lambda *_: {"ready": False}):
            with self.assertRaisesRegex(RuntimeError, "Collection incomplete"):
                self.fixture.execute()
        self.assertEqual(self.fixture.calls, [])

    def test_failed_child_preserves_artifact_and_stops_then_resumes(self):
        f = self.fixture
        f.fail_stage = "train"
        with self.assertRaisesRegex(RuntimeError, "train exited 7"):
            f.execute()
        self.assertEqual(f.calls, ["postprocess", "train"])
        self.assertEqual((f.paths["MODEL"] / "preserved_partial").read_text(), "do not delete")
        self.assertEqual((f.run / "train.exit_code").read_text(), "7\n")
        # The real train stage intentionally requires diagnosis for partial output;
        # this fixture models a separately repaired/revalidated stage on relaunch.
        f.fail_stage = None
        f.calls.clear()
        self.assertEqual(f.execute()["status"], "complete")
        self.assertEqual(f.calls[0], "train")
        self.assertTrue((f.paths["MODEL"] / "preserved_partial").exists())

    def test_success_exit_with_failed_evaluation_validation_blocks_report(self):
        self.fixture.bad_eval_validation = True
        with self.assertRaisesRegex(RuntimeError, "Evaluation validation incomplete"):
            self.fixture.execute()
        self.assertEqual(self.fixture.calls, ["postprocess", "train", "evaluate"])

    def test_report_missing_appendix_blocks_render_validation(self):
        self.fixture.omit_section = True
        with self.assertRaisesRegex(RuntimeError, "Recovery analysis section missing"):
            self.fixture.execute()
        self.assertNotIn("validate_html", self.fixture.calls)

    def test_existing_postprocess_wrong_dataset_is_not_silently_reused(self):
        f = self.fixture
        f.postprocess()
        state = json.loads((f.paths["POSTPROCESS"] / "status.json").read_text())
        state["merged_output"] = str(f.root / "different_dataset")
        put(f.paths["POSTPROCESS"] / "status.json", state)
        with self.assertRaisesRegex(RuntimeError, "Postprocess merged path mismatch"):
            f.execute()
        self.assertEqual(f.calls, [])

    def test_changed_source_blocks_resume_before_any_stage(self):
        f = self.fixture
        f.execute()
        f.calls.clear()
        f.frozen = {"fixture": "v2"}
        with self.assertRaisesRegex(RuntimeError, "frozen pipeline"):
            f.execute()
        self.assertEqual(f.calls, [])

    def test_abort_escalates_and_records_failure(self):
        f = self.fixture
        p = master.Pipeline(f.run)
        class Stubborn:
            pid = 6789
            calls = 0
            def poll(self): return None
            def wait(self, timeout=None):
                self.calls += 1
                if self.calls == 1:
                    raise subprocess.TimeoutExpired("fixture", timeout)
                return -9
        p.child = Stubborn()
        sent = []
        with patch.object(master.os, "killpg", lambda pid, sig: sent.append((pid, sig))):
            p.abort(RuntimeError("fixture stop"))
        self.assertEqual(sent, [(6789, signal.SIGTERM), (6789, signal.SIGKILL)])
        self.assertEqual(json.loads((f.run / "status.json").read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
