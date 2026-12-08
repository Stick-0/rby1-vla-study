#!/usr/bin/env python3
"""CPU-only publication tests; all mutations and Git pushes stay in /tmp."""
from __future__ import annotations
import argparse
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REAL_ROOT = HERE.parent
SPEC = importlib.util.spec_from_file_location("delta_publication_tested", HERE / "publish_joint_delta_action15.py")
p = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(p)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(p.encoded(value))


def command(*args):
    return subprocess.check_output(list(map(str, args)), text=True, stderr=subprocess.DEVNULL).strip()


class PublicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="joint-delta-publication-")
        cls.root = Path(cls.temporary.name)
        cls.remote = cls.root / "remote.git"
        cls.repo = cls.root / "rby1-vla-study"
        command("git", "clone", "--bare", "--no-hardlinks", REAL_ROOT / "rby1-vla-study", cls.remote)
        command("git", "clone", cls.remote, cls.repo)
        command("git", "-C", cls.repo, "config", "user.name", "Publication CPU Test")
        command("git", "-C", cls.repo, "config", "user.email", "publication-test@example.invalid")
        cls.old = cls.root / "vla/runs/joint_delta_20261203"
        cls.new = cls.root / "vla/runs/joint_delta_action15_20261203"
        cls.report = cls.root / "vla/reports/failure_analysis_20261127/failure_analysis.html"
        cls.original_constants = {k: getattr(p, k) for k in ("ROOT", "OLD", "NEW", "REPORT", "REMOTE", "__file__")}
        p.ROOT, p.OLD, p.NEW, p.REPORT, p.REMOTE = cls.root, cls.old, cls.new, cls.report, str(cls.remote)
        for name in ("joint_delta.py", "joint_delta_data.py", "joint_delta_action15.py", "train_joint_delta.py",
                     "prepare_joint_delta_data.py", "run_joint_delta_pipeline.py", "run_joint_delta_action15_pipeline.py",
                     "publish_joint_delta_action15.py", "test_publish_joint_delta_action15.py"):
            target = cls.root / "vla" / name; target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(HERE / name, target)
        p.__file__ = str(cls.root / "vla/publish_joint_delta_action15.py")
        cls.build_evidence()

    @classmethod
    def tearDownClass(cls):
        for key, value in cls.original_constants.items(): setattr(p, key, value)
        cls.temporary.cleanup()

    @classmethod
    def build_evidence(cls):
        original_model = REAL_ROOT / "vla/runs/joint_delta_20261203" / p.MODEL_REL
        model = cls.old / p.MODEL_REL; model.mkdir(parents=True)
        manifest = p.read(original_model / "joint_delta_manifest.json")
        for name in ("config.json", "train_config.json", "joint_delta_stats.json", "policy_preprocessor.json", "policy_postprocessor.json"):
            shutil.copyfile(original_model / name, model / name)
        (model / "model.safetensors").write_bytes(b"CPU fixture identity only; no model loaded")
        manifest["model_sha256"] = p.sha(model / "model.safetensors")
        for name in manifest["processor_sha256"]:
            if not (model / name).exists(): (model / name).write_bytes(b"CPU fixture processor identity")
            manifest["processor_sha256"][name] = p.sha(model / name)
        write(model / "joint_delta_manifest.json", manifest)
        write(cls.old / "train/training_status.json", {"status": "complete", "step": 25000})
        write(cls.old / "train/training_config_audit.json", {"status": "PASS"})
        (cls.old / "train/metrics.jsonl").write_text('{"step":25000,"loss":0.01}\n')
        write(cls.old / "status.json", {"status": "complete"})
        write(cls.new / "status.json", {"status": "evaluation_complete", "updated_at": "fixture"})
        source_map = {str(path): p.sha(path) for path in (cls.root / "vla").glob("*.py")}
        baseline, outcomes = {}, []
        for folder, steps in ((cls.old, 50), (cls.new, 15)):
            for name, expected in source_map.items():
                target = folder / "source" / Path(name).relative_to(cls.root)
                target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(name, target)
            write(folder / "immutable_manifest.json", {"source_sha256": source_map, "input_sha256": {}})
            protocol = {"experiment": folder.name, "evaluation": {"n_action_steps": steps}}
            write(folder / "experiment_protocol.json", protocol)
            write(folder / "stages/analysis.json", {"status": "PASS"})
            current, validations, tasks = {}, [], {}
            for task in p.TASKS:
                base_rows = p.read(cls.repo / "artifacts/results/baseline" / task / "episodes.json")[:25]
                baseline.update({(task, row["seed"]): row["success"] for row in base_rows})
                rows = [{"task": task, "seed": seed, "success": bool((seed + int(task[1:]) + steps) % 3),
                         "chunk_size": 50, "n_action_steps": steps} for seed in p.SEEDS]
                current.update({(task, row["seed"]): row["success"] for row in rows})
                horizon = p.read(cls.repo / "artifacts/results/baseline" / task / "summary.json")["horizon_steps"]
                metadata = dict(model_sha256=manifest["model_sha256"], policy_config_sha256=manifest["config_sha256"],
                    training_config_sha256=manifest["training_config_sha256"], stats_sha256=manifest["stats_sha256"],
                    processor_sha256=manifest["processor_sha256"], delta_manifest_sha256=p.sha(model / "joint_delta_manifest.json"),
                    completed_training_steps=25000, training_mode="official", chunk_size=50, n_action_steps=steps,
                    fps=15, horizon_steps=horizon, source_sha256=source_map)
                summary = dict(task=task, episodes=25, successes=sum(r["success"] for r in rows), complete=True,
                    smoke_only=False, chunk_size=50, n_action_steps=steps, policy_path=str(model),
                    horizon_steps=horizon, joint_delta_metadata=metadata)
                sub = folder / "eval" / task
                write(sub / "episodes.json", rows); write(sub / "summary.json", summary); write(sub / "run_metadata.json", metadata)
                validations.append(dict(task=task, status="PASS", episodes=25,
                    summary_sha256=p.sha(sub / "summary.json"), episodes_sha256=p.sha(sub / "episodes.json")))
                left = baseline if steps == 50 else outcomes[0]
                choose = lambda table: {k: v for k, v in table.items() if k[0] == task}
                tasks[task] = {"paired": p.paired(choose(left), choose(current))}
            comparison = dict(status="complete", experiment=folder.name, protocol=protocol, tasks=tasks,
                              validation=validations, combined=p.paired(baseline if steps == 50 else outcomes[0], current))
            if steps == 15:
                comparison["absolute_baseline_context"] = p.paired(baseline, current)
                comparison["action50_vs_absolute_baseline"] = p.read(cls.old / "analysis/comparison.json")["combined"]
            outcomes.append(current)
            write(folder / "analysis/comparison.json", comparison)
            (folder / "analysis/report.html").write_text('<!doctype html><html><body><h2>Fixture</h2><a href="missing.npz">NPZ</a></body></html>')
        # Original report bytes keep old images and content for real link checks.
        source = (REAL_ROOT / "vla/reports/failure_analysis_20261127/failure_analysis.html").read_text()
        cls.report.parent.mkdir(parents=True, exist_ok=True)
        before = p.digest(source.encode())
        for folder, identifier in ((cls.old, "joint-delta-20261203"), (cls.new, "joint-delta-action15-20261203")):
            source = source.replace("</body>", f'<section id="{identifier}"><h2>Fixture {identifier}</h2></section></body>')
            after = p.digest(source.encode())
            write(folder / "analysis/append_report_receipt.json", dict(status="APPENDED", target=str(cls.report),
                before_sha256=before, after_sha256=after, comparison_sha256=p.sha(folder / "analysis/comparison.json")))
            before = after
        cls.report.write_text(source)

    def args(self, **kwargs):
        return argparse.Namespace(parent_run=self.old, run=self.new, repo=self.repo,
                                  dry_run=kwargs.get("dry_run", False), push=kwargs.get("push", False))

    def test_01_incomplete_is_rejected_without_repo_write(self):
        path = self.new / "status.json"; old = path.read_bytes()
        write(path, {"status": "running"})
        try:
            with self.assertRaisesRegex(ValueError, "not complete"): p.publish(self.args())
            self.assertFalse((self.new / "publication_receipt.json").exists())
            self.assertEqual(p.changed_paths(self.repo), set())
        finally: path.write_bytes(old)

    def test_02_seed_and_model_mismatch_rejected(self):
        path = self.new / "eval/T1/episodes.json"; old = path.read_bytes(); value = json.loads(old)
        value[1]["seed"] = value[0]["seed"]; write(path, value)
        try:
            with self.assertRaisesRegex(ValueError, "count/seeds"): p.validate_runs(self.old, self.new, self.repo)
        finally: path.write_bytes(old)
        path = self.old / p.MODEL_REL / "model.safetensors"; old = path.read_bytes(); path.write_bytes(b"wrong")
        try:
            with self.assertRaisesRegex(ValueError, "identity mismatch"): p.validate_runs(self.old, self.new, self.repo)
        finally: path.write_bytes(old)

    def test_03_git_guards_and_plan_deduplication(self):
        path = self.repo / "foreign.txt"; path.write_text("unrelated work")
        try:
            with self.assertRaisesRegex(ValueError, "unrelated"): p.repository_guard(self.repo)
        finally: path.unlink()
        plan = p.source_plan(self.old, self.new)
        self.assertEqual(len([x for x in plan if x == "overlay/vla/joint_delta.py"]), 1)
        self.assertTrue(all(x.suffix in p.SAFE_SUFFIXES for x in plan.values()))
        with self.assertRaisesRegex(ValueError, "Unsafe"): p.safe_destination(self.repo, "../outside")
        with self.assertRaisesRegex(ValueError, "Unsafe"): p.safe_destination(self.repo, ".git/config")

    def test_04_full_no_push_then_recover_push_and_idempotency(self):
        with contextlib.redirect_stdout(io.StringIO()):
            dry = p.publish(self.args(dry_run=True))
        self.assertEqual(dry["status"], "DRY_RUN")
        self.assertFalse((self.new / "publication_receipt.json").exists())
        with contextlib.redirect_stdout(io.StringIO()): receipt = p.publish(self.args())
        self.assertEqual(receipt["status"], "archived")
        self.assertEqual(p.git(self.repo, "rev-parse", "HEAD"), p.EXPECTED_HEAD)
        verification = p.read(self.new / "publication_verification.json")
        self.assertEqual(verification["checks"]["status"], "PASS")
        self.assertIn("joint_delta_action15", verification)
        # Live supervisor snapshots may move while immutable evidence remains fixed.
        write(self.new / "status.json", {"status": "publication_failed", "updated_at": "later"})
        changed = self.repo / "README.md"; original = changed.read_bytes(); changed.write_bytes(original + b"foreign")
        try:
            with self.assertRaisesRegex(ValueError, "Foreign edit"): p.publish(self.args(push=True))
        finally: changed.write_bytes(original)
        changed.write_bytes(original + b"foreign staged")
        command("git", "-C", self.repo, "add", "--", "README.md")
        changed.write_bytes(original)
        try:
            with self.assertRaisesRegex(ValueError, "Foreign staged edit"): p.publish(self.args(push=True))
        finally:
            command("git", "-C", self.repo, "restore", "--staged", "--", "README.md")
        marker = self.new / "CANCEL_PUBLICATION"; marker.write_text("test")
        try:
            with self.assertRaisesRegex(ValueError, "Cancellation"): p.publish(self.args(push=True))
        finally: marker.unlink()
        # Inject process failure after Git commit, before durable commit receipt.
        original_git = p.git
        def interruption(repo, *args, **kwargs):
            result = original_git(repo, *args, **kwargs)
            if args and args[0] == "commit": raise RuntimeError("after commit crash fixture")
            return result
        with patch.object(p, "git", side_effect=interruption), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "after commit crash"): p.publish(self.args(push=True))
        committed = original_git(self.repo, "rev-parse", "HEAD")
        self.assertNotEqual(committed, p.EXPECTED_HEAD)
        self.assertEqual(p.read(self.new / "publication_receipt.json")["phase"], "committing")
        with contextlib.redirect_stdout(io.StringIO()): result = p.publish(self.args(push=True))
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["commit"], committed)
        self.assertEqual(p.remote_head(self.repo), committed)
        self.assertEqual(p.changed_paths(self.repo), set())
        # Subsequent pipeline-stage files do not alter the already journaled plan.
        write(self.new / "stages/publication.json", {"status": "PASS"})
        with contextlib.redirect_stdout(io.StringIO()): again = p.publish(self.args(push=True))
        self.assertEqual(again["commit"], committed)
        self.assertEqual(p.changed_paths(self.repo), set())


if __name__ == "__main__":
    unittest.main(verbosity=2)
