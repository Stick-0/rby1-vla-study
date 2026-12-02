#!/usr/bin/env python3
"""Explicitly resume only unfinished GT-pose evaluation; never retrain models."""
from __future__ import annotations
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal

import run_gt_pose_pipeline as pipeline
from gt_pose_data import RUN, ROOT, read_json, write_json, sha
from gt_pose_policy import validate_gt_pose_checkpoint
from gt_pose_resume_merge import inspect_partial, merge, recover_pending
from train_gt_pose import now
from evaluate_joint_target_slew import process_identity, gpu_sample


def inspect(run):
    pipeline.verify(read_json(run / "immutable_manifest.json"))
    for arm in ("control", "candidate"):
        state = read_json(run / arm / "status.json")
        assert state["status"] == "complete" and state["steps"] == 5000
        manifest, _ = validate_gt_pose_checkpoint(run / arm / "pretrained_model")
        assert manifest["base_model_sha256"] == state["model_sha256"]
        training = read_json(run / arm / "pretrained_model/training_manifest.json")
        for filename, digest in training["processor_sha256"].items():
            assert sha(run / arm / "pretrained_model" / filename) == digest
    original = read_json(run / "launcher.json")["identity"]
    assert process_identity(original["pid"]) != original, "Original supervisor is still running"
    plan = []
    for arm in ("control", "candidate"):
        for task in pipeline.TASKS:
            item = inspect_partial(run / arm / "eval" / task, task, enabled=arm == "candidate")
            plan.append({"arm": arm, "task": task, "completed_seeds": item["completed_seeds"],
                         "remaining_seeds": item["remaining_seeds"]})
    return plan


def execute(run, plan):
    assert read_json(run / "status.json")["status"] in ("paused", "failed"), "Experiment is not paused"
    assert not gpu_sample()[1], "A compute process is already using GPU"
    assert shutil.disk_usage(run).free > 5 * 1024**3, "Insufficient disk reserve"
    attempt = run / "resumes" / now().replace(":", "").replace("+", "_")
    attempt.mkdir(parents=True, exist_ok=False)
    write_json(attempt / "plan.json", {"created_at": now(), "tasks": plan,
                                      "resume_runner_sha256": sha(__file__),
                                      "merge_helper_sha256": sha(Path(__file__).with_name("gt_pose_resume_merge.py"))})
    previous = read_json(run / "status.json")
    write_json(attempt / "previous_status.json", previous)
    marker = run / "CANCEL_PIPELINE"
    assert marker.is_file(), "Explicit pause marker is missing"
    manifest = read_json(run / "immutable_manifest.json")
    for source in (Path(__file__).resolve(), Path(__file__).with_name("gt_pose_resume_merge.py").resolve()):
        manifest["source_sha256"][str(source)] = sha(source)
        shutil.copy2(source, attempt / source.name)
    write_json(attempt / "immutable_manifest.json", manifest)
    completed = previous.get("completed_stages", [])
    original_progress = pipeline.snapshot_progress
    def resume_progress(folder):
        result = original_progress(folder)
        for arm in ("control", "candidate"):
            rows = {}
            for task in pipeline.TASKS:
                for root in (run, attempt):
                    path = root / arm / "eval" / task / "episodes.json"
                    try:
                        for row in read_json(path):
                            rows[(task, row["seed"])] = row
                    except (FileNotFoundError, json.JSONDecodeError):
                        pass
            result["evaluation"][arm] = {"evaluated": len(rows),
                "successes": sum(bool(row["success"]) for row in rows.values()), "target": 75}
        result["resume_attempt"] = str(attempt)
        return result
    pipeline.snapshot_progress = resume_progress
    def interrupted(signum, frame):
        if pipeline._spawn_critical:
            pipeline._pending_signal = signum
            return
        raise RuntimeError(f"Resume supervisor received signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        marker.unlink()  # Explicit --resume under the lock, with interruption recovery already installed.
        with (run / "vram.csv").open("a", buffering=1) as memory_file:
            memory = csv.writer(memory_file)
            for item in plan:
                remaining = item["remaining_seeds"]
                if not remaining:
                    continue
                arm, task = item["arm"], item["task"]
                seeds_dir = attempt / "seeds"
                seeds_dir.mkdir(exist_ok=True)
                write_json(seeds_dir / f"{task}.json", {"task": task, "seeds": remaining})
                segment = attempt / arm / "eval"
                stage = f"{attempt.name}_{arm}_{task}"
                argv = pipeline.command(pipeline.EVALUATOR, "--policy-path", run / arm / "pretrained_model",
                    "--task", task, "--episodes", len(remaining), "--seeds-dir", seeds_dir, "--output", segment)
                completed.append(pipeline.run_child(run, stage, argv, manifest, completed, memory))
                receipt = merge(run / arm / "eval" / task, segment / task, task, enabled=arm == "candidate")
                write_json(attempt / f"{arm}_{task}_merge.json", receipt)
            argv = pipeline.command(pipeline.ANALYZER,
                "--control-dir", run / "control/eval", "--candidate-dir", run / "candidate/eval",
                "--output-dir", run / "analysis", "--baseline-dir", ROOT / "vla/runs/eval_smolvla_t1_t10",
                "--append-report", ROOT / "vla/reports/failure_analysis_20261127/failure_analysis.html")
            completed.append(pipeline.run_child(run, f"{attempt.name}_analysis", argv, manifest, completed, memory))
        pipeline.verify(manifest)
        write_json(run / "status.json", {"status": "complete", "finished_at": now(),
            "completed_stages": completed, "owned_processes": [],
            "report": str(run / "analysis/report.html"), **pipeline.snapshot_progress(run)})
    except BaseException as exc:
        marker.write_text("Paused or interrupted. Resume only by explicit user command.\n")
        write_json(run / "status.json", {"status": "paused", "stopped_at": now(), "error": repr(exc),
            "completed_stages": completed, "owned_processes": [], **pipeline.snapshot_progress(run)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="CPU-only integrity check; never starts an experiment")
    action.add_argument("--resume", action="store_true", help="Explicit authorization to resume pending evaluation")
    args = parser.parse_args()
    with (ROOT / "vla/runs/.smolvla_evaluation.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            assert read_json(args.run / "status.json")["status"] in ("paused", "failed")
            pipeline.verify(read_json(args.run / "immutable_manifest.json"))
            for arm in ("control", "candidate"):
                for task in pipeline.TASKS:
                    recover_pending(args.run / arm / "eval" / task, task, enabled=arm == "candidate")
        plan = inspect(args.run)
        if args.check:
            print(json.dumps({"status": "READY", "remaining_episodes": sum(len(p["remaining_seeds"]) for p in plan),
                              "tasks": plan}, ensure_ascii=False, indent=2))
        else:
            execute(args.run, plan)


if __name__ == "__main__":
    main()
