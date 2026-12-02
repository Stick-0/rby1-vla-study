#!/usr/bin/env python3
"""Supervise the authorized GT-pose pilot: matched training and evaluation.

Uses isolated output folders, cancellation markers, owned process groups,
immutable input/source hashes, a 16 GiB GPU limit, and automatic JSON/HTML analysis.
No cancelled recovery experiment is imported as an executable pipeline.
"""
from __future__ import annotations
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from gt_pose_data import ROOT, RUN, BASELINE, ORIGINAL_SHA, read_json, write_json, sha
from train_gt_pose import now, cancelled
from evaluate_joint_target_slew import process_identity, group_members, stop_child, gpu_sample

PROJECT = ROOT / "lightwheel_rby1_transfer"
PYTHON = Path("/home/jm/miniforge3/envs/lerobot-vla/bin/python")
TASKS = ("T1", "T3", "T7")
TRAINER = ROOT / "vla/train_gt_pose.py"
EVALUATOR = PROJECT / "vla_lab/scripts/eval_smolvla_gt_pose.py"
ANALYZER = ROOT / "vla/analyze_gt_pose.py"
_spawn_critical = False
_pending_signal = None


def command(script, *args):
    return ["/bin/bash", "--noprofile", "--norc", "-c",
            'source "$1" >/dev/null && export PYTHONPATH="$2/vla_lab/scripts:$3/vla" && shift 3 && exec ./run_python.sh "$@"',
            "gt-pose", str(ROOT / "vla/activate.sh"), str(PROJECT), str(ROOT), str(script), *map(str, args)]


def source_paths():
    files = [ROOT / "vla" / name for name in (
        "run_gt_pose_pipeline.py", "train_gt_pose.py", "gt_pose_data.py",
        "gt_pose_policy.py", "prepare_gt_pose_data.py", "analyze_gt_pose.py",
        "finetune_recovery_policy.py", "evaluate_joint_target_slew.py", "check_gt_pose_gpu.py", "activate.sh",
        "gt_pose_features.py", "test_gt_pose_policy.py", "test_gt_pose_features.py")]
    files += [PROJECT / "vla_lab/scripts" / name for name in
              ("eval_smolvla_gt_pose.py", "check_gt_pose_sim.py", "eval_diagnostics.py", "failure_analysis.py", "sim_env.py", "video.py")]
    files += [PROJECT / "scripts" / name for name in (
        "project_paths.py", "rby1_format.py", "kinematics.py", "layout_randomization.py",
        "success_original.py", "vendor/original_predicates.py")]
    files += [PROJECT / "run_python.sh", PROJECT / "vla_lab/eval_horizons.json"]
    files += list((PROJECT / "vla_lab/eval_seeds").glob("*.json"))
    files += list((ROOT / "lerobot/src/lerobot/policies/smolvla").glob("*.py"))
    files += [ROOT / "lerobot/src/lerobot/datasets" / name for name in ("lerobot_dataset.py", "video_utils.py")]
    for task in TASKS:
        files += [PROJECT / f"environments/T{int(task[1:]):02d}.{extension}" for extension in ("json", "usd")]
    files += sorted((ROOT / "rby1-sim-isaac/assets").rglob("*.usd"))
    files += sorted((ROOT / "rby1-sim-isaac/assets").rglob("*.usda"))
    return list(dict.fromkeys(files))


def freeze(run):
    snapshot = run / "source"
    snapshot.mkdir(parents=True, exist_ok=True)
    files = {str(path): sha(path) for path in source_paths()}
    for path in source_paths():
        destination = snapshot / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    evidence = [run / name for name in ("gt_pose.npz", "gt_pose_data_manifest.json", "dataset_manifest.json",
                                         "feature_schema.json", "prepare_gt_pose_receipt.json", "cpu_data_check.json",
                                         "gpu_preflight.json", "sim_preflight.json", "experiment_protocol.json",
                                         "gt_pose_features_cpu_checks.json", "cpu_policy_check.json")]
    manifest = {"source_sha256": files, "input_sha256": {str(path): sha(path) for path in evidence},
                "baseline_sha256": {str(path): sha(path) for path in BASELINE.iterdir() if path.is_file()},
                "frozen_at": now()}
    write_json(run / "immutable_manifest.json", manifest)
    return manifest


def verify(manifest):
    for group in ("source_sha256", "input_sha256", "baseline_sha256"):
        for path, expected in manifest[group].items():
            assert sha(path) == expected, f"Immutable file changed: {path}"


def snapshot_progress(run):
    result = {}
    for arm in ("control", "candidate"):
        path = run / arm / "status.json"
        if path.exists():
            result[arm] = read_json(path)
    evaluations = {}
    for arm in ("control", "candidate"):
        completed = success = 0
        for task in TASKS:
            path = run / arm / "eval" / task / "episodes.json"
            if path.exists():
                try:
                    rows = read_json(path)
                except (json.JSONDecodeError, FileNotFoundError):
                    # The evaluator updates this live progress file in place.
                    # Final comparison still strictly validates complete results.
                    continue
                completed += len(rows)
                success += sum(bool(item["success"]) for item in rows)
        evaluations[arm] = {"evaluated": completed, "successes": success, "target": 75}
    return {"training": result, "evaluation": evaluations}


def run_child(run, stage, argv, manifest, completed, vram_log):
    global _spawn_critical, _pending_signal
    cancelled(run)
    verify(manifest)
    assert shutil.disk_usage(run).free > 5 * 1024**3, "Insufficient disk reserve"
    logfile = run / "logs" / f"{stage}.log"
    logfile.parent.mkdir(parents=True, exist_ok=True)
    assert not logfile.exists(), f"Refuse to overwrite stage log: {logfile}"
    child, known = None, {}
    started = time.monotonic()
    try:
        with logfile.open("w") as log:
            _spawn_critical = True
            try:
                child = subprocess.Popen(argv, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
                identity = process_identity(child.pid)
                if identity:
                    known[child.pid] = identity
                known.update(group_members(child.pid))
            finally:
                _spawn_critical = False
            if _pending_signal is not None:
                raise RuntimeError(f"Signal during process creation: {_pending_signal}")
            peak = 0
            while True:
                returncode = child.poll()
                cancelled(run)
                known.update(group_members(child.pid))
                total, gpu_processes = gpu_sample()
                peak = max(peak, total)
                vram_log.writerow([now(), stage, total, json.dumps(gpu_processes)])
                assert total <= 16 * 1024, f"GPU memory exceeded course cap: {total} MiB"
                assert shutil.disk_usage(run).free > 5 * 1024**3, "Disk reserve exhausted"
                state = {"status": "running", "stage": stage, "updated_at": now(),
                         "stage_elapsed_seconds": time.monotonic() - started,
                         "supervisor_pid": os.getpid(), "owned_processes": list(group_members(child.pid).values()),
                         "gpu_memory_mib": total, "stage_peak_gpu_mib": peak,
                         "completed_stages": completed, **snapshot_progress(run)}
                write_json(run / "status.json", state)
                if returncode is not None:
                    assert returncode == 0, f"Stage {stage} exited {returncode}; see {logfile}"
                    break
                time.sleep(10)
            child.wait(timeout=10)
        assert not group_members(child.pid), f"Stage {stage} left child processes behind"
        verify(manifest)
        receipt = {"stage": stage, "status": "PASS", "finished_at": now(), "elapsed_seconds": time.monotonic() - started,
                   "peak_gpu_mib": peak, "command": argv, "log_sha256": sha(logfile)}
        write_json(run / "stages" / f"{stage}.json", receipt)
        return receipt
    finally:
        if child is not None and (child.poll() is None or group_members(child.pid)):
            _spawn_critical = True
            try:
                stop_child(child, known)
            finally:
                _spawn_critical = False


def preflight(run):
    assert sha(BASELINE / "model.safetensors") == ORIGINAL_SHA
    assert read_json(run / "cpu_data_check.json")["status"] == "PASS"
    assert read_json(run / "gpu_preflight.json")["status"] == "PASS"
    assert read_json(run / "sim_preflight.json")["status"] == "PASS"
    assert read_json(run / "gt_pose_features_cpu_checks.json")["status"] == "PASS"
    assert read_json(run / "cpu_policy_check.json")["status"] == "PASS"
    assert read_json(run / "prepare_gt_pose_receipt.json")["status"] == "PASS"
    from gt_pose_data import validate_source_manifest
    validate_source_manifest(run / "dataset_manifest.json")
    from prepare_gt_pose_data import verify_manifest
    verify_manifest(run / "gt_pose_data_manifest.json", full_hash=True)
    cancelled(run)
    assert shutil.disk_usage(run).free > 12 * 1024**3
    assert not gpu_sample()[1], "A compute process already occupies the GPU"
    # No orphaned or unrelated simulator/trainer is allowed to share the experiment.
    forbidden = {"train_smolvla.py", "lerobot_train.py", "eval_smolvla.py", "eval_smolvla_gt_pose.py",
                 "eval_smolvla_instrumented.py", "eval_smolvla_slew_instrumented.py", "train_gt_pose.py",
                 "check_gt_pose_gpu.py", "check_gt_pose_sim.py", "train_state_observer.py",
                 "eval_smolvla_observer.py", "check_state_observer_gpu.py"}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            arguments = (entry / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        assert not any(Path(os.fsdecode(arg)).name in forbidden for arg in arguments if arg), f"Existing job: {entry.name}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    # Deliberately no automatic resume: partial output is retained for review.
    assert not (run / "immutable_manifest.json").exists(), "Pipeline already launched; inspect its state instead"
    with (ROOT / "vla/runs/.smolvla_evaluation.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight(run)
        manifest = freeze(run)
        completed = []
        def interrupted(signum, frame):
            global _pending_signal
            if _spawn_critical:
                _pending_signal = signum
                return
            raise RuntimeError(f"Supervisor received signal {signum}")
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        try:
            with (run / "vram.csv").open("w", buffering=1) as memory_file:
                memory = csv.writer(memory_file)
                memory.writerow(["time", "stage", "compute_process_total_mib", "processes"])
                for mode in ("control", "candidate"):
                    completed.append(run_child(run, mode, command(TRAINER, "--mode", mode, "--run", run), manifest, completed, memory))
                c0 = read_json(run / "control/pretrained_model/training_manifest.json")
                c1 = read_json(run / "candidate/pretrained_model/training_manifest.json")
                for key in ("sample_order_sha256", "first_20_noise_time_sha256", "projection_initial_sha256"):
                    assert c0[key] == c1[key], f"Unmatched training: {key}"
                for arm in ("control", "candidate"):
                    for task in TASKS:
                        argv = command(EVALUATOR, "--policy-path", run / arm / "pretrained_model",
                                       "--task", task, "--episodes", 25, "--output", run / arm / "eval")
                        completed.append(run_child(run, f"{arm}_{task}", argv, manifest, completed, memory))
                argv = command(ANALYZER, "--control-dir", run / "control/eval", "--candidate-dir", run / "candidate/eval",
                               "--output-dir", run / "analysis", "--baseline-dir", ROOT / "vla/runs/eval_smolvla_t1_t10",
                               "--append-report", ROOT / "vla/reports/failure_analysis_20261127/failure_analysis.html")
                completed.append(run_child(run, "analysis", argv, manifest, completed, memory))
            verify(manifest)
            write_json(run / "status.json", {"status": "complete", "finished_at": now(), "completed_stages": completed,
                       "owned_processes": [], "report": str(run / "analysis/report.html"), **snapshot_progress(run)})
        except BaseException as exc:
            write_json(run / "status.json", {"status": "failed", "stopped_at": now(), "error": repr(exc),
                       "completed_stages": completed, "owned_processes": [], **snapshot_progress(run)})
            raise


if __name__ == "__main__":
    main()
