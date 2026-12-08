#!/usr/bin/env python3
"""Supervise the joint-delta model's 25k training and T1-T10 x 25 evaluation.

Requires completed CPU/GPU/simulator preflights. All output is isolated in this
experiment; resumption validates sources and keeps committed evaluation seeds.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from joint_delta_data import ROOT, RUN, MANIFEST_NAME, STATS_NAME, read, sha, write_json, cancelled, validate_manifest
from evaluate_joint_target_slew import process_identity, group_members, stop_child, gpu_sample

PROJECT = ROOT / "lightwheel_rby1_transfer"
TASKS = [f"T{i}" for i in range(1, 11)]
TRAINER = ROOT / "vla/train_joint_delta.py"
EVALUATOR = PROJECT / "vla_lab/scripts/eval_smolvla_joint_delta.py"
ANALYZER = ROOT / "vla/analyze_joint_delta.py"
_stop = False


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def command(script, *args):
    return ["/bin/bash", "--noprofile", "--norc", "-c",
            'source "$1" >/dev/null && export PYTHONPATH="$2/vla_lab/scripts:$3/vla" '
            '&& export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false '
            '&& shift 3 && exec ./run_python.sh "$@"',
            "joint-delta", str(ROOT / "vla/activate.sh"), str(PROJECT), str(ROOT), str(script), *map(str, args)]


def source_paths():
    files = [ROOT / "vla" / name for name in (
        "joint_delta.py", "joint_delta_data.py", "prepare_joint_delta_data.py", "train_joint_delta.py",
        "test_joint_delta.py", "run_joint_delta_pipeline.py", "analyze_joint_delta.py", "activate.sh",
        "evaluate_joint_target_slew.py", "resume_joint_delta.sh")]
    files += [PROJECT / "vla_lab/scripts" / name for name in (
        "eval_smolvla_joint_delta.py", "eval_diagnostics.py", "failure_analysis.py", "sim_env.py", "video.py")]
    files += [PROJECT / "scripts" / name for name in (
        "project_paths.py", "rby1_format.py", "kinematics.py", "layout_randomization.py", "success_original.py", "vendor/original_predicates.py")]
    files += [PROJECT / "run_python.sh", PROJECT / "vla_lab/eval_horizons.json"]
    files += list((PROJECT / "vla_lab/eval_seeds").glob("*.json"))
    files += list((ROOT / "lerobot/src/lerobot/policies/smolvla").glob("*.py"))
    files += [ROOT / "lerobot/src/lerobot" / name for name in (
        "scripts/lerobot_train.py", "configs/train.py", "datasets/factory.py", "datasets/lerobot_dataset.py",
        "datasets/video_utils.py", "policies/factory.py")]
    return list(dict.fromkeys(files))


def verify(manifest):
    for category in ("source_sha256", "input_sha256"):
        for name, expected in manifest[category].items():
            assert sha(name) == expected, f"Frozen experiment file changed: {name}"


def freeze(run):
    source = {str(path): sha(path) for path in source_paths()}
    for path in source_paths():
        target = run / "source" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    inputs = [run / name for name in (MANIFEST_NAME, STATS_NAME, "experiment_protocol.json", "cpu_checks.json",
                                     "gpu_preflight.json", "sim_preflight.json")]
    for task in TASKS:
        inputs += [PROJECT / f"environments/T{int(task[1:]):02d}.{extension}" for extension in ("json", "usd")]
        baseline = ROOT / "vla/runs/eval_smolvla_t1_t10" / task
        inputs += [baseline / "episodes.json", baseline / "summary.json"]
        inputs += [baseline / f"episode_seed{seed}.npz" for seed in range(100000, 100025)]
    inputs += sorted(p for p in (ROOT / "rby1-sim-isaac/assets").rglob("*") if p.is_file())
    manifest = dict(created_at=now(), source_sha256=source, input_sha256={str(p): sha(p) for p in inputs})
    write_json(run / "immutable_manifest.json", manifest)
    return manifest


def progress(run):
    training_path = run / "train/training_status.json"
    training = read(training_path) if training_path.exists() else {"status": "queued", "steps": 0}
    tasks = {}
    for task in TASKS:
        path = run / "eval" / task / "episodes.json"
        rows = read(path) if path.exists() else []
        tasks[task] = dict(evaluated=len(rows), successes=sum(bool(r["success"]) for r in rows), target=25)
    return dict(training=training, evaluation=dict(tasks=tasks, evaluated=sum(t["evaluated"] for t in tasks.values()),
                                                 successes=sum(t["successes"] for t in tasks.values()), target=250))


def should_stop(run):
    if _stop:
        raise KeyboardInterrupt("Supervisor stop requested; completed checkpoints/episodes retained")
    cancelled(run)


def run_stage(run, stage, argv, manifest, completed):
    should_stop(run); verify(manifest)
    attempt = 1 + len(list((run / "logs").glob(f"{stage}_attempt*.log")))
    log_path = run / "logs" / f"{stage}_attempt{attempt:02d}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    child, known = None, {}
    started = time.monotonic(); peak = 0
    try:
        with log_path.open("x") as log, (run / "vram.csv").open("a", newline="") as mem:
            writer = csv.writer(mem)
            if mem.tell() == 0:
                writer.writerow(["time", "stage", "compute_memory_mib", "processes"])
            child = subprocess.Popen(argv, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            initial = process_identity(child.pid)
            if initial:
                known[child.pid] = initial
            known.update(group_members(child.pid))
            while True:
                should_stop(run)
                code = child.poll()
                known.update(group_members(child.pid))
                memory, processes = gpu_sample()
                peak = max(peak, memory)
                writer.writerow([now(), stage, memory, json.dumps(processes)]); mem.flush()
                assert memory <= 16 * 1024, f"Compute GPU memory exceeded course cap: {memory} MiB"
                assert shutil.disk_usage(run).free >= 3 * 1024**3, "Less than 3 GiB free; stopped before filling disk"
                write_json(run / "status.json", dict(status="running", stage=stage, updated_at=now(),
                           supervisor_pid=os.getpid(), owned_processes=list(group_members(child.pid).values()),
                           current_log=str(log_path), stage_elapsed_seconds=round(time.monotonic()-started, 1),
                           current_gpu_mib=memory, stage_peak_gpu_mib=peak, completed_stages=completed, **progress(run)))
                if code is not None:
                    assert code == 0, f"{stage} exited {code}; inspect {log_path}"
                    break
                time.sleep(10)
            child.wait(timeout=10)
        assert not group_members(child.pid), f"{stage} left processes behind"
        verify(manifest)
        receipt = dict(status="PASS", stage=stage, command=argv, log=str(log_path), log_sha256=sha(log_path),
                       finished_at=now(), elapsed_seconds=time.monotonic()-started, peak_gpu_mib=peak)
        write_json(run / "stages" / f"{stage}.json", receipt)
        return receipt
    finally:
        if child is not None and (child.poll() is None or group_members(child.pid)):
            stop_child(child, known)


def train_command(run, resume):
    output = run / "train"
    args = ["--run", run, "--output", output, "--max-vram-gb", "7.0"]
    if output.exists() and any(output.iterdir()):
        assert resume, "Training output exists; use --resume after inspecting the run"
        # Retain interrupted checkpoint writes outside the active checkpoint
        # directory so a restart from the previous complete checkpoint can save.
        for directory in sorted((output / "checkpoints").glob("*")):
            if directory.is_dir() and directory.name.isdigit() and not (directory / "pretrained_model" / MANIFEST_NAME).exists():
                archive = run / "interrupted_checkpoints" / str(time.time_ns())
                archive.parent.mkdir(parents=True, exist_ok=True)
                directory.replace(archive)
        checkpoints = sorted(p for p in (output / "checkpoints").glob("*/pretrained_model/" + MANIFEST_NAME)
                             if p.parent.parent.name.isdigit())
        if checkpoints:
            config = checkpoints[-1].parent / "train_config.json"
            args += ["--resume", "--config-path", config]
        else:
            archive = run / "interrupted_training" / str(time.time_ns())
            archive.parent.mkdir(parents=True, exist_ok=True)
            output.replace(archive)
            write_json(run / "training_restart_receipt.json", dict(
                reason="Interrupted before first complete checkpoint; retained attempt and restart from pinned public base",
                retained_attempt=str(archive), created_at=now()))
    return command(TRAINER, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    locks = []
    try:
        for name in (".smolvla_training.lock", ".smolvla_evaluation.lock"):
            lock = (ROOT / "vla/runs" / name).open("a+")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); locks.append(lock)
        should_stop(run)
        assert shutil.disk_usage(run).free >= 10 * 1024**3, "Need 10 GiB reserve for checkpoints and evaluation"
        assert not gpu_sample()[1], "Another compute process is already on the GPU"
        validate_manifest(run, full_hash=True)
        for name in ("cpu_checks.json", "gpu_preflight.json", "sim_preflight.json"):
            assert read(run / name)["status"] == "PASS", f"Required preflight is not PASS: {name}"
        protocol = read(run / "experiment_protocol.json")
        assert protocol["evaluation"]["tasks"] == TASKS and protocol["evaluation"]["episodes_per_task"] == 25
        assert protocol["training"]["steps"] == 25000 and protocol["training"]["episodes"] == 500
        immutable = run / "immutable_manifest.json"
        if immutable.exists():
            assert args.resume, "Already launched; inspect status or explicitly resume"
            manifest = read(immutable); verify(manifest)
        else:
            assert not args.resume, "No original launch to resume"
            manifest = freeze(run)
        completed = []
        status_path = run / "train/training_status.json"
        policy = run / "train/checkpoints/025000/pretrained_model"
        if (policy / MANIFEST_NAME).exists() and (not status_path.exists() or read(status_path).get("status") != "complete"):
            # A crash after the final checkpoint commit but before the status
            # write requires no extra optimizer update. Verify its full receipt.
            sys.path.insert(0, str(PROJECT / "vla_lab/scripts"))
            from eval_smolvla_joint_delta import validate_checkpoint
            final = validate_checkpoint(policy, policy / MANIFEST_NAME, smoke=False)
            for name, expected in final["training_state_sha256"].items():
                assert sha(policy.parent / "training_state" / name) == expected
            assert final["preparation_manifest_sha256"] == sha(run / MANIFEST_NAME)
            write_json(status_path, dict(status="complete", step=25000, steps=25000, training_mode="official",
                       last_checkpoint=str(policy.parent), recovered_at=now(),
                       recovery_note="Final committed checkpoint verified after interrupted status write"))
        if not status_path.exists() or read(status_path).get("status") != "complete":
            run_stage(run, "training", train_command(run, args.resume), manifest, completed)
        assert read(status_path)["status"] == "complete"
        checkpoint = read(policy / MANIFEST_NAME)
        assert checkpoint["completed_steps"] == 25000 and checkpoint["training_mode"] == "official"
        completed.append("training")
        # One independent simulator process per task; committed seeds survive interruption.
        from analyze_joint_delta import validate_task
        for task in TASKS:
            should_stop(run)
            directory = run / "eval" / task
            if (directory / "summary.json").exists() and read(directory / "summary.json").get("complete") is True:
                checked = validate_task(run, task)
            else:
                argv = command(EVALUATOR, "--policy-path", policy, "--delta-manifest", policy / MANIFEST_NAME,
                               "--task", task, "--output", run / "eval", "--episodes", 25,
                               "--n-action-steps", 50, "--resume")
                run_stage(run, f"eval_{task}", argv, manifest, completed)
                checked = validate_task(run, task)
            write_json(directory / "validation.json", checked)
            completed.append(f"eval_{task}")
        validate_manifest(run, full_hash=True)
        run_stage(run, "analysis", command(ANALYZER, "--run", run, "--append-html"), manifest, completed)
        completed.append("analysis")
        verify(manifest)
        comparison = read(run / "analysis/comparison.json")
        write_json(run / "status.json", dict(status="complete", finished_at=now(), supervisor_pid=os.getpid(),
                   completed_stages=completed, result=comparison["combined"], report=str(run / "analysis/report.html"),
                   **progress(run)))
        print(json.dumps({"status": "complete", **comparison["combined"]}), flush=True)
    except BaseException as exc:
        write_json(run / "status.json", dict(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                   updated_at=now(), supervisor_pid=os.getpid(), error=repr(exc), **progress(run)))
        raise
    finally:
        for lock in reversed(locks):
            lock.close()


def interrupted(signum, _frame):
    global _stop
    _stop = True


if __name__ == "__main__":
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    main()
