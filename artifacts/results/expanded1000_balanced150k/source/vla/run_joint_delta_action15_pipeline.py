#!/usr/bin/env python3
"""Queue same-checkpoint action15 evaluation after the action50 run completes.

No training is performed. Each committed evaluation seed is resumable. Parent
completion, source/checkpoint identity, simulator preflight, all 250 archives,
analysis, and Git publication are separate recorded gates.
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

from joint_delta_data import ROOT, MANIFEST_NAME, read, sha, write_json, cancelled
from run_joint_delta_pipeline import PROJECT, TASKS, command, now, source_paths, verify
from evaluate_joint_target_slew import process_identity, group_members, stop_child, gpu_sample

PARENT = ROOT / "vla/runs/joint_delta_20261203"
RUN = ROOT / "vla/runs/joint_delta_action15_20261203"
EVALUATOR = PROJECT / "vla_lab/scripts/eval_smolvla_joint_delta_action15.py"
ANALYZER = ROOT / "vla/analyze_joint_delta_action15.py"
PUBLISHER = ROOT / "vla/publish_joint_delta_action15.py"
_stop = False


def should_stop(run):
    if _stop:
        raise KeyboardInterrupt("Stopped; completed episodes are retained for --resume")
    cancelled(run)


def progress(run):
    tasks = {}
    for task in TASKS:
        path = run / "eval" / task / "episodes.json"
        rows = read(path) if path.exists() else []
        tasks[task] = dict(evaluated=len(rows), successes=sum(bool(r["success"]) for r in rows), target=25)
    return dict(tasks=tasks, evaluated=sum(x["evaluated"] for x in tasks.values()),
                successes=sum(x["successes"] for x in tasks.values()), target=250)


def status(run, state, stage, **fields):
    write_json(run / "status.json", dict(status=state, stage=stage, updated_at=now(),
               supervisor_pid=os.getpid(), supervisor_identity=process_identity(os.getpid()),
               parent_run=str(PARENT), policy_path=str(PARENT / "train/checkpoints/025000/pretrained_model"),
               chunk_size=50, n_action_steps=15, retraining=False, evaluation=progress(run), **fields))


def parent_ready(parent):
    value = read(parent / "status.json")
    state = value["status"]
    if state in ("failed", "interrupted", "cancelled"):
        raise RuntimeError(f"Parent evaluation {state}; resume parent before this queue: {value.get('error', '')}")
    if state != "complete":
        pid = value.get("supervisor_pid")
        if pid and process_identity(pid) is None:
            raise RuntimeError("Parent supervisor is absent without a complete receipt; resume parent first")
        return False, value
    assert read(parent / "stages/analysis.json")["status"] == "PASS"
    comparison = read(parent / "analysis/comparison.json")
    assert comparison["status"] == "complete" and comparison["combined"]["episodes"] == 250
    assert value["evaluation"]["evaluated"] == 250
    assert read(parent / "analysis/append_report_receipt.json")["status"] == "APPENDED"
    return True, value


def freeze(run, policy):
    paths = source_paths() + [EVALUATOR, ANALYZER, PUBLISHER]
    paths += [ROOT / "vla" / name for name in (
        "joint_delta_action15.py", "test_joint_delta_action15.py",
        "run_joint_delta_action15_pipeline.py", "resume_joint_delta_action15.sh",
        "test_joint_delta_action15_pipeline.py")]
    # Include analyzer/publisher fixture tests when present.
    paths += sorted((ROOT / "vla").glob("test_*joint_delta_action15*.py"))
    paths = list(dict.fromkeys(paths))
    for path in paths:
        target = run / "source" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    inputs = [run / "experiment_protocol.json", run / "cpu_checks.json",
              run / "cpu_checkpoint_preflight.json", PARENT / "immutable_manifest.json"]
    inputs += sorted(p for p in policy.iterdir() if p.is_file())
    # Retain the parent's frozen simulator USD/assets and baseline inputs too.
    # Merely hashing its manifest would not detect a later asset modification.
    input_hashes = dict(read(PARENT / "immutable_manifest.json")["input_sha256"])
    input_hashes.update({str(p): sha(p) for p in inputs})
    manifest = dict(created_at=now(), source_sha256={str(p): sha(p) for p in paths},
                    input_sha256=input_hashes)
    verify(manifest)
    write_json(run / "immutable_manifest.json", manifest)
    return manifest


def freeze_parent_results(run, parent):
    path = run / "parent_completion.json"
    if path.exists():
        receipt = read(path)
        for name, expected in receipt["sha256"].items():
            assert sha(name) == expected, f"Completed parent result changed: {name}"
        return receipt
    ready, _ = parent_ready(parent)
    assert ready
    verify(read(parent / "immutable_manifest.json"))
    inputs = [parent / "status.json", parent / "stages/analysis.json"]
    inputs += [parent / "analysis" / name for name in ("comparison.json", "report.html", "append_report_receipt.json")]
    for task in TASKS:
        folder = parent / "eval" / task
        inputs += [folder / name for name in ("summary.json", "episodes.json", "validation.json", "run_metadata.json")]
        inputs += sorted((folder / "_commits").glob("*.json"))
        inputs += sorted(folder.glob("episode_seed*.npz"))
    receipt = dict(status="PASS", completed_at=now(), parent_run=str(parent), sha256={str(p): sha(p) for p in inputs})
    write_json(path, receipt)
    return receipt


def run_stage(run, stage, argv, manifest, completed, *, publishing=False):
    should_stop(run); verify(manifest)
    log_dir = run / "logs"; log_dir.mkdir(exist_ok=True)
    attempt = len(list(log_dir.glob(f"{stage}_attempt*.log"))) + 1
    log_path = log_dir / f"{stage}_attempt{attempt:02d}.log"
    child, known = None, {}
    started = time.monotonic(); peak = 0
    try:
        with log_path.open("x") as log, (run / "vram.csv").open("a", newline="") as mem:
            writer = csv.writer(mem)
            if mem.tell() == 0:
                writer.writerow(["time", "stage", "compute_memory_mib", "processes"])
            child = subprocess.Popen(argv, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            identity = process_identity(child.pid)
            if identity:
                known[child.pid] = identity
            while True:
                should_stop(run)
                code = child.poll(); known.update(group_members(child.pid))
                memory, processes = gpu_sample(); peak = max(peak, memory)
                writer.writerow([now(), stage, memory, json.dumps(processes)]); mem.flush()
                if not publishing:
                    assert memory <= 16 * 1024, f"GPU compute memory exceeded 16 GiB: {memory} MiB"
                assert shutil.disk_usage(run).free >= 3 * 1024**3, "Less than 3 GiB free disk"
                status(run, "evaluation_complete" if publishing else "running", stage,
                       owned_processes=list(group_members(child.pid).values()), current_log=str(log_path),
                       current_gpu_mib=memory, stage_peak_gpu_mib=peak,
                       stage_elapsed_seconds=round(time.monotonic() - started, 1), completed_stages=completed)
                if code is not None:
                    assert code == 0, f"{stage} exited {code}; inspect {log_path}"
                    break
                time.sleep(10)
            child.wait(timeout=10)
        assert not group_members(child.pid), f"{stage} left child processes behind"
        verify(manifest)
        receipt = dict(status="PASS", stage=stage, command=argv, log=str(log_path), log_sha256=sha(log_path),
                       finished_at=now(), elapsed_seconds=time.monotonic()-started, peak_gpu_mib=peak)
        write_json(run / "stages" / f"{stage}.json", receipt)
        return receipt
    finally:
        if child is not None and (child.poll() is None or group_members(child.pid)):
            stop_child(child, known)


def validate_preflight(run):
    sys.path.insert(0, str(PROJECT / "vla_lab/scripts"))
    from eval_smolvla_joint_delta_action15 import inspect_commits, validate_checkpoint
    directory = run / "preflight_eval/T1"
    meta = read(directory / "run_metadata.json")
    policy = PARENT / "train/checkpoints/025000/pretrained_model"
    checkpoint = validate_checkpoint(policy, policy / MANIFEST_NAME, smoke=False)
    expected = dict(policy_path=str(policy), model_sha256=checkpoint["model_sha256"],
                    policy_config_sha256=checkpoint["config_sha256"],
                    training_config_sha256=checkpoint["training_config_sha256"],
                    stats_sha256=checkpoint["stats_sha256"], processor_sha256=checkpoint["processor_sha256"],
                    delta_manifest_sha256=sha(policy / MANIFEST_NAME),
                    completed_training_steps=25000, training_mode="official", task="T1", seeds=[100000],
                    horizons_sha256=sha(PROJECT / "vla_lab/eval_horizons.json"),
                    seed_file_sha256=sha(PROJECT / "vla_lab/eval_seeds/T1.json"))
    assert all(meta.get(key) == value for key, value in expected.items()), "Preflight checkpoint/protocol differs"
    for name, expected_sha in meta["source_sha256"].items():
        assert sha(name) == expected_sha, f"Preflight source changed: {name}"
    assert meta["preflight_only"] and meta["preflight_steps"] == 31
    assert meta["chunk_size"] == 50 and meta["n_action_steps"] == 15
    rows = inspect_commits(directory, meta)
    # inspect_commits returns (records, retained video outcomes).
    if isinstance(rows, tuple):
        rows = rows[0]
    assert len(rows) == 1 and rows[0]["action_count"] == 31 and rows[0]["inference_count"] == 3
    receipt_path = run / "sim_preflight.json"
    checked_at = read(receipt_path)["checked_at"] if receipt_path.exists() else now()
    result = dict(status="PASS", checked_at=checked_at, actions=31, replans=3, chunk_size=50, n_action_steps=15,
                  official_model_sha256=meta["model_sha256"], metadata_sha256=sha(directory / "run_metadata.json"))
    if receipt_path.exists():
        assert read(receipt_path) == result, "Completed simulator preflight receipt changed"
    else:
        write_json(receipt_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(); run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    locks = []; queue_lock = None; completed = []
    try:
        queue_lock = (run / "queue.lock").open("a+")
        fcntl.flock(queue_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        should_stop(run)
        assert read(run / "cpu_checks.json")["status"] == "PASS"
        assert read(run / "cpu_checkpoint_preflight.json")["status"] == "PASS"
        protocol = read(run / "experiment_protocol.json")
        assert protocol["evaluation"]["tasks"] == TASKS and protocol["evaluation"]["episodes_per_task"] == 25
        assert protocol["evaluation"]["n_action_steps"] == 15 and protocol["training"]["performed"] is False
        policy = PARENT / "train/checkpoints/025000/pretrained_model"
        immutable = run / "immutable_manifest.json"
        if immutable.exists():
            assert args.resume, "Existing queue; inspect status and use --resume"
            manifest = read(immutable); verify(manifest)
        else:
            assert not args.resume, "No original queue to resume"
            manifest = freeze(run, policy)
        while True:
            should_stop(run)
            ready, parent = parent_ready(PARENT)
            if ready:
                break
            status(run, "queued", "waiting_for_action50", parent_status=parent["status"],
                   parent_stage=parent.get("stage"), parent_evaluation=parent.get("evaluation"))
            time.sleep(10)
        freeze_parent_results(run, PARENT)
        completed.append("parent_action50")
        # Parent may still be releasing locks after writing its final status.
        for name in (".smolvla_training.lock", ".smolvla_evaluation.lock"):
            lock = (ROOT / "vla/runs" / name).open("a+")
            locks.append(lock)
            while True:
                should_stop(run)
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); break
                except BlockingIOError:
                    status(run, "queued", "waiting_for_gpu_lock", completed_stages=completed)
                    time.sleep(10)
        assert not gpu_sample()[1], "Another compute process is on the GPU"
        assert shutil.disk_usage(run).free >= 5 * 1024**3, "Need 5 GiB reserve for evaluation"
        verify(manifest)
        preflight = run / "preflight_eval/T1/summary.json"
        if not preflight.exists() or not read(preflight).get("complete"):
            run_stage(run, "sim_preflight", command(EVALUATOR, "--policy-path", policy,
                      "--delta-manifest", policy / MANIFEST_NAME, "--task", "T1", "--output", run / "preflight_eval",
                      "--episodes", 1, "--n-action-steps", 15, "--preflight-steps", 31, "--no-video", "--resume"),
                      manifest, completed)
        validate_preflight(run); completed.append("sim_preflight")
        from analyze_joint_delta_action15 import validate_task
        for task in TASKS:
            should_stop(run)
            directory = run / "eval" / task
            if not (directory / "summary.json").exists() or not read(directory / "summary.json").get("complete"):
                run_stage(run, f"eval_{task}", command(EVALUATOR, "--policy-path", policy,
                          "--delta-manifest", policy / MANIFEST_NAME, "--task", task, "--output", run / "eval",
                          "--episodes", 25, "--n-action-steps", 15, "--resume"), manifest, completed)
            checked = validate_task(run, task)
            write_json(directory / "validation.json", checked); completed.append(f"eval_{task}")
        freeze_parent_results(run, PARENT)
        if (run / "analysis/append_report_receipt.json").exists() and (run / "stages/analysis.json").exists():
            from analyze_joint_delta_action15 import analyze
            assert read(run / "stages/analysis.json")["status"] == "PASS"
            analyze(run, append_html=True)
        else:
            run_stage(run, "analysis", command(ANALYZER, "--run", run, "--append-html"), manifest, completed)
        completed.append("analysis")
        comparison = read(run / "analysis/comparison.json")
        assert comparison["status"] == "complete" and comparison["combined"]["episodes"] == 250
        status(run, "evaluation_complete", "publication", completed_stages=completed, result=comparison["combined"])
        for lock in reversed(locks):
            lock.close()
        locks.clear()
        run_stage(run, "publication", command(PUBLISHER, "--run", run, "--parent-run", PARENT,
                  "--repo", ROOT / "rby1-vla-study", "--push"), manifest, completed, publishing=True)
        completed.append("publication")
        publication = read(run / "publication_receipt.json")
        assert publication["status"] == "complete"
        status(run, "complete", "complete", finished_at=now(), completed_stages=completed,
               result=comparison["combined"], report=str(run / "analysis/report.html"), publication=publication)
        print(json.dumps({"status": "complete", "result": comparison["combined"], "publication": publication}), flush=True)
    except BaseException as exc:
        state = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        if (run / "analysis/comparison.json").exists() and read(run / "analysis/comparison.json").get("status") == "complete":
            state = "publication_failed"
        # A duplicate launcher must not replace the live supervisor's status.
        if queue_lock is not None and not isinstance(exc, BlockingIOError):
            status(run, state, "stopped", error=repr(exc), completed_stages=completed)
        raise
    finally:
        for lock in reversed(locks):
            lock.close()
        if queue_lock is not None:
            queue_lock.close()


def interrupted(_signum, _frame):
    global _stop
    _stop = True


if __name__ == "__main__":
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    main()
