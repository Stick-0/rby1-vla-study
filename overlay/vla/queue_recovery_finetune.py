#!/usr/bin/env python3
"""Wait for the current validated evaluation, then fine-tune the original policy."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time

import run_failure_recovery_pipeline as previous
import train_failure_recovery_policy as helpers

VLA = Path(__file__).resolve().parent
RUN = VLA / "runs/finetune_recovery_only_20261130"
OUTPUT = VLA / "runs/smolvla_recovery_only_finetune_20261130"
BASELINE = helpers.BASELINE
read, write, sha, require, now = previous.read, previous.write, previous.sha, previous.require, previous.now


def sources():
    paths = set(helpers.sources())
    paths.update(str(VLA / name) for name in (
        "queue_recovery_finetune.py", "prepare_recovery_finetune.py", "finetune_recovery_policy.py",
        "run_failure_recovery_pipeline.py", "verify_finetune_normalization.py"))
    paths.update(str(VLA.parent / "lerobot/src/lerobot" / name) for name in (
        "configs/default.py", "configs/parser.py", "optim/schedulers.py", "optim/factory.py"))
    return {p: sha(p) for p in sorted(paths)}


def gate(pipeline, evaluation):
    """Return False while work is active; never admit an unsuccessful predecessor."""
    require(pipeline.get("status") in {"starting", "running", "complete"},
            f"Previous pipeline stopped: {pipeline.get('status')}: {pipeline.get('error')}")
    require(evaluation.get("status") in {"starting", "running", "complete"},
            f"Previous evaluation stopped: {evaluation.get('status')}: {evaluation.get('error')}")
    if pipeline["status"] != "complete" or evaluation["status"] != "complete":
        return False
    require(evaluation.get("evaluated") == 250 and len(evaluation.get("tasks", {})) == 10 and
            all(t.get("status") == "complete" and t.get("evaluated") == 25
                for t in evaluation["tasks"].values()), "Predecessor did not finish all 250 episodes")
    return True


def cancelled():
    marker = previous.cancellation([RUN, OUTPUT, previous.RUN, previous.EVAL])
    require(marker is None, f"Cancelled by marker: {marker}")
    for root in (RUN, OUTPUT):
        for parent in (root, *root.parents):
            require(not (parent / "CANCEL_TRAINING").exists(), f"Cancelled by marker in {parent}")


def command():
    return ["/bin/bash", "--noprofile", "--norc", "-c",
            'source "$1" && exec "$RBY1_PYTHON" "$2" --out "$3" -- "$RBY1_PYTHON" "$4" '
            '--train --selection-json "$5" --output "$6" --run-dir "$7"',
            "recovery-finetune", str(VLA / "activate.sh"),
            str(previous.PROJECT / "vla_lab/scripts/vram_monitor.py"), str(RUN / "vram.csv"),
            str(VLA / "finetune_recovery_policy.py"), str(RUN / "selection.json"), str(OUTPUT), str(RUN)]


def validate_output():
    from prepare_recovery_finetune import verify_selection
    from finetune_recovery_policy import assert_training_config
    from verify_finetune_normalization import verify_checkpoint_processors

    verify_selection(RUN / "selection.json", full_hash=True)
    selected = read(RUN / "selection.json")
    last = OUTPUT / "checkpoints/last"
    # LeRobot pads step names to at least six digits; some versions use total-step width.
    require(last.is_dir() and int(last.resolve().name) == 5000, "Final checkpoint must be additional step 5000")
    require(read(last / "training_state/training_step.json")["step"] == 5000, "Final step differs")
    checkpoints = sorted(p for p in (OUTPUT / "checkpoints").iterdir() if p.name.isdigit())
    require([int(p.name) for p in checkpoints] == list(range(1000, 5001, 1000)), "Missing intermediate checkpoint")
    for checkpoint in checkpoints:
        for name in ("pretrained_model/model.safetensors", "pretrained_model/config.json",
                     "pretrained_model/train_config.json", "training_state/optimizer_state.safetensors"):
            require((checkpoint / name).stat().st_size > 0, f"Missing checkpoint artifact: {checkpoint / name}")
    policy = last / "pretrained_model"
    cfg = read(policy / "train_config.json")
    configuration_check = assert_training_config(cfg, selected, OUTPUT, "cuda")
    require(Path(cfg["policy"]["pretrained_path"]).resolve() == BASELINE, "Wrong starting checkpoint")
    require(cfg["dataset"]["episodes"] == selected["episode_indices"] and
            Path(cfg["dataset"]["root"]).resolve() == helpers.DATASET, "Not the selected recovery-only data")
    require(cfg["steps"] == 5000 and cfg["batch_size"] == 16 and cfg["resume"] is False and
            cfg["policy"]["chunk_size"] == cfg["policy"]["n_action_steps"] == 50 and
            cfg["optimizer"]["lr"] == 1e-5, "Unexpected fine-tuning settings")
    normalization_check = verify_checkpoint_processors(policy, BASELINE)
    log = (RUN / "train.log").read_text(errors="replace")
    require("End of training" in log, "Missing training completion log")
    losses = [float(x) for x in re.findall(r"\bloss:(\S+)", log)]
    require(losses and all(math.isfinite(x) for x in losses), "Missing or nonfinite loss")
    rows = list(csv.DictReader((RUN / "vram.csv").open()))
    peak = max((int(r["total_mib"]) for r in rows), default=0)
    require(0 < peak <= 16384, "No VRAM measurements or memory budget exceeded")
    peak_reserved = re.findall(r"PEAK torch reserved ([0-9.]+) Gi?B", log)
    require(peak_reserved and float(peak_reserved[-1]) <= 7.01, "PyTorch memory cap not verified")
    require(sha(policy / "model.safetensors") != sha(BASELINE / "model.safetensors"), "Weights did not change")
    loaded_weights = read(RUN / "loaded_weight_validation.json")
    require(loaded_weights.get("status") == "PASS" and loaded_weights.get("pretrained_weights_match_original")
            and loaded_weights.get("model_sha256") == sha(BASELINE / "model.safetensors"),
            "Missing verification of original weights before fine-tuning")
    loaded_dataset = read(RUN / "loaded_dataset_validation.json")
    require(loaded_dataset.get("status") == "PASS" and loaded_dataset.get("episodes") == 250
            and loaded_dataset.get("frames") == 98173
            and loaded_dataset.get("episode_indices") == selected["episode_indices"], "Loaded data was not recovery-only")
    require(read(RUN / "optimizer_validation.json").get("fresh_optimizer") is True and
            read(RUN / "loaded_processor_validation.json").get("normalization_matches_original_checkpoint") is True,
            "Missing optimizer/normalization validation at startup")
    return {"status": "PASS", "additional_steps": 5000, "baseline_steps": 25000,
            "baseline_policy": str(BASELINE), "policy_path": str(policy.resolve()),
            "recovery_episodes": 250, "recovery_frames": 98173, "baseline_episodes_in_training": 0,
            "normalization_preserved": True, "final_logged_loss": losses[-1], "peak_total_mib": peak,
            "peak_torch_reserved_gib": float(peak_reserved[-1]), "model_sha256": sha(policy / "model.safetensors"),
            "configuration_check": configuration_check, "initial_weights_verified": True,
            "normalization_check": normalization_check,
            "effective_recovery_epochs": 5000 * 16 / 98173, "completed_at": now()}


def execute():
    from prepare_recovery_finetune import verify_selection
    require(not (RUN / "status.json").exists(), "Existing queue state preserved; inspect before relaunch")
    cancelled()
    verify_selection(RUN / "selection.json", full_hash=True)
    selection = read(RUN / "selection.json")
    dataset_args = argparse.Namespace(dataset=helpers.DATASET, postprocess_run=helpers.POSTPROCESS)
    expected_identity = helpers.dataset_identity(dataset_args, full_hash=False)
    baseline_stats = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in BASELINE.iterdir() if p.is_file()}
    frozen = sources()
    manifest = {"created_at": now(), "command": command(), "source_sha256": frozen,
                "selection_sha256": sha(RUN / "selection.json"),
                "wait_for": str(previous.RUN), "baseline_policy": str(BASELINE),
                "output": str(OUTPUT), "additional_steps": 5000, "learning_rate": 1e-5,
                "normalization": "preserve original checkpoint", "scope": "additional_training_only"}
    write(RUN / "run.json", manifest)
    for path in frozen:
        p = Path(path)
        target = RUN / "source" / p.relative_to(VLA.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
    state = {"status": "waiting_for_evaluation", "pid": os.getpid(), "queued_at": now(),
             "target_steps": 5000, "last_completed_logged_step": 0, "output_directory": str(OUTPUT),
             "baseline_policy": str(BASELINE), "recovery_episodes": 250, "recovery_frames": 98173}
    child, known, spawning, pending = None, {}, False, None

    def save():
        state["updated_at"] = now()
        write(RUN / "status.json", state)

    def guard():
        cancelled()
        require(sources() == frozen, "Frozen source changed")
        require(sha(RUN / "selection.json") == manifest["selection_sha256"], "Selection changed")
        require(helpers.dataset_identity(dataset_args, full_hash=False) == expected_identity,
                "Dataset artifacts changed during the queued run")
        require(all((Path(p).stat().st_size, Path(p).stat().st_mtime_ns) == value for p, value in baseline_stats.items()),
                "Original checkpoint changed")
        require(all(sha(p) == digest for p, digest in selection["receipts"].items()), "Dataset receipt changed")

    def stop(signum, _frame):
        nonlocal pending
        if spawning:
            pending = signum
        else:
            raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    save()
    try:
        while True:
            guard()
            old, evaluation = read(previous.RUN / "status.json"), read(previous.EVAL / "status.json")
            state["previous_evaluation"] = {k: evaluation.get(k) for k in
                                            ("status", "evaluated", "successes", "current_task", "updated_at")}
            save()
            if gate(old, evaluation):
                state["previous_evaluation_validation"] = previous.validate_stage("evaluate")
                # Ensure the completed simulator and supervisor no longer occupy the GPU.
                owned = evaluation.get("owned_processes", [])
                if not any(helpers.process_identity(p["pid"]) == p for p in owned):
                    break
            time.sleep(10)
        with (VLA / "runs/.failure_recovery_downstream.lock").open("a") as pipeline_lock, \
             (VLA / "runs/.smolvla_training.lock").open("a") as training_lock:
            # The old pipeline can still be returning after its final status write.
            state["status"] = "waiting_for_training_locks"
            save()
            for lock in (pipeline_lock, training_lock):
                while True:
                    guard()
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        time.sleep(10)
            guard()
            require(not OUTPUT.exists(), "Existing fine-tuning output preserved")
            require(shutil.disk_usage(VLA).free >= 30 * 1024**3, "Need 30 GiB free before fine-tuning")
            verify_selection(RUN / "selection.json", full_hash=True)
            with (RUN / "train.log").open("wb", buffering=0) as log:
                spawning = True
                try:
                    child = subprocess.Popen(command(), cwd=VLA.parent, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                             env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1",
                                                      HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
                    known.update(helpers.group_members(child.pid))
                    require(known, "Training process identity unavailable")
                    state.update(status="training", started_at=now(), monitor_pid=child.pid)
                    save()
                finally:
                    spawning = False
                if pending is not None:
                    raise KeyboardInterrupt(f"signal {pending} during startup")
                while child.poll() is None:
                    known.update(helpers.group_members(child.pid))
                    guard()
                    require(shutil.disk_usage(VLA).free >= 8 * 1024**3, "Low disk space during fine-tuning")
                    content = (RUN / "train.log").read_text(errors="replace")
                    metrics = [line for line in content.splitlines() if re.search(r"\bstep:\S+.*\bloss:", line)]
                    if metrics:
                        loss = float(re.search(r"\bloss:(\S+)", metrics[-1]).group(1))
                        require(math.isfinite(loss), "Nonfinite training loss")
                        state.update(last_completed_logged_step=len(metrics) * 100, last_loss=loss)
                    state["checkpoints"] = sorted(p.name for p in (OUTPUT / "checkpoints").glob("[0-9]*"))
                    state["owned_processes"] = list(known.values())
                    save()
                    time.sleep(10)
                code = child.returncode
                helpers.stop_owned_group(child, known)
                child = None
            require(code == 0, f"Fine-tuning exited {code}; see train.log")
            state["status"] = "validating"
            save()
            guard()
            report = validate_output()
            write(RUN / "validation.json", report)
            state.update(status="complete", finished_at=now(), last_completed_logged_step=5000,
                         validation=str(RUN / "validation.json"), policy_path=report["policy_path"])
            save()
    except BaseException as exc:
        cleanup_error = None
        try:
            helpers.stop_owned_group(child, known)
        except BaseException as cleanup:
            cleanup_error = repr(cleanup)
        state.update(status="cancelled" if isinstance(exc, KeyboardInterrupt) or "Cancelled" in str(exc) else "failed",
                     error=repr(exc), cleanup_error=cleanup_error, stopped_at=now())
        save()
        raise


def self_test():
    active = {"status": "running"}
    complete = {"status": "complete", "evaluated": 250,
                "tasks": {f"T{i}": {"status": "complete", "evaluated": 25} for i in range(1, 11)}}
    assert not gate(active, complete) and not gate(complete, active)
    assert gate(complete, complete)
    for p, e in (({"status": "failed"}, complete), (complete, {"status": "cancelled"}),
                 (complete, {**complete, "evaluated": 249}),
                 (complete, {**complete, "tasks": {"T1": {"status": "complete", "evaluated": 250}}})):
        try:
            gate(p, e)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Invalid predecessor admitted")
    print("PASS: waits for both completions; refuses cancelled, failed and incomplete evaluation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.plan:
        print(json.dumps({"command": command(), "wait_for": str(previous.RUN), "output": str(OUTPUT),
                          "training_started": False, "source_sha256": sources()}, indent=2))
        return
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute()


if __name__ == "__main__":
    main()
