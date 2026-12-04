#!/usr/bin/env python3
"""Original SmolVLA, action50, 0.8rad/s arm-target slew: paired T1/T3/T7 pilot.

Only evaluation is performed. Data and model files are immutable. Completed tasks
can be validated on restart; partial tasks are preserved, never overwritten.
After all 75 trials pass validation, a paired JSON/HTML analysis is generated.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "lightwheel_rby1_transfer"
TASKS = ["T1", "T3", "T7"]
SEEDS = list(range(100000, 100025))
TARGET_EPISODES = len(TASKS) * len(SEEDS)
GPU_LIMIT_MIB = 16 * 1024
SPEED = 0.8
FPS = 15
DEFAULT_POLICY = ROOT / "vla/runs/smolvla_t1_t10/checkpoints/025000/pretrained_model"
DEFAULT_RUN = ROOT / "vla/runs/eval_smolvla_joint_slew08_action50_T1_T3_T7_n25_20261130"
DEFAULT_BASELINE = ROOT / "vla/runs/eval_smolvla_t1_t10"
ORIGINAL_SHA = "8f6df521bb3292dacdbfb41a9260f24f12f353362666b5c550cbce6851f56812"
EVALUATOR = "eval_smolvla_slew_instrumented.py"
HELPER = "joint_target_slew.py"

# Process cleanup and source-integrity helpers are unchanged from the established evaluator.
def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def command(script, *arguments):
    # Arguments are positional shell parameters, never interpolated shell code.
    return ["/bin/bash", "--noprofile", "--norc", "-c",
            'source "$1" >/dev/null && export PYTHONPATH="$2/vla_lab/scripts${PYTHONPATH:+:$PYTHONPATH}" '
            '&& shift 2 && exec ./run_python.sh "$@"',
            "vla-recovery-eval", str(ROOT / "vla/activate.sh"), str(PROJECT),
            str(script), *map(str, arguments)]


def reject_cancelled(path):
    for parent in (Path(path), *Path(path).parents):
        require(not (parent / "CANCELLED_BY_USER").exists(), f"Cancelled experiment: {parent}")


def verify_hashes(metadata, *, policy=True, sources=True, baseline=False):
    for name, expected in metadata["receipt_file_sha256"].items():
        require(sha(name) == expected, f"Validation receipt/dataset provenance changed: {name}")
    if policy:
        folder = Path(metadata["resolved_policy"])
        for name, expected in metadata["policy_file_sha256"].items():
            require(sha(folder / name) == expected, f"Policy file changed: {name}")
    if sources:
        for name, expected in metadata["immutable_source_sha256"].items():
            require(sha(ROOT / name) == expected, f"Immutable evaluation source changed: {name}")
    if baseline:
        for name, expected in metadata["baseline_file_sha256"].items():
            require(sha(Path(metadata["baseline_root"]) / name) == expected, f"Baseline changed: {name}")


def verify_snapshot(run):
    for relative, expected in read_json(run / "source_manifest.json").items():
        require(sha(run / relative) == expected, f"Frozen source changed: {relative}")


def gpu_sample():
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
    require(result.returncode == 0, "GPU monitor failed: " + result.stderr.strip())
    processes = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        values = [value.strip() for value in line.split(",")]
        require(len(values) == 2 and all(value.isdigit() for value in values), "Unrecognized GPU memory row: " + line)
        processes.append({"pid": int(values[0]), "used_mib": int(values[1])})
    return sum(process["used_mib"] for process in processes), processes


def find_running_evaluators():
    """Reject orphan/independently launched evaluators sharing this GPU session."""
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            arguments = (entry / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if any(Path(os.fsdecode(argument)).name in {"eval_smolvla.py", "eval_smolvla_instrumented.py", EVALUATOR}
               for argument in arguments if argument):
            found.append(int(entry.name))
    return found


def process_identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] == "Z":
            return None
        return {"pid": pid, "pgrp": int(fields[2]), "session": int(fields[3]), "start_ticks": int(fields[19])}
    except (FileNotFoundError, ProcessLookupError):
        return None


def group_members(group):
    members = {}
    for path in Path("/proc").iterdir():
        if path.name.isdigit():
            identity = process_identity(int(path.name))
            if identity and identity["pgrp"] == group and identity["session"] == group:
                members[identity["pid"]] = identity
    return members


def stop_child(child, known):
    """Signal only a session proven to contain our original child/descendants."""
    if child is None:
        return
    current = group_members(child.pid)
    if not current:
        child.wait(timeout=10)
        return
    require(any(current.get(pid) == identity for pid, identity in known.items()),
            f"Refuse cleanup of unowned/reused evaluation process group {child.pid}")
    known.update(current)
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        child.wait(timeout=10)
        return
    deadline = time.monotonic() + 30
    while group_members(child.pid) and time.monotonic() < deadline:
        child.poll()
        time.sleep(.2)
    current = group_members(child.pid)
    if current:
        require(any(current.get(pid) == identity for pid, identity in known.items()), "Evaluation child identity changed")
        os.killpg(child.pid, signal.SIGKILL)
    child.wait(timeout=10)


def disk_guard(path, minimum):
    path = Path(path)
    while not path.exists():
        path = path.parent
    free = shutil.disk_usage(path).free / 1024**3
    require(free >= minimum, f"Free disk {free:.2f}GiB is below evaluation reserve {minimum}GiB.")
    return free


def validate_standard_task(run, task, metadata):
    """Full output validation; usable offline against prior instrumented runs."""
    import numpy as np
    directory = run / task
    summary = read_json(directory / "summary.json")
    rows = read_json(directory / "episodes.json")
    interval = metadata["n_action_steps"]
    prefix = f"{task}: "
    require(len(rows) == summary["episodes"] == 25, prefix + "incomplete episode count")
    require([row["seed"] for row in rows] == SEEDS, prefix + "wrong seeds/order")
    require(summary["task"] == task and summary["n_action_steps"] == interval
            and summary["chunk_size"] == 50, prefix + "wrong task/action configuration")
    require(summary["horizon_steps"] == metadata["horizons"][task], prefix + "horizon changed")
    require(summary["seeds"] == [SEEDS[0], SEEDS[-1]], prefix + "summary seed range mismatch")
    require(Path(summary["policy_path"]).resolve() == Path(metadata["resolved_policy"]).resolve(), prefix + "wrong policy")
    require({p.name for p in directory.glob("episode_seed*.npz")} ==
            {f"episode_seed{seed}.npz" for seed in SEEDS}, prefix + "wrong episode artifact set")
    errors = []
    artifacts = {name: sha(directory / name) for name in ("summary.json", "episodes.json")}
    total_inferences = 0
    for row in rows:
        require(row["task"] == task and row["chunk_size"] == 50 and row["n_action_steps"] == interval,
                prefix + "episode configuration mismatch")
        require(type(row["success"]) is bool and 1 <= row["steps"] <= summary["horizon_steps"],
                prefix + "invalid success/step metadata")
        path = directory / f"episode_seed{row['seed']}.npz"
        with np.load(path, allow_pickle=False) as data:
            n = len(data["actions"])
            require(data["actions"].shape == (n, 16) and np.isfinite(data["actions"]).all(), prefix + "invalid actions")
            require(bool(data["success"]) == row["success"], prefix + "success mismatch")
            require(len(data["trace"]) == n == row["action_count"], prefix + "action/trace count mismatch")
            require(len(data["diagnostics"]) == row["steps"] == n + int(row["success"]), prefix + "diagnostic count mismatch")
            expected = np.arange(n) % interval == 0
            require(np.array_equal(data["action_replan"], expected), prefix + "actual replanning interval mismatch")
            require(int(expected.sum()) == row["inference_count"], prefix + "inference count mismatch")
            total_inferences += row["inference_count"]
            require(data["select_action_wall_ms"].shape == (n,)
                    and np.isfinite(data["select_action_wall_ms"]).all()
                    and (data["select_action_wall_ms"] >= 0).all(), prefix + "invalid inference timing")
            diagnostics = [json.loads(value) for value in data["diagnostics"]]
            terminal = json.loads(str(data["terminal_diagnostics"]))
            diagnostic_metadata = json.loads(str(data["diagnostic_metadata"]))
            for item in [*diagnostics, terminal, diagnostic_metadata]:
                if item.get("capture_errors"):
                    errors.append((row["seed"], item["capture_errors"]))
            require(all(item["control_step"] == index + 1 for index, item in enumerate(diagnostics)), prefix + "diagnostic tick mismatch")
            require(all(item["task"] == task and item["schema_version"] == 1 for item in diagnostics), prefix + "diagnostic schema/task mismatch")
            require(sum(bool(item.get("raw_predicate")) for item in diagnostics) == row["raw_predicate_true_frames"], prefix + "raw predicate count mismatch")
            if row["success"]:
                require(terminal["phase"] == "post_update_terminal_success" and terminal["success_original"], prefix + "invalid success terminal state")
            else:
                require(row["steps"] == summary["horizon_steps"] and terminal["phase"] == "post_action_refresh_only", prefix + "invalid failure terminal state")
        artifacts[path.name] = sha(path)
    require(not errors, prefix + f"diagnostic capture errors: {errors[:3]}")
    successes = sum(row["success"] for row in rows)
    require(successes == summary["successes"] and total_inferences == summary["inference_count"], prefix + "summary counts mismatch")
    for outcome, needed in (("success", successes > 0), ("failure", successes < 25)):
        video = summary["videos"][outcome]
        if needed:
            require(isinstance(video, str) and Path(video).name == video, prefix + "invalid video path")
            require((directory / video).is_file() and (directory / video).stat().st_size > 0, prefix + "missing video")
            artifacts[video] = sha(directory / video)
        else:
            require(video is None, prefix + "unexpected outcome video")
    return {"task": task, "episodes": 25, "successes": successes, "status": "PASS",
            "action_interval_verified": interval, "finite_actions": True,
            "diagnostic_errors": 0, "inference_count": total_inferences,
            "artifact_sha256": artifacts}


def run_evaluation(args, proposed):
    run = Path(proposed["physical_output"])
    disk_guard(run, proposed["min_free_gib"])
    lock_path = ROOT / "vla/runs/.smolvla_evaluation.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = find_running_evaluators()
        require(not active, f"Another evaluation process is alive: {active}")
        if (run / "run.json").exists():
            metadata = read_json(run / "run.json")
            for key, value in proposed.items():
                if key != "created_at":
                    require(metadata.get(key) == value, f"Resume metadata changed: {key}")
            verify_snapshot(run)
        else:
            require(not run.exists() or not any(run.iterdir()), f"Nonempty output without run.json: {run}")
            run.mkdir(parents=True, exist_ok=True)
            freeze_sources(run, proposed)
            atomic_json(run / "run.json", proposed)
            metadata = proposed
        previous = read_json(run / "status.json") if (run / "status.json").exists() else {}
        state = {"status": "running", "pid": os.getpid(), "started_at": previous.get("started_at", now()),
                 "resumed_at": now() if previous else None, "updated_at": now(),
                 "output_directory": str(run), "target_episodes": TARGET_EPISODES, "evaluated": 0, "successes": 0,
                 "n_action_steps": metadata["n_action_steps"], "chunk_size": 50, "episodes_per_task": 25,
                 "seed_start": SEEDS[0], "seed_end": SEEDS[-1], "independent_holdout": False,
                 "current_task": None, "task_pid": None, "gpu_limit_mib": GPU_LIMIT_MIB,
                 "tasks": {task: {"status": "queued", "evaluated": 0, "successes": 0} for task in TASKS}}
        peak = int(previous.get("gpu_peak_mib", 0))
        child = None
        known = {}
        spawning = False
        pending_signal = None

        def save():
            state["updated_at"] = now()
            state["evaluated"] = sum(item["evaluated"] for item in state["tasks"].values())
            state["successes"] = sum(item["successes"] for item in state["tasks"].values())
            state["gpu_peak_mib"] = peak
            atomic_json(run / "status.json", state)

        def interrupted(signum, _frame):
            nonlocal pending_signal
            if spawning:
                pending_signal = signum
                return
            raise KeyboardInterrupt(f"signal {signum}")

        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        save()
        validations = []
        try:
            # Audit all pre-existing outputs before starting any new GPU work.
            for task in TASKS:
                if (run / task).exists():
                    require((run / task / "summary.json").exists(),
                            f"Partial task output preserved: {run / task}. Investigate before any restart; no automatic overwrite.")
                    checked = validate_task(run, task, metadata)
                    if (run / task / "validation.json").exists():
                        old = read_json(run / task / "validation.json")
                        require(old == checked, f"Verified output changed: {task}")
                    atomic_json(run / task / "validation.json", checked)
                    validations.append(checked)
                    state["tasks"][task].update(status="complete", evaluated=25, successes=checked["successes"], resumed=True)
            save()
            verify_hashes(metadata, baseline=True)
            require(peak <= GPU_LIMIT_MIB, "Previous GPU usage exceeded 16 GiB.")
            with (run / "vram.csv").open("a", newline="") as memory_file, (run / "eval.log").open("a", buffering=1) as log:
                memory_writer = csv.writer(memory_file)
                if memory_file.tell() == 0:
                    memory_writer.writerow(["time", "total_mib", "processes", "task", "task_pid", "returncode"])
                for task in TASKS:
                    if state["tasks"][task]["status"] == "complete":
                        continue
                    verify_hashes(metadata)
                    verify_snapshot(run)
                    reject_cancelled(run)
                    state["free_disk_gib"] = disk_guard(run, metadata["min_free_gib"])
                    total, gpu = gpu_sample()
                    peak = max(peak, total)
                    require(total <= GPU_LIMIT_MIB, f"Pre-evaluation GPU usage is {total} MiB (>16 GiB).")
                    directory = run / task
                    directory.mkdir()
                    cmd = task_command(run, Path(metadata["resolved_policy"]), task, metadata["n_action_steps"])
                    atomic_json(directory / "command.json", cmd)
                    state["current_task"] = task
                    state["tasks"][task]["status"] = "running"
                    save()
                    log.write(f"{now()} START {task}\n")
                    with (directory / "evaluation.log").open("ab", buffering=0) as task_log:
                        known = {}
                        spawning = True
                        try:
                            child = subprocess.Popen(cmd, cwd=PROJECT, stdin=subprocess.DEVNULL,
                                                     stdout=task_log, stderr=subprocess.STDOUT,
                                                     start_new_session=True, env=dict(os.environ, PYTHONUNBUFFERED="1"))
                            known.update(group_members(child.pid))
                            require(known or child.poll() is not None, "Cannot identify newly launched evaluation child")
                            state["task_pid"] = child.pid
                            state["owned_processes"] = list(known.values())
                            save()
                        finally:
                            spawning = False
                        if pending_signal is not None:
                            raise KeyboardInterrupt(f"signal {pending_signal} during child startup")
                        last_count = 0
                        save()
                        while True:
                            known.update(group_members(child.pid))
                            reject_cancelled(run)
                            state["free_disk_gib"] = disk_guard(run, metadata["min_free_gib"])
                            total, gpu = gpu_sample()
                            peak = max(peak, total)
                            code = child.poll()
                            memory_writer.writerow([now(), total, json.dumps(gpu), task, child.pid, code])
                            memory_file.flush()
                            require(total <= GPU_LIMIT_MIB, f"GPU usage {total} MiB exceeded 16 GiB; stopping evaluation.")
                            episodes = directory / "episodes.json"
                            if episodes.exists():
                                rows = read_json(episodes)
                                require([row["seed"] for row in rows] == SEEDS[:len(rows)] and len(rows) <= 25,
                                        f"Unexpected live episode seeds: {task}")
                                for row in rows[last_count:]:
                                    log.write(f"{now()} [{task}] {row['seed']} {'SUCCESS' if row['success'] else 'fail'} "
                                              f"({row['steps']} steps, {row['wall_seconds']} s)\n")
                                last_count = len(rows)
                                state["tasks"][task].update(evaluated=len(rows), successes=sum(row["success"] for row in rows),
                                                            last_seed=rows[-1]["seed"] if rows else None)
                            state["gpu_processes"] = gpu
                            state["owned_processes"] = list(known.values())
                            state["child_alive"] = code is None
                            save()
                            if code is not None:
                                break
                            time.sleep(10)
                        stop_child(child, known)
                        child = None
                        known = {}
                    require(code == 0, f"{task} exited {code}; see {directory / 'evaluation.log'}")
                    verify_hashes(metadata)
                    checked = validate_task(run, task, metadata)
                    validations.append(checked)
                    atomic_json(directory / "validation.json", checked)
                    state["tasks"][task].update(status="complete", evaluated=25, successes=checked["successes"])
                    state["task_pid"] = None
                    save()
                    log.write(f"{now()} COMPLETE {task}: {checked['successes']}/25\n")
                state.update(status="validating", current_task=None, task_pid=None)
                save()
                subprocess.run(command(run / "source/eval_summary.py", "--output", run), cwd=PROJECT,
                               stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)
                verify_hashes(metadata, baseline=True)
                verify_snapshot(run)
                results = read_json(run / "results.json")
                require([row["task"] for row in results["tasks"]] == TASKS, "Incomplete final task results.")
                require(sum(row["episodes"] for row in results["tasks"]) == TARGET_EPISODES, "Incomplete final episode count.")
                require(math.isclose(results["macro_average"], state["successes"] / TARGET_EPISODES, abs_tol=1e-12), "Aggregate rate mismatch.")
                validations.sort(key=lambda item: TASKS.index(item["task"]))
                verification = {"status": "PASS", "verified_at": now(), "episodes": TARGET_EPISODES,
                                "successes": state["successes"], "macro_average": results["macro_average"],
                                "tasks": validations, "gpu_peak_mib": peak, "within_16gib": peak <= GPU_LIMIT_MIB,
                                "model_unchanged": True, "model_sha256": metadata["model_sha256"],
                                "resolved_policy": metadata["resolved_policy"], "checkpoint_step": 25000,
                                "chunk_size": 50, "n_action_steps": 50, "episodes_per_task": 25,
                                "seeds": SEEDS, "fixed_seed_set_verified": True, "independent_holdout": False,
                                "historical_reference_paired": True, "joint_target_speed_rad_s": SPEED, "control_fps": FPS,
                                "receipt_file_sha256": metadata["receipt_file_sha256"],
                                "immutable_sources_verified": True, "results_sha256": sha(run / "results.json")}
                atomic_json(run / "validation.json", verification)
                state.update(status="analyzing", evaluation_finished_at=now(), owned_processes=[], gpu_processes=[])
                save()
                reject_cancelled(run)
                subprocess.run([sys.executable, str(run / "source/analyze_joint_target_slew.py"),
                                "--run-dir", str(run), "--baseline-dir", metadata["baseline_root"]],
                               cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
                require((run / "analysis/comparison.json").is_file() and (run / "analysis/report.html").is_file(),
                        "Paired analysis did not produce JSON/HTML")
                verify_hashes(metadata, baseline=True)
                verify_snapshot(run)
                state["analysis_json"] = str(run / "analysis/comparison.json")
                state["analysis_html"] = str(run / "analysis/report.html")
                atomic_json(run / "analysis_validation.json", {"status": "PASS", "created_at": now(),
                            "comparison_sha256": sha(run / "analysis/comparison.json"),
                            "html_sha256": sha(run / "analysis/report.html")})
                state.update(status="complete", finished_at=now(),
                             macro_average=results["macro_average"], child_alive=False)
                save()
                (run / "exit_code").write_text("0\n")
                print(json.dumps({"status": "complete", "output": str(run), "successes": state["successes"], "episodes": TARGET_EPISODES}))
        except BaseException as error:
            stop_child(child, known)
            cancelled = (run / "CANCELLED_BY_USER").exists() or isinstance(error, KeyboardInterrupt)
            if cancelled:
                for item in state["tasks"].values():
                    if item["status"] != "complete":
                        item["status"] = "cancelled"
            state.update(status="cancelled" if cancelled else "failed", error=repr(error),
                         finished_at=now(), task_pid=None, current_task=None, child_alive=False,
                         owned_processes=[], gpu_processes=[])
            save()
            (run / "exit_code").write_text("1\n")
            raise


def task_command(run, policy, task, n_action_steps):
    return command(run / "source" / EVALUATOR,
                   "--policy-path", policy, "--task", task, "--output", run,
                   "--episodes", len(SEEDS), "--n-action-steps", n_action_steps,
                   "--joint-target-speed", SPEED,
                   "--seeds-dir", run / "source/eval_seeds",
                   "--horizons", run / "source/eval_horizons.json")


def source_paths():
    relative = [
        "vla/activate.sh", "vla/evaluate_joint_target_slew.py", "vla/analyze_joint_target_slew.py",
        "lightwheel_rby1_transfer/run_python.sh",
        *[f"lightwheel_rby1_transfer/vla_lab/scripts/{name}" for name in
          [EVALUATOR, HELPER, "eval_smolvla_instrumented.py", "eval_diagnostics.py",
           "eval_summary.py", "eval_smolvla.py", "sim_env.py", "video.py", "failure_analysis.py"]],
        *[f"lightwheel_rby1_transfer/scripts/{name}" for name in
          ["project_paths.py", "rby1_format.py", "kinematics.py", "layout_randomization.py",
           "success_original.py", "vendor/original_predicates.py"]],
        "lightwheel_rby1_transfer/vla_lab/eval_horizons.json",
        *[f"lerobot/src/lerobot/policies/smolvla/{name}" for name in
          ["modeling_smolvla.py", "configuration_smolvla.py", "processor_smolvla.py",
           "smolvlm_with_expert.py"]],
    ]
    for task in TASKS:
        relative.extend([f"lightwheel_rby1_transfer/vla_lab/eval_seeds/{task}.json",
                         f"lightwheel_rby1_transfer/environments/T{int(task[1:]):02d}.json",
                         f"lightwheel_rby1_transfer/environments/T{int(task[1:]):02d}.usd"])
    # Freeze the robot USD layers too; external Lightwheel assets remain in the
    # same installed cache used by collection and the historical baseline.
    paths = [ROOT / item for item in relative]
    paths.extend(sorted((ROOT / "rby1-sim-isaac/assets").rglob("*.usd")))
    paths.extend(sorted((ROOT / "rby1-sim-isaac/assets").rglob("*.usda")))
    return paths


def build_metadata(args):
    policy = args.policy.expanduser().resolve(strict=True)
    baseline = args.baseline.expanduser().resolve(strict=True)
    run = args.run_dir.expanduser().resolve()
    require(policy == DEFAULT_POLICY.resolve() and baseline == DEFAULT_BASELINE.resolve(),
            "This experiment uses the original 25k model and original 50-action reference only")
    require(args.episodes == 25 and args.n_action_steps == 50 and args.joint_target_speed == SPEED,
            "The single intervention is 0.8rad/s arm-target slew, with 25 episodes and action50")
    require(args.min_free_gib >= 2, "Reserve at least 2GiB disk space")
    require(not any(run == p or run.is_relative_to(p) or p.is_relative_to(run)
                    for p in (policy, baseline)), "Output must be separate from policy and reference")
    for path in (policy, baseline, run):
        reject_cancelled(path)
    config = read_json(policy / "config.json")
    require(config.get("type") == "smolvla" and config.get("chunk_size") == config.get("n_action_steps") == 50,
            "Original checkpoint configuration must be SmolVLA chunk50/action50")
    require(config.get("output_features", {}).get("action", {}).get("shape") == [16], "Expected 16D actions")
    policy_hashes = {p.name: sha(p) for p in sorted(policy.iterdir()) if p.is_file()}
    require(policy_hashes["model.safetensors"] == ORIGINAL_SHA, "Original baseline model SHA differs")
    training_status = ROOT / "vla/runs/train_smolvla_20261126/status.json"
    training = read_json(training_status)
    require(training["status"] == "complete" and training["last_completed_logged_step"] == 25000
            and training["exit_code"] == 0, "Original training did not complete")
    historical_manifest_path = ROOT / "vla/runs/eval_smolvla_action10_n25_20261127/run.json"
    historical = read_json(historical_manifest_path)
    require(historical["model_sha256"] == ORIGINAL_SHA, "Historical policy identity differs")
    for name, expected in historical["immutable_source_sha256"].items():
        require(sha(ROOT / name) == expected, f"Original simulation/inference source changed: {name}")
    horizons = read_json(PROJECT / "vla_lab/eval_horizons.json")
    baseline_hashes, baseline_counts = {}, {}
    for task in TASKS:
        require(read_json(PROJECT / f"vla_lab/eval_seeds/{task}.json")["seeds"][:25] == SEEDS,
                f"{task}: course seeds differ")
        rows = read_json(baseline / task / "episodes.json")
        summary = read_json(baseline / task / "summary.json")
        require(len(rows) == summary["episodes"] == 50 and [r["seed"] for r in rows[:25]] == SEEDS,
                f"{task}: historical reference incomplete or seeds changed")
        require(summary["task"] == task and summary["horizon_steps"] == horizons[task]
                and Path(summary["policy_path"]).expanduser().resolve() == policy,
                f"{task}: historical task/horizon/policy mismatch")
        require(all(row["task"] == task and type(row["success"]) is bool for row in rows),
                f"{task}: malformed reference episodes")
        require(sum(row["success"] for row in rows) == summary["successes"], f"{task}: reference count mismatch")
        baseline_counts[task] = sum(row["success"] for row in rows[:25])
        for name in ["episodes.json", "summary.json", *[f"episode_seed{s}.npz" for s in SEEDS]]:
            baseline_hashes[f"{task}/{name}"] = sha(baseline / task / name)
    require(baseline_counts == {"T1": 18, "T3": 5, "T7": 5}, "Historical paired reference counts changed")
    receipts = {str(path): sha(path) for path in (training_status, historical_manifest_path)}
    return {
        "schema_version": 1, "created_at": now(), "experiment": "joint_target_slew_08_pilot",
        "checkpoint_step": 25000, "resolved_policy": str(policy), "policy_path": str(policy),
        "model_sha256": policy_hashes["model.safetensors"], "policy_file_sha256": policy_hashes,
        "single_intervention": "clip each of 14 arm targets relative to previous applied target at 0.8rad/s",
        "joint_target_speed_rad_s": SPEED, "control_fps": FPS, "max_target_step_rad": SPEED / FPS,
        "chunk_size": 50, "n_action_steps": 50, "episodes_per_task": 25, "target_episodes": TARGET_EPISODES,
        "tasks": TASKS, "seeds": SEEDS, "seed_start": SEEDS[0], "seed_end": SEEDS[-1],
        "horizons": {task: horizons[task] for task in TASKS}, "physical_output": str(run),
        "baseline_root": str(baseline), "baseline_file_sha256": baseline_hashes,
        "baseline_successes": baseline_counts, "baseline_paired_successes": 28,
        "baseline_relation": "same original model and nominal scene seeds; historical baseline execution",
        "independent_holdout": False,
        "split_note": "diagnostic pilot: these public seeds informed the hypothesis; RTX rendering is not bitwise deterministic",
        "immutable_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in source_paths()},
        "receipt_file_sha256": receipts, "gpu_limit_mib": GPU_LIMIT_MIB, "min_free_gib": args.min_free_gib,
        "diagnostic_schema": "success-snapshot-v1+arm-target-slew-v1",
        "video": "first success and first failure per task",
        "postprocessing": "automatic paired JSON/HTML analysis after all 75 episodes pass validation",
        "scope": "T1/T3/T7 pilot only; no training or automatic expansion",
    }


def freeze_sources(run, metadata):
    source = run / "source"
    source.mkdir()
    for relative in metadata["immutable_source_sha256"]:
        destination = source / "environment" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    for name in [EVALUATOR, HELPER, "eval_diagnostics.py", "eval_summary.py", "failure_analysis.py"]:
        shutil.copy2(PROJECT / "vla_lab/scripts" / name, source / name)
    shutil.copy2(ROOT / "vla/analyze_joint_target_slew.py", source / "analyze_joint_target_slew.py")
    shutil.copy2(PROJECT / "vla_lab/eval_horizons.json", source / "eval_horizons.json")
    (source / "eval_seeds").mkdir()
    for task in TASKS:
        atomic_json(source / "eval_seeds" / f"{task}.json",
                    {"task": task, "seeds": SEEDS, "purpose": "paired diagnostic pilot against original action50"})
    (source / "receipts").mkdir()
    for index, name in enumerate(metadata["receipt_file_sha256"]):
        shutil.copy2(name, source / "receipts" / f"{index:02d}_{Path(name).name}")
    atomic_json(run / "source_manifest.json", {
        str(path.relative_to(run)): sha(path) for path in source.rglob("*") if path.is_file()})


def validate_task(run, task, metadata):
    import numpy as np
    checked = validate_standard_task(run, task, metadata)
    summary = read_json(run / task / "summary.json")
    require(summary.get("control_adapter") == "joint-target-slew-v1"
            and summary.get("joint_target_speed_rad_s") == SPEED and summary.get("control_fps") == FPS,
            f"{task}: slew adapter metadata differs")
    counts, peak, limited = 0, 0.0, 0
    for row in read_json(run / task / "episodes.json"):
        with np.load(run / task / f"episode_seed{row['seed']}.npz", allow_pickle=False) as data:
            raw = data["actions"].astype(float)
            applied = data["applied_actions"].astype(float)
            previous = data["previous_arm_targets"].astype(float)
            bounds = data["arm_joint_limits"].astype(float)
            initial = data["initial_arm_targets"].astype(float)
            require(applied.shape == raw.shape and previous.shape == (len(raw), 14)
                    and bounds.shape == (14, 2) and initial.shape == (14,), f"{task}: invalid slew array dimensions")
            require(all(np.isfinite(x).all() for x in (raw, applied, previous, bounds, initial)),
                    f"{task}: nonfinite slew telemetry")
            require(len(raw) > 0 and np.allclose(previous[0], initial, rtol=0, atol=2e-6),
                    f"{task}: initial applied target differs from reset target")
            require(float(data["joint_target_speed_rad_s"]) == SPEED and float(data["control_fps"]) == FPS
                    and str(data["control_adapter"]) == "joint-target-slew-v1"
                    and str(data["slew_reference"]) == "previous_applied_arm_target",
                    f"{task}: episode slew configuration differs")
            require(np.array_equal(applied[:, 14:], raw[:, 14:]), f"{task}: gripper commands changed")
            require(np.allclose(previous[1:], applied[:-1, :14], rtol=0, atol=2e-6),
                    f"{task}: previous applied target chain changed")
            require(np.all(previous >= bounds[:, 0] - 2e-6) and np.all(previous <= bounds[:, 1] + 2e-6),
                    f"{task}: limit-external previous target")
            expected = np.clip(raw[:, :14], previous - SPEED/FPS, previous + SPEED/FPS)
            expected = np.clip(expected, bounds[:, 0], bounds[:, 1])
            require(np.allclose(applied[:, :14], expected, rtol=0, atol=2e-6), f"{task}: incorrect target slew")
            delta = np.max(np.abs(applied[:, :14] - previous), axis=1)
            require(np.all(delta <= SPEED/FPS + 2e-6), f"{task}: applied target exceeds slew cap")
            counts += len(raw)
            peak = max(peak, float(delta.max()))
            limited += int(np.count_nonzero(np.max(np.abs(raw[:, :14]-applied[:, :14]), axis=1) > 2e-6))
    checked.update(slew_cap_verified=True, gripper_commands_preserved=True,
                   joint_target_speed_rad_s=SPEED, control_fps=FPS,
                   applied_target_max_step_rad=peak, action_count=counts, limited_action_count=limited)
    return checked


def self_test():
    import tempfile
    checks = []
    require(TARGET_EPISODES == 75 and TASKS == ["T1", "T3", "T7"] and SEEDS == list(range(100000, 100025)),
            "Pilot design changed")
    checks.append("three_tasks_75_matched_trials")
    cmd = task_command(Path("/tmp/slew-test"), DEFAULT_POLICY, "T1", 50)
    require(any(Path(x).name == EVALUATOR for x in cmd), "Wrong evaluator command")
    for flag, value in [("--episodes", "25"), ("--n-action-steps", "50"), ("--joint-target-speed", "0.8")]:
        require(cmd[cmd.index(flag)+1] == value, "Wrong protocol flag: " + flag)
    checks.append("only_new_slew_evaluator_with_exact_protocol")
    with tempfile.TemporaryDirectory(prefix="slew-cancel-check-") as folder:
        path = Path(folder)
        (path / "CANCELLED_BY_USER").write_text("test")
        try:
            reject_cancelled(path / "nested")
        except ValueError:
            checks.append("cancelled_ancestor_rejected")
        else:
            raise AssertionError("Cancellation marker ignored")
    return {"status": "PASS", "checks": checks, "gpu_used": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--n-action-steps", type=int, default=50)
    parser.add_argument("--joint-target-speed", type=float, default=SPEED)
    parser.add_argument("--min-free-gib", type=float, default=2.0)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return
    metadata = build_metadata(args)
    if args.plan:
        print(json.dumps({"status": "PLAN_ONLY", "gpu_used": False, "metadata": metadata,
                          "free_disk_gib": disk_guard(args.run_dir, args.min_free_gib),
                          "commands": {task: task_command(args.run_dir.resolve(), Path(metadata["resolved_policy"]), task, 50)
                                       for task in TASKS}}, indent=2))
        return
    run_evaluation(args, metadata)


if __name__ == "__main__":
    main()


