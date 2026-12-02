#!/usr/bin/env python3
"""Evaluate T1–T10 on the fixed first 25 course seeds, with restart-safe outputs.

Run this with the lerobot-vla Python. --plan validates inputs and prints the plan
without creating files, loading the model, starting Isaac Sim, or using the GPU.
Completed tasks are fully validated before being skipped on a restart. Partial
task directories are deliberately preserved and require explicit investigation.
The caller owns report generation; completion here means evaluation validation.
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
TASKS = [f"T{i}" for i in range(1, 11)]
SEEDS = list(range(100000, 100025))
GPU_LIMIT_MIB = 16 * 1024
DEFAULT_BASELINE = ROOT / "vla/runs/eval_smolvla_t1_t10"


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


def task_command(run, policy, task, n_action_steps):
    return command(run / "source/eval_smolvla_instrumented.py",
                   "--policy-path", policy, "--task", task, "--output", run,
                   "--episodes", len(SEEDS), "--n-action-steps", n_action_steps,
                   "--seeds-dir", run / "source/eval_seeds",
                   "--horizons", run / "source/eval_horizons.json")


def source_paths():
    relative = [
        "vla/activate.sh", "vla/evaluate_recovery_policy.py",
        "lightwheel_rby1_transfer/run_python.sh",
        "lightwheel_rby1_transfer/vla_lab/scripts/eval_smolvla_instrumented.py",
        "lightwheel_rby1_transfer/vla_lab/scripts/eval_diagnostics.py",
        "lightwheel_rby1_transfer/vla_lab/scripts/eval_summary.py",
        "lightwheel_rby1_transfer/vla_lab/scripts/eval_smolvla.py",
        "lightwheel_rby1_transfer/vla_lab/scripts/sim_env.py",
        "lightwheel_rby1_transfer/vla_lab/scripts/video.py",
        "lightwheel_rby1_transfer/scripts/project_paths.py",
        "lightwheel_rby1_transfer/scripts/rby1_format.py",
        "lightwheel_rby1_transfer/scripts/kinematics.py",
        "lightwheel_rby1_transfer/scripts/layout_randomization.py",
        "lightwheel_rby1_transfer/scripts/success_original.py",
        "lightwheel_rby1_transfer/scripts/vendor/original_predicates.py",
        "lightwheel_rby1_transfer/vla_lab/eval_horizons.json",
        "lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py",
        "lerobot/src/lerobot/policies/smolvla/configuration_smolvla.py",
        "lerobot/src/lerobot/policies/smolvla/processor_smolvla.py",
    ]
    for task in TASKS:
        relative.extend([
            f"lightwheel_rby1_transfer/vla_lab/eval_seeds/{task}.json",
            f"lightwheel_rby1_transfer/environments/T{int(task[1:]):02d}.json",
            f"lightwheel_rby1_transfer/environments/T{int(task[1:]):02d}.usd",
        ])
    return [ROOT / value for value in relative]


def build_metadata(args):
    policy = args.policy.expanduser().resolve(strict=True)
    run = args.run_dir.expanduser().resolve()
    baseline = args.baseline.expanduser().resolve(strict=True)
    require(args.episodes == 25, "This matched course experiment requires exactly 25 episodes/task.")
    require(1 <= args.n_action_steps <= 50, "n_action_steps must be in [1, 50].")
    require(run != baseline and not policy.is_relative_to(run), "Evaluation output must be separate from policy/baseline.")
    config = read_json(policy / "config.json")
    require(config.get("type") == "smolvla", "Expected a SmolVLA policy.")
    require(config.get("chunk_size") == 50, "The prediction chunk_size must remain 50.")
    require(config.get("output_features", {}).get("action", {}).get("shape") == [16], "Expected 16D actions.")
    require((policy / "model.safetensors").is_file(), "Missing model.safetensors.")
    require(policy.parent.name.isdigit(), "Policy must resolve to a numbered checkpoint directory.")
    checkpoint_step = int(policy.parent.name)
    horizons = read_json(PROJECT / "vla_lab/eval_horizons.json")
    baseline_hashes = {}
    for task in TASKS:
        require(read_json(PROJECT / f"vla_lab/eval_seeds/{task}.json")["seeds"][:25] == SEEDS,
                f"{task}: evaluation seeds differ from fixed 100000..100024.")
        rows = read_json(baseline / task / "episodes.json")
        summary = read_json(baseline / task / "summary.json")
        require([row["seed"] for row in rows[:25]] == SEEDS, f"{task}: baseline seed mismatch.")
        require(summary["task"] == task and summary["horizon_steps"] == horizons[task],
                f"{task}: baseline horizon/task mismatch.")
        require(all(row["task"] == task for row in rows[:25]), f"{task}: wrong baseline task.")
        for name in ("episodes.json", "summary.json"):
            baseline_hashes[f"{task}/{name}"] = sha(baseline / task / name)
    files = sorted(path for path in policy.iterdir() if path.is_file())
    policy_hashes = {path.name: sha(path) for path in files}
    sources = {str(path.relative_to(ROOT)): sha(path) for path in source_paths()}
    return {
        "schema_version": 1, "created_at": now(), "checkpoint_step": checkpoint_step,
        "resolved_policy": str(policy), "policy_path": str(policy),
        "model_sha256": policy_hashes["model.safetensors"], "policy_file_sha256": policy_hashes,
        "chunk_size": 50, "n_action_steps": args.n_action_steps, "episodes_per_task": 25,
        "tasks": TASKS, "seeds": SEEDS, "seed_start": SEEDS[0], "seed_end": SEEDS[-1],
        "horizons": {task: horizons[task] for task in TASKS},
        "baseline_root": str(baseline), "baseline": str(baseline),
        "baseline_file_sha256": baseline_hashes, "physical_output": str(run),
        "diagnostic_schema": "success-snapshot-v1", "immutable_source_sha256": sources,
        "gpu_limit_mib": GPU_LIMIT_MIB, "video": "first success and first failure per task",
        "comparison": "same seeds100000..100024; original horizons and success predicates",
        "diagnostics": "cached success snapshot each existing tick; terminal refresh only; no extra physics ticks",
        "report_stage": "caller appends HTML after this runner validates all 250 episodes",
    }


def verify_hashes(metadata, *, policy=True, sources=True, baseline=False):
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


def freeze_sources(run, metadata):
    source = run / "source"
    source.mkdir()
    # Preserve source paths for audit; only evaluator and its pure diagnostics
    # helper are executed from the snapshot. Path-sensitive environment modules
    # remain in the repository and their hashes are checked before/after tasks.
    for relative in metadata["immutable_source_sha256"]:
        destination = source / "environment" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    for name in ("eval_smolvla_instrumented.py", "eval_diagnostics.py", "eval_summary.py"):
        shutil.copy2(PROJECT / "vla_lab/scripts" / name, source / name)
    shutil.copy2(PROJECT / "vla_lab/eval_horizons.json", source / "eval_horizons.json")
    (source / "eval_seeds").mkdir()
    for task in TASKS:
        shutil.copy2(PROJECT / f"vla_lab/eval_seeds/{task}.json", source / "eval_seeds" / f"{task}.json")
    snapshot_hashes = {str(path.relative_to(run)): sha(path) for path in source.rglob("*") if path.is_file()}
    atomic_json(run / "source_manifest.json", snapshot_hashes)


def verify_snapshot(run):
    for relative, expected in read_json(run / "source_manifest.json").items():
        require(sha(run / relative) == expected, f"Frozen source changed: {relative}")


def validate_task(run, task, metadata):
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
        if any(Path(os.fsdecode(argument)).name in {"eval_smolvla.py", "eval_smolvla_instrumented.py"}
               for argument in arguments if argument):
            found.append(int(entry.name))
    return found


def stop_child(child):
    if child is not None and child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=10)


def run_evaluation(args, proposed):
    run = Path(proposed["physical_output"])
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
                 "output_directory": str(run), "target_episodes": 250, "evaluated": 0, "successes": 0,
                 "n_action_steps": metadata["n_action_steps"], "chunk_size": 50, "episodes_per_task": 25,
                 "current_task": None, "task_pid": None, "gpu_limit_mib": GPU_LIMIT_MIB,
                 "tasks": {task: {"status": "queued", "evaluated": 0, "successes": 0} for task in TASKS}}
        peak = int(previous.get("gpu_peak_mib", 0))
        child = None

        def save():
            state["updated_at"] = now()
            state["evaluated"] = sum(item["evaluated"] for item in state["tasks"].values())
            state["successes"] = sum(item["successes"] for item in state["tasks"].values())
            state["gpu_peak_mib"] = peak
            atomic_json(run / "status.json", state)

        def interrupted(signum, _frame):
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
                        child = subprocess.Popen(cmd, cwd=PROJECT, stdin=subprocess.DEVNULL,
                                                 stdout=task_log, stderr=subprocess.STDOUT,
                                                 start_new_session=True, env=dict(os.environ, PYTHONUNBUFFERED="1"))
                        state["task_pid"] = child.pid
                        last_count = 0
                        save()
                        while True:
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
                            state["child_alive"] = code is None
                            save()
                            if code is not None:
                                break
                            time.sleep(10)
                        child = None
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
                require(sum(row["episodes"] for row in results["tasks"]) == 250, "Incomplete final episode count.")
                require(math.isclose(results["macro_average"], state["successes"] / 250, abs_tol=1e-12), "Aggregate rate mismatch.")
                validations.sort(key=lambda item: TASKS.index(item["task"]))
                verification = {"status": "PASS", "verified_at": now(), "episodes": 250,
                                "successes": state["successes"], "macro_average": results["macro_average"],
                                "tasks": validations, "gpu_peak_mib": peak, "within_16gib": peak <= GPU_LIMIT_MIB,
                                "model_unchanged": True, "matched_seeds_verified": True,
                                "immutable_sources_verified": True, "results_sha256": sha(run / "results.json")}
                atomic_json(run / "validation.json", verification)
                state.update(status="complete", finished_at=now(), evaluation_finished_at=now(),
                             macro_average=results["macro_average"], child_alive=False)
                save()
                (run / "exit_code").write_text("0\n")
                print(json.dumps({"status": "complete", "output": str(run), "successes": state["successes"], "episodes": 250}))
        except BaseException as error:
            stop_child(child)
            state.update(status="failed", error=repr(error), finished_at=now(), task_pid=None, child_alive=False)
            save()
            (run / "exit_code").write_text("1\n")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--n-action-steps", type=int, default=50)
    parser.add_argument("--plan", action="store_true", help="read-only input validation; no files or GPU work")
    args = parser.parse_args()
    metadata = build_metadata(args)
    if args.plan:
        print(json.dumps({"status": "PLAN_ONLY", "will_write_files": False, "will_use_gpu": False,
                          "metadata": metadata,
                          "commands": {task: task_command(Path(metadata["physical_output"]), Path(metadata["resolved_policy"]),
                                                          task, args.n_action_steps) for task in TASKS}}, indent=2))
        return
    run_evaluation(args, metadata)


if __name__ == "__main__":
    main()
