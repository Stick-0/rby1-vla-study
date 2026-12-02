#!/usr/bin/env python3
"""Evaluate the new failure/recovery mix on untouched seeds200000..200024.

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
SEEDS = list(range(200000, 200025))
GPU_LIMIT_MIB = 16 * 1024
DEFAULT_BASELINE = ROOT / "vla/runs/eval_smolvla_t1_t10"
DEFAULT_RUN = ROOT / "vla/runs/eval_smolvla_failure_recovery_action50_n25_20261129"
DEFAULT_POLICY = ROOT / "vla/runs/smolvla_failure_recovery_t1_t10_20261129/checkpoints/last/pretrained_model"
DEFAULT_COLLECTION = ROOT / "vla/runs/failure_recovery_20261128/t7_supplement_20261129/final_collection_validation.json"
DEFAULT_TRAINING = ROOT / "vla/runs/train_smolvla_failure_recovery_20261129/validation.json"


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
        "vla/activate.sh", "vla/evaluate_failure_recovery_policy.py",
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


def reject_cancelled(path):
    for parent in (Path(path), *Path(path).parents):
        require(not (parent / "CANCELLED_BY_USER").exists(), f"Cancelled experiment: {parent}")


def validate_receipts(args, policy, model_sha):
    """Inspect immutable CPU validation receipts; never repeat collection/GPU work."""
    collection_path = args.collection_validation.expanduser().resolve(strict=True)
    training_path = args.training_validation.expanduser().resolve(strict=True)
    collection, training = read_json(collection_path), read_json(training_path)
    require(collection.get("status") == "PASS" and collection.get("episodes") == 500,
            "Collection must have a strict PASS receipt for all500 episodes.")
    require(collection.get("tasks") == TASKS and len(collection.get("results", [])) == 10,
            "Collection receipt must cover T1..T10.")
    training_seeds, model_layers = set(), {}
    for task, result in zip(TASKS, collection["results"]):
        rows = result.get("episodes", [])
        require(result.get("task") == task and result.get("status") == "PASS"
                and result.get("origins") == {"baseline": 25, "induced_recovery": 25}
                and len(rows) == 50, f"Incomplete collection receipt: {task}")
        for origin in ("baseline", "induced_recovery"):
            require(sum(row.get("mix_origin") == origin for row in rows) == 25,
                    f"Wrong collection origin count: {task}/{origin}")
        for row in rows:
            require(row.get("status") == "PASS" and row.get("task") == task, "Failed collection episode receipt")
            seed = row.get("training_seed") if row["mix_origin"] == "induced_recovery" else row.get("seed")
            require(isinstance(seed, int) and 0 <= seed < 10000, "Invalid training seed in collection receipt")
            training_seeds.add(seed)
            evidence = row.get("policy_arm_prefix_validation", {}).get("model_evidence", {})
            for name, expected in evidence.get("composed_usd_layer_sha256", {}).items():
                require(name not in model_layers or model_layers[name] == expected, "Inconsistent model asset receipts")
                model_layers[name] = expected
    require(not training_seeds.intersection(SEEDS), "Evaluation seeds overlap training layouts.")
    catalog_path = Path(collection["run_dir"]) / "catalog.json"
    require(sha(catalog_path) == collection["catalog_sha256"], "Collection catalog changed.")
    catalog = read_json(catalog_path)
    source_seeds = {case["source_seed"] for case in catalog["cases"]}
    require(source_seeds and all(100000 <= seed < 100050 for seed in source_seeds),
            "Unexpected curriculum source seed family; review heldout split.")
    require(not source_seeds.intersection(SEEDS), "Evaluation seeds overlap failure curriculum sources.")
    require(training.get("status") == "PASS" and training.get("step") == 25000,
            "Training requires PASS at exactly25000 steps.")
    require(Path(training.get("policy_path", "")).resolve() == policy
            and Path(training.get("checkpoint", "")).resolve() == policy.parent,
            "Training receipt does not identify this resolved checkpoint.")
    require(training.get("model_sha256") == model_sha, "Training receipt model SHA mismatch.")
    configuration = training.get("configuration", {})
    require(configuration.get("status") == "PASS" and configuration.get("chunk_size") == 50
            and configuration.get("n_action_steps") == 50, "Training action configuration is not50/50.")
    require(training.get("source_unchanged") is True and training.get("normalization_matches_dataset") is True,
            "Training provenance/normalization validation failed.")
    require(training.get("data_split") == {"baseline": 250, "recovery": 250, "episodes": 500, "tasks": 10},
            "Training receipt must identify the new250+250 mix.")
    dataset = Path(training["dataset_root"]).expanduser().resolve(strict=True)
    manifest = Path(training["dataset_manifest"]["path"]).expanduser().resolve(strict=True)
    require(sha(dataset / "meta/info.json") == training["dataset_info_sha256"], "Training dataset info changed.")
    require(sha(manifest) == training["dataset_manifest"]["sha256"], "Training dataset manifest changed.")
    for path in (collection_path.parent, training_path.parent, dataset):
        reject_cancelled(path)
    receipt_files = [collection_path, training_path, catalog_path, manifest, dataset / "meta/info.json"]
    return {
        "collection_validation": str(collection_path), "training_validation": str(training_path),
        "receipt_file_sha256": {str(path): sha(path) for path in receipt_files},
        "training_dataset_root": str(dataset), "training_data_split": training["data_split"],
        "training_layout_seeds": sorted(training_seeds), "curriculum_source_seeds": sorted(source_seeds),
        "heldout_seed_disjoint": True,
    }, model_layers


def build_metadata(args):
    policy = args.policy.expanduser().resolve(strict=True)
    run = args.run_dir.expanduser().resolve()
    baseline = args.baseline.expanduser().resolve(strict=True)
    require(args.episodes == 25, "This experiment requires exactly25 episodes/task.")
    require(args.seed_start == 200000, "Fresh heldout seed_start must be200000.")
    require(args.n_action_steps == 50, "Execute exactly50 actions per prediction chunk.")
    require(args.min_free_gib >= 2, "Reserve at least2 GiB for evaluation outputs.")
    require(run != baseline and not policy.is_relative_to(run), "Evaluation output must be separate from policy/baseline.")
    reject_cancelled(run)
    reject_cancelled(policy)
    config = read_json(policy / "config.json")
    require(config.get("type") == "smolvla", "Expected a SmolVLA policy.")
    require(config.get("chunk_size") == 50, "The prediction chunk_size must remain 50.")
    require(config.get("n_action_steps") == 50, "Checkpoint n_action_steps must be50.")
    require(config.get("output_features", {}).get("action", {}).get("shape") == [16], "Expected 16D actions.")
    require((policy / "model.safetensors").is_file(), "Missing model.safetensors.")
    require(policy.parent.name.isdigit(), "Policy must resolve to a numbered checkpoint directory.")
    checkpoint_step = int(policy.parent.name)
    require(checkpoint_step == 25000, "Evaluate only the verified25000-step final checkpoint.")
    horizons = read_json(PROJECT / "vla_lab/eval_horizons.json")
    baseline_hashes = {}
    for task in TASKS:
        rows = read_json(baseline / task / "episodes.json")
        summary = read_json(baseline / task / "summary.json")
        require([row["seed"] for row in rows[:25]] == list(range(100000, 100025)),
                f"{task}: unexpected historical reference seed family.")
        require(summary["task"] == task and summary["horizon_steps"] == horizons[task],
                f"{task}: baseline horizon/task mismatch.")
        require(all(row["task"] == task for row in rows[:25]), f"{task}: wrong baseline task.")
        for name in ("episodes.json", "summary.json"):
            baseline_hashes[f"{task}/{name}"] = sha(baseline / task / name)
    files = sorted(path for path in policy.iterdir() if path.is_file())
    policy_hashes = {path.name: sha(path) for path in files}
    receipts, model_layers = validate_receipts(args, policy, policy_hashes["model.safetensors"])
    sources = {str(path.relative_to(ROOT)): sha(path) for path in source_paths()}
    require(model_layers, "Collection receipt has no robot model asset provenance.")
    for name, expected in model_layers.items():
        path = Path(name).resolve(strict=True)
        require(path.is_relative_to(ROOT) and sha(path) == expected, f"Robot model asset changed: {path}")
        sources[str(path.relative_to(ROOT))] = expected
    return {
        "schema_version": 2, "created_at": now(), "checkpoint_step": checkpoint_step,
        "experiment": "failure_recovery_250plus250_fresh_holdout", **receipts,
        "resolved_policy": str(policy), "policy_path": str(policy),
        "model_sha256": policy_hashes["model.safetensors"], "policy_file_sha256": policy_hashes,
        "chunk_size": 50, "n_action_steps": args.n_action_steps, "episodes_per_task": 25,
        "tasks": TASKS, "seeds": SEEDS, "seed_start": SEEDS[0], "seed_end": SEEDS[-1],
        "horizons": {task: horizons[task] for task in TASKS},
        "baseline_root": str(baseline), "baseline": str(baseline),
        "baseline_file_sha256": baseline_hashes, "physical_output": str(run),
        "baseline_relation": "historical_reference_only_unpaired_different_seeds",
        "diagnostic_schema": "success-snapshot-v1", "immutable_source_sha256": sources,
        "gpu_limit_mib": GPU_LIMIT_MIB, "video": "first success and first failure per task",
        "comparison": "fresh seeds200000..200024; historical100000 seeds informed curriculum, not a paired holdout comparison",
        "min_free_gib": args.min_free_gib,
        "diagnostics": "cached success snapshot each existing tick; terminal refresh only; no extra physics ticks",
        "scope": "evaluation_and_strict_validation_only; no HTML stage",
    }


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
        atomic_json(source / "eval_seeds" / f"{task}.json",
                    {"task": task, "seeds": SEEDS, "purpose": "fresh heldout; disjoint from curriculum sources and training layouts"})
    receipts = source / "receipts"
    receipts.mkdir()
    for index, name in enumerate(metadata["receipt_file_sha256"]):
        shutil.copy2(name, receipts / f"{index:02d}_{Path(name).name}")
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
                 "output_directory": str(run), "target_episodes": 250, "evaluated": 0, "successes": 0,
                 "n_action_steps": metadata["n_action_steps"], "chunk_size": 50, "episodes_per_task": 25,
                 "seed_start": SEEDS[0], "seed_end": SEEDS[-1], "heldout_seed_disjoint": True,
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
                require(sum(row["episodes"] for row in results["tasks"]) == 250, "Incomplete final episode count.")
                require(math.isclose(results["macro_average"], state["successes"] / 250, abs_tol=1e-12), "Aggregate rate mismatch.")
                validations.sort(key=lambda item: TASKS.index(item["task"]))
                verification = {"status": "PASS", "verified_at": now(), "episodes": 250,
                                "successes": state["successes"], "macro_average": results["macro_average"],
                                "tasks": validations, "gpu_peak_mib": peak, "within_16gib": peak <= GPU_LIMIT_MIB,
                                "model_unchanged": True, "model_sha256": metadata["model_sha256"],
                                "resolved_policy": metadata["resolved_policy"], "checkpoint_step": 25000,
                                "chunk_size": 50, "n_action_steps": 50, "episodes_per_task": 25,
                                "seeds": SEEDS, "fixed_seed_set_verified": True, "heldout_seed_disjoint": True,
                                "historical_reference_paired": False,
                                "receipt_file_sha256": metadata["receipt_file_sha256"],
                                "immutable_sources_verified": True, "results_sha256": sha(run / "results.json")}
                atomic_json(run / "validation.json", verification)
                state.update(status="complete", finished_at=now(), evaluation_finished_at=now(),
                             macro_average=results["macro_average"], child_alive=False)
                save()
                (run / "exit_code").write_text("0\n")
                print(json.dumps({"status": "complete", "output": str(run), "successes": state["successes"], "episodes": 250}))
        except BaseException as error:
            stop_child(child, known)
            state.update(status="failed", error=repr(error), finished_at=now(), task_pid=None, child_alive=False)
            save()
            (run / "exit_code").write_text("1\n")
            raise


def self_test():
    """Use a dummy checkpoint and synthetic receipts/artifacts, without GPU APIs."""
    import tempfile
    from types import SimpleNamespace
    import numpy as np

    global ROOT, PROJECT, source_paths, find_running_evaluators, gpu_sample, task_command
    originals = (ROOT, PROJECT, source_paths, find_running_evaluators, gpu_sample, task_command)
    checks = []

    def rejected(call, label):
        try:
            call()
        except (ValueError, AssertionError):
            checks.append(label)
        else:
            raise AssertionError("Expected rejection: " + label)

    def put(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path, value)

    try:
        with tempfile.TemporaryDirectory(prefix="vla-fresh-eval-cpu-") as temporary:
            ROOT = Path(temporary)
            PROJECT = ROOT / "lightwheel_rby1_transfer"
            dummy_source = ROOT / "vla/evaluate_failure_recovery_policy.py"
            dummy_source.parent.mkdir(parents=True)
            dummy_source.write_text("# synthetic source\n")
            source_paths = lambda: [dummy_source]
            for name in ("eval_smolvla_instrumented.py", "eval_diagnostics.py", "eval_summary.py"):
                path = PROJECT / "vla_lab/scripts" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("# CPU test placeholder, never executed\n")
            put(PROJECT / "vla_lab/eval_horizons.json", {task: 104 for task in TASKS})
            policy = ROOT / "model/checkpoints/025000/pretrained_model"
            config = {"type": "smolvla", "chunk_size": 50, "n_action_steps": 50,
                      "output_features": {"action": {"shape": [16]}}}
            put(policy / "config.json", config)
            (policy / "model.safetensors").write_bytes(b"dummy checkpoint; must never load on GPU")
            (policy.parent.parent / "last").symlink_to(policy.parent, target_is_directory=True)
            model_layer = ROOT / "robot.usd"
            model_layer.write_text("# synthetic robot asset\n")
            baseline = ROOT / "historical"
            for task in TASKS:
                put(baseline / task / "episodes.json", [{"task": task, "seed": seed} for seed in range(100000, 100025)])
                put(baseline / task / "summary.json", {"task": task, "horizon_steps": 104})
            collection_run = ROOT / "collection"
            catalog_path = collection_run / "catalog.json"
            put(catalog_path, {"cases": [{"source_seed": 100008}]})
            collection = {"status": "PASS", "episodes": 500, "tasks": TASKS,
                          "run_dir": str(collection_run), "catalog_sha256": sha(catalog_path), "results": []}
            for task in TASKS:
                rows = [{"task": task, "status": "PASS", "mix_origin": "baseline", "seed": seed}
                        for seed in range(25)]
                rows += [{"task": task, "status": "PASS", "mix_origin": "induced_recovery", "training_seed": seed,
                          "policy_arm_prefix_validation": {"model_evidence": {"composed_usd_layer_sha256":
                                                                               {str(model_layer): sha(model_layer)}}}}
                         for seed in range(2000, 2025)]
                collection["results"].append({"task": task, "status": "PASS", "episodes": rows,
                                              "origins": {"baseline": 25, "induced_recovery": 25}})
            collection_path = collection_run / "validation.json"
            put(collection_path, collection)
            dataset = ROOT / "merged"
            put(dataset / "meta/info.json", {"total_episodes": 500})
            manifest = dataset / "output_manifest.json"
            put(manifest, {"status": "PASS", "episodes": 500})
            training = {"status": "PASS", "step": 25000, "policy_path": str(policy), "checkpoint": str(policy.parent),
                        "model_sha256": sha(policy / "model.safetensors"), "configuration": {"status": "PASS", "chunk_size": 50, "n_action_steps": 50},
                        "source_unchanged": True, "normalization_matches_dataset": True,
                        "data_split": {"baseline": 250, "recovery": 250, "episodes": 500, "tasks": 10},
                        "dataset_root": str(dataset), "dataset_info_sha256": sha(dataset / "meta/info.json"),
                        "dataset_manifest": {"path": str(manifest), "sha256": sha(manifest)}}
            training_path = ROOT / "train/validation.json"
            put(training_path, training)
            args = SimpleNamespace(policy=policy.parent.parent / "last/pretrained_model", run_dir=ROOT / "eval",
                                   baseline=baseline, collection_validation=collection_path, training_validation=training_path,
                                   seed_start=200000, episodes=25, n_action_steps=50, min_free_gib=2)
            metadata = build_metadata(args)
            assert not args.run_dir.exists() and metadata["resolved_policy"] == str(policy)
            assert metadata["seeds"] == list(range(200000, 200025)) and metadata["heldout_seed_disjoint"]
            assert metadata["baseline_relation"] == "historical_reference_only_unpaired_different_seeds"
            checks.append("read-only planning with stub checkpoint and unpaired historical reference")
            if DEFAULT_COLLECTION.is_file():
                args.collection_validation = DEFAULT_COLLECTION
                real_receipts, real_layers = validate_receipts(args, policy, sha(policy / "model.safetensors"))
                assert real_receipts["heldout_seed_disjoint"] and real_layers
                assert 2270 in real_receipts["training_layout_seeds"]
                checks.append("actual finalized500 collection receipt/schema and catalog accepted with stub training checkpoint")
                args.collection_validation = collection_path
            for field, value, label in [("seed_start", 100000, "old curriculum seeds rejected"),
                                        ("n_action_steps", 10, "action10 rejected"), ("episodes", 24, "partial quota rejected")]:
                old = getattr(args, field)
                setattr(args, field, value)
                rejected(lambda: build_metadata(args), label)
                setattr(args, field, old)
            original_model = (policy / "model.safetensors").read_bytes()
            (policy / "model.safetensors").write_bytes(b"wrong model")
            rejected(lambda: build_metadata(args), "training model SHA mismatch rejected")
            (policy / "model.safetensors").write_bytes(original_model)
            training["step"] = 20000
            put(training_path, training)
            rejected(lambda: build_metadata(args), "unfinished training rejected")
            training["step"] = 25000
            put(training_path, training)
            collection["results"][-1]["episodes"].pop()
            put(collection_path, collection)
            rejected(lambda: build_metadata(args), "499-episode receipt rejected")
            collection["results"][-1]["episodes"].append({"task": "T10", "status": "PASS", "mix_origin": "induced_recovery", "training_seed": 2024})
            put(collection_path, collection)
            put(catalog_path, {"cases": [{"source_seed": 200000}]})
            collection["catalog_sha256"] = sha(catalog_path)
            put(collection_path, collection)
            rejected(lambda: build_metadata(args), "curriculum source holdout overlap rejected")
            put(catalog_path, {"cases": [{"source_seed": 100008}]})
            collection["catalog_sha256"] = sha(catalog_path)
            put(collection_path, collection)
            (ROOT / "CANCELLED_BY_USER").touch()
            rejected(lambda: build_metadata(args), "cancelled ancestor rejected")
            (ROOT / "CANCELLED_BY_USER").unlink()
            metadata = build_metadata(args)
            args.run_dir.mkdir()
            freeze_sources(args.run_dir, metadata)
            verify_snapshot(args.run_dir)
            for task in TASKS:
                assert read_json(args.run_dir / "source/eval_seeds" / f"{task}.json")["seeds"] == SEEDS
            checks.append("ten immutable fresh seed files generated; original seeds untouched")
            frozen_seed = args.run_dir / "source/eval_seeds/T1.json"
            saved_seed = frozen_seed.read_bytes()
            frozen_seed.write_text('{"seeds":[100000]}')
            rejected(lambda: verify_snapshot(args.run_dir), "frozen seed tamper rejected")
            frozen_seed.write_bytes(saved_seed)
            saved_info = (dataset / "meta/info.json").read_bytes()
            put(dataset / "meta/info.json", {"total_episodes": 499})
            rejected(lambda: verify_hashes(metadata), "dataset receipt tamper rejected")
            (dataset / "meta/info.json").write_bytes(saved_info)
            verify_hashes(metadata, baseline=True)
            folder = args.run_dir / "T1"
            folder.mkdir()
            rows = []
            for i, seed in enumerate(SEEDS):
                success = i % 2 == 0
                n = 101 if success else 104
                steps = n + int(success)
                diagnostics = [{"task": "T1", "schema_version": 1, "control_step": j + 1, "raw_predicate": False}
                               for j in range(steps)]
                terminal = {"phase": "post_update_terminal_success" if success else "post_action_refresh_only", "success_original": success}
                data = {"actions": np.zeros((n, 16), dtype=np.float32), "success": success,
                        "trace": np.array(["{}"] * n), "diagnostics": np.array([json.dumps(d) for d in diagnostics]),
                        "terminal_diagnostics": json.dumps(terminal), "diagnostic_metadata": "{}",
                        "action_replan": np.arange(n) % 50 == 0, "select_action_wall_ms": np.zeros(n)}
                np.savez_compressed(folder / f"episode_seed{seed}.npz", **data)
                rows.append({"task": "T1", "seed": seed, "success": success, "steps": steps,
                             "chunk_size": 50, "n_action_steps": 50, "action_count": n,
                             "inference_count": 3, "raw_predicate_true_frames": 0})
            summary = {"task": "T1", "policy_path": str(policy), "episodes": 25, "successes": 13,
                       "n_action_steps": 50, "chunk_size": 50, "horizon_steps": 104, "seeds": [200000, 200024],
                       "inference_count": 75, "videos": {"success": "success.mp4", "failure": "failure.mp4"}}
            for name in summary["videos"].values():
                (folder / name).write_bytes(b"synthetic nonempty video fixture")
            put(folder / "summary.json", summary)
            put(folder / "episodes.json", rows)
            checked = validate_task(args.run_dir, "T1", metadata)
            assert checked["status"] == "PASS" and checked["action_interval_verified"] == 50
            checks.append("25 episodes validate actual replanning every50 actions and terminal counts")
            artifact = folder / "episode_seed200000.npz"
            before = artifact.read_bytes()
            with np.load(artifact, allow_pickle=False) as archive:
                data = {name: archive[name] for name in archive.files}
            data["action_replan"][25] = True
            np.savez_compressed(artifact, **data)
            rejected(lambda: validate_task(args.run_dir, "T1", metadata), "wrong actual replanning rejected")
            artifact.write_bytes(before)
            rows[0]["seed"] = 100000
            put(folder / "episodes.json", rows)
            rejected(lambda: validate_task(args.run_dir, "T1", metadata), "wrong recorded evaluation seed rejected")
            rows[0]["seed"] = 200000
            put(folder / "episodes.json", rows[:-1])
            rejected(lambda: validate_task(args.run_dir, "T1", metadata), "incomplete outputs rejected")
            put(folder / "episodes.json", rows)
            put(args.run_dir / "run.json", metadata)
            partial = args.run_dir / "T2"
            partial.mkdir()
            (partial / "partial.bin").write_bytes(b"must remain intact")
            find_running_evaluators = lambda: []
            def no_gpu():
                raise AssertionError("CPU test must not access GPU")
            gpu_sample = no_gpu
            rejected(lambda: run_evaluation(args, metadata), "partial task aborts before any GPU work")
            assert (partial / "partial.bin").read_bytes() == b"must remain intact" and artifact.read_bytes() == before
            state = read_json(args.run_dir / "status.json")
            assert state["status"] == "failed" and state["tasks"]["T1"]["status"] == "complete"
            checks.append("only verified complete task resumes; partial files preserved")
            cpu = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
            known = group_members(cpu.pid)
            try:
                assert known
                wrong = {pid: {**identity, "start_ticks": identity["start_ticks"] + 1} for pid, identity in known.items()}
                rejected(lambda: stop_child(cpu, wrong), "mismatched child start-time refuses cleanup")
                assert cpu.poll() is None
            finally:
                stop_child(cpu, known)
            assert cpu.poll() is not None and not group_members(cpu.pid)
            checks.append("owned CPU child session terminated and reaped")
            args.run_dir = ROOT / "race_eval"
            metadata = build_metadata(args)
            gpu_sample = lambda: (0, [])
            task_command = lambda *_: [sys.executable, "-c", "import time; time.sleep(60)"]
            original_popen = subprocess.Popen
            cpu_children = []
            def signal_during_popen(*positional, **keywords):
                spawned = original_popen(*positional, **keywords)
                cpu_children.append(spawned)
                os.kill(os.getpid(), signal.SIGTERM)
                return spawned
            subprocess.Popen = signal_during_popen
            try:
                try:
                    run_evaluation(args, metadata)
                except KeyboardInterrupt:
                    pass
                else:
                    raise AssertionError("Signal during Popen must interrupt evaluation")
            finally:
                subprocess.Popen = original_popen
            assert len(cpu_children) == 1 and cpu_children[0].poll() is not None
            assert not group_members(cpu_children[0].pid)
            checks.append("termination during Popen deferred until identity recorded; no orphan child")
        print(json.dumps({"status": "PASS", "checks": checks, "gpu_launched": False, "real_data_modified": False}))
    finally:
        ROOT, PROJECT, source_paths, find_running_evaluators, gpu_sample, task_command = originals


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--collection-validation", type=Path, default=DEFAULT_COLLECTION)
    parser.add_argument("--training-validation", type=Path, default=DEFAULT_TRAINING)
    parser.add_argument("--seed-start", type=int, default=200000)
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--n-action-steps", type=int, default=50)
    parser.add_argument("--min-free-gib", type=float, default=2.0)
    parser.add_argument("--plan", action="store_true", help="read-only input validation; no files or GPU work")
    parser.add_argument("--self-test", action="store_true", help="synthetic CPU tests in a temporary directory; no GPU work")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    metadata = build_metadata(args)
    if args.plan:
        print(json.dumps({"status": "PLAN_ONLY", "will_write_files": False, "will_use_gpu": False,
                          "free_disk_gib": disk_guard(Path(metadata["physical_output"]), metadata["min_free_gib"]),
                          "metadata": metadata,
                          "commands": {task: task_command(Path(metadata["physical_output"]), Path(metadata["resolved_policy"]),
                                                          task, args.n_action_steps) for task in TASKS}}, indent=2))
        return
    run_evaluation(args, metadata)


if __name__ == "__main__":
    main()
