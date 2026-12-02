#!/usr/bin/env python3
"""Collect all reachable tasks while quarantining each newly failed seed.

Uses the existing six recovery sources and raw validator. A failed task does not
block other tasks, but never skips its failed seed. Only an explicit reviewed
task list can retry failures present at launch; new failures always need review.
--plan is read-only. The dataset is complete only after all ten tasks validate
exactly 50 contiguous successful seeds each.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from collect_recovery_oracles import SOURCES, validate

VLA = Path(__file__).resolve().parent
PROJECT = VLA.parent / "lightwheel_rby1_transfer"
TASKS = [f"T{i}" for i in range(1, 11)]
MIN_FREE_BYTES = 30 * 1024**3
CONTROL = {
    "task_failure": "preserve all data, quarantine that task/seed, continue other unfinished tasks",
    "new_failure": "never auto-retry; manual diagnosis and explicit --retry-tasks required on next launch",
    "retry_scope": "only reviewed failures present at launch; each permission is consumed once",
    "seed_policy": "contiguous seeds1000..1049; never skip a failed seed within its task",
    "completion": "complete only when all T1..T10 validate exactly50 successful demonstrations",
    "global_abort": "disk below30GiB, changed sources, interruption or launcher infrastructure error",
}


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def require(value, message):
    if not value:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hashes():
    return {name: sha(PROJECT / "vla_lab/scripts" / name) for name in SOURCES}


def read_journal(raw, task):
    path = raw / "oracle_attempts.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    expected = 1000
    for row in rows:
        require(row["task"] == task and type(row["saved"]) is bool, f"{task}: wrong task/saved flag in journal")
        require(row["seed"] == expected, f"{task}: failed seed skipped or duplicate success at seed {row['seed']}; expected {expected}")
        if row["saved"]:
            expected += 1
        elif row.get("frames", 0) > 0:
            require(row.get("archive") and Path(row["archive"]).is_dir(), f"{task}: captured failure archive missing")
    require(expected <= 1050, f"{task}: more than 50 successful demonstrations")
    return rows


def journal_token(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def prior_failure(task, rows, prior_state):
    info = prior_state.get("tasks", {}).get(task, {})
    if rows and not rows[-1]["saved"]:
        return "archived_failed_seed"
    if info.get("status") in {"needs_diagnosis", "quarantined", "failed", "interrupted"} or info.get("exit_code", 0):
        return "previous_task_failed_or_interrupted"
    if info.get("status") == "running":
        return "previous_running_task_requires_review"
    return None


def inventory(dataset, prior_state, retry_tasks):
    items = {}
    for task in TASKS:
        raw = dataset / task / "oracle_raw"
        try:
            rows = read_journal(raw, task)
            pending = sorted(path.name for path in raw.glob("pending-*"))
            saved = sum(row["saved"] for row in rows)
            failure = prior_failure(task, rows, prior_state)
            items[task] = {"saved": saved, "raw": str(raw), "journal_token": journal_token(rows),
                           "prior_failure": failure, "failed_seed": 1000 + saved if failure else None,
                           "pending_recordings": pending, "retry_authorized": bool(failure and task in retry_tasks and not pending),
                           "error": None}
        except Exception as error:
            items[task] = {"saved": 0, "raw": str(raw), "prior_failure": "inventory_invalid",
                           "retry_authorized": False, "error": repr(error), "pending_recordings": []}
    return items


def validate_existing(raw, task, saved, accepted_hashes):
    require(not list(raw.glob("pending-*")), f"{task}: pending recording requires manual archive/repair")
    if saved:
        return validate(raw, task, saved, accepted_hashes)
    require(not list(raw.glob("episode-*")), f"{task}: unjournaled episode directories")
    return {"episodes": 0, "frames": 0, "recovery_events": 0}


def disk_guard(dataset):
    free = shutil.disk_usage(dataset).free
    if free < MIN_FREE_BYTES:
        raise RuntimeError(f"Global disk guard: {free / 1024**3:.2f} GiB free; at least 30 GiB required")
    return free


def guard_sources(expected):
    require(source_hashes() == expected, "Source changed while collection active; global abort")


def quarantine(info, reason, saved=None):
    if info.get("progress") is not None:
        info["last_progress"] = info["progress"]
    info["progress"] = None
    info.update(status="needs_diagnosis", error=reason, quarantined_at=now(), pid=None)
    if saved is not None:
        info["saved"] = saved
    info["failed_seed"] = 1000 + info.get("saved", 0)


def collect_sequence(state, dataset, accepted_hashes, initial, update, run_task,
                     validator=validate_existing, global_guard=lambda: None):
    """CPU-testable state machine. run_task alone is responsible for simulator IO."""
    # Validate every existing saved episode before treating a task as passed.
    for task in TASKS:
        info = state["tasks"][task]
        item = initial[task]
        raw = dataset / task / "oracle_raw"
        info.update(saved=item["saved"], raw=str(raw), retry_authorized=item["retry_authorized"])
        if item.get("error") or item["pending_recordings"]:
            quarantine(info, item.get("error") or f"Pending recordings need manual review: {item['pending_recordings']}")
        else:
            try:
                info["validation"] = validator(raw, task, item["saved"], accepted_hashes)
                require(info["validation"]["episodes"] == item["saved"], f"{task}: validation count mismatch")
                if item["prior_failure"] and not item["retry_authorized"]:
                    quarantine(info, "Prior failure not authorized for retry: " + item["prior_failure"])
                elif item["saved"] == 50:
                    # Even 50 valid files cannot erase an unresolved later attempt.
                    require(not item["prior_failure"], f"{task}: unresolved failure despite 50 saved episodes")
                    info["status"] = "complete"
                else:
                    info["status"] = "pilot_passed" if item["saved"] else "queued"
            except Exception as error:
                quarantine(info, "Existing output validation failed: " + repr(error))
        update()
    for target, phase in ((1, "pilot"), (50, "collection")):
        for task in TASKS:
            info = state["tasks"][task]
            if info["status"] == "needs_diagnosis" or info["saved"] >= target:
                continue
            global_guard()
            raw = dataset / task / "oracle_raw"
            try:
                before = read_journal(raw, task)
                require(sum(row["saved"] for row in before) == info["saved"], f"{task}: journal changed unexpectedly")
                authorized = bool(info.get("retry_authorized"))
                if authorized:
                    require(journal_token(before) == initial[task]["journal_token"], f"{task}: reviewed failed attempt changed")
                elif before and not before[-1]["saved"]:
                    raise ValueError(f"{task}: new failed seed cannot be retried automatically")
            except Exception as error:
                quarantine(info, repr(error))
                update()
                continue
            # Consume authorization before launch. A failure in this launch never
            # reuses the flag during the collection pass or a later task pass.
            info["retry_authorized"] = False
            info.update(status="running", phase=phase, attempt_started_at=now(),
                        retried_prior_failure=authorized, error=None, failed_seed=None)
            state.update(status=phase, current_task=task)
            update()
            print(f"{now()} START {phase} {task} target={target} reviewed_retry={authorized}", flush=True)
            code = run_task(task, phase, target, authorized and bool(before and not before[-1]["saved"]), info)
            info.update(exit_code=code, pid=None, finished_at=now())
            global_guard()
            try:
                after = read_journal(raw, task)
                saved = sum(row["saved"] for row in after)
                info["saved"] = saved
                if code:
                    raise RuntimeError(f"Collector exited {code}; full records preserved; task quarantined")
                require(after and after[-1]["saved"], f"{task}: process exited0 with an unresolved failed seed")
                require(saved == target, f"{task}: process exited0 with {saved}/{target} successful demonstrations")
                info["validation"] = validator(raw, task, saved, accepted_hashes)
                require(info["validation"]["episodes"] == target, f"{task}: validation result count mismatch")
                info.update(status="complete" if target == 50 else "pilot_passed", progress=None,
                            validated_at=now(), failed_seed=None, error=None)
                print(f"{now()} VERIFIED {task}: {info['validation']}", flush=True)
            except Exception as error:
                quarantine(info, repr(error))
                print(f"{now()} QUARANTINED {task}: {error}; continuing other tasks", flush=True)
            update()
    state["current_task"] = None
    # A separate final validation gate prevents stale status or short pilots
    # from being mistaken for the complete 500-episode dataset.
    for task in TASKS:
        info = state["tasks"][task]
        if info["status"] != "complete":
            continue
        try:
            rows = read_journal(dataset / task / "oracle_raw", task)
            require(len([row for row in rows if row["saved"]]) == 50 and rows[-1]["saved"], f"{task}: final journal incomplete")
            info["validation"] = validator(dataset / task / "oracle_raw", task, 50, accepted_hashes)
            require(info["validation"]["episodes"] == 50, f"{task}: final validation incomplete")
        except Exception as error:
            quarantine(info, "Final validation failed: " + repr(error))
    global_guard()
    pending = {task: {"saved": info.get("saved", 0), "failed_seed": info.get("failed_seed"),
                      "reason": info.get("error") or "Incomplete task", "raw": info.get("raw")}
               for task, info in state["tasks"].items()
               if info["status"] != "complete" or info.get("validation", {}).get("episodes") != 50}
    state.update(status="needs_diagnosis" if pending else "complete", pending_tasks=pending,
                 finished_at=now(), current_task=None)
    update()
    return 1 if pending else 0


def snapshot_sources(run, hashes):
    version = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    snapshots = run / "source_versions" / version
    snapshots.mkdir(parents=True, exist_ok=True)
    for name, expected in hashes.items():
        destination = snapshots / name
        if destination.exists():
            require(sha(destination) == expected, f"Source snapshot collision: {destination}")
        else:
            shutil.copy2(PROJECT / "vla_lab/scripts" / name, destination)
            require(sha(destination) == expected, f"Source changed while copying: {name}")
    write_json(snapshots / "manifest.json", hashes)
    accepted = []
    for folder in [run / "source", *sorted((run / "source_versions").iterdir())]:
        if folder.is_dir() and all((folder / name).is_file() for name in SOURCES):
            values = {name: sha(folder / name) for name in SOURCES}
            if (folder / "manifest.json").exists():
                require(read_json(folder / "manifest.json") == values, f"Historical source snapshot changed: {folder}")
            if values not in accepted:
                accepted.append(values)
    require(hashes in accepted, "Current source snapshot missing")
    return version, snapshots, accepted


def provenance(run, dataset, hashes, retry_tasks):
    path = run / "run.json"
    value = read_json(path) if path.exists() else {
        "purpose": "T1..T10 continuous same-scene recovery demonstrations",
        "target_per_task": 50, "total_successful_demonstrations": 500,
        "training_layout_seeds": [1000, 1049], "dataset_root": str(dataset),
        "baseline_preserved": True, "noise_injection": False, "scene_resets_within_episode": 0,
        "record_failed_submotions": True, "evaluation_predicates_unchanged": True,
    }
    require(value.get("target_per_task") == 50 and Path(value["dataset_root"]).resolve() == dataset,
            "Existing run manifest target/dataset mismatch")
    launcher_hash = sha(__file__)
    snapshot = run / "launchers" / f"collect_recovery_oracles_resilient_{launcher_hash[:16]}.py"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    if snapshot.exists():
        require(sha(snapshot) == launcher_hash, "Launcher snapshot hash mismatch")
    else:
        shutil.copy2(__file__, snapshot)
    value["current_collection_control"] = CONTROL
    value.setdefault("revisions", []).append({
        "updated_at": now(), "reason": "Continue independent tasks while quarantining each unreviewed failed seed",
        "launcher_path": str(Path(__file__).resolve()), "launcher_sha256": launcher_hash,
        "launcher_snapshot": str(snapshot),
        "validator_path": str(VLA / "collect_recovery_oracles.py"),
        "validator_sha256": sha(VLA / "collect_recovery_oracles.py"),
        "control_semantics": CONTROL, "reviewed_retry_tasks": sorted(retry_tasks, key=TASKS.index),
        "source_sha256": hashes, "scene_and_success_criteria_unchanged": True,
    })
    write_json(path, value)


def stop_child(child):
    if child is not None and child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--target", type=int, default=50)
    parser.add_argument("--retry-interrupted-seed", action="store_true")
    parser.add_argument("--retry-tasks", nargs="+", choices=TASKS, default=[], help="Only previously diagnosed tasks to retry once")
    parser.add_argument("--plan", action="store_true", help="read-only inventory/plan; no files or GPU work")
    args = parser.parse_args()
    if args.target != 50:
        parser.error("This experiment requires exactly50 demonstrations/task; pilots run automatically.")
    if bool(args.retry_tasks) != args.retry_interrupted_seed:
        parser.error("Use --retry-interrupted-seed together with explicit --retry-tasks T3 ... after diagnosis.")
    run, dataset = args.run_dir.expanduser().resolve(), args.dataset_root.expanduser().resolve()
    prior_state = read_json(run / "status.json") if (run / "status.json").exists() else {}
    retry_tasks = set(args.retry_tasks)
    initial = inventory(dataset, prior_state, retry_tasks)
    for task in retry_tasks:
        require(initial[task].get("prior_failure"), f"{task}: no prior failed/interrupted task exists to authorize")
    if args.plan:
        print(json.dumps({"status": "PLAN_ONLY", "will_write_files": False, "will_use_gpu": False,
                          "run_dir": str(run), "dataset_root": str(dataset), "tasks": initial,
                          "control_semantics": CONTROL, "source_sha256": source_hashes()}, ensure_ascii=False, indent=2))
        return 0
    run.mkdir(parents=True, exist_ok=True)
    dataset.mkdir(parents=True, exist_ok=True)
    with (VLA / "runs/.oracle_sequence.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Re-read state/journals while holding the shared sequence lock.
        prior_state = read_json(run / "status.json") if (run / "status.json").exists() else {}
        initial = inventory(dataset, prior_state, retry_tasks)
        for task in retry_tasks:
            require(initial[task].get("prior_failure"), f"{task}: reviewed prior failure disappeared before lock acquisition")
        disk_guard(dataset)
        hashes = source_hashes()
        version, snapshots, accepted = snapshot_sources(run, hashes)
        if (run / "status.json").exists():
            shutil.copy2(run / "status.json", run / f"status_before_resilient_resume_{time.time_ns()}.json")
        provenance(run, dataset, hashes, retry_tasks)
        state = {"status": "starting", "started_at": prior_state.get("started_at", now()), "resumed_at": now(),
                 "pid": os.getpid(), "launcher": str(Path(__file__).resolve()), "dataset_root": str(dataset),
                 "target_per_task": 50, "target_total": 500, "seed_start": 1000, "source_sha256": hashes,
                 "source_version": version, "source_snapshots": str(snapshots), "control_semantics": CONTROL,
                 "tasks": {task: {"status": "queued", "saved": 0} for task in TASKS}}
        child = None

        def update():
            state["updated_at"] = now()
            state["saved_total"] = sum(info.get("saved", 0) for info in state["tasks"].values())
            state["validated_saved_total"] = sum(info.get("validation", {}).get("episodes", 0) for info in state["tasks"].values())
            write_json(run / "status.json", state)

        def interrupt(signum, _frame):
            raise KeyboardInterrupt(f"signal {signum}")

        signal.signal(signal.SIGTERM, interrupt)
        signal.signal(signal.SIGINT, interrupt)

        def global_guard():
            state["free_disk_gib"] = disk_guard(dataset) / 1024**3
            guard_sources(hashes)

        def run_task(task, phase, target, retry, info):
            nonlocal child
            command = ["/bin/bash", "--noprofile", "--norc", "-c",
                       'source "$1" && exec ./vla_lab/collect_oracle_recovery.sh --task "$2" --num-demos "$3" '
                       '--seed-start 1000 --output "$4" "${@:5}"',
                       "recovery-resilient", str(VLA / "activate.sh"), task, str(target), str(dataset / task / "oracle")]
            if retry:
                command.append("--retry-interrupted-seed")
            logpath = run / f"{task}_{phase}.log"
            info.update(log=str(logpath), command=command)
            with logpath.open("ab", buffering=0) as log:
                child = subprocess.Popen(command, cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                info["pid"] = child.pid
                update()
                while child.poll() is None:
                    global_guard()
                    progress = dataset / task / "oracle_raw/progress.json"
                    if progress.exists():
                        value = read_json(progress)
                        # Ignore the preceding collector's stale progress until
                        # the newly launched PID has written its first update.
                        if value.get("pid") == child.pid:
                            info.update(progress=value, saved=value["saved"])
                    update()
                    time.sleep(10)
                code = child.returncode
                child = None
            return code

        update()
        try:
            code = collect_sequence(state, dataset, accepted, initial, update, run_task, global_guard=global_guard)
            (run / "resilient_exit_code").write_text(str(code) + "\n")
            return code
        except BaseException as error:
            stop_child(child)
            task = state.get("current_task")
            if task:
                try:
                    rows = read_journal(dataset / task / "oracle_raw", task)
                    state["tasks"][task]["saved"] = sum(row["saved"] for row in rows)
                except Exception as journal_error:
                    state["tasks"][task]["journal_error"] = repr(journal_error)
                quarantine(state["tasks"][task], "Global interruption: " + repr(error))
            state.update(status="needs_diagnosis", error=repr(error), global_abort=True, current_task=None, finished_at=now())
            state["pending_tasks"] = {name: {"saved": info.get("saved", 0), "reason": info.get("error") or "Global abort before completion"}
                                      for name, info in state["tasks"].items() if info.get("status") != "complete"}
            update()
            (run / "resilient_exit_code").write_text("1\n")
            raise


if __name__ == "__main__":
    sys.exit(main())
