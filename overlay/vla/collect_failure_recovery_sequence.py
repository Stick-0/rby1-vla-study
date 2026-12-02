#!/usr/bin/env python3
"""Sequential GPU collection for the NEW logged-failure + expert-suffix mix.

Baseline preparation is separate. This launcher never resumes the cancelled
natural-retry experiment. A current run can resume only with explicit --resume.
One failed task is retained for diagnosis while other selected tasks continue.
--plan and --self-test run on CPU and never start a simulator.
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
import tempfile
import time

VLA = Path(__file__).resolve().parent
PROJECT = VLA.parent / "lightwheel_rby1_transfer"
TASKS = [f"T{i}" for i in range(1, 11)]
PROTOCOL = "logged_actions_on_new_training_layout_then_expert_v1"
OLD_NAMES = {"recovery_oracle_20261127", "recovery_pipeline_20261127", "vla_lab_recovery_20261127"}


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def require_new_path(path):
    path = Path(path).resolve()
    require(not (set(path.parts) & OLD_NAMES), f"Cancelled experiment path is forbidden: {path}")
    require(not any((parent / "CANCELLED_BY_USER").exists() for parent in (path, *path.parents)),
            f"Cancelled path is forbidden: {path}")


def source_paths():
    return [Path(__file__), VLA / "activate.sh", PROJECT / "run_python.sh",
            VLA / "failure_recovery_io.py", VLA / "failure_replay_window.py", VLA / "build_failure_catalog_pickplace.py",
            VLA / "build_failure_catalog_articulated.py"] + [PROJECT / "vla_lab/scripts" / name for name in (
                "collect_failure_recovery.py", "oracle_recovery.py", "oracle_recovery_pickplace.py",
                "oracle_recovery_articulated.py", "oracle.py", "sim_env.py", "recovery_recorder.py")]


def hashes():
    return {str(path): sha(path) for path in source_paths()}


def command_for(args, task):
    # Positional shell parameters keep user paths out of shell interpolation.
    return ["/bin/bash", "--noprofile", "--norc", "-c",
            'source "$1" && shift && exec ./run_python.sh vla_lab/scripts/collect_failure_recovery.py "$@"',
            "failure-recovery-sequence", str(VLA / "activate.sh"), "--task", task,
            "--catalog", str(args.catalog), "--output", str(args.dataset_root / task / "oracle"),
            "--target-recovery", str(args.target_recovery), "--max-candidates", str(args.max_candidates),
            "--seed-start", str(args.seed_start), "--max-seconds", str(args.max_seconds),
            "--max-skill-attempts", str(args.max_skill_attempts), "--min-free-gib", str(args.min_free_gib)]


def inspect_task(dataset, task):
    root = dataset / task
    raw = root / "oracle_raw"
    require(raw.is_dir(), f"{task}: prepare baseline25 first: {raw}")
    for folder in (raw, root / "failure_audit_raw"):
        require(not list(folder.glob("pending-*")), f"{task}: incomplete pending recording requires diagnosis: {folder}")
    episodes = sorted(raw.glob("episode-*"))
    origins = {"baseline": [], "induced_recovery": []}
    for episode in episodes:
        m = read(episode / "episode.json")
        require(m.get("task") == task and m.get("mix_origin") in origins, f"{task}: invalid origin/task: {episode}")
        require(m.get("success_original") is True and m.get("success") is True and m.get("status") == "saved",
                f"{task}: non-success in exportable raw data: {episode}")
        origins[m["mix_origin"]].append(episode)
    require(len(origins["baseline"]) == 25, f"{task}: expected baseline25, got {len(origins['baseline'])}")
    for episode in origins["baseline"]:
        require((episode / "baseline_provenance.json").is_file(), f"{task}: missing preserved-baseline provenance")
    journal = root / "failure_recovery_attempts.jsonl"
    rows = [json.loads(x) for x in journal.read_text().splitlines() if x.strip()] if journal.exists() else []
    require(all(r.get("task") == task and type(r.get("saved")) is bool for r in rows), f"{task}: journal schema")
    require(len(origins["induced_recovery"]) == sum(r["saved"] for r in rows), f"{task}: journal/raw count mismatch")
    return origins, rows


def prepare_existing_task(args, task, catalog_sha, reconcile=None, validator=None):
    """Reconcile committed suffixes under the collector lock, then inspect.

    A fully validated exact quota is complete without starting Isaac Sim. A
    pilot's target1 summary never substitutes for the bulk target25 validation.
    Pending recordings and invalid exact-quota outputs need diagnosis rather
    than launching a no-op GPU process to overwrite their summaries.
    """
    raw = args.dataset_root / task / "oracle_raw"
    require(raw.is_dir(), f"{task}: prepare baseline25 first")
    sys.path[:0] = [str(PROJECT / "scripts"), str(PROJECT / "vla_lab/scripts")]
    if reconcile is None:
        from failure_recovery_io import reconcile_committed_suffixes
        reconcile = reconcile_committed_suffixes
    validator = validator or validate_task
    with (raw / ".collection.lock").open("a") as task_lock:
        fcntl.flock(task_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for folder in (raw, raw.parent / "failure_audit_raw"):
            require(not list(folder.glob("pending-*")), f"{task}: pending recording requires diagnosis: {folder}")
        journal = raw.parent / "failure_recovery_attempts.jsonl"
        rows = [json.loads(x) for x in journal.read_text().splitlines() if x.strip()] if journal.exists() else []
        require(all(r.get("task") == task and type(r.get("saved")) is bool for r in rows), f"{task}: invalid journal")
        require([r["training_seed"] for r in rows] == list(range(args.seed_start, args.seed_start + len(rows))),
                f"{task}: candidate history skips/duplicates seeds")
        before = len(rows)
        reconcile(raw, journal, rows, args.seed_start)
        origins, rows = inspect_task(args.dataset_root, task)
        saved = len(origins["induced_recovery"])
        require(saved <= args.target_recovery, f"{task}: more saved corrections than target")
        require(len(rows) <= args.max_candidates, f"{task}: prior candidate count exceeds this run's budget")
        info = {"status": "queued", "preflight_blocked": False, "baseline": 25, "recovery_saved": saved,
                "candidates": len(rows), "reconciled_commits": len(rows) - before}
        if saved == args.target_recovery:
            checked = validator(args, task, catalog_sha)
            require(checked.get("status") == "PASS" and checked.get("baseline") == 25
                    and checked.get("recovery") == args.target_recovery
                    and checked.get("episodes") == 25 + args.target_recovery,
                    f"{task}: exact-target validator did not return PASS")
            info.update(status="complete", validation=checked, skipped_gpu_existing_exact_target=True,
                        validation_performed_this_launch=True, finished_at=now())
        return info


def validate_handoff_window(case, handoff, trace, provenance):
    """Rebuild source eligibility at the actual handoff; support legacy exact N."""
    import numpy as np
    require(type(handoff.get("frame")) is int, "Handoff frame must be an integer")
    frame = handoff["frame"]
    require(frame == len(trace) - 1 == provenance["expert_handoff_frame"], "Handoff/history/provenance frame mismatch")
    require(handoff.get("raw_predicate") is False and handoff.get("success_latch_active") is False,
            "Handoff must be before original task success/latch")
    require(sha(case["source_path"]) == case["source_sha256"], "Replay source changed")
    with np.load(case["source_path"], allow_pickle=False) as recording:
        require(not bool(recording["success"].item()), "Replay source is not a failed episode")
        if "replay_window" not in handoff:
            from failure_recovery_io import evaluate
            require(frame == case["prefix_frames"], "Legacy handoff must equal original catalog cut")
            source_trace = [json.loads(str(x)) for x in recording["trace"][:frame + 1]]
            require(len(source_trace) == frame + 1 and evaluate(case, source_trace)["passed"], "Legacy source gate failed")
            return "legacy_exact_cut"
        from failure_replay_window import source_window
        window = source_window(case, recording, margin=45)
        require(frame in window["eligible_states"], "Actual handoff is not in the bounded eligible source window")
        expected = {key: value for key, value in window.items() if key != "eligible_states"}
        expected.update(selected_frame=frame, **window["eligible_states"][frame])
        require(handoff["replay_window"] == expected, "Recorded replay window differs from regenerated source evidence")
        return "bounded_source_window"


def validate_task(args, task, expected_catalog_sha):
    sys.path[:0] = [str(PROJECT / "scripts"), str(PROJECT / "vla_lab/scripts")]
    from failure_recovery_io import validate_raw, evaluate
    origins, rows = inspect_task(args.dataset_root, task)
    require(len(origins["induced_recovery"]) == args.target_recovery, f"{task}: recovery quota incomplete")
    require([r["training_seed"] for r in rows] == list(range(args.seed_start, args.seed_start + len(rows))),
            f"{task}: candidate seeds were skipped/duplicated")
    require(len(rows) <= args.max_candidates, f"{task}: candidate budget exceeded")
    summary = read(args.dataset_root / task / "collection_summary.json")
    require(summary.get("status") == "complete" and summary.get("baseline") == 25
            and summary.get("target") == summary.get("recovery_saved") == args.target_recovery
            and summary.get("catalog_sha256") == expected_catalog_sha, f"{task}: child summary does not pass")
    catalog = {c["id"]: c for c in read(args.catalog)["cases"] if c["task"] == task}
    saved = {str(Path(row["raw"]).resolve()): row for row in rows if row["saved"]}
    require(len(saved) == args.target_recovery, f"{task}: duplicated saved paths")
    frames = 0
    seeds = set()
    handoff_modes = {"legacy_exact_cut": 0, "bounded_source_window": 0}
    for origin, episodes in origins.items():
        for episode in episodes:
            result = validate_raw(episode, origin)
            frames += result["frames"]
            initial = read(episode / "initial_state.json")
            seed = initial["layout"]["seed"]
            require(0 <= seed < 10000 and seed not in seeds, f"{task}: duplicated or held-out seed")
            seeds.add(seed)
            if origin == "induced_recovery":
                require(str(episode.resolve()) in saved, f"{task}: suffix not journaled")
                row = saved[str(episode.resolve())]
                p = read(episode / "failure_recovery_provenance.json")
                case = p["case"]
                require(case == catalog.get(case["id"]) and row["case_id"] == case["id"], f"{task}: unknown/changed source case")
                require(row["gate"]["passed"] and not row.get("self_contacts") and row.get("resets_within_episode") == 0,
                        f"{task}: failed journal gate/contact/reset")
                audit = Path(p["full_audit"])
                trace = [json.loads(x) for x in (audit / "reproduction_trace.jsonl").read_text().splitlines()]
                require(evaluate(case, trace)["passed"], f"{task}: live failure gate no longer passes")
                handoff = read(audit / "handoff_state.json")
                require(handoff == read(episode / "handoff_state.json"), f"{task}: audit/suffix handoff differs")
                mode = validate_handoff_window(case, handoff, trace, p)
                handoff_modes[mode] += 1
                recovery = read(audit / "recovery_summary.json")
                require(recovery.get("final_raw_predicate") is True and not recovery.get("self_contacts")
                        and recovery.get("resets_within_episode") == 0, f"{task}: recovery final evidence failed")
    return {"status": "PASS", "task": task, "baseline": 25, "recovery": args.target_recovery,
            "episodes": 25 + args.target_recovery, "frames": frames, "candidate_attempts": len(rows),
            "catalog_sha256": expected_catalog_sha, "handoff_validation_modes": handoff_modes, "completed_at": now()}


def process_identity(pid):
    try:
        # /proc comm may contain spaces/parentheses; fields start after final ')'.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return {"pid": pid, "start_ticks": int(fields[19]), "pgrp": int(fields[2])}
    except (FileNotFoundError, ProcessLookupError):
        return None


def stop_owned_child(child, identity, timeout=30):
    if child is None or child.poll() is not None:
        return
    current = process_identity(child.pid)
    require(identity is not None and current == identity and current["pgrp"] == child.pid,
            "Refuse to signal PID/group whose original child identity is not verified")
    os.killpg(child.pid, signal.SIGTERM)
    try:
        child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        require(process_identity(child.pid) == identity, "Child identity changed before forced stop")
        os.killpg(child.pid, signal.SIGKILL)
        child.wait(timeout=10)


def collect_tasks(state, launch, validate, update, guard=lambda: None):
    """CPU-testable task state machine; only launch may start a simulator."""
    for task, info in state["tasks"].items():
        guard()
        if info.get("preflight_blocked"):
            update()
            continue
        if info.get("status") == "complete":
            if info.pop("validation_performed_this_launch", False):
                update()
                continue
            try:
                info["validation"] = validate(task)
                update()
                continue
            except Exception as exc:
                info.update(status="needs_diagnosis", error="Prior completion invalid: " + repr(exc))
                update()
                continue
        info.update(status="running", started_at=now())
        update()
        try:
            code = launch(task, info)
            info["exit_code"] = code
            require(code == 0, f"Collector exited {code}")
            info["validation"] = validate(task)
            info.update(status="complete", finished_at=now(), pid=None)
        except (KeyboardInterrupt, OSError):
            raise
        except Exception as exc:
            info.update(status="needs_diagnosis", error=repr(exc), finished_at=now(), pid=None)
        update()
    state["status"] = "complete" if all(x["status"] == "complete" for x in state["tasks"].values()) else "needs_diagnosis"
    update()
    return 0 if state["status"] == "complete" else 1


def self_test():
    state = {"tasks": {t: {"status": "queued"} for t in ("T1", "T2", "T3")}}
    launched = []
    def launch(task, info):
        launched.append(task)
        return 1 if task == "T2" else 0
    code = collect_tasks(state, launch, lambda t: {"status": "PASS"}, lambda: None)
    require(code == 1 and launched == ["T1", "T2", "T3"] and state["tasks"]["T3"]["status"] == "complete",
            "Task failure did not allow independent following task")
    state = {"tasks": {"T1": {"status": "queued"}}}
    def invalid(_):
        raise ValueError("incomplete provenance")
    require(collect_tasks(state, lambda *x: 0, invalid, lambda: None) == 1, "Unvalidated child success accepted")
    with tempfile.TemporaryDirectory(prefix="failure-sequence-test-") as temporary:
        from types import SimpleNamespace
        dataset = Path(temporary)
        raw = dataset / "T1/oracle_raw"
        raw.mkdir(parents=True)
        for i in range(25):
            episode = raw / f"episode-baseline{i}"
            episode.mkdir()
            write(episode / "episode.json", {"task": "T1", "mix_origin": "baseline", "status": "saved",
                                             "success": True, "success_original": True})
            write(episode / "baseline_provenance.json", {})
        orphan = raw / "episode-corrective"
        orphan.mkdir()
        write(orphan / "episode.json", {"task": "T1", "mix_origin": "induced_recovery", "status": "saved",
                                       "success": True, "success_original": True})
        args = SimpleNamespace(dataset_root=dataset, seed_start=2000, target_recovery=1, max_candidates=16)
        def reconcile(raw_root, journal, rows, seed_start):
            if not rows:
                row = {"task": "T1", "training_seed": seed_start, "saved": True, "raw": str(orphan)}
                journal.write_text(json.dumps(row) + "\n")
                rows.append(row)
        checked = {"status": "PASS", "baseline": 25, "recovery": 1, "episodes": 26}
        info = prepare_existing_task(args, "T1", "test", reconcile=reconcile, validator=lambda *x: checked)
        require(info["status"] == "complete" and info["reconciled_commits"] == 1, "Committed orphan not reconciled before inspection")
        launched = []
        require(collect_tasks({"tasks": {"T1": info}}, lambda *x: launched.append(x), invalid, lambda: None) == 0
                and not launched, "Existing validated exact quota launched GPU child")
        args.target_recovery = 25
        info = prepare_existing_task(args, "T1", "test", reconcile=reconcile, validator=invalid)
        require(info["status"] == "queued" and info["recovery_saved"] == 1, "Pilot target1 mistaken for bulk target25")
        blocked = {"tasks": {"T1": {"status": "needs_diagnosis", "preflight_blocked": True}}}
        require(collect_tasks(blocked, lambda *x: launched.append(x), invalid, lambda: None) == 1
                and not launched, "Invalid exact quota launched a no-op collector")
    for path in (VLA / "runs/recovery_oracle_20261127", VLA / "datasets/vla_lab_recovery_20261127"):
        try:
            require_new_path(path)
        except ValueError:
            pass
        else:
            raise AssertionError("Cancelled experiment path accepted")
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"], start_new_session=True)
    identity = process_identity(child.pid)
    try:
        try:
            stop_owned_child(child, {**identity, "start_ticks": identity["start_ticks"] + 1}, timeout=.1)
        except ValueError:
            pass
        else:
            raise AssertionError("Wrong PID identity allowed signaling")
        require(child.poll() is None, "Wrong identity killed a process")
        stop_owned_child(child, identity, timeout=1)
        require(child.poll() is not None, "Owned child not stopped")
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    print(json.dumps({"status": "PASS", "checks": ["failed task continues", "validation required", "committed orphan reconciliation before inspect", "exact-target GPU skip", "pilot summary does not satisfy bulk quota", "invalid preflight blocks task", "cancelled paths rejected", "PID identity defense", "owned child cleanup"], "gpu_launched": False}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    p.add_argument("--target-recovery", type=int, default=25)
    p.add_argument("--max-candidates", type=int, default=125)
    p.add_argument("--catalog", type=Path)
    p.add_argument("--dataset-root", type=Path)
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--seed-start", type=int, default=2000)
    p.add_argument("--max-seconds", type=float, default=180.)
    p.add_argument("--max-skill-attempts", type=int, default=4)
    p.add_argument("--min-free-gib", type=float, default=30.)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not all((args.catalog, args.dataset_root, args.run_dir)):
        p.error("--catalog, --dataset-root and --run-dir are required")
    require(len(args.tasks) == len(set(args.tasks)), "Duplicate tasks")
    require(1 <= args.target_recovery <= 25 and args.target_recovery <= args.max_candidates, "Invalid quotas")
    require(0 <= args.seed_start < args.seed_start + args.max_candidates < 10000, "Use fresh training seeds, not evaluation seeds")
    args.catalog, args.dataset_root, args.run_dir = [x.expanduser().resolve() for x in (args.catalog, args.dataset_root, args.run_dir)]
    for path in (args.catalog, args.dataset_root, args.run_dir):
        require_new_path(path)
    catalog = read(args.catalog)
    ids = [c["id"] for c in catalog["cases"]]
    require(len(ids) == len(set(ids)), "Duplicate catalog case IDs")
    for task in args.tasks:
        require(any(c["task"] == task for c in catalog["cases"]), f"Missing catalog task: {task}")
    catalog_hash = sha(args.catalog)
    identity = {"protocol": PROTOCOL, "catalog": str(args.catalog), "catalog_sha256": catalog_hash,
                "dataset_root": str(args.dataset_root), "tasks": args.tasks, "target_recovery": args.target_recovery,
                "baseline_per_task": 25, "max_candidates": args.max_candidates, "seed_start": args.seed_start}
    if args.plan:
        print(json.dumps({"status": "PLAN_ONLY", "will_use_gpu": False, "will_write_files": False,
                          "identity": identity, "commands": {t: command_for(args, t) for t in args.tasks}}, indent=2))
        return 0
    args.run_dir.mkdir(parents=True, exist_ok=True)
    require(args.dataset_root.is_dir(), "Prepare the new baseline mix before launch")
    with (VLA / "runs/.oracle_sequence.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = args.run_dir / "sequence_manifest.json"
        if manifest.exists():
            require(args.resume, "Existing new sequence requires explicit --resume; no automatic restart")
            require(read(manifest)["identity"] == identity, "Cannot resume a different experiment/configuration")
        else:
            require(not (args.run_dir / "status.json").exists(), "Unrecognized status exists; use a distinct new run directory")
            write(manifest, {"identity": identity, "created_at": now()})
        prepared = {}
        for task in args.tasks:
            try:
                prepared[task] = prepare_existing_task(args, task, catalog_hash)
            except (BlockingIOError, OSError):
                # A concurrently held collector lock / IO failure is global;
                # never proceed to launch another GPU child in this situation.
                raise
            except Exception as exc:
                prepared[task] = {"status": "needs_diagnosis", "preflight_blocked": True,
                                  "error": "Existing output validation failed: " + repr(exc), "pid": None}
        source_hashes = hashes()
        version = hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()[:16]
        snapshot = args.run_dir / "source_versions" / version
        snapshot.mkdir(parents=True, exist_ok=True)
        for path in source_paths():
            destination = snapshot / path.relative_to(VLA.parent)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                require(sha(destination) == source_hashes[str(path)], "Snapshot changed")
            else:
                shutil.copy2(path, destination)
        write(snapshot / "manifest.json", {"source_sha256": source_hashes})
        state = read(args.run_dir / "status.json") if (args.run_dir / "status.json").exists() else {"tasks": {t: {"status": "queued"} for t in args.tasks}}
        state["tasks"] = {task: {**state.get("tasks", {}).get(task, {}), **prepared[task]} for task in args.tasks}
        for info in state["tasks"].values():
            if info["status"] != "complete":
                info.pop("validation", None)
                info.pop("validation_performed_this_launch", None)
                info.pop("skipped_gpu_existing_exact_target", None)
            if not info.get("preflight_blocked"):
                info.pop("error", None)
        state.update(status="running", protocol=PROTOCOL, pid=os.getpid(), started_at=state.get("started_at", now()),
                     resumed_at=now(), identity=identity, source_sha256=source_hashes, source_snapshot=str(snapshot))
        child, child_identity = None, None
        spawning = False
        deferred_signal = None
        def update():
            state["updated_at"] = now()
            state["validated_total"] = sum(x.get("validation", {}).get("episodes", 0) for x in state["tasks"].values())
            write(args.run_dir / "status.json", state)
        def guard():
            require_new_path(args.run_dir)
            require_new_path(args.dataset_root)
            require(sha(args.catalog) == catalog_hash and hashes() == source_hashes, "Catalog/source changed while running")
            free = shutil.disk_usage(args.dataset_root).free / 1024**3
            if free < args.min_free_gib:
                raise OSError(f"Disk guard: {free:.2f} GiB free")
            state["free_disk_gib"] = free
        def interrupt(signum, frame):
            nonlocal deferred_signal
            if spawning:
                deferred_signal = signum
                return
            raise KeyboardInterrupt(f"signal {signum}")
        signal.signal(signal.SIGTERM, interrupt)
        signal.signal(signal.SIGINT, interrupt)
        def launch(task, info):
            nonlocal child, child_identity, spawning
            logfile = args.run_dir / f"{task}_collection.log"
            command = command_for(args, task)
            info.update(command=command, log=str(logfile))
            try:
                with logfile.open("ab", buffering=0) as log:
                    # A cancellation must not interrupt Popen before its owned
                    # child handle/start-tick receipt are available to cleanup.
                    spawning = True
                    try:
                        child = subprocess.Popen(command, cwd=PROJECT, stdin=subprocess.DEVNULL,
                                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                        child_identity = process_identity(child.pid)
                        info.update(pid=child.pid, process_identity=child_identity)
                        update()
                    finally:
                        spawning = False
                    if deferred_signal is not None:
                        raise KeyboardInterrupt(f"deferred signal {deferred_signal}")
                    while child.poll() is None:
                        guard()
                        progress = args.dataset_root / task / "progress.json"
                        if progress.exists():
                            value = read(progress)
                            if value.get("pid") == child.pid:
                                info["progress"] = value
                                info["recovery_saved"] = value.get("recovery_saved", 0)
                        update()
                        time.sleep(5)
                    code = child.returncode
                    child, child_identity = None, None
                    return code
            except BaseException:
                # A source/disk/progress error must never leave a GPU child alive
                # while the state machine advances to another task.
                stop_owned_child(child, child_identity)
                child, child_identity = None, None
                raise
        update()
        try:
            code = collect_tasks(state, launch, lambda t: validate_task(args, t, catalog_hash), update, guard)
            if code == 0:
                write(args.run_dir / "validation.json", {"status": "PASS", "tasks": {t: x["validation"] for t, x in state["tasks"].items()},
                                                         "episodes": state["validated_total"], "identity": identity, "finished_at": now()})
            return code
        except BaseException as exc:
            state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=repr(exc))
            try:
                stop_owned_child(child, child_identity)
            finally:
                state["child_pid"] = None
                update()
            raise


if __name__ == "__main__":
    raise SystemExit(main())
