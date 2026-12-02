#!/usr/bin/env python3
"""Supervise the new pilot -> measured-failure recovery collection, and stop.

This entry point performs collection only. It never starts conversion, training,
evaluation or report generation. --plan / --self-test never launch a simulator.
An existing master requires --resume; diagnosed task failures are not silently
retried. The cancelled natural-retry experiment is forbidden.
"""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import collect_failure_recovery_sequence as seq

VLA = Path(__file__).resolve().parent
DEFAULT_RUN = VLA / "runs/failure_recovery_20261128"
DEFAULT_DATASET = VLA / "datasets/vla_lab_failure_recovery_20261128"
TASKS = seq.TASKS
# The one-correction pilot covers T10 soup first. Start bulk with T10 so its
# tomato corrective suffix is observed before leaving the full run unattended.
BULK_TASK_ORDER = ["T10", *[task for task in TASKS if task != "T10"]]
TERMINAL = {"complete", "needs_diagnosis", "failed", "interrupted", "cancelled"}
CANCEL_MARKERS = ("CANCELLED_BY_USER", "CANCEL_COLLECTION")


class Cancelled(RuntimeError):
    pass


def cancellation(paths):
    for path in paths:
        path = Path(path).resolve()
        for parent in (path, *path.parents):
            for marker in CANCEL_MARKERS:
                if (parent / marker).exists():
                    return str(parent / marker)
    return None


def commandline(pid):
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().decode().strip("\0").split("\0")
    except (FileNotFoundError, ProcessLookupError):
        return []


def option_is(command, name, value):
    return any(command[i] == name and command[i + 1] == str(value) for i in range(len(command) - 1))


def live_identity(pid):
    identity = seq.process_identity(pid)
    if identity is None:
        return None
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else identity
    except FileNotFoundError:
        return None


def identify_sequence(directory, state, expected=None):
    pid = state.get("pid")
    if not isinstance(pid, int):
        return None
    identity = live_identity(pid)
    if identity is None:
        return None
    if expected is not None:
        seq.require(identity == expected, "Sequence PID identity changed; refuse adoption/signaling")
    command = commandline(pid)
    matches = (any(Path(x).name == "collect_failure_recovery_sequence.py" for x in command)
               and option_is(command, "--run-dir", directory))
    if not matches and expected is None and state.get("status") in TERMINAL:
        # A finished launcher can leave an expired/reused PID, including one
        # recorded inside a different PID namespace. Never adopt or signal the
        # unrelated process. A matching terminal launcher is still awaited.
        return None
    seq.require(matches, "Unrecognized live process in sequence status")
    return identity


def collector_identities(directory, dataset):
    """Capture only positively identified collector children for cancellation."""
    path = directory / "status.json"
    if not path.exists():
        return []
    result = []
    for task, info in seq.read(path).get("tasks", {}).items():
        expected = info.get("process_identity")
        if not expected or live_identity(expected["pid"]) != expected:
            continue
        command = commandline(expected["pid"])
        if (any(Path(x).name == "collect_failure_recovery.py" for x in command)
                and option_is(command, "--task", task)
                and option_is(command, "--output", dataset / task / "oracle")):
            result.append(expected)
    return result


def stop_verified_sequence(directory, dataset, expected, wait_seconds=35):
    """TERM a verified launcher; it normally archives/stops its own GPU child.

    If cleanup stalls, signal only captured matching child identities. Never use
    an unverified PID or an external launcher's process group.
    """
    children = collector_identities(directory, dataset)
    if expected and live_identity(expected["pid"]) == expected:
        identify_sequence(directory, {"pid": expected["pid"]}, expected)
        os.kill(expected["pid"], signal.SIGTERM)
    deadline = time.monotonic() + wait_seconds
    while expected and live_identity(expected["pid"]) == expected and time.monotonic() < deadline:
        time.sleep(.25)
    # Include a child launched just before the launcher processed TERM.
    for identity in collector_identities(directory, dataset):
        if identity not in children:
            children.append(identity)
    for identity in children:
        if live_identity(identity["pid"]) == identity:
            os.kill(identity["pid"], signal.SIGTERM)
    deadline = time.monotonic() + 5
    while any(live_identity(x["pid"]) == x for x in children) and time.monotonic() < deadline:
        time.sleep(.25)
    for identity in children:
        if live_identity(identity["pid"]) == identity:
            seq.require(identity["pgrp"] == identity["pid"], "Refuse unverified collector group cleanup")
            os.killpg(identity["pid"], signal.SIGKILL)
    if expected and live_identity(expected["pid"]) == expected:
        identify_sequence(directory, {"pid": expected["pid"]}, expected)
        os.kill(expected["pid"], signal.SIGKILL)


def validator_args(args, target, candidates):
    return SimpleNamespace(dataset_root=args.dataset_root, catalog=args.catalog,
                           target_recovery=target, max_candidates=candidates, seed_start=2000)


def validation_identity(run_dir, existing_snapshot_paths=None):
    """Freeze the CPU verifier, its local dependencies and composed robot model.

    Existing collection snapshots are frozen as well. Future bulk snapshots are
    checked by the strict verifier against the already-frozen collector mapping.
    """
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import check_failure_recovery_mix as checker
    paths = [VLA / name for name in ("check_failure_recovery_mix.py",
                                    "prepare_failure_recovery_mix.py", "failure_recovery_io.py")]
    paths += [seq.PROJECT / "scripts" / name for name in (
        "rby1_format.py", "replay_success_original.py", "success_original.py",
        "kinematics.py", "project_paths.py", "vendor/original_predicates.py")]
    snapshots = [Path(p) for p in existing_snapshot_paths] if existing_snapshot_paths is not None else []
    if existing_snapshot_paths is None:
        for root in [run_dir / "source_versions", *run_dir.glob("*/source_versions")]:
            if root.is_dir():
                snapshots.extend(p for p in root.rglob("*") if p.is_file()
                                 and "__pycache__" not in p.parts and p.suffix != ".pyc")
    return {"checker": str(VLA / "check_failure_recovery_mix.py"),
            "python_sha256": {str(p): seq.sha(p) for p in paths},
            "existing_snapshot_sha256": {str(p): seq.sha(p) for p in sorted(set(snapshots))},
            "model_evidence": checker.model_joint_limit_evidence()[2],
            "scope": "Full CPU source/action/image/success replay; no simulator launch"}


def guard_validation_source(identity):
    mappings = [identity["python_sha256"], identity["existing_snapshot_sha256"],
                identity["model_evidence"]["model_loader_sha256"],
                identity["model_evidence"]["composed_usd_layer_sha256"]]
    for mapping in mappings:
        for path, digest in mapping.items():
            seq.require(seq.sha(path) == digest, f"Frozen validation source/model changed: {path}")


def admission_evidence(args, task, validation):
    origins, _ = seq.inspect_task(args.dataset_root, task)
    seq.require(len(origins["induced_recovery"]) == 1, "Pilot admission requires exactly one correction")
    files = []
    for origin, episodes in origins.items():
        for episode in episodes:
            files.extend([episode / "episode.json", episode / "trajectory.npz"])
            if origin == "induced_recovery":
                provenance = episode / "failure_recovery_provenance.json"
                files.append(provenance)
                audit = Path(seq.read(provenance)["full_audit"])
                files.extend([audit / "reproduction_trace.jsonl", audit / "recovery_summary.json"])
    return {"status": "PASS", "validation": validation,
            "baseline_episodes": [str(x) for x in origins["baseline"]],
            "pilot_recovery_episode": str(origins["induced_recovery"][0]),
            "evidence_sha256": {str(path): seq.sha(path) for path in files}, "admitted_at": seq.now()}


def verify_admission(record):
    """On resume, verify the original 25+1 evidence even after bulk has grown."""
    seq.require(record.get("status") == "PASS" and record["validation"].get("recovery") == 1,
                "Invalid pilot admission record")
    for path, digest in record["evidence_sha256"].items():
        seq.require(seq.sha(path) == digest, f"Pilot admission evidence changed: {path}")
    sys.path[:0] = [str(seq.PROJECT / "scripts"), str(seq.PROJECT / "vla_lab/scripts")]
    from failure_recovery_io import validate_raw
    seq.require(len(record["baseline_episodes"]) == 25, "Admission baseline count differs")
    for path in record["baseline_episodes"]:
        validate_raw(path, "baseline")
    validate_raw(record["pilot_recovery_episode"], "induced_recovery")


def choose_pilots(pilot_state, validate, capture):
    passed, tasks = {}, {}
    for task in TASKS:
        info = pilot_state.get("tasks", {}).get(task, {})
        try:
            seq.require(info.get("status") == "complete" and info.get("validation", {}).get("status") == "PASS",
                        "Pilot did not finish with task validation PASS")
            checked = validate(task)
            seq.require(checked["status"] == "PASS" and checked["baseline"] == 25 and checked["recovery"] == 1,
                        "Actual pilot 25+1 validation failed")
            passed[task] = capture(task, checked)
            tasks[task] = {"status": "bulk_eligible", "pilot_validation": checked}
        except Exception as exc:
            tasks[task] = {"status": "needs_diagnosis", "failure_phase": "pilot",
                           "error": repr(exc), "pilot_status": info.get("status"),
                           "pilot_error": info.get("error"), "pilot_log": info.get("log")}
    return passed, tasks


def actual_counts(dataset):
    tasks = {}
    for task in TASKS:
        counts = {"baseline": 0, "recovery_saved": 0}
        try:
            for episode in (dataset / task / "oracle_raw").glob("episode-*"):
                m = seq.read(episode / "episode.json")
                if m.get("status") == "saved" and m.get("success_original") is True:
                    if m.get("mix_origin") == "baseline":
                        counts["baseline"] += 1
                    elif m.get("mix_origin") == "induced_recovery":
                        counts["recovery_saved"] += 1
        except Exception as exc:
            counts["inventory_error"] = repr(exc)
        tasks[task] = counts
    return {"baseline": sum(x["baseline"] for x in tasks.values()),
            "recovery_saved": sum(x["recovery_saved"] for x in tasks.values()), "task_counts": tasks}


def bulk_command(args, eligible, resume=False):
    command = [sys.executable, str(VLA / "collect_failure_recovery_sequence.py"),
               "--run-dir", str(args.run_dir / "bulk_sequence"),
               "--dataset-root", str(args.dataset_root), "--catalog", str(args.catalog),
               "--tasks", *eligible, "--target-recovery", "25", "--max-candidates", str(args.max_candidates), "--seed-start", "2000"]
    return command + (["--resume"] if resume else [])


def ordered_bulk_tasks(eligible):
    return [task for task in BULK_TASK_ORDER if task in eligible]


def require_t10_counts(counts):
    seq.require(dict(counts) == {"alphabet_soup": 13, "tomato_sauce": 12},
                f"T10 requires13 soup +12 tomato induced failures, observed {dict(counts)}")


def validate_final_task(args, task, catalog_hash, strict_check=None, sequence_check=None):
    result = (sequence_check or seq.validate_task)(validator_args(args, 25, args.max_candidates), task, catalog_hash)
    if task == "T10":
        origins, _ = seq.inspect_task(args.dataset_root, task)
        counts = Counter(seq.read(path / "failure_recovery_provenance.json")["case"]["object"]
                         for path in origins["induced_recovery"])
        require_t10_counts(counts)
        result["induced_failure_object_counts"] = dict(counts)
    output = args.run_dir / "strict_collection_validation" / f"{task}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        if strict_check is None:
            import check_failure_recovery_mix as checker
            strict_check = checker.check
        strict = strict_check(args.dataset_root, args.run_dir, [task], expected_recovery=25)
        seq.require(strict.get("status") == "PASS" and strict.get("episodes") == 50
                    and strict.get("tasks") == [task] and len(strict.get("results", [])) == 1
                    and strict["results"][0].get("task") == task
                    and strict["results"][0].get("status") == "PASS"
                    and strict["results"][0].get("origins") == {"baseline": 25, "induced_recovery": 25},
                    "Full strict 25+25 source/action/image/success validation failed")
    except Exception as exc:
        seq.write(output, {"status": "FAIL", "task": task, "checked_at": seq.now(),
                           "error": repr(exc), "expected_recovery_per_task": 25})
        raise
    seq.write(output, strict)
    result["strict_validation"] = {"status": "PASS", "episodes": 50, "report": str(output),
                                   "report_sha256": seq.sha(output)}
    return result


def require_bulk_identity(args, eligible, catalog_hash):
    manifest = args.run_dir / "bulk_sequence/sequence_manifest.json"
    expected = {"protocol": seq.PROTOCOL, "catalog": str(args.catalog), "catalog_sha256": catalog_hash,
                "dataset_root": str(args.dataset_root), "tasks": eligible, "target_recovery": 25,
                "baseline_per_task": 25, "max_candidates": args.max_candidates, "seed_start": 2000}
    seq.require(seq.read(manifest)["identity"] == expected, "Bulk sequence identity/configuration differs")


def finalize(state, eligible, validate):
    validations = {}
    for task in TASKS:
        if task not in eligible:
            continue
        try:
            result = validate(task)
            seq.require(result.get("status") == "PASS" and result.get("baseline") == 25
                        and result.get("recovery") == 25 and result.get("episodes") == 50
                        and result.get("strict_validation", {}).get("status") == "PASS"
                        and result["strict_validation"].get("episodes") == 50,
                        "Final 25+25 validation failed")
            validations[task] = result
            state["tasks"][task].update(status="complete", validation=result)
        except Exception as exc:
            state["tasks"][task].update(status="needs_diagnosis", failure_phase="bulk", error=repr(exc))
    complete = len(validations) == 10 and sum(v["episodes"] for v in validations.values()) == 500
    state.update(status="complete" if complete else "needs_diagnosis", phase="finished",
                 validated_episodes=sum(v["episodes"] for v in validations.values()), validations=validations)
    return 0 if complete else 1


def self_test():
    pilot = {"tasks": {t: {"status": "complete", "validation": {"status": "PASS"}} for t in TASKS}}
    pilot["tasks"]["T2"]["status"] = "needs_diagnosis"
    def validate(task):
        if task == "T3":
            raise ValueError("actual evidence fails")
        return {"status": "PASS", "baseline": 25, "recovery": 1}
    eligible, tasks = choose_pilots(pilot, validate, lambda t, v: {"validation": v})
    assert len(eligible) == 8 and "T2" not in eligible and "T3" not in eligible
    state = {"tasks": tasks}
    result = {"status": "PASS", "baseline": 25, "recovery": 25, "episodes": 50,
              "strict_validation": {"status": "PASS", "episodes": 50}}
    assert finalize(state, eligible, lambda t: result) == 1 and state["validated_episodes"] == 400
    state = {"tasks": {t: {} for t in TASKS}}
    assert finalize(state, TASKS, lambda t: result) == 0 and state["validated_episodes"] == 500
    with tempfile.TemporaryDirectory(prefix="failure-master-test-") as tmp:
        root = Path(tmp)
        assert cancellation([root]) is None
        (root / "CANCELLED_BY_USER").write_text("test")
        assert cancellation([root / "child"]) == str(root / "CANCELLED_BY_USER")
        fake = root / "fake.json"
        fake.write_text("original")
        digest = seq.sha(fake)
        fake.write_text("changed")
        assert seq.sha(fake) != digest
        args = SimpleNamespace(run_dir=root, dataset_root=root / "dataset", catalog=root / "catalog.json",
                               max_candidates=250)
        checked = []
        def strict_check(dataset, run, tasks, expected_recovery):
            checked.append((dataset, run, tasks, expected_recovery))
            return {"status": "PASS", "episodes": 50, "tasks": tasks,
                    "results": [{"task": tasks[0], "status": "PASS",
                                 "origins": {"baseline": 25, "induced_recovery": 25}}]}
        def sequence_check(config, task, digest):
            assert config.max_candidates == 250 and config.target_recovery == 25
            return {k: v for k, v in result.items() if k != "strict_validation"}
        verified = validate_final_task(args, "T1", "catalog", strict_check, sequence_check)
        assert checked == [(args.dataset_root, root, ["T1"], 25)]
        receipt = verified["strict_validation"]
        assert receipt["report_sha256"] == seq.sha(receipt["report"])
        def bad_strict(*unused, **kwargs):
            raise ValueError("synthetic altered image")
        try:
            validate_final_task(args, "T1", "catalog", bad_strict, sequence_check)
        except ValueError:
            assert seq.read(receipt["report"])["status"] == "FAIL"
        else:
            raise AssertionError("Strict failure accepted")
        unchecked = {k: v for k, v in result.items() if k != "strict_validation"}
        bad_state = {"tasks": {t: {} for t in TASKS}}
        assert finalize(bad_state, TASKS, lambda t: unchecked) == 1 and bad_state["validated_episodes"] == 0
        assert option_is(bulk_command(args, ["T1"]), "--max-candidates", 250)
        assert ordered_bulk_tasks(TASKS) == ["T10", *TASKS[:9]]
        assert ordered_bulk_tasks(["T2", "T10", "T5"]) == ["T10", "T2", "T5"]
        identity = {"python_sha256": {str(fake): seq.sha(fake)}, "existing_snapshot_sha256": {},
                    "model_evidence": {"model_loader_sha256": {}, "composed_usd_layer_sha256": {}}}
        guard_validation_source(identity)
        fake.write_text("validator tampered")
        try:
            guard_validation_source(identity)
        except ValueError:
            pass
        else:
            raise AssertionError("Changed validation dependency accepted")
        # Real CPU-only process verifies identity matching and cancellation;
        # the temporary names match the launcher protocol but import no GPU code.
        test_run = root / "sequence"
        test_run.mkdir()
        script = root / "collect_failure_recovery_sequence.py"
        script.write_text("import time\ntime.sleep(20)\n")
        child = subprocess.Popen([sys.executable, str(script), "--run-dir", str(test_run)], start_new_session=True)
        try:
            identity = live_identity(child.pid)
            seq.write(test_run / "status.json", {"pid": child.pid, "tasks": {}})
            assert identify_sequence(test_run, {"pid": child.pid}, identity) == identity
            assert identify_sequence(test_run, {"pid": child.pid, "status": "complete"}) == identity
            # This live self PID deliberately represents an unrelated process
            # occupying a finished launcher's stale/namespace-local PID.
            unrelated = {"pid": os.getpid(), "status": "complete"}
            assert identify_sequence(test_run, unrelated) is None
            for state, receipt in [({**unrelated, "status": "running"}, None),
                                   (unrelated, live_identity(os.getpid()))]:
                try:
                    identify_sequence(test_run, state, receipt)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Unrecognized live launcher accepted outside terminal stale-PID case")
            bad = {**identity, "start_ticks": identity["start_ticks"] + 1}
            stop_verified_sequence(test_run, root / "dataset", bad, wait_seconds=.1)
            assert child.poll() is None
            stop_verified_sequence(test_run, root / "dataset", identity, wait_seconds=1)
            child.wait(timeout=2)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    assert not option_is(["python", "--run-dir", "/different"], "--run-dir", "/target")
    require_t10_counts({"alphabet_soup": 13, "tomato_sauce": 12})
    try:
        require_t10_counts({"alphabet_soup": 25})
    except ValueError:
        pass
    else:
        raise AssertionError("Unbalanced T10 accepted")
    print(json.dumps({"status": "PASS", "checks": ["only actual pilot PASS admitted", "failed pilots retained", "partial completion not 500", "all-task500 required", "ancestor cancellation", "evidence tamper detection", "PID command target matching", "actual CPU child identity/cleanup", "T10 thirteen/twelve object quotas", "strict source/action/image/success receipt", "strict FAIL blocks completion and persists", "missing strict PASS blocks500", "candidate budget propagated", "validation dependency tamper blocks", "T10-first bulk order including partial admission", "terminal stale PID ignored without adoption/signaling", "matching terminal child still awaited", "nonterminal/expected-identity mismatches still rejected"], "gpu_launched": False}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    p.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--catalog", type=Path)
    p.add_argument("--pilot-run-dir", type=Path, help="Completed/running target1 pilot sequence; its candidate budget is read from the manifest")
    p.add_argument("--max-candidates", type=int, default=250, help="Per-task candidate budget including pilots (25..500); accepted recovery target remains25")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return 0
    seq.require(25 <= args.max_candidates <= 500, "--max-candidates must be25..500")
    args.run_dir = args.run_dir.expanduser().resolve()
    args.dataset_root = args.dataset_root.expanduser().resolve()
    args.catalog = (args.catalog or args.run_dir / "catalog.json").expanduser().resolve()
    args.pilot_run_dir = (args.pilot_run_dir or args.run_dir / "pilot_sequence").expanduser().resolve()
    for path in (args.run_dir, args.dataset_root, args.catalog, args.pilot_run_dir):
        seq.require_new_path(path)
    pilot = args.pilot_run_dir
    bulk = args.run_dir / "bulk_sequence"
    pilot_state = seq.read(pilot / "status.json")
    pilot_manifest = seq.read(pilot / "sequence_manifest.json")["identity"]
    pilot_candidates = pilot_manifest["max_candidates"]
    seq.require(pilot_manifest["protocol"] == seq.PROTOCOL and pilot_manifest["target_recovery"] == 1
                and isinstance(pilot_candidates, int) and 1 <= pilot_candidates <= 125 and pilot_manifest["seed_start"] == 2000
                and pilot_manifest["tasks"] == TASKS and pilot_manifest["dataset_root"] == str(args.dataset_root)
                and pilot_manifest["catalog"] == str(args.catalog), "Not the intended new all-task pilot")
    catalog_hash = seq.sha(args.catalog)
    seq.require(catalog_hash == pilot_manifest["catalog_sha256"], "Pilot catalog changed")
    source_hashes = pilot_state["source_sha256"]
    seq.require(seq.hashes() == source_hashes, "Pilot frozen sources changed; diagnosis required")
    manifest_path = args.run_dir / "master_collection_manifest.json"
    previous_identity = seq.read(manifest_path)["identity"] if manifest_path.exists() else None
    frozen_snapshots = (previous_identity["validation_source"]["existing_snapshot_sha256"]
                        if previous_identity else None)
    validation_source = validation_identity(args.run_dir, frozen_snapshots)
    guard_validation_source(validation_source)
    if args.plan:
        print(json.dumps({"status": "PLAN_ONLY", "will_use_gpu": False, "will_write_files": False,
                          "pilot_status": pilot_state["status"], "pilot_dir": str(pilot), "bulk_dir": str(bulk),
                          "pilot_target": 1, "pilot_max_candidates": pilot_candidates,
                          "bulk_admission": "Only independently validated baseline25+recovery1 pilot tasks",
                          "bulk_task_order": BULK_TASK_ORDER,
                          "bulk_order_reason": "T10 first to observe tomato recovery after the soup-only target1 pilot",
                          "bulk_target": 25, "max_candidates": args.max_candidates, "final_required": 500,
                          "strict_final_validation": "Every task requires full source/action/image/success replay PASS",
                          "validation_source": validation_source,
                          "training_evaluation_reporting": "not connected"}, indent=2))
        return 0
    status_path = args.run_dir / "master_collection_status.json"
    admission_path = args.run_dir / "pilot_admission.json"
    identity = {"protocol": seq.PROTOCOL, "run_dir": str(args.run_dir), "dataset_root": str(args.dataset_root),
                "catalog": str(args.catalog), "catalog_sha256": catalog_hash, "pilot_dir": str(pilot),
                "pilot_target": 1, "pilot_max_candidates": pilot_candidates,
                "bulk_dir": str(bulk), "source_sha256": source_hashes, "master_sha256": seq.sha(__file__),
                "validation_source": validation_source, "bulk_max_candidates": args.max_candidates,
                "bulk_task_order": BULK_TASK_ORDER,
                "scope": "collection_only", "baseline_per_task": 25, "recovery_per_task": 25}
    with (args.run_dir / ".master_collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if manifest_path.exists():
            seq.require(args.resume, "Existing master requires explicit --resume")
            seq.require(seq.read(manifest_path)["identity"] == identity, "Frozen master identity changed")
        else:
            seq.require(not status_path.exists(), "Unrecognized master status; refuse overwrite")
            seq.write(manifest_path, {"identity": identity, "created_at": seq.now()})
            shutil.copy2(__file__, args.run_dir / "run_failure_recovery_collection.snapshot.py")
        state = seq.read(status_path) if status_path.exists() else {"tasks": {t: {"status": "awaiting_pilot"} for t in TASKS}}
        state.update(status="running", phase="waiting_for_pilots", pid=os.getpid(), identity=identity,
                     started_at=state.get("started_at", seq.now()), resumed_at=seq.now(), baseline_target=250,
                     recovery_target=250, dataset_total_target=500, max_candidates_per_task=args.max_candidates)
        active_dir, active_identity = pilot, None
        child = None
        spawning = False
        deferred_signal = None
        def update():
            state.update(actual_counts(args.dataset_root))
            state["updated_at"] = seq.now()
            seq.write(status_path, state)
        def guard():
            marker = cancellation([args.run_dir, args.dataset_root, active_dir])
            if marker:
                raise Cancelled(f"Cancellation marker: {marker}")
            seq.require(seq.sha(args.catalog) == catalog_hash and seq.hashes() == source_hashes
                        and seq.sha(__file__) == identity["master_sha256"], "Frozen source/catalog changed")
            guard_validation_source(validation_source)
            if shutil.disk_usage(args.dataset_root).free < 30 * 1024**3:
                raise OSError("Disk guard: less than30GiB free")
        def wait_sequence(directory, expected=None):
            nonlocal active_dir, active_identity
            active_dir = directory
            active_identity = expected
            while True:
                guard()
                current = seq.read(directory / "status.json")
                found = identify_sequence(directory, current, active_identity)
                if found:
                    active_identity = found
                state["active_sequence"] = {"directory": str(directory), "status": current.get("status"),
                                            "process_identity": active_identity, "tasks": current.get("tasks", {})}
                update()
                if found is None:
                    seq.require(current.get("status") in TERMINAL, "Sequence disappeared with nonterminal state; diagnosis required")
                    seq.require(not collector_identities(directory, args.dataset_root),
                                "Sequence exited but a verified collector is still alive; refuse overlapping GPU launch")
                    active_identity = None
                    return current
                time.sleep(5)
        def interrupted(signum, frame):
            nonlocal deferred_signal
            if spawning:
                # Defer the Python exception until Popen's handle and start-tick
                # receipt exist. Unlike blocking OS signals, this does not pass
                # a blocked signal mask to the collector process.
                deferred_signal = signum
                return
            raise KeyboardInterrupt(f"signal {signum}")
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        update()
        try:
            if not admission_path.exists():
                finished = wait_sequence(pilot)
                state["phase"] = "validating_pilots"
                update()
                eligible, tasks = choose_pilots(finished,
                    lambda t: seq.validate_task(validator_args(args, 1, pilot_candidates), t, catalog_hash),
                    lambda t, v: admission_evidence(args, t, v))
                seq.write(admission_path, {"protocol": seq.PROTOCOL, "catalog_sha256": catalog_hash,
                                          "source_sha256": source_hashes, "eligible": eligible, "tasks": tasks})
                manifest = seq.read(manifest_path)
                manifest["pilot_admission_sha256"] = seq.sha(admission_path)
                seq.write(manifest_path, manifest)
            admission = seq.read(admission_path)
            seq.require(seq.sha(admission_path) == seq.read(manifest_path).get("pilot_admission_sha256"),
                        "Pilot admission receipt changed/missing from master manifest")
            eligible = ordered_bulk_tasks(admission["eligible"])
            for task in eligible:
                guard()
                verify_admission(admission["eligible"][task])
            state["tasks"] = admission["tasks"]
            state["eligible_bulk_tasks"] = eligible
            update()
            if not eligible:
                state.update(status="needs_diagnosis", phase="finished", error="No pilot passed actual 25+1 validation")
                update()
                seq.write(args.run_dir / "collection_feedback.json", state)
                return 1
            # An explicit --resume may encounter a manually restarted pilot.
            # Do not rely on the old admission receipt to establish GPU idleness.
            latest_pilot = seq.read(pilot / "status.json")
            if identify_sequence(pilot, latest_pilot) or collector_identities(pilot, args.dataset_root):
                state["phase"] = "waiting_for_resumed_pilot"
                update()
                wait_sequence(pilot)
            state["phase"] = "bulk_collection"
            active_dir, active_identity = bulk, None
            update()
            bulk_status_path = bulk / "status.json"
            prior = seq.read(bulk_status_path) if bulk_status_path.exists() else None
            recorded_child = state.get("bulk_child_identity")
            if recorded_child and live_identity(recorded_child["pid"]) == recorded_child:
                # Handles a master crash between spawn and first child status write.
                # The stored start tick + exact command target prevent duplicate launch.
                active_identity = identify_sequence(bulk, {"pid": recorded_child["pid"]}, recorded_child)
                while not bulk_status_path.exists() or seq.read(bulk_status_path).get("pid") != recorded_child["pid"]:
                    guard()
                    seq.require(live_identity(recorded_child["pid"]) == recorded_child,
                                "Adopted bulk child exited without publishing status")
                    update()
                    time.sleep(1)
                require_bulk_identity(args, eligible, catalog_hash)
                finished_bulk = wait_sequence(bulk, recorded_child)
            elif prior and identify_sequence(bulk, prior):
                require_bulk_identity(args, eligible, catalog_hash)
                finished_bulk = wait_sequence(bulk)
            elif prior and prior.get("status") in {"complete", "needs_diagnosis"}:
                # A diagnosed child is reported, never automatically retried.
                require_bulk_identity(args, eligible, catalog_hash)
                finished_bulk = prior
            else:
                guard()
                command = bulk_command(args, eligible, resume=(bulk / "sequence_manifest.json").exists())
                seq.write(args.run_dir / "bulk_launch.json", {"command": command, "created_at": seq.now(), "eligible": eligible})
                logfile = args.run_dir / "bulk_sequence.log"
                with logfile.open("ab", buffering=0) as log:
                    spawning = True
                    try:
                        child = subprocess.Popen(command, cwd=VLA, stdin=subprocess.DEVNULL,
                                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                        active_identity = seq.process_identity(child.pid)
                        state["bulk_child_identity"] = active_identity
                        update()
                    finally:
                        spawning = False
                    if deferred_signal is not None:
                        raise KeyboardInterrupt(f"deferred signal {deferred_signal}")
                    # Do not accidentally read preceding-run stale state before new launcher writes.
                    while True:
                        guard()
                        if child.poll() is not None:
                            raise RuntimeError(f"Bulk sequence exited before adopting status: {child.returncode}; see {logfile}")
                        if bulk_status_path.exists() and seq.read(bulk_status_path).get("pid") == child.pid:
                            break
                        update()
                        time.sleep(1)
                    require_bulk_identity(args, eligible, catalog_hash)
                    finished_bulk = wait_sequence(bulk, active_identity)
                    child.wait(timeout=10)
                    state["bulk_exit_code"] = child.returncode
                    child = None
            state["bulk_terminal_status"] = finished_bulk.get("status")
            state["phase"] = "validating_final_collection"
            update()
            guard()
            def validate_with_guard(task):
                guard()
                state["validating_task"] = task
                update()
                checked = validate_final_task(args, task, catalog_hash)
                guard()
                return checked
            code = finalize(state, eligible, validate_with_guard)
            guard()
            if finished_bulk.get("status") != "complete":
                state.update(status="needs_diagnosis", error="Bulk sequence requires diagnosis: " + str(finished_bulk.get("status")))
                code = 1
            update()
            if code == 0:
                seq.require(state["baseline"] == 250 and state["recovery_saved"] == 250, "Actual collection does not contain500 episodes")
                seq.write(args.run_dir / "collection_validation.json", {"status": "PASS", "episodes": 500,
                    "baseline": 250, "recovery": 250, "tasks": state["validations"], "identity": identity, "finished_at": seq.now()})
            else:
                seq.write(args.run_dir / "collection_feedback.json", state)
            return code
        except BaseException as exc:
            state.update(status="cancelled" if isinstance(exc, Cancelled) else "interrupted" if isinstance(exc, KeyboardInterrupt) else "needs_diagnosis",
                         error=repr(exc), stopped_at=seq.now())
            try:
                # This is also used for the explicitly adopted, already-running pilot.
                if child is not None and child.poll() is None and active_identity is None:
                    active_identity = identify_sequence(bulk, {"pid": child.pid})
                    active_dir = bulk
                if active_identity is None and (active_dir / "status.json").exists():
                    active_identity = identify_sequence(active_dir, seq.read(active_dir / "status.json"))
                stop_verified_sequence(active_dir, args.dataset_root, active_identity)
            except Exception as cleanup_error:
                state["cleanup_error"] = repr(cleanup_error)
            finally:
                update()
                seq.write(args.run_dir / "collection_feedback.json", state)
            return 130 if isinstance(exc, KeyboardInterrupt) else 1


if __name__ == "__main__":
    raise SystemExit(main())
