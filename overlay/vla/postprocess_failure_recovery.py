#!/usr/bin/env python3
"""Export the verified25+25 mix, merge, verify and atomically publish. CPU only."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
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

import collect_failure_recovery_sequence as seq
import run_failure_recovery_collection as master

VLA, PROJECT, TASKS = seq.VLA, seq.PROJECT, seq.TASKS
DEFAULT_COLLECTION = VLA / "runs/failure_recovery_20261128"
DEFAULT_DATASET = VLA / "datasets/vla_lab_failure_recovery_20261128"
DEFAULT_RUN = VLA / "runs/postprocess_failure_recovery_20261129"
MERGED_NAME = "RBY1-T1-T10-FailureRecovery"


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sources():
    paths = [Path(__file__), VLA / "activate.sh", VLA / "verify_merged_oracles.py",
             VLA / "failure_recovery_io.py", Path(seq.__file__), Path(master.__file__),
             PROJECT / "export_dataset.sh", PROJECT / "run_python.sh", PROJECT / "selected_tasks.csv"]
    paths += [PROJECT / "scripts" / name for name in (
        "export_dataset.py", "export_keyboard_episode.py", "validate_keyboard_dataset.py",
        "rby1_format.py", "replay_success_original.py", "success_original.py", "vendor/original_predicates.py")]
    paths += [PROJECT / "vla_lab/scripts" / name for name in ("merge_datasets.py", "summarize_dataset.py")]
    paths += [VLA.parent / "lerobot/src/lerobot/datasets" / name for name in (
        "lerobot_dataset.py", "aggregate.py", "video_utils.py", "compute_stats.py", "utils.py", "image_writer.py")]
    return {str(p): seq.sha(p) for p in paths}


def inspect_inputs(collection, dataset, validate_numeric=False):
    status_path = collection / "t7_supplement_20261129/supervisor_status.json"
    status = seq.read(status_path)
    final_path = collection / "t7_supplement_20261129/final_collection_validation.json"
    seq.require(status.get("status") == "complete" and status.get("validated_episodes") == 500
                and Path(status["validation"]).resolve() == final_path
                and seq.sha(final_path) == status["validation_sha256"], "Final collection receipt is not complete/unchanged")
    strict = seq.read(final_path)
    seq.require(strict.get("status") == "PASS" and strict.get("episodes") == 500
                and strict.get("tasks") == TASKS and strict["dataset_root"] == str(dataset), "Full500 raw validation missing")
    expected = {Path(e.get("episode", e.get("destination_raw", ""))).resolve(): e
                for task in strict["results"] for e in task["episodes"]}
    seq.require(len(expected) == 500, "Strict report episode IDs duplicate")
    if validate_numeric:
        sys.path.insert(0, str(PROJECT / "scripts"))
        from failure_recovery_io import validate_raw
    inventory, tasks = {}, {}
    for task in TASKS:
        raw = dataset / task / "oracle_raw"
        seq.require(raw.is_dir() and not raw.is_symlink() and not list(raw.glob("pending-*")), f"{task}: unsafe/incomplete raw root")
        paths = sorted(raw.glob("episode-*"))
        seq.require(len(paths) == 50 and all(p.is_dir() and not p.is_symlink() for p in paths), f"{task}: expected50 raw episodes")
        origins, frames, evaluators = Counter(), 0, set()
        for path in paths:
            path = path.resolve()
            metadata = seq.read(path / "episode.json")
            origin = metadata.get("mix_origin")
            seq.require(path in expected and origin in {"baseline", "induced_recovery"}
                        and expected[path]["status"] == "PASS" and expected[path]["mix_origin"] == origin,
                        f"Unverified raw episode: {path}")
            seq.require(metadata["task"] == task and metadata["status"] == "saved" and metadata["success_original"] is True
                        and metadata["success"] is True and metadata.get("eligible_for_training") is True
                        and metadata["fps"] == 15 and metadata.get("profile") == "rby1", "Raw eligibility/schema mismatch")
            trajectory_sha = seq.sha(path / "trajectory.npz")
            seq.require(trajectory_sha == expected[path]["trajectory_sha256"], f"Validated trajectory changed: {path}")
            seed = seq.read(path / "initial_state.json")["layout"]["seed"]
            seq.require(0 <= seed < 10000, "Held-out evaluation seed in training raw")
            record = {"task": task, "raw_directory": str(path), "raw_episode_id": metadata["episode_id"],
                      "mix_origin": origin, "frames": metadata["frames"], "training_seed": seed,
                      "failed_policy_actions_in_training": 0, "trajectory_sha256": trajectory_sha}
            files = ["episode.json", "trajectory.npz", "initial_state.json", "success_state.jsonl"]
            if origin == "induced_recovery":
                provenance = seq.read(path / "failure_recovery_provenance.json")
                seq.require(provenance["failed_policy_actions_in_training"] == provenance["resets_within_episode"] == 0
                            and provenance["binary_gripper_commands_exact"] is True and provenance["gate"]["passed"] is True,
                            "Correction suffix includes failure actions/reset/invalid gate")
                record.update(case_id=provenance["case"]["id"], failure_object=provenance["case"]["object"],
                              expert_handoff_frame=provenance["expert_handoff_frame"],
                              training_start_frame=provenance["training_start_frame"],
                              full_audit=provenance["full_audit"])
                files += ["failure_recovery_provenance.json", "handoff_state.json"]
            else:
                files.append("baseline_provenance.json")
            record["raw_files_sha256"] = {name: seq.sha(path / name) for name in files}
            if validate_numeric:
                validate_raw(path, origin)
            inventory[str(path)] = record
            origins[origin] += 1
            frames += metadata["frames"]
            evaluators.add(digest_json(metadata["success_evaluator"]))
        seq.require(origins == {"baseline": 25, "induced_recovery": 25} and len(evaluators) == 1, f"{task}: mix/evaluator mapping differs")
        tasks[task] = {"episodes": 50, "baseline": 25, "recovery": 25, "frames": frames}
    seq.require(set(inventory) == {str(p) for p in expected}, "Raw input set differs from strict500 report")
    frames = sum(t["frames"] for t in tasks.values())
    seq.require(frames == strict["frames"], "Raw frames differ from strict receipt")
    return {"status": "PASS", "episodes": 500, "baseline": 250, "recovery": 250, "frames": frames,
            "tasks": tasks, "source_final_validation": {"path": str(final_path), "sha256": seq.sha(final_path)},
            "raw_inventory_sha256": digest_json(inventory), "inventory": inventory,
            "validation_note": "Reuses completed full source/pixel/snapshot official-success validation; current numeric arrays and raw metadata rechecked before export. No simulation from reset for partial suffixes."}


def check_export(output, task, inventory):
    info = seq.read(output / "meta/info.json")
    validation = seq.read(output.parent / "validation.json")
    history = seq.read(output / "meta/keyboard_episodes.json")
    config = seq.read(output / "meta/keyboard_collection.json")
    records = {r["raw_episode_id"]: r for r in inventory.values() if r["task"] == task}
    frames = sum(r["frames"] for r in records.values())
    seq.require(config["task"] == task and config["export_format"] == "rby1" and info["robot_type"] == "rby1"
                and info["codebase_version"] == "v3.0" and info["total_tasks"] == 1, "Export task/format mismatch")
    seq.require(info["total_episodes"] == validation["episodes"] == len(history) == 50
                and info["total_frames"] == validation["frames"] == frames and info["fps"] == validation["fps"] == 15,
                "Export counts/FPS differ")
    seq.require(validation["numeric_arrays_exact_to_raw"] is True and validation["all_video_frame_counts_match"] is True
                and len(validation["episode_checks"]) == 50 and validation["max_raw_to_video_mse"] < 50,
                "Export raw numeric/video validation failed")
    seq.require([h["episode_index"] for h in history] == list(range(50))
                and {h["raw_episode_id"] for h in history} == set(records), "Export raw IDs/order invalid")
    for entry in history:
        record = records[entry["raw_episode_id"]]
        seq.require(Path(entry["raw_directory"]).resolve() == Path(record["raw_directory"])
                    and entry["frames"] == record["frames"] and entry["success_original"] is True
                    and entry["success"] is True and not entry.get("is_smoke_test"), "Foreign or invalid exported episode")
    seq.require(not (output / "meta/keyboard_export_in_progress.json").exists(), "Incomplete export")
    seq.require(all(info["features"][k]["shape"] == [16] for k in ("action", "observation.state")), "Expected16-D numeric features")
    videos = {k:v for k,v in info["features"].items() if v["dtype"] == "video"}
    seq.require(set(videos) == {f"observation.images.{cam}" for cam in ("front", "right", "left")}
                and all(v["info"]["video.codec"] == "av1" for v in videos.values()), "Camera/codec schema differs")
    return history


class Pipeline:
    def __init__(self, args):
        self.args = args
        self.final = args.dataset_root / "merged" / MERGED_NAME
        self.child = self.child_identity = None
        self.spawning = False
        self.deferred_signal = None
        self.source_hashes = sources()
        self.evidence_hashes = {}
        self.state = {"status": "starting", "pid": os.getpid(), "started_at": seq.now(), "steps": {},
                      "dataset_root": str(args.dataset_root), "collection_run": str(args.collection_run),
                      "merged_output": str(self.final), "tasks": {t: {"status": "queued"} for t in TASKS}}

    def update(self):
        self.state["updated_at"] = seq.now()
        seq.write(self.args.run_dir / "status.json", self.state)

    def guard(self):
        marker = master.cancellation([self.args.run_dir, self.args.dataset_root, self.args.collection_run])
        if marker:
            raise master.Cancelled(marker)
        seq.require(sources() == self.source_hashes, "Frozen conversion source changed")
        for path, digest in self.evidence_hashes.items():
            seq.require(seq.sha(path) == digest, f"Final raw validation receipt changed: {path}")
        free = shutil.disk_usage(self.args.dataset_root).free / 1024**3
        self.state["free_disk_gib"] = free
        seq.require(free >= 30, f"Disk guard: {free:.2f}GiB available; require30GiB")

    def interrupt(self, signum, frame):
        if self.spawning:
            self.deferred_signal = signum
        else:
            raise KeyboardInterrupt(f"signal {signum}")

    def step(self, name, command, output=None):
        self.guard()
        full = ["/bin/bash", "--noprofile", "--norc", "-c", 'source "$1" && shift && exec "$@"',
                "failure-mix-postprocess", str(VLA / "activate.sh"), *map(str, command)]
        entry = {"status": "running", "command": full, "started_ns": time.time_ns(),
                 "started_at": seq.now(), "log": str(self.args.run_dir / f"{name}.log")}
        self.state["steps"][name] = entry
        self.state["current_step"] = name
        self.update()
        with Path(entry["log"]).open("ab", buffering=0) as log:
            self.spawning = True
            try:
                self.child = subprocess.Popen(full, cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=log,
                                              stderr=subprocess.STDOUT, start_new_session=True,
                                              env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1"))
                self.child_identity = seq.process_identity(self.child.pid)
                entry["process_identity"] = self.child_identity
                self.update()
            finally:
                self.spawning = False
            if self.deferred_signal is not None:
                raise KeyboardInterrupt(f"deferred signal {self.deferred_signal}")
            while self.child.poll() is None:
                self.guard()
                if output and (output / "meta/keyboard_episodes.json").exists():
                    self.state["tasks"][output.parent.name]["exported"] = len(seq.read(output / "meta/keyboard_episodes.json"))
                self.update()
                time.sleep(5)
            code = self.child.returncode
            self.child = self.child_identity = None
        entry.update(status="complete" if code == 0 else "failed", exit_code=code, finished_at=seq.now())
        self.update()
        seq.require(code == 0, f"{name} exited{code}: {entry['log']}")
        return entry

    def execute(self):
        a = self.args
        with ExitStack() as locks:
            for path in (VLA / "runs/.oracle_postprocess.lock", VLA / "runs/.oracle_sequence.lock"):
                lock = locks.enter_context(path.open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            seq.require(not (a.run_dir / "status.json").exists(), "Existing postprocess status; refuse implicit restart")
            for task in TASKS:
                lock = locks.enter_context((a.dataset_root / task / "oracle_raw/.collection.lock").open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                seq.require(not (a.dataset_root / task / "oracle").exists(), f"{task}: export exists; preserve for review")
            seq.require(not self.final.exists() and not self.final.with_name(MERGED_NAME + ".building").exists(), "Merged output/staging exists")
            self.guard()
            for path, digest in self.source_hashes.items():
                dest = a.run_dir / "source" / Path(path).relative_to(VLA.parent)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
            seq.write(a.run_dir / "source_manifest.json", self.source_hashes)
            self.state["status"] = "checking_raw_data"
            self.update()
            raw = inspect_inputs(a.collection_run, a.dataset_root, validate_numeric=True)
            self.evidence_hashes[raw["source_final_validation"]["path"]] = raw["source_final_validation"]["sha256"]
            seq.write(a.run_dir / "raw_validation.json", raw)
            inputs, mapping = [], []
            for task in TASKS:
                output = a.dataset_root / task / "oracle"
                self.state.update(status="exporting_and_validating", current_task=task)
                self.state["tasks"][task].update(status="running", output=str(output), exported=0)
                step = self.step(f"export_{task}", ["./export_dataset.sh", "--output", output,
                                 "--raw-root", output.with_name("oracle_raw"), "--format", "rby1", "--validate"], output)
                seq.require((output.parent / "validation.json").stat().st_mtime_ns >= step["started_ns"], "Stale export validation")
                history = check_export(output, task, raw["inventory"])
                for entry in history:
                    record = dict(raw["inventory"][str(Path(entry["raw_directory"]).resolve())])
                    record.update(episode_index=len(mapping), task_episode_index=entry["episode_index"])
                    mapping.append(record)
                self.state["tasks"][task].update(status="complete", exported=50, frames=raw["tasks"][task]["frames"])
                inputs.append(output)
                self.update()
            input_bytes = sum(p.stat().st_size for root in inputs for p in root.rglob("*") if p.is_file())
            seq.require(shutil.disk_usage(a.dataset_root).free >= 30 * 1024**3 + 2 * input_bytes, "Insufficient merge headroom above30GiB reserve")
            staging = self.final.with_name(MERGED_NAME + ".building")
            self.final.parent.mkdir(parents=True, exist_ok=True)
            self.state.update(status="merging", current_task=None)
            self.step("merge", ["./run_python.sh", "vla_lab/scripts/merge_datasets.py", "--inputs", *inputs,
                               "--output", staging, "--repo-id", "local/" + MERGED_NAME])
            self.state["status"] = "verifying_merge"
            report_path = a.run_dir / "merged_validation.json"
            self.step("verify_merge", ["./run_python.sh", VLA / "verify_merged_oracles.py", "--root", staging,
                                       "--inputs", *inputs, "--report", report_path])
            report = seq.read(report_path)
            seq.require(report["status"] == "PASS" and report["episodes"] == 500 and report["tasks"] == 10
                        and report["frames"] == raw["frames"] and report["fps"] == 15, "Merged validation mismatch")
            self.step("summarize", ["./run_python.sh", "vla_lab/scripts/summarize_dataset.py", "--root", staging,
                                    "--json", a.run_dir / "dataset_summary.json"])
            seq.require({r["task"]: r["episodes"] for r in seq.read(a.run_dir / "dataset_summary.json")} == {t:50 for t in TASKS}, "Merged task balance differs")
            for record in raw["inventory"].values():
                for filename, digest in record["raw_files_sha256"].items():
                    seq.require(seq.sha(Path(record["raw_directory"]) / filename) == digest, "Raw payload/provenance changed during export")
            provenance = {"schema": "failure-recovery-export-v1", "episodes": mapping,
                          "baseline": 250, "recovery": 250, "failed_policy_actions_in_training": 0,
                          "source_final_validation": raw["source_final_validation"], "raw_inventory_sha256": raw["raw_inventory_sha256"]}
            seq.write(staging / "meta/failure_recovery_provenance.json", provenance)
            self.guard()
            staging.rename(self.final)
            provenance_path = self.final / "meta/failure_recovery_provenance.json"
            report.update(root=str(self.final), verified_before_publication_at=str(staging), baseline=250, recovery=250,
                          raw_validation=str(a.run_dir / "raw_validation.json"), raw_validation_sha256=seq.sha(a.run_dir / "raw_validation.json"),
                          input_provenance=str(provenance_path), input_provenance_sha256=seq.sha(provenance_path))
            seq.write(report_path, report)
            files = {p.relative_to(self.final).as_posix(): seq.sha(p) for p in sorted(self.final.rglob("*")) if p.is_file()}
            seq.write(a.run_dir / "output_manifest.json", {"dataset_root": str(self.final), "files": files,
                      "total_bytes": sum((self.final / p).stat().st_size for p in files), "created_at": seq.now()})
            self.guard()
            self.state.update(status="complete", current_step=None, finished_at=seq.now(), total_episodes=500,
                              total_frames=raw["frames"], validation=str(report_path),
                              output_manifest=str(a.run_dir / "output_manifest.json"))
            self.update()


def self_test():
    assert digest_json({"a":1,"b":2}) == digest_json({"b":2,"a":1})
    with tempfile.TemporaryDirectory(prefix="failure-export-test-") as temporary:
        p = Path(temporary)
        (p / "CANCEL_COLLECTION").write_text("test")
        assert master.cancellation([p / "child"])
        records = {"a": {"task": "T1", "mix_origin": "baseline"}, "b": {"task": "T1", "mix_origin": "induced_recovery"}}
        assert digest_json(records) != digest_json({"a":records["a"]})
    print("PASS: stable inventory digest, detects missing origin/episode, cancellation; no export/GPU")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    p.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--collection-run", type=Path, default=DEFAULT_COLLECTION)
    p.add_argument("--dry-plan", action="store_true")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return 0
    for key in ("run_dir", "dataset_root", "collection_run"):
        setattr(a, key, getattr(a, key).expanduser().resolve())
        seq.require_new_path(getattr(a, key))
    seq.require(a.dataset_root == DEFAULT_DATASET and a.collection_run == DEFAULT_COLLECTION
                and not a.run_dir.is_relative_to(a.dataset_root) and a.run_dir != a.collection_run,
                "Use only the authorized new mix and a separate postprocess run")
    if a.dry_plan:
        raw = inspect_inputs(a.collection_run, a.dataset_root)
        print(json.dumps({"status":"PLAN_ONLY", "ready":True, "episodes":raw["episodes"], "frames":raw["frames"],
                          "baseline":250,"recovery":250,"source_final_validation":raw["source_final_validation"],
                          "merged_output":str(a.dataset_root / "merged" / MERGED_NAME),
                          "source_files":len(sources()), "free_disk_gib":shutil.disk_usage(a.dataset_root).free / 1024**3,
                          "writes":False,"gpu":False}, indent=2))
        return 0
    a.run_dir.mkdir(parents=True, exist_ok=True)
    pipeline = Pipeline(a)
    signal.signal(signal.SIGTERM, pipeline.interrupt)
    signal.signal(signal.SIGINT, pipeline.interrupt)
    try:
        pipeline.execute()
    except BaseException as exc:
        seq.stop_owned_child(pipeline.child, pipeline.child_identity)
        # A competing launcher cannot overwrite the owner's live status.
        status = a.run_dir / "status.json"
        if not status.exists() or seq.read(status).get("pid") == os.getpid():
            pipeline.state.update(status="cancelled" if isinstance(exc, master.Cancelled) else "failed", error=repr(exc), finished_at=seq.now())
            pipeline.update()
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
