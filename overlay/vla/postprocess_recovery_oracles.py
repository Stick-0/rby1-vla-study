#!/usr/bin/env python3
"""Wait for 500 recovery episodes, inspect, export/validate, and publish a verified merge.

--dry-plan is read-only and never treats pilot completion as dataset completion.
Incomplete archives stay outside all export inputs. This script never trains or
evaluates a policy and never modifies the baseline dataset.
"""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import time

from collect_recovery_oracles import SOURCES, VLA, now, validate, write_json
from postprocess_oracles import Pipeline as BasePipeline, check_export

TASKS = [f"T{i}" for i in range(1, 11)]
TARGET = 50
DATASET = VLA / "datasets/vla_lab_recovery_20261127"
COLLECTION = VLA / "runs/recovery_oracle_20261127"
RUN = VLA / "runs/postprocess_recovery_20261127"


def read_json(path):
    return json.loads(path.read_text())


def journal(raw):
    path = raw / "oracle_attempts.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines(keepends=True)
            if line.strip() and line.endswith("\n")] if path.exists() else []


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def source_snapshots(collection):
    """Hash preserved source bytes; manifests alone are not trusted."""
    known = [read_json(p).get("source_sha256") for p in
             [collection / "status.json", *collection.glob("status_before_resume_*.json")]]
    snapshots = [collection / "source"]
    if (collection / "source_versions").exists():
        snapshots += sorted((collection / "source_versions").iterdir())
    accepted, evidence = [], []
    for snapshot in snapshots:
        if not snapshot.is_dir():
            continue
        require(all((snapshot / name).is_file() for name in SOURCES), f"Incomplete source snapshot: {snapshot}")
        hashes = {name: hashlib.sha256((snapshot / name).read_bytes()).hexdigest() for name in SOURCES}
        manifest = snapshot / "manifest.json"
        if manifest.exists():
            require(read_json(manifest) == hashes, f"Source manifest differs from bytes: {snapshot}")
            version = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
            require(snapshot.name == version, f"Source version differs from manifest: {snapshot}")
        else:
            require(snapshot.name == "source" and hashes in known, f"Unregistered legacy snapshot: {snapshot}")
        if hashes not in accepted:
            accepted.append(hashes)
        evidence.append({"path": str(snapshot), "source_sha256": hashes})
    require(bool(accepted), "No verified recovery source snapshots")
    return accepted, evidence


def collection_state(collection, dataset):
    state = read_json(collection / "status.json")
    require(Path(state["dataset_root"]).resolve() == dataset, "Collection/dataset path mismatch")
    require(state["target_per_task"] == TARGET and state["seed_start"] == 1000,
            "Expected frozen collection target 50/task and seed start 1000")
    require(set(state["tasks"]) == set(TASKS), "Expected exactly T1..T10")
    return state


def dry_plan(collection, dataset):
    state = collection_state(collection, dataset)
    _, evidence = source_snapshots(collection)
    counts = {task: sum(bool(row["saved"]) for row in journal(dataset / task / "oracle_raw")) for task in TASKS}
    ready = (state["status"] == "complete" and all(count == TARGET for count in counts.values())
             and all(state["tasks"][task]["status"] == "complete" for task in TASKS))
    return {"status": "ready_for_raw_validation" if ready else "waiting_for_collection",
            "collection_status": state["status"], "ready": ready, "saved_per_task": counts,
            "total_saved": sum(counts.values()), "required_episodes": 500,
            "dataset_root": str(dataset), "merged_output": str(dataset / "merged/RBY1-T1-T10-Recovery"),
            "verified_source_snapshots": evidence, "commands_executed": False,
            "steps": ["validate_all_raw_and_exclude_archives", "export_each_task_with_validate",
                      "merge_to_staging", "verify_numeric_metadata_and_video", "atomic_publish"]}


def recovery_categories(events):
    """Event-derived episode flags; categories overlap and are not causal labels."""
    flags = {"recovered": False, "margin_retry": False, "placement_or_grasp_retry": False,
             "other_retry": False}
    for event in events:
        name = event["event"]
        repeated = (event.get("attempt", 0) > 1 or "retry" in name or "failed" in name
                    or (name == "plan_start" and event.get("cycle", 1) > 1)
                    or name == "latched_then_undone")
        if not repeated:
            continue
        flags["recovered"] = True
        skill = str(event.get("skill", ""))
        reason = str(event.get("reason", ""))
        if ("drawer_open" in name or skill == "drawer_open" or "opening_margin" in reason):
            flags["margin_retry"] = True
        elif (name in {"lift_failed", "placement_failed", "grasp_failed"}
              or any(word in skill for word in ("rim_place", "bottle", "pick", "place"))):
            flags["placement_or_grasp_retry"] = True
        else:
            flags["other_retry"] = True
    return flags


def inspect_raw(raw, task, accepted, expected_count=TARGET):
    """Reuse collector validation, then check frozen semantics and excluded archives."""
    result = validate(raw, task, expected_count, accepted)
    rows = journal(raw)
    saved = [row for row in rows if row["saved"]]
    raw_summary = read_json(raw / "oracle_summary.json")
    require(raw_summary["task"] == task and raw_summary["status"] == "complete"
            and raw_summary["saved"] == raw_summary["target"] == expected_count
            and raw_summary["attempts"] == len(rows), f"{task}: raw collection summary mismatch")
    names = {row["raw"] for row in saved}
    require(names == {p.name for p in raw.glob("episode-*")}, f"{task}: saved episode mismatch")
    counts = {name: 0 for name in ("recovered", "margin_retry", "placement_or_grasp_retry", "other_retry")}
    episode_results, archive_results = [], []
    for row in saved:
        episode = raw / row["raw"]
        require(episode.parent.resolve() == raw.resolve(), f"{task}: unsafe episode path")
        meta = read_json(episode / "episode.json")
        options = meta["oracle"]
        require(meta["task"] == task and meta["fps"] == 15, f"{task}: metadata mismatch")
        require(options["max_skill_attempts"] == 8 and options["max_seconds"] == 600.0
                and options["noise_injection"] is False and options["reset_within_episode"] is False,
                f"{task}: frozen recovery parameters changed")
        require(read_json(episode / "initial_state.json")["layout"]["seed"] == row["seed"], f"{task}: layout seed mismatch")
        summary = read_json(episode / "recovery_summary.json")
        events = [json.loads(line) for line in (episode / "recovery_events.jsonl").read_text().splitlines()]
        require(events == row["events"] == summary["events"], f"{task}: event journals differ")
        require(summary["seed"] == row["seed"] and summary["resets_within_episode"] == 0,
                f"{task}: recovery summary mismatch")
        require(all(0 <= e["frame"] <= row["frames"] for e in events), f"{task}: event frame outside episode")
        flags = recovery_categories(events)
        for key, value in flags.items():
            counts[key] += int(value)
        episode_results.append({"episode": row["raw"], "seed": row["seed"], "frames": row["frames"], **flags})
    archive_root = raw.parent / "oracle_incomplete"
    for row in rows:
        if row["saved"]:
            continue
        require(not row.get("raw") and bool(row.get("archive")), f"{task}: failed attempt missing archive")
        archive = Path(row["archive"]).resolve()
        require(archive.parent == archive_root.resolve(), f"{task}: archive not isolated from export inputs")
        meta = read_json(archive / "episode.json")
        require(meta["status"] == "quarantined" and meta["eligible_for_training"] is False
                and meta["success"] is False and meta["frames"] == row["frames"], f"{task}: archive eligibility mismatch")
        require(archive.name.removeprefix("attempt-") not in {n.removeprefix("episode-") for n in names},
                f"{task}: incomplete archive included in saved data")
        archive_results.append({"path": str(archive), "seed": row["seed"], "frames": row["frames"],
                                "eligible_for_training": False, "error": row.get("error")})
    require({p.resolve() for p in archive_root.glob("attempt-*")} == {Path(row["path"]) for row in archive_results},
            f"{task}: unjournaled incomplete archive requires inspection")
    return {**result, "recovered_episode_counts": counts, "episodes_detail": episode_results,
            "excluded_archives": archive_results}


class Pipeline(BasePipeline):
    def __init__(self, run, collection, dataset):
        super().__init__(run, collection)
        self.owns_pipeline_lock = False
        self.dataset = dataset
        self.final = dataset / "merged/RBY1-T1-T10-Recovery"
        self.state.update(dataset_root=str(dataset), merged_output=str(self.final),
                          seed_range=[1000, 1049], target_per_task=TARGET,
                          baseline_preserved=True, incomplete_archives_excluded=True)

    def wait_for_collection(self):
        self.state["status"] = "waiting_for_collection"
        while True:
            state = collection_state(self.collection, self.dataset)
            self.state["collection_progress"] = {"status": state["status"],
                "current_task": state.get("current_task"), "updated_at": state["updated_at"],
                "saved": sum(item.get("saved", 0) for item in state["tasks"].values())}
            self.update()
            if state["status"] == "complete":
                require(dry_plan(self.collection, self.dataset)["ready"], "Collection claims complete without 50 episodes per task")
                return
            if state["status"] in {"failed", "needs_diagnosis"}:
                raise RuntimeError(f"Collection needs diagnosis; no exports started: {state.get('error')}")
            try:
                os.kill(int(state["pid"]), 0)
            except ProcessLookupError:
                if collection_state(self.collection, self.dataset)["status"] == "complete":
                    continue
                raise RuntimeError("Collection stopped without complete status")
            time.sleep(15)

    def execute(self):
        with ExitStack() as stack:
            for path in (VLA / "runs/.oracle_postprocess.lock",):
                lock = stack.enter_context(path.open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.owns_pipeline_lock = True
            self.wait_for_collection()
            sequence = stack.enter_context((VLA / "runs/.oracle_sequence.lock").open("a"))
            while True:
                try:
                    fcntl.flock(sequence, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(5)
            require(dry_plan(self.collection, self.dataset)["ready"], "Collection changed before raw validation")
            accepted, evidence = source_snapshots(self.collection)
            self.state["status"] = "checking_raw_data"
            self.update()
            reports = {}
            for task in TASKS:
                raw = self.dataset / task / "oracle_raw"
                lock = stack.enter_context((raw / ".collection.lock").open("r"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                reports[task] = inspect_raw(raw, task, accepted)
                self.state["tasks"][task].update(raw_validation=reports[task])
            counts = {key: sum(report["recovered_episode_counts"][key] for report in reports.values())
                      for key in next(iter(reports.values()))["recovered_episode_counts"]}
            raw_report = {"status": "PASS", "episodes": 500, "seeds_per_task": [1000, 1049],
                          "source_snapshots": evidence, "tasks": reports, "recovered_episode_counts": counts,
                          "category_note": "Episode flags overlap; margin_retry means drawer opening margin, placement_or_grasp_retry is distinct. Incomplete archived attempts are excluded."}
            write_json(self.run / "raw_validation.json", raw_report)
            self.state["recovered_episode_counts"] = counts
            require(shutil.disk_usage(self.dataset).free >= 30 * 1024**3, "Less than 30 GiB free before export")
            inputs = []
            for task in TASKS:
                output = self.dataset / task / "oracle"
                self.state.update(status="exporting_and_validating", current_task=task)
                info = self.state["tasks"][task]
                info.update(status="running", exported=0, output=str(output))
                if output.exists():
                    config = read_json(output / "meta/keyboard_collection.json")
                    require(config["task"] == task and config["export_format"] == "rby1", "Existing export provenance differs")
                    history = read_json(output / "meta/keyboard_episodes.json")
                    raw = output.with_name("oracle_raw")
                    valid = {r["raw"].removeprefix("episode-") for r in journal(raw) if r["saved"]}
                    require(all(h["raw_episode_id"] in valid and Path(h["raw_directory"]).resolve() == raw / ("episode-" + h["raw_episode_id"]) for h in history), "Existing export contains foreign episodes")
                    require(not (output / "meta/keyboard_export_in_progress.json").exists(), "Interrupted export requires inspection")
                step = self.step(f"export_{task}", ["./export_dataset.sh", "--output", output,
                                 "--format", "rby1", "--validate"], output)
                require((output.parent / "validation.json").stat().st_mtime_ns >= step["started_ns"], "Stale export validation")
                info.update(status="complete", exported=TARGET, **check_export(output, task, TARGET))
                inputs.append(output)
                self.update()
            self.state.update(status="merging", current_task=None)
            self.update()
            self.final.parent.mkdir(parents=True, exist_ok=True)
            staging = self.final.with_name(self.final.name + ".building")
            require(not self.final.exists() and not staging.exists(), "Merge output/staging exists; preserved for inspection")
            input_bytes = sum(p.stat().st_size for root in inputs for p in root.rglob("*") if p.is_file())
            require(shutil.disk_usage(self.dataset).free >= 2 * input_bytes + 10 * 1024**3, "Insufficient merge disk space")
            self.step("merge", ["./run_python.sh", "vla_lab/scripts/merge_datasets.py", "--inputs", *inputs, "--output", staging])
            self.state["status"] = "verifying_merge"
            report_path = self.run / "merged_validation.json"
            self.step("verify_merge", ["./run_python.sh", VLA / "verify_merged_oracles.py", "--root", staging,
                      "--inputs", *inputs, "--report", report_path])
            report = read_json(report_path)
            require(report["status"] == "PASS" and report["episodes"] == 500 and report["tasks"] == 10, "Merged validation failed")
            require(report["frames"] == sum(r["frames"] for r in reports.values()), "Merged frame count differs from raw")
            self.step("summarize", ["./run_python.sh", "vla_lab/scripts/summarize_dataset.py", "--root", staging,
                      "--json", self.run / "dataset_summary.json"])
            require({r["task"]: r["episodes"] for r in read_json(self.run / "dataset_summary.json")} == {t: TARGET for t in TASKS}, "Merged task balance differs")
            require(not self.final.exists(), "Merge destination appeared during verification")
            staging.rename(self.final)
            report.update(root=str(self.final), verified_before_publication_at=str(staging),
                          recovered_episode_counts=counts, raw_validation=str(self.run / "raw_validation.json"))
            write_json(report_path, report)
            self.state.update(status="complete", current_step=None, finished_at=now(), total_episodes=500,
                              total_frames=report["frames"], validation=str(report_path))
            self.update()


    def abort(self, exc):
        # A duplicate launcher must not overwrite the active launcher's status.
        if self.owns_pipeline_lock:
            super().abort(exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--collection-run", type=Path, default=COLLECTION)
    parser.add_argument("--dataset-root", type=Path, default=DATASET)
    parser.add_argument("--dry-plan", action="store_true", help="Read-only readiness/provenance inspection; never export")
    args = parser.parse_args()
    run, collection, dataset = args.run_dir.resolve(), args.collection_run.resolve(), args.dataset_root.resolve()
    baseline = (VLA / "datasets/vla_lab").resolve()
    require(dataset != baseline and not dataset.is_relative_to(baseline) and not baseline.is_relative_to(dataset),
            "Recovery processing must not overlap baseline data")
    require(run != collection and not run.is_relative_to(dataset), "Run logs must be separate from collection and datasets")
    require(not run.is_relative_to(baseline) and not baseline.is_relative_to(run), "Run logs must not overlap baseline data")
    if args.dry_plan:
        print(json.dumps(dry_plan(collection, dataset), ensure_ascii=False, indent=2))
        return
    run.mkdir(parents=True, exist_ok=True)
    require(not (run / "status.json").exists() or read_json(run / "status.json").get("status") != "complete",
            "This postprocess run is already complete")
    pipeline = Pipeline(run, collection, dataset)
    def stop(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        pipeline.execute()
    except BaseException as exc:
        pipeline.abort(exc)
        raise


if __name__ == "__main__":
    main()
