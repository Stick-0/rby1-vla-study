#!/usr/bin/env python3
"""Wait for all 500 raw demos, export and validate each task, then merge and verify."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from collect_remaining_oracles import ROOT, VLA, attempts, now, validate, write_json

TASKS = [f"T{i}" for i in range(1, 11)]
FINAL = ROOT / "merged/RBY1-T1-T10-Oracle"


def check_export(output, expected_task, expected_count=50):
    info = json.loads((output / "meta/info.json").read_text())
    report = json.loads((output.parent / "validation.json").read_text())
    history = json.loads((output / "meta/keyboard_episodes.json").read_text())
    config = json.loads((output / "meta/keyboard_collection.json").read_text())
    raw = output.with_name(output.name + "_raw")
    rows = [r for r in attempts(raw) if r["saved"]]
    expected_frames = sum(r["frames"] for r in rows)
    assert config["task"] == expected_task and config["export_format"] == "rby1"
    assert info["codebase_version"] == "v3.0" and info["robot_type"] == "rby1"
    assert info["total_episodes"] == report["episodes"] == len(history) == len(rows) == expected_count
    assert info["total_frames"] == report["frames"] == expected_frames
    assert info["total_tasks"] == 1 and info["fps"] == report["fps"] == 15
    assert report["format"] == "rby1"
    assert report["numeric_arrays_exact_to_raw"] is True and report["all_video_frame_counts_match"] is True
    assert len(report["episode_checks"]) == expected_count and report["max_raw_to_video_mse"] < 50
    assert not (output / "meta/keyboard_export_in_progress.json").exists()
    assert [h["episode_index"] for h in history] == list(range(expected_count))
    assert {h["raw_episode_id"] for h in history} == {r["raw"].removeprefix("episode-") for r in rows}
    for entry in history:
        assert Path(entry["raw_directory"]).resolve() == raw / ("episode-" + entry["raw_episode_id"])
        assert entry["success"] is True and entry["success_original"] is True
        assert entry["format"] == "rby1" and not entry.get("is_smoke_test", False)
    for key in ("action", "observation.state"):
        assert info["features"][key]["shape"] == [16]
    videos = {key: value for key, value in info["features"].items() if value["dtype"] == "video"}
    assert set(videos) == {f"observation.images.{name}" for name in ("front", "right", "left")}
    assert all(v["info"]["video.codec"] == "av1" for v in videos.values())
    return {"episodes": expected_count, "frames": expected_frames, "validation": str(output.parent / "validation.json")}


class Pipeline:
    def __init__(self, run, collection):
        self.run = run
        self.collection = collection
        self.child = None
        self.state = {"status": "starting", "pid": os.getpid(), "started_at": now(),
                      "collection_run": str(collection), "dataset_root": str(ROOT),
                      "merged_output": str(FINAL), "tasks": {task: {"status": "queued"} for task in TASKS},
                      "steps": {}}

    def update(self):
        self.state["updated_at"] = now()
        write_json(self.run / "status.json", self.state)

    def wait_for_collection(self):
        self.state["status"] = "waiting_for_collection"
        while True:
            collection = json.loads((self.collection / "status.json").read_text())
            self.state["collection_progress"] = {
                "status": collection["status"], "current_task": collection.get("current_task"),
                "saved": sum(t.get("summary", {}).get("saved", t.get("saved", 0)) for t in collection["tasks"].values()),
                "updated_at": collection["updated_at"]}
            self.update()
            if collection["status"] == "complete":
                assert all(collection["tasks"][t]["status"] == "complete" for t in TASKS)
                return
            if collection["status"] == "failed":
                raise RuntimeError(f"Collection failed: {collection.get('error')}; see {self.collection}")
            try:
                os.kill(int(collection["pid"]), 0)
            except ProcessLookupError:
                # The collector may have published completion after our first read.
                if json.loads((self.collection / "status.json").read_text())["status"] == "complete":
                    continue
                raise RuntimeError("Collection process stopped without a complete status")
            time.sleep(15)

    def step(self, name, command, progress_output=None):
        full = ["/bin/bash", "--noprofile", "--norc", "-c",
                'source "$1" && shift && exec "$@"', "vla-postprocess", str(VLA / "activate.sh"), *map(str, command)]
        info = {"status": "running", "started_at": now(), "started_ns": time.time_ns(),
                "command": full, "log": str(self.run / f"{name}.log")}
        self.state["current_step"] = name
        self.state["steps"][name] = info
        self.update()
        print(f"{now()} START {name}", flush=True)
        with Path(info["log"]).open("ab", buffering=0) as log:
            log.write(f"\n--- {now()} {name} ---\n".encode())
            self.child = subprocess.Popen(full, cwd=VLA.parent, stdin=subprocess.DEVNULL,
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                          env=dict(os.environ, PYTHONUNBUFFERED="1"))
            info["pid"] = self.child.pid
            while self.child.poll() is None:
                if progress_output is not None:
                    try:
                        history = json.loads((progress_output / "meta/keyboard_episodes.json").read_text())
                        self.state["tasks"][progress_output.parent.name]["exported"] = len(history)
                    except (FileNotFoundError, json.JSONDecodeError):
                        pass
                self.update()
                time.sleep(10)
            code = self.child.returncode
            self.child = None
        (self.run / f"{name}.exit_code").write_text(f"{code}\n")
        info.update(exit_code=code, finished_at=now(), status="complete" if code == 0 else "failed")
        self.update()
        if code != 0:
            raise RuntimeError(f"{name} exited with {code}; see {info['log']}")
        print(f"{now()} COMPLETE {name}", flush=True)
        return info

    def execute(self):
        with ExitStack() as stack:
            lock = stack.enter_context((VLA / "runs/.oracle_postprocess.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.wait_for_collection()
            # Own the locks, then recheck completion, so no new writer can start.
            lock = stack.enter_context((VLA / "runs/.oracle_sequence.lock").open("a"))
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    self.update()
                    time.sleep(5)
            assert json.loads((self.collection / "status.json").read_text())["status"] == "complete"
            self.state["status"] = "checking_raw_data"
            self.update()
            for task in TASKS:
                raw = ROOT / task / "oracle_raw"
                lock = stack.enter_context((raw / ".collection.lock").open("r"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                validate(raw, task)
            if shutil.disk_usage(ROOT).free < 30 * 1024 ** 3:
                raise RuntimeError("Less than 30 GiB free before export")
            inputs = []
            for task in TASKS:
                self.state.update(status="exporting_and_validating", current_task=task)
                output = ROOT / task / "oracle"
                info = self.state["tasks"][task]
                info.update(status="running", exported=0, output=str(output))
                # Existing completed episodes may be resumed only with matching provenance.
                if output.exists():
                    config = json.loads((output / "meta/keyboard_collection.json").read_text())
                    assert config["task"] == task and config["export_format"] == "rby1"
                    history = json.loads((output / "meta/keyboard_episodes.json").read_text())
                    raw = output.with_name("oracle_raw")
                    valid_ids = {r["raw"].removeprefix("episode-") for r in attempts(raw) if r["saved"]}
                    assert all(h["raw_episode_id"] in valid_ids and Path(h["raw_directory"]).resolve() == raw / ("episode-" + h["raw_episode_id"]) for h in history)
                    assert not (output / "meta/keyboard_export_in_progress.json").exists()
                step = self.step(f"export_{task}", ["./export_dataset.sh", "--output", output,
                                                  "--format", "rby1", "--validate"], output)
                assert (output.parent / "validation.json").stat().st_mtime_ns >= step["started_ns"]
                info.update(status="complete", exported=50, **check_export(output, task))
                inputs.append(output)
                self.update()
            self.state.update(status="merging", current_task=None)
            self.update()
            FINAL.parent.mkdir(parents=True, exist_ok=True)
            staging = FINAL.with_name(FINAL.name + ".building")
            if FINAL.exists() or staging.exists():
                raise RuntimeError(f"Merge destination already exists; preserved for inspection: {FINAL} / {staging}")
            input_bytes = sum(p.stat().st_size for root in inputs for p in root.rglob("*") if p.is_file())
            if shutil.disk_usage(ROOT).free < 2 * input_bytes + 10 * 1024 ** 3:
                raise RuntimeError("Insufficient disk space for merge and temporary video files")
            self.step("merge", ["./run_python.sh", "vla_lab/scripts/merge_datasets.py", "--inputs", *inputs, "--output", staging])
            self.state["status"] = "verifying_merge"
            report_path = self.run / "merged_validation.json"
            self.step("verify_merge", ["./run_python.sh", VLA / "verify_merged_oracles.py", "--root", staging,
                                       "--inputs", *inputs, "--report", report_path])
            report = json.loads(report_path.read_text())
            assert report["status"] == "PASS" and report["episodes"] == 500 and report["tasks"] == 10
            self.step("summarize", ["./run_python.sh", "vla_lab/scripts/summarize_dataset.py", "--root", staging,
                                    "--json", self.run / "dataset_summary.json"])
            rows = json.loads((self.run / "dataset_summary.json").read_text())
            assert {row["task"]: row["episodes"] for row in rows} == {task: 50 for task in TASKS}
            assert not FINAL.exists(), f"Destination appeared during merge: {FINAL}"
            staging.rename(FINAL)
            report.update(root=str(FINAL), verified_before_publication_at=str(staging))
            write_json(report_path, report)
            self.state.update(status="complete", current_step=None, finished_at=now(),
                              total_episodes=500, total_frames=report["frames"], validation=str(report_path))
            self.update()
            print(f"{now()} COMPLETE: {FINAL}", flush=True)

    def abort(self, exc):
        if self.child is not None and self.child.poll() is None:
            os.killpg(self.child.pid, signal.SIGTERM)
            try:
                self.child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(self.child.pid, signal.SIGKILL)
                self.child.wait()
        task = self.state.get("current_task")
        if task:
            self.state["tasks"][task]["status"] = "failed"
        self.state.update(status="failed", error=repr(exc), finished_at=now())
        self.update()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--collection-run", required=True, type=Path)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    pipeline = Pipeline(args.run_dir.resolve(), args.collection_run.resolve())

    def stop(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, stop)
    try:
        pipeline.execute()
    except BaseException as exc:
        pipeline.abort(exc)
        raise


if __name__ == "__main__":
    main()
