#!/usr/bin/env python3
"""Validate one episode per task, then collect the remaining continuous recovery demos."""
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
import time

VLA = Path(__file__).resolve().parent
PROJECT = VLA.parent / "lightwheel_rby1_transfer"
SOURCES = ["collect_oracle_recovery.py", "oracle_recovery.py", "oracle_recovery_pickplace.py",
           "oracle_recovery_articulated.py", "recovery_recorder.py", "oracle.py"]


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def validate(raw, task, target, accepted_hashes):
    import numpy as np
    rows = [json.loads(line) for line in (raw / "oracle_attempts.jsonl").read_text().splitlines()]
    saved = [row for row in rows if row["saved"]]
    assert len(saved) == target, (task, len(saved), target)
    assert [row["seed"] for row in saved] == list(range(1000, 1000 + target))
    assert len(list(raw.glob("episode-*"))) == target
    assert not list(raw.glob("pending-*"))
    for row in saved:
        assert row["task"] == task and row["resets_within_episode"] == 0
        assert row["source_sha256"] in accepted_hashes and not row["self_contacts"]
        episode = raw / row["raw"]
        meta = json.loads((episode / "episode.json").read_text())
        assert meta["status"] == "saved" and meta["success_original"] and meta["success"]
        assert meta["frames"] == row["frames"]
        assert meta["oracle"]["source_sha256"] == row["source_sha256"]
        with np.load(episode / "trajectory.npz") as data:
            count = row["frames"]
            assert all(len(data[key]) == count and np.isfinite(data[key]).all() for key in data.files)
            assert data["action"].shape == (count, 18)
            assert bool(data["success_original"][-1, 0])
            times = data["observation.sim_time"].reshape(-1)
            assert np.allclose(np.diff(times), 1 / 15, atol=1e-6)
        assert sum(1 for _ in (episode / "success_state.jsonl").open()) == count
        for camera in meta["cameras"]:
            assert len(list((episode / camera).glob("*.png"))) == count
        assert (episode / "recovery_events.jsonl").is_file()
        assert json.loads((episode / "recovery_summary.json").read_text())["final_raw_predicate"]
    return {"episodes": len(saved), "frames": sum(row["frames"] for row in saved),
            "recovery_events": sum(sum("retry" in e["event"] or "failed" in e["event"] for e in row["events"]) for row in saved)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--target", type=int, default=50)
    parser.add_argument("--retry-interrupted-seed", action="store_true",
                        help="After diagnosis/fix, start a NEW episode for the retained failed seed")
    args = parser.parse_args()
    run, dataset = args.run_dir.resolve(), args.dataset_root.resolve()
    run.mkdir(parents=True, exist_ok=True)
    dataset.mkdir(parents=True, exist_ok=True)
    lock = (VLA / "runs/.oracle_sequence.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    hashes = {name: hashlib.sha256((PROJECT / "vla_lab/scripts" / name).read_bytes()).hexdigest() for name in SOURCES}
    version = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    snapshots = run / "source_versions" / version
    snapshots.mkdir(parents=True, exist_ok=True)
    for name in SOURCES:
        shutil.copy2(PROJECT / "vla_lab/scripts" / name, snapshots / name)
    write_json(snapshots / "manifest.json", hashes)
    accepted_hashes = []
    prior_snapshots = [run / "source", *list((run / "source_versions").iterdir())]
    for snapshot in prior_snapshots:
        if all((snapshot / name).is_file() for name in SOURCES):
            accepted_hashes.append({name: hashlib.sha256((snapshot / name).read_bytes()).hexdigest() for name in SOURCES})
    prior_state = {}
    if (run / "status.json").exists():
        prior_state = json.loads((run / "status.json").read_text())
        shutil.copy2(run / "status.json", run / f"status_before_resume_{int(time.time())}.json")
    state = {"status": "starting", "started_at": prior_state.get("started_at", now()),
             "resumed_at": now() if prior_state else None, "pid": os.getpid(),
             "dataset_root": str(dataset), "target_per_task": args.target, "seed_start": 1000,
             "source_sha256": hashes, "source_version": version,
             "source_snapshots": str(snapshots),
             "tasks": {f"T{i}": {"status": "queued"} for i in range(1, 11)}}
    child = None

    def update():
        state["updated_at"] = now()
        write_json(run / "status.json", state)

    def stop(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    update()
    try:
        for target in dict.fromkeys([1, args.target]):
            phase = "pilot" if target == 1 else "collection"
            for number in range(1, 11):
                task = f"T{number}"
                raw = dataset / task / "oracle_raw"
                state.update(status=phase, current_task=task)
                info = state["tasks"][task]
                journal = raw / "oracle_attempts.jsonl"
                rows = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
                saved = sum(bool(row["saved"]) for row in rows)
                if saved >= target:
                    info.update(status="pilot_passed" if target == 1 else "complete",
                                validation=validate(raw, task, saved, accepted_hashes), saved=saved)
                    update()
                    continue
                assert all(hashlib.sha256((PROJECT / "vla_lab/scripts" / name).read_bytes()).hexdigest() == sha
                           for name, sha in hashes.items()), "Source changed while collection active"
                if shutil.disk_usage(dataset).free < 30 * 1024**3:
                    raise RuntimeError("Less than 30 GiB free")
                command = ["/bin/bash", "--noprofile", "--norc", "-c",
                           'source "$1" && exec ./vla_lab/collect_oracle_recovery.sh --task "$2" --num-demos "$3" --seed-start 1000 --output "$4" "${@:5}"',
                           "recovery-collection", str(VLA / "activate.sh"), task, str(target), str(dataset / task / "oracle")]
                if rows and not rows[-1]["saved"] and args.retry_interrupted_seed:
                    command.append("--retry-interrupted-seed")
                logpath = run / f"{task}_{phase}.log"
                info.update(status="running", phase=phase, saved=saved, log=str(logpath), raw=str(raw))
                print(f"{now()} START {phase} {task} target={target}", flush=True)
                with logpath.open("ab", buffering=0) as log:
                    child = subprocess.Popen(command, cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                    info["pid"] = child.pid
                    update()
                    while child.poll() is None:
                        progress = raw / "progress.json"
                        if progress.exists():
                            info["progress"] = json.loads(progress.read_text())
                            info["saved"] = info["progress"]["saved"]
                        update()
                        time.sleep(10)
                    code = child.returncode
                    child = None
                info["exit_code"] = code
                if code:
                    raise RuntimeError(f"{task} stopped with code {code}; all captured data preserved: {logpath}")
                info.update(status="pilot_passed" if target == 1 else "complete", saved=target,
                            validation=validate(raw, task, target, accepted_hashes), finished_at=now())
                print(f"{now()} VERIFIED {task}: {info['validation']}", flush=True)
                update()
        state.update(status="complete", current_task=None, finished_at=now())
        update()
    except BaseException as exc:
        if child and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        state.update(status="needs_diagnosis", error=repr(exc), finished_at=now())
        update()
        raise


if __name__ == "__main__":
    main()
