#!/usr/bin/env python3
"""Collect T2..T10 using the course commands, checking each task before advancing."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
from datetime import datetime

VLA = Path(__file__).resolve().parent
ROOT = VLA / "datasets" / "vla_lab"
TARGET = 50


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def attempts(raw):
    path = raw / "oracle_attempts.jsonl"
    if not path.exists():
        return []
    # Ignore an unfinished final line while the collector is appending it.
    return [json.loads(line) for line in path.read_text().splitlines(keepends=True)
            if line.endswith("\n") and line.strip()]


def validate(raw, task):
    summary = json.loads((raw / "oracle_summary.json").read_text())
    rows = attempts(raw)
    saved = [row for row in rows if row["saved"]]
    if summary["task"] != task or summary["saved"] != TARGET or len(saved) != TARGET:
        raise RuntimeError(f"{task}: expected {TARGET} successful demonstrations")
    if summary["attempts"] != len(rows) or any(row["task"] != task for row in rows):
        raise RuntimeError(f"{task}: summary/attempt log mismatch")
    seeds = [row["seed"] for row in rows]
    if seeds != list(range(len(rows))):
        raise RuntimeError(f"{task}: non-sequential or duplicate seeds")
    names = [row["raw"] for row in saved]
    if len(set(names)) != TARGET or set(names) != {p.name for p in raw.glob("episode-*")}:
        raise RuntimeError(f"{task}: episode files/attempt log mismatch")
    if list(raw.glob("pending-*")):
        raise RuntimeError(f"{task}: unfinished recording exists")
    for row in saved:
        episode = raw / row["raw"]
        metadata = json.loads((episode / "episode.json").read_text())
        if (metadata["task"] != task or metadata["status"] != "saved"
                or metadata["success"] is not True or metadata["success_original"] is not True
                or metadata["frames"] != row["frames"]):
            raise RuntimeError(f"{task}: invalid episode metadata: {episode}")
        for filename in ("trajectory.npz", "initial_state.json", "success_state.jsonl"):
            if (episode / filename).stat().st_size == 0:
                raise RuntimeError(f"{task}: empty {episode / filename}")
        for camera in ("first_person", "left_hand", "right_hand"):
            if sum(1 for _ in (episode / camera).glob("*.png")) != row["frames"]:
                raise RuntimeError(f"{task}: missing camera frames: {episode / camera}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (VLA / "runs" / ".oracle_sequence.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {"status": "starting", "pid": os.getpid(), "started_at": now(),
                 "dataset_root": str(ROOT), "target_per_task": TARGET,
                 "tasks": {f"T{i}": {"status": "queued"} for i in range(1, 11)}}
        child = None

        def update():
            state["updated_at"] = now()
            write_json(run / "status.json", state)

        def stop(signum, _frame):
            raise KeyboardInterrupt(f"signal {signum}")

        signal.signal(signal.SIGTERM, stop)
        try:
            state["tasks"]["T1"] = {"status": "complete", "summary": validate(ROOT / "T1/oracle_raw", "T1")}
            update()
            for number in range(2, 11):
                task = f"T{number}"
                raw = ROOT / task / "oracle_raw"
                state["current_task"] = task
                info = state["tasks"][task]
                if (raw / "oracle_summary.json").exists():
                    prior = json.loads((raw / "oracle_summary.json").read_text())
                    if prior.get("saved", 0) >= TARGET:
                        info.update(status="complete", summary=validate(raw, task))
                        update()
                        continue
                if shutil.disk_usage(ROOT).free < 30 * 1024 ** 3:
                    raise RuntimeError("Less than 30 GiB free; collection paused to protect existing data")
                command = ["/bin/bash", "--noprofile", "--norc", "-c",
                           'source "$1" && exec ./vla_lab/collect_oracle.sh --task "$2" --num-demos 50 --seed-start 0',
                           "vla-oracle", str(VLA / "activate.sh"), task]
                info.update(status="running", started_at=now(), command=command,
                            raw_directory=str(raw), log=str(run / f"{task}.log"))
                state["status"] = "collecting"
                with (run / f"{task}.log").open("ab", buffering=0) as log:
                    log.write(f"\n--- {now()} {task} collection ---\n".encode())
                    child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                             stderr=subprocess.STDOUT, cwd=VLA.parent)
                    info["pid"] = child.pid
                    print(f"{now()} START {task} pid={child.pid} -> {raw}", flush=True)
                    update()
                    while child.poll() is None:
                        rows = attempts(raw)
                        info.update(attempts=len(rows), saved=sum(bool(row["saved"]) for row in rows))
                        update()
                        time.sleep(10)
                    returncode = child.returncode
                    child = None
                (run / f"{task}.exit_code").write_text(f"{returncode}\n")
                info.update(exit_code=returncode, finished_at=now())
                if returncode != 0:
                    raise RuntimeError(f"{task}: collector exited with {returncode}; see {info['log']}")
                info.update(status="complete", summary=validate(raw, task), saved=TARGET)
                print(f"{now()} COMPLETE {task}: {TARGET} verified demonstrations", flush=True)
                update()
            state.update(status="complete", finished_at=now(), current_task=None)
            update()
            print(f"{now()} COMPLETE T1..T10: 500 verified demonstrations", flush=True)
        except BaseException as exc:
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            task = state.get("current_task")
            if task:
                state["tasks"][task]["status"] = "failed"
            state.update(status="failed", error=repr(exc), finished_at=now())
            update()
            raise


if __name__ == "__main__":
    main()
