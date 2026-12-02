"""Collect continuous failure -> correction -> success demonstrations.

One reset per seed, never between skill retries. Unrecoverable/interrupted attempts
are archived with their complete observations and actions; the batch then stops.
The original collector, datasets and success predicates are not modified.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
import project_paths as paths
from fetch_assets import missing_assets

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--task", choices=[f"T{i}" for i in range(1, 11)], required=True)
p.add_argument("--num-demos", type=int, default=50)
p.add_argument("--seed-start", type=int, default=1000)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--max-skill-attempts", type=int, default=8)
p.add_argument("--max-seconds", type=float, default=600.0,
               help="Watchdog in simulated seconds; archive and stop on exhaustion")
p.add_argument("--joint-speed", type=float, default=0.8)
p.add_argument("--min-free-gib", type=float, default=30)
p.add_argument("--retry-interrupted-seed", action="store_true",
               help="Explicitly start a NEW episode for an archived unsuccessful seed")
a = p.parse_args()
if not (a.num_demos > 0 and a.max_skill_attempts > 0 and a.max_seconds > 0
        and 0 <= a.seed_start <= a.seed_start + a.num_demos - 1 <= 9999):
    p.error("Positive limits and training seeds 0..9999 are required")
output = a.output.expanduser().resolve()
rawroot = output.with_name(output.name + "_raw")
archive_root = output.with_name(output.name + "_incomplete")
rawroot.mkdir(parents=True, exist_ok=True)
lock = (rawroot / ".collection.lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
log_path = rawroot / "oracle_attempts.jsonl"
previous = [json.loads(line) for line in log_path.read_text().splitlines()] if log_path.exists() else []
if list(rawroot.glob("pending-*")):
    p.error("Interrupted pending recording exists; inspect/archive it before resuming (nothing deleted)")
if previous and any(row["task"] != a.task for row in previous):
    p.error("Output belongs to another task")
if previous and not previous[-1]["saved"] and not a.retry_interrupted_seed:
    p.error("Last attempt is archived; inspect its cause before --retry-interrupted-seed")
saved_rows = [row for row in previous if row["saved"]]
if [row["seed"] for row in saved_rows] != list(range(a.seed_start, a.seed_start + len(saved_rows))):
    p.error("Saved seeds do not match the requested contiguous seed range")
if len(list(rawroot.glob("episode-*"))) != len(saved_rows):
    p.error("Saved episodes and journal disagree; inspect before resuming")
paths.prepare_assets()
missing = missing_assets(paths.LIGHTWHEEL_CACHE)
if missing:
    p.error(f"Missing assets: {missing}")

import pinocchio  # noqa: F401
from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "width": 1440, "height": 900, "renderer": "RayTracedLighting"})
import numpy as np
import sim_env
from oracle_recovery import RecoveryOracle
from recovery_recorder import RecoveryRecorder, atomic_json

env = sim_env.TaskEnv(app, a.task, joint_speed=a.joint_speed)
source_names = ["collect_oracle_recovery.py", "oracle_recovery.py", "oracle_recovery_pickplace.py",
                "oracle_recovery_articulated.py", "recovery_recorder.py", "oracle.py"]
hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in source_names}
metadata = env.recorder_metadata(extra={"oracle": {
    "script": "vla_lab/scripts/oracle_recovery.py", "source_sha256": hashes,
    "joint_speed": a.joint_speed, "recovery": "same-scene state-feedback skill retries",
    "max_skill_attempts": a.max_skill_attempts, "max_seconds": a.max_seconds,
    "noise_injection": False, "reset_within_episode": False,
    "recording": "full trajectory including unsuccessful submotions and corrections",
}})
rec = RecoveryRecorder(rawroot, metadata, archive_root)
FINGER_PAIRS = {("ee_finger_l1", "ee_finger_l2"), ("ee_finger_r1", "ee_finger_r2")}
started = time.monotonic()
rows = list(previous)
exit_code = 0
oracle = None
contacts = {}


def progress(**fields):
    atomic_json(rawroot / "progress.json", {
        "task": a.task, "saved": sum(bool(row["saved"]) for row in rows),
        "target": a.num_demos, "pid": os.getpid(), "updated_unix": time.time(), **fields,
    })


def interrupted(signum, _frame):
    raise KeyboardInterrupt(f"signal {signum}")


signal.signal(signal.SIGTERM, interrupted)
signal.signal(signal.SIGINT, interrupted)


def collect(seed):
    global oracle
    env.reset(seed)
    rec.start(env.initial_state())
    oracle = RecoveryOracle(env, a.max_skill_attempts, rec.event)
    contacts.clear()
    stages = {}
    last_stage = None
    last_update = 0.0
    while True:
        env.success.update()
        oracle.frame_index = rec.count
        complete = bool(env.success.success_original and env.success.raw_predicate and rec.count >= 2)
        q = env.get_q()
        ee = env.fk(q)
        goals = {"left": None, "right": None} if complete else oracle.step()
        act = env.action(q, goals)
        if oracle.stage not in stages:
            stages[oracle.stage] = len(stages)
        if oracle.stage != last_stage:
            oracle.event("stage", stage_id=stages[oracle.stage])
            last_stage = oracle.stage
        images, camera_times = env.capture()
        rec.append({
            "success_original": np.array([env.success.success_original], dtype=np.int64),
            "observation.state": q.astype(np.float32),
            "observation.velocity": np.asarray(env.robot.get_joint_velocities(), dtype=np.float32),
            "action": act.astype(np.float32), "observation.ee_pose": ee,
            "teleop.command": oracle.command_vector(),
            "observation.sim_time": np.array([env.time], dtype=np.float64),
            "observation.camera_time": camera_times,
            "oracle.stage_id": np.array([stages[oracle.stage]], dtype=np.int64),
        }, images, env.success.snapshot())
        env.apply(act)
        for pair, impulse in env.self_contact.items():
            if pair not in FINGER_PAIRS:
                item = contacts.setdefault("|".join(pair), {"frames": 0, "max_impulse": 0.0, "first_frame": rec.count})
                item["frames"] += 1
                item["max_impulse"] = max(item["max_impulse"], float(impulse))
        if complete:
            env.success.refresh()
            final_predicate = bool(env.success.context._check_success(env.success.env).item())
            if final_predicate:
                atomic_json(rec.path / "recovery_summary.json", {
                    "seed": seed, "stage_ids": stages, "events": oracle.events,
                    "recovery_counts": oracle.recovery_counts, "self_contacts": contacts,
                    "final_raw_predicate": True, "resets_within_episode": 0,
                })
                if contacts:
                    raise RuntimeError("Task succeeded but self-contact quality check failed; full trajectory retained")
                return
            oracle.event("latched_then_undone", reason="continue_recovery_in_same_scene")
        if rec.count >= int(a.max_seconds * sim_env.FPS):
            raise RuntimeError("Episode watchdog reached; complete unsuccessful trajectory retained")
        if rec.count % 300 == 0:
            rec.checkpoint()
        if rec.count % 150 == 0 and shutil.disk_usage(rawroot).free < a.min_free_gib * 1024**3:
            raise RuntimeError("Low free disk space; complete trajectory retained")
        if time.monotonic() - last_update > 10:
            progress(status="collecting", seed=seed, frames=rec.count, stage=oracle.stage,
                     sim_seconds=env.time, recovery_counts=oracle.recovery_counts)
            last_update = time.monotonic()


try:
    for seed in range(a.seed_start + len(saved_rows), a.seed_start + a.num_demos):
        t0 = time.monotonic()
        oracle = None
        path = None
        error = None
        ok = False
        try:
            if shutil.disk_usage(rawroot).free < a.min_free_gib * 1024**3:
                raise RuntimeError("Low free disk space before episode")
            collect(seed)
            frames = rec.count
            path = rec.save(success_original=True)
            ok = path is not None
        except BaseException as exc:
            error = repr(exc)
            traceback.print_exc()
            frames = rec.count if rec.active else 0
            if rec.active:
                rec.event({"event": "attempt_interrupted", "frame": frames, "error": error})
                try:
                    env.success.refresh()
                    atomic_json(rec.path / "terminal_state.json", {
                        "phase": "post_action_refresh_without_latch_update", "sim_time": env.time,
                        "raw_predicate": bool(env.success.context._check_success(env.success.env).item()),
                        "snapshot": env.success.snapshot(),
                    })
                except Exception as diagnostic_error:
                    rec.event({"event": "terminal_diagnostic_error", "error": repr(diagnostic_error)})
                path = rec.archive(error)
            exit_code = 1
        entry = {
            "task": a.task, "seed": seed, "saved": ok, "frames": frames,
            "seconds": round(frames / sim_env.FPS, 3), "wall_s": round(time.monotonic() - t0, 2),
            "raw": path.name if ok else None, "archive": str(path) if path and not ok else None,
            "failure_stage": None if ok else getattr(oracle, "stage", "initialization"),
            "error": error, "recovery_counts": getattr(oracle, "recovery_counts", {}),
            "events": getattr(oracle, "events", []), "self_contacts": contacts,
            "source_sha256": hashes, "resets_within_episode": 0,
        }
        with log_path.open("a") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        rows.append(entry)
        print(f"[{a.task}] seed {seed}: {'SAVED' if ok else 'ARCHIVED - NEEDS DIAGNOSIS'} "
              f"{frames} frames, {entry['wall_s']} s; saved {sum(r['saved'] for r in rows)}/{a.num_demos}", flush=True)
        if not ok:
            break
finally:
    rec.close()
    summary = {"task": a.task, "attempts": len(rows), "saved": sum(bool(row["saved"]) for row in rows),
               "target": a.num_demos, "status": "complete" if exit_code == 0 else "needs_diagnosis",
               "raw": str(rawroot), "archive": str(archive_root), "source_sha256": hashes,
               "wall_minutes_this_run": round((time.monotonic() - started) / 60, 2)}
    atomic_json(rawroot / "oracle_summary.json", summary)
    progress(status=summary["status"])
    print("SUMMARY", json.dumps(summary), flush=True)
    if exit_code:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)  # SimulationApp.close otherwise overrides the failure exit code.
    app.close()
