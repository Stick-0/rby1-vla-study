#!/usr/bin/env python3
"""Append 50 successes/task using the exact latest500 collection strategies.

One attempt per unused training seed100..399; optional pilot9000..9014 is
excluded from training. Physics/actions/cameras/success remain the originals.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "vla"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from expanded1000_io import (TASKS, ORIGINAL_TASKS, OFFICIAL_SEEDS, PILOT_SEEDS,
    read, write, now, require, owned, cancelled, disk_guard, task_manifest,
    check_commit, clean_raw_pngs, validate_strategy)

FINGER_PAIRS = {("ee_finger_l1", "ee_finger_l2"), ("ee_finger_r1", "ee_finger_r2")}

def export_episode(run, directory):
    result = subprocess.run([sys.executable, str(ROOT / "vla/export_expanded1000.py"),
                             "--run", str(run), "--episode", str(directory)], check=False)
    require(result.returncode == 0, f"Episode export/validation failed: {directory}")
    return check_commit(directory / "commit.json")

def retain_failure(rec, directory, np):
    if not rec.active or rec.count < 2:
        rec.discard(); return None
    recorded = any(bool(v[0]) for v in rec.arrays.get("success_original", []))
    raw = rec.save(success_original=recorded, smoke=True)
    metadata = read(raw / "episode.json")
    preview = directory / "preview"; preview.mkdir(exist_ok=True)
    for camera in metadata["cameras"]:
        for frame in sorted({0, metadata["frames"]//2, metadata["frames"]-1}):
            shutil.copy2(raw / camera / f"{frame:06d}.png", preview / f"{camera}_{frame:06d}.png")
    clean_raw_pngs(raw, directory)
    return raw

def one_attempt(env, app, task, seed, directory, run, horizon, factory, EpisodeRecorder, np):
    env.reset(seed)
    try:
        oracle = factory(env)
    except BaseException as exc:
        write(directory / "attempt.json",dict(task=task,seed=seed,status="FAILED",success_original=False,
            strategy_report=dict(passed=False,construction_error=repr(exc)),failure_stage="oracle_initialization",
            error=repr(exc),finished_at=now()))
        if isinstance(exc,ValueError): return False
        raise
    metadata = env.recorder_metadata(extra={"oracle": dict(script=str(Path(__file__).resolve()),
        joint_speed=.8, recovery="none; one attempt per layout seed", collection_strategy="same_as_latest500", task=task,
        pilot="preflight_oracles" in directory.parts)})
    rec = EpisodeRecorder(directory / "raw", metadata)
    rec.start(env.initial_state()); contacts = {}; scenes = {}; frames = 0
    started = time.monotonic(); error = None; fatal = None; original_success = False
    trace_path = directory / "strategy_trace.jsonl"
    try:
        with trace_path.open("x") as trace:
            while frames < horizon:
                cancelled(run)
                if frames % 75 == 0: disk_guard(run, 3.)
                env.success.update(); q = env.get_q(); ee = env.fk(q)
                goals = oracle.step(); act = env.action(q, goals)
                images, times = env.capture()
                rec.append({"success_original": np.array([env.success.success_original], dtype=np.int64),
                    "observation.state": q.astype(np.float32),
                    "observation.velocity": np.asarray(env.robot.get_joint_velocities(), dtype=np.float32),
                    "action": act.astype(np.float32), "observation.ee_pose": ee,
                    "teleop.command": oracle.command_vector(),
                    "observation.sim_time": np.array([env.time], dtype=np.float64),
                    "observation.camera_time": times}, images, env.success.snapshot())
                frames += 1; original_success = bool(env.success.success_original and frames >= 2)
                phase = oracle.stage; pre = oracle.metadata()
                env.apply(act)
                observation = oracle.observe() if hasattr(oracle, "observe") else None
                trace.write(json.dumps(dict(frame=frames, sim_time=float(env.time), stage=phase,
                    metadata=pre, post_apply=observation), allow_nan=False) + "\n")
                if frames % 30 == 0: trace.flush()
                for pair, impulse in env.self_contact.items():
                    if tuple(pair) not in FINGER_PAIRS:
                        value = contacts.setdefault("|".join(pair), dict(frames=0, max_impulse=0., first_frame=frames))
                        value["frames"] += 1; value["max_impulse"] = max(value["max_impulse"], float(impulse))
                for pair, impulse in env.scene_contact.items():
                    value = scenes.setdefault("|".join(pair), dict(frames=0, max_impulse=0.))
                    value["frames"] += 1; value["max_impulse"] = max(value["max_impulse"], float(impulse))
                if getattr(oracle, "failure_reason", None) is not None: break
                # T4 can latch success before the complete measured pull gate.
                # Keep recording until the requested method is proven as well.
                if original_success and oracle.strategy_report().get("passed") is True: break
    except ValueError as exc:
        error = repr(exc)
    except BaseException as exc:
        error = repr(exc); fatal = exc
    try:
        env.success.refresh(); env.fk(env.get_q())
        try:
            report = oracle.strategy_report()
            if report.get("passed") is True: validate_strategy(task, report)
        except BaseException as exc:
            report = dict(passed=False,report_error=repr(exc))
            error = error or repr(exc)
            if not isinstance(exc,ValueError): fatal = fatal or exc
        final_predicate = bool(env.success.raw_predicate)
        accepted = bool(original_success and final_predicate and not contacts
                        and report.get("passed") is True and error is None)
        raw = rec.save(success_original=True) if accepted else retain_failure(rec, directory, np)
        result = dict(task=task, seed=seed, status="ready_to_export" if accepted else "FAILED",
            success_original=original_success, final_raw_predicate=final_predicate,
            strategy_report=report, self_contacts=contacts, scene_contacts=scenes,
            frames=frames, raw_directory=str(raw) if raw else None, failure_stage=None if accepted else oracle.stage,
            error=error, moves=oracle.log, notes=oracle.notes,
            wall_seconds=round(time.monotonic()-started, 2), finished_at=now())
        write(directory / "attempt.json", result)
        print("STRATEGY_ATTEMPT " + json.dumps(result, allow_nan=False), flush=True)
    finally:
        rec.close()
        if hasattr(oracle, "close"): oracle.close()
    if fatal is not None: raise fatal
    if accepted: export_episode(run, directory)
    return accepted


class OriginalOracleAdapter:
    """Delegate the unchanged planner; no additional grasp-method claim is made."""
    def __init__(self, env, oracle_type=None):
        require(env.task in ORIGINAL_TASKS, 'Original planner is not selected for this task')
        if oracle_type is None:
            from oracle import Oracle
            oracle_type = Oracle
        self._base = oracle_type(env)
        self.task = env.task

    def __getattr__(self, name):
        return getattr(self._base, name)

    def metadata(self):
        return dict(strategy='original_oracle_unchanged', task=self.task,
                    phase=self._base.stage, planner_done=bool(self._base.done))

    def strategy_report(self):
        # This says which unchanged planner ran, not that a grasp was measured.
        # Actual acceptance still requires original + final success and no self-contact.
        return dict(passed=True, task=self.task, strategy='original_oracle_unchanged',
                    method_gate='not_applicable_original_oracle')


def make_factory(task):
    require(task in TASKS, 'Unknown task')
    if task in ORIGINAL_TASKS: return OriginalOracleAdapter
    if task in ('T3', 'T10'):
        from oracle_strategy_pickplace import PickPlaceStrategyOracle
        return PickPlaceStrategyOracle
    from oracle_strategy_drawer_clearance import DrawerStrategyOracle
    return DrawerStrategyOracle


def validate_parent_seeds():
    parent = read(ROOT/'vla/runs/drawer_clearance_balanced_20261205/dataset_manifest.json')
    require(parent['status'] == 'PASS' and parent['episodes'] == 500, 'Incomplete latest500 parent')
    for task in TASKS:
        rows = [r for r in parent['provenance'] if r['task'] == task]
        require(len(rows) == 50 and len({r['seed'] for r in rows}) == 50
                and all(type(r['seed']) is int and 0 <= r['seed'] < 100 for r in rows),
                'Parent training seeds overlap additional/pilot seeds')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True); p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--pilot", action="store_true"); a=p.parse_args(); run=a.run.resolve()
    require(run.is_relative_to(ROOT / "vla/runs"), "Collection must belong to the experiment runs")
    target = 1 if a.pilot else 50
    seeds = PILOT_SEEDS if a.pilot else OFFICIAL_SEEDS
    validate_parent_seeds()
    task_root=run / ("preflight_oracles" if a.pilot else "oracles") / a.task
    task_root.mkdir(parents=True, exist_ok=True)
    lock=(task_root / ".collection.lock").open("a+"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cancelled(run); disk_guard(run, 4.)
    manifest=task_manifest(task_root,a.task,target)
    if manifest["status"] == "complete": return
    # Recover completed physics/export before allocating a simulator.
    for directory in sorted(task_root.glob("episodes/seed*")):
        if (directory / "commit.json").exists(): continue
        if (directory / "attempt.json").exists():
            if read(directory / "attempt.json")["status"] == "ready_to_export": export_episode(run,directory)
        else:
            # An interrupted seed is consumed, never silently retried. Preserve
            # numeric fragments/previews but free this run's incomplete PNGs.
            preview=directory / "interrupted_preview"; preview.mkdir(exist_ok=True)
            for camera in directory.glob("raw/*/*"):
                if not camera.is_dir(): continue
                require(camera.parent.name.startswith(("pending-", "episode-"))
                        and camera.name in ("first_person", "left_hand", "right_hand"),
                        "Unexpected interrupted raw directory")
                frames=sorted(camera.glob("*.png"))
                for frame in frames[:1]+frames[-1:]:
                    shutil.copy2(frame,preview / f"{camera.name}_{frame.name}")
                for frame in frames: owned(frame,directory).unlink()
            write(directory / "attempt.json",dict(status="INTERRUPTED", task=a.task,
                  seed=int(directory.name.removeprefix("seed")),success_original=False,finished_at=now()))
    manifest=task_manifest(task_root,a.task,target)
    if manifest["status"] == "complete": return
    import project_paths as paths
    from fetch_assets import missing_assets
    paths.prepare_assets(); require(not missing_assets(paths.LIGHTWHEEL_CACHE),"Missing simulation assets")
    import pinocchio  # noqa: F401 -- before Isaac
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True,"width":1440,"height":900,"renderer":"RayTracedLighting"})
    import numpy as np
    from keyboard_recorder import EpisodeRecorder
    import sim_env
    env=sim_env.TaskEnv(app,a.task,joint_speed=.8)
    factory=make_factory(a.task)
    horizon=int(read(ROOT / "lightwheel_rby1_transfer/vla_lab/eval_horizons.json")[a.task])
    failed=False
    try:
        for seed in seeds:
            cancelled(run)
            if manifest["saved"] == target: break
            directory=task_root / "episodes" / f"seed{seed:06d}"
            if directory.exists(): continue
            directory.mkdir(parents=True)
            one_attempt(env,app,a.task,seed,directory,run,horizon,factory,EpisodeRecorder,np)
            manifest=task_manifest(task_root,a.task,target)
            print(f"COLLECTION {a.task} {'PILOT' if a.pilot else 'OFFICIAL'} {manifest['saved']}/{target} seed={seed}",flush=True)
        require(manifest["saved"] == target,
                f"{a.task}: method/success collection incomplete ({manifest['saved']}/{target}); inspect attempts before further collection")
    except BaseException:
        traceback.print_exc(); failed=True
    finally:
        if failed:
            sys.stdout.flush(); sys.stderr.flush(); os._exit(1)  # SimulationApp.close can mask failures
        app.close()

if __name__ == "__main__": main()
