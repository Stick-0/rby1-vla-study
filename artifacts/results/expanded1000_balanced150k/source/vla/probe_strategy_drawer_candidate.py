#!/usr/bin/env python3
"""Isolated live drawer-method probe; outputs are NEVER training demonstrations.

Example (launch separately, after releasing other simulation/training jobs):
  ./run_python.sh ../vla/probe_strategy_drawer_candidate.py --task T4 --seed 9000 \
    --oracle-module oracle_strategy_drawer_v3 --output ../vla/runs/drawer_probe/T4_9000 --previews

The original TaskEnv,15Hz action/apply,0.8rad/s arm controller, success latch and
contact filters are preserved. No EpisodeRecorder/export/dataset is created.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "lightwheel_rby1_transfer"
for directory in (ROOT / "vla", PROJECT / "scripts", PROJECT / "vla_lab/scripts"):
    sys.path.insert(0, str(directory))
from strategy_replacement_io import read, write, sha, now, require, cancelled

FINGER_PAIRS = {frozenset(("ee_finger_l1", "ee_finger_l2")), frozenset(("ee_finger_r1", "ee_finger_r2"))}


def plain(value):
    """No object arrays/pickle in probe outputs; fail on unsupported values."""
    if isinstance(value, dict): return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [plain(item) for item in value]
    if hasattr(value, "tolist"): return plain(value.tolist())
    if isinstance(value, Path): return str(value)
    return value


def contacts(values):
    return [{"pair": list(pair), "max_impulse_ns": float(impulse)} for pair, impulse in sorted(values.items())]


def accumulate(summary, values, frame):
    for pair, impulse in sorted(values.items()):
        key = "|".join(pair)
        item = summary.setdefault(key, dict(pair=list(pair), frames=0, first_frame=frame, max_impulse_ns=0.))
        item["frames"] += 1; item["max_impulse_ns"] = max(item["max_impulse_ns"], float(impulse))


def poses(env):
    return {side: {"position_robot": plain(env.tcp(side)[0]), "rotation_robot": plain(env.tcp(side)[1])}
            for side in ("left", "right")}


def output_path(path):
    path = path.expanduser().resolve()
    roots = (ROOT / "vla/runs", Path("/tmp"))
    require(any(path != root and path.is_relative_to(root) for root in roots), "Output must be below vla/runs or /tmp")
    require(not path.exists(), "Probe output already exists; choose a new directory")
    return path


def source_paths(module_path):
    values = {Path(__file__).resolve(), module_path, ROOT / "vla/strategy_replacement_io.py",
              PROJECT / "vla_lab/scripts/sim_env.py", PROJECT / "vla_lab/scripts/oracle.py",
              PROJECT / "scripts/rby1_format.py", PROJECT / "scripts/success_original.py",
              PROJECT / "scripts/vendor/original_predicates.py", PROJECT / "vla_lab/eval_horizons.json"}
    for name, module in tuple(sys.modules.items()):
        if name.startswith("oracle_strategy_drawer") and getattr(module, "__file__", None):
            values.add(Path(module.__file__).resolve())
    return sorted(values)


def preview(env, output, label, frame, stored):
    if label in {item["label"] for item in stored}: return
    from PIL import Image
    images, camera_times = env.capture()
    directory = output / "preview"; directory.mkdir(exist_ok=True)
    files = {}
    for camera, pixels in images.items():
        require(Path(camera).name == camera, "Unsafe camera name")
        path = directory / f"{label}_{frame:06d}_{camera}.png"
        Image.fromarray(pixels).save(path)
        files[str(path.relative_to(output))] = sha(path)
    stored.append(dict(label=label, frame=frame, sim_time=float(env.time), camera_times=plain(camera_times), files=files))


def execute(args):
    import project_paths as paths
    from fetch_assets import missing_assets
    paths.prepare_assets(); require(not missing_assets(paths.LIGHTWHEEL_CACHE), "Missing simulation assets")
    import pinocchio  # noqa: F401 -- required before SimulationApp, as in collection.
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "width": 1440, "height": 900, "renderer": "RayTracedLighting"})
    # Simulator-dependent imports and candidate construction occur only after app.
    import numpy as np
    import sim_env
    env = oracle = None; frames = 0; stopped = "initialization"; exception = None; code = 0
    self_contacts, scene_contacts, previews = {}, {}, []
    arrays = {key: [] for key in ("q_before", "action", "q_after", "time_before", "time_after", "success_original_pre_action")}
    report = dict(passed=False, reason="oracle not initialized"); terminal = None
    started = time.monotonic(); frozen = {}
    try:
        require(sim_env.FPS == 15, "Original control frequency changed")
        candidate = importlib.import_module(args.oracle_module)
        require(Path(candidate.__file__).resolve() == args.module_path, "Unexpected oracle module resolution")
        factory = getattr(candidate, "make_oracle", None) or getattr(candidate, "DrawerStrategyOracle", None)
        require(callable(factory), "Candidate needs make_oracle(env) or DrawerStrategyOracle(env)")
        frozen = {str(path): sha(path) for path in source_paths(args.module_path)}
        for name in frozen:
            source = Path(name); target = args.output / "source" / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(source, target)
        write(args.output / "source_manifest.json", dict(status="FROZEN", source_sha256=frozen))
        env = sim_env.TaskEnv(app, args.task, joint_speed=.8)
        env.reset(args.seed); env.fk(env.get_q())
        write(args.output / "initial_state.json", plain(env.initial_state()))
        write(args.output / "environment.json", plain(env.recorder_metadata(extra={"probe_only": True, "training_eligible": False})))
        oracle = factory(env)
        with (args.output / "frames.jsonl").open("x") as stream:
            for frame in range(1, args.horizon + 1):
                cancelled(args.output)
                env.success.update(); q = env.get_q().copy(); env.fk(q)
                before_time = float(env.time); before_poses = poses(env)
                snapshot = plain(env.success.snapshot())
                goals = oracle.step(); action = env.action(q, goals)
                stage = str(oracle.stage); phase = str(getattr(oracle, "phase", stage))
                method_metadata = plain(oracle.metadata())
                require(q.shape == action.shape == (len(env.names),) and np.isfinite(q).all()
                        and np.isfinite(action).all(), "Nonfinite or malformed original-controller action")
                env.apply(action)
                post_method = plain(oracle.observe()) if callable(getattr(oracle, "observe", None)) else None
                after_q = env.get_q().copy(); env.fk(after_q)
                require(np.isfinite(after_q).all() and abs(float(env.time)-before_time-1/15) < 1e-6,
                        "Physics time or measured state differs")
                frames = frame
                accumulate(self_contacts, env.self_contact, frame); accumulate(scene_contacts, env.scene_contact, frame)
                row = dict(frame=frame, task=args.task, seed=args.seed, stage=stage, phase=phase,
                    time_before=before_time, time_after=float(env.time), q_before=plain(q), action=plain(action), q_after=plain(after_q),
                    tcp_before=before_poses, tcp_after=poses(env), method_metadata=method_metadata, post_apply=post_method,
                    success_snapshot_pre_action=snapshot, self_contacts=contacts(env.self_contact), scene_contacts=contacts(env.scene_contact),
                    oracle_done=bool(getattr(oracle, "done", False)), failure_reason=getattr(oracle, "failure_reason", None))
                stream.write(json.dumps(plain(row), ensure_ascii=False, allow_nan=False) + "\n")
                values = (q, action.copy(), after_q, before_time, float(env.time), bool(snapshot["success_original"]))
                for key, value in zip(arrays, values): arrays[key].append(value)
                if frame % 15 == 0:
                    stream.flush(); os.fsync(stream.fileno())
                    write(args.output / "progress.json", dict(status="probing", frame=frame, horizon=args.horizon,
                        stage=stage, phase=phase, success_original=bool(env.success.success_original), updated_at=now()))
                if args.previews:
                    for label in ("insert", "pull"):
                        if phase.startswith(label): preview(env, args.output, label, frame, previews)
                if getattr(oracle, "failure_reason", None) is not None:
                    stopped = "method_failure"; break
                if bool(env.success.success_original):
                    report = plain(oracle.strategy_report())
                    if report.get("passed") is True:
                        stopped = "original_success_and_method_pass"; break
                # Done alone is insufficient: withdrawal and the original latch
                # must still settle. Holding through the original horizon is safe.
            else: stopped = "horizon"
            stream.flush(); os.fsync(stream.fileno())
    except BaseException as error:
        exception = repr(error); stopped = "interrupted" if isinstance(error, KeyboardInterrupt) else "error"
        code = 130 if isinstance(error, KeyboardInterrupt) else 1
        traceback.print_exc()
    finally:
        if env is not None:
            try:
                env.success.refresh(); env.fk(env.get_q())
                terminal = plain(env.success.snapshot())
                if oracle is not None: report = plain(oracle.strategy_report())
                if args.previews: preview(env, args.output, "terminal", frames, previews)
            except BaseException as error:
                exception = exception or repr(error); code = code or 1
        nonfinger = {key: value for key, value in self_contacts.items() if frozenset(value["pair"]) not in FINGER_PAIRS}
        original_success = bool(terminal and terminal["success_original"])
        final_predicate = bool(terminal and terminal["predicate"])
        try:
            require(all(sha(name) == value for name, value in frozen.items()), "Probe source changed during execution")
            # Shape remains explicit even if construction failed before any frame.
            width = len(env.names) if env is not None else 18
            packed = {key: np.asarray(value, dtype=np.bool_ if key == "success_original_pre_action" else np.float64)
                      for key, value in arrays.items()}
            for key in ("q_before", "action", "q_after"): packed[key] = packed[key].reshape(-1, width)
            temporary = args.output / "trajectory.npz.tmp"
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **packed); stream.flush(); os.fsync(stream.fileno())
            temporary.replace(args.output / "trajectory.npz")
        except BaseException as error:
            exception = exception or repr(error); code = code or 1
        accepted = bool(original_success and final_predicate and report.get("passed") is True and not nonfinger and exception is None)
        result = dict(schema="drawer-candidate-probe-v1", status="complete" if code == 0 else "interrupted" if code == 130 else "error",
            task=args.task, seed=args.seed, probe_only=True, training_eligible=False, oracle_module=args.oracle_module,
            frames=frames, horizon=args.horizon, stop_reason=stopped, success_original=original_success,
            final_raw_predicate=final_predicate, strategy_report=report, all_collection_gates_passed=accepted,
            self_contacts=self_contacts, nonfinger_self_contacts=nonfinger, scene_contacts=scene_contacts,
            contact_scope="All TaskEnv-reported contacts; its original scene filter excludes fingers/base/wheels. Candidate finger contacts remain in post_apply.",
            terminal_success_snapshot=terminal, previews=previews, source_sha256=frozen, error=exception,
            elapsed_seconds=time.monotonic()-started, finished_at=now())
        result["artifact_sha256"] = {str(path.relative_to(args.output)): sha(path) for path in sorted(args.output.rglob("*"))
                                     if path.is_file() and path.name != "attempt.json"}
        write(args.output / "attempt.json", plain(result))
        print("DRAWER_PROBE " + json.dumps(plain(result), ensure_ascii=False, allow_nan=False), flush=True)
        if oracle is not None and callable(getattr(oracle, "close", None)): oracle.close()
        if code == 0: app.close()
        # Failed Isaac shutdown can mask exit codes; caller exits after lock release.
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("T4", "T7"), required=True)
    parser.add_argument("--seed", type=int, default=9000)
    parser.add_argument("--oracle-module", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--previews", action="store_true", help="At most insert/pull/terminal RGB captures")
    args = parser.parse_args()
    require(re.fullmatch(r"oracle_strategy_drawer(?:_[A-Za-z0-9_]+)?", args.oracle_module) is not None, "Expected a drawer oracle module name")
    args.module_path = (PROJECT / "vla_lab/scripts" / f"{args.oracle_module}.py").resolve(strict=True)
    require(args.module_path.is_relative_to(PROJECT / "vla_lab/scripts"), "Oracle module outside project scripts")
    official = int(read(PROJECT / "vla_lab/eval_horizons.json")[args.task])
    args.horizon = official if args.horizon is None else args.horizon
    require(0 <= args.seed < 100000 and 1 <= args.horizon <= 100000, "Invalid training-layout seed or horizon")
    args.output = output_path(args.output); cancelled(args.output)
    with ExitStack() as stack:
        for name in (".smolvla_training.lock", ".smolvla_evaluation.lock"):
            lock = stack.enter_context((ROOT / "vla/runs" / name).open("a+"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.output.mkdir(parents=True)
        write(args.output / "probe_manifest.json", dict(schema="drawer-candidate-probe-v1", task=args.task, seed=args.seed,
            oracle_module=args.oracle_module, oracle_path=str(args.module_path), oracle_sha256=sha(args.module_path),
            output=str(args.output), horizon=args.horizon, official_horizon=official, fps=15, joint_speed_rad_s=.8,
            full_png_recording=False, previews=args.previews, training_eligible=False, probe_only=True,
            gpu_locks=[".smolvla_training.lock", ".smolvla_evaluation.lock"], pid=os.getpid(), started_at=now()))
        def interrupted(signum, _frame): raise KeyboardInterrupt(f"signal {signum}")
        for sig in (signal.SIGTERM, signal.SIGINT): signal.signal(sig, interrupted)
        code = execute(args)
    if code:
        sys.stdout.flush(); sys.stderr.flush(); os._exit(code)


if __name__ == "__main__": main()
