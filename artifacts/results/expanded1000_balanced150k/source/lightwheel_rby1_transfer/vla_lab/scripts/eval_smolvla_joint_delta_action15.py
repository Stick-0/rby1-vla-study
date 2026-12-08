"""Evaluate the official delta checkpoint with prediction50 / execution15.

The unchanged checkpoint predicts 50 actions. The wrapper denormalizes the full
chunk, adds one measured start-q anchor, and queues only its first 15 actions.
The next action captures a fresh anchor and discards the old 35-action suffix.
Simulator, grippers, seeds and official success are unchanged. Preflight uses
the same official checkpoint with a short horizon and separate output metadata.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

SCRIPT = Path(__file__).resolve()
PROJECT = SCRIPT.parents[2]
ROOT = PROJECT.parent
sys.path.insert(0, str(SCRIPT.parent))
sys.path.insert(0, str(ROOT / "vla"))
TASKS = [f"T{i}" for i in range(1, 11)]
SEEDS = list(range(100000, 100025))
INITIAL_SHA = "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"
REPRESENTATION = "chunk_start_joint_delta_v1"
PREDICTION_STEPS = 50
EXECUTION_STEPS = 15
EXECUTION_POLICY = "first15_of_predicted50_reanchor_from_current_raw_state"


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path); sync_directory(path.parent)


def validate_checkpoint(policy, supplied_manifest, smoke=False):
    # Preflight changes only the evaluation horizon. It must use the SAME
    # official 25k model, never the earlier two-update training smoke model.
    from eval_smolvla_joint_delta import validate_checkpoint as validate_original_checkpoint
    return validate_original_checkpoint(policy, supplied_manifest, smoke=False)


def validate_archive(path, record, metadata):
    import numpy as np
    require(metadata["schema"] == "joint-delta-action15-evaluation-v1"
            and metadata["chunk_size"] == PREDICTION_STEPS
            and metadata["n_action_steps"] == EXECUTION_STEPS
            and metadata["checkpoint_n_action_steps"] == PREDICTION_STEPS
            and metadata["execution_policy"] == EXECUTION_POLICY
            and metadata["training_mode"] == "official" and metadata["completed_training_steps"] == 25000,
            "Execution15 protocol or official checkpoint identity differs")
    require(type(metadata["preflight_only"]) is bool
            and metadata["smoke_only"] is metadata["preflight_only"]
            and metadata["smoke_steps"] == metadata["preflight_steps"]
            and metadata["evaluation_mode"] == ("preflight" if metadata["preflight_only"] else "official")
            and ((type(metadata["preflight_steps"]) is int and 1 <= metadata["preflight_steps"] <= 31)
                 if metadata["preflight_only"] else metadata["preflight_steps"] is None),
            "Preflight/official metadata is inconsistent")
    with np.load(path, allow_pickle=False) as values:
        data = {key: values[key] for key in values.files}
    n = record["action_count"]
    shapes = {"actions": (n, 16), "raw_delta_actions": (n, 16), "chunk_anchors": (n, 14),
              "measured_states": (n, 16), "applied_arm_targets": (n, 14), "arm_joint_limits": (14, 2),
              "select_action_wall_ms": (n,)}
    require(n > 0, "Empty committed rollout")
    for key, shape in shapes.items():
        require(data[key].shape == shape and np.isfinite(data[key]).all(), "Invalid rollout array: " + key)
    replan = np.arange(n) % EXECUTION_STEPS == 0
    require(data["predicted_chunk_lengths"].shape == data["retained_chunk_lengths"].shape == (n,)
            and np.all(data["predicted_chunk_lengths"] == PREDICTION_STEPS)
            and np.all(data["retained_chunk_lengths"] == EXECUTION_STEPS),
            "Prediction50 / execution15 lengths differ")
    require(data["action_replan"].dtype == np.bool_ and np.array_equal(data["action_replan"], replan)
            and np.array_equal(data["chunk_indices"], np.arange(n) // EXECUTION_STEPS)
            and np.array_equal(data["chunk_offsets"], np.arange(n) % EXECUTION_STEPS), "Delta queue/replan mismatch")
    expected_anchors = data["measured_states"][(np.arange(n) // EXECUTION_STEPS) * EXECUTION_STEPS, :14]
    require(np.array_equal(data["chunk_anchors"], expected_anchors), "Anchor is stale, normalized or moving inside chunk")
    require(np.allclose(data["actions"][:, :14], data["raw_delta_actions"][:, :14] + expected_anchors,
                        rtol=0, atol=1e-6), "Absolute reconstruction differs")
    require(np.array_equal(data["actions"][:, 14:], data["raw_delta_actions"][:, 14:]), "Gripper action changed")
    limits = data["arm_joint_limits"]
    require(np.all(limits[:, 0] <= limits[:, 1]) and np.allclose(data["applied_arm_targets"],
            np.clip(data["actions"][:, :14], limits[:, 0], limits[:, 1]), rtol=0, atol=1e-6),
            "Applied arm targets differ from unchanged physical clipping")
    require(record["task"] == metadata["task"] and record["seed"] in metadata["seeds"]
            and record["smoke_only"] is metadata["smoke_only"]
            and record["preflight_only"] is metadata["preflight_only"]
            and record["execution_policy"] == EXECUTION_POLICY
            and record["action_representation"] == REPRESENTATION
            and record["chunk_size"] == PREDICTION_STEPS and record["n_action_steps"] == EXECUTION_STEPS
            and record["inference_count"] == int(replan.sum()), "Episode identity differs")
    require(type(record["success"]) is bool and bool(data["success"]) == record["success"]
            and record["steps"] == n + int(record["success"]), "Episode steps/outcome differ")
    maximum = metadata["smoke_steps"] or metadata["horizon_steps"]
    require(1 <= record["steps"] <= maximum and (record["success"] or record["steps"] == maximum),
            "Incomplete episode committed")
    diagnostics = [json.loads(str(row)) for row in data["diagnostics"]]
    terminal = json.loads(str(data["terminal_diagnostics"]))
    require(len(data["trace"]) == n and len(diagnostics) == record["steps"]
            and all(d["task"] == metadata["task"] and d["control_step"] == i+1
                    and not d.get("capture_errors") for i, d in enumerate(diagnostics)), "Invalid diagnostics")
    require(not terminal.get("capture_errors") and terminal["success_original"] is record["success"]
            and terminal["phase"] == ("post_update_terminal_success" if record["success"] else "post_action_refresh_only"),
            "Official terminal predicate differs")
    require(json.loads(str(data["joint_delta_metadata"])) == metadata, "Archive provenance differs")
    return data


def inspect_commits(out, metadata):
    rows, kept = [], {"success": None, "failure": None}
    for path in sorted((out / "_commits").glob("episode_seed*.json")):
        receipt = read(path); record = receipt["record"]
        require(receipt.get("schema") == "joint-delta-action15-episode-commit-v1"
                and receipt["protocol_sha256"] == identity(metadata), "Committed protocol changed")
        require(path.name == f"episode_seed{record['seed']}.json", "Commit filename differs")
        for name, digest in receipt["artifact_sha256"].items():
            require(Path(name).name == name and sha(out / name) == digest, "Committed artifact changed: " + name)
        archive = out / f"episode_seed{record['seed']}.npz"
        require(archive.name in receipt["artifact_sha256"], "Commit missing NPZ hash")
        validate_archive(archive, record, metadata)
        video = receipt.get("video")
        if video is not None:
            require(video in receipt["artifact_sha256"], "Video not committed")
            kind = "success" if record["success"] else "failure"
            require(kept[kind] is None, "More than one committed video for outcome")
            kept[kind] = video
        rows.append(record)
    rows.sort(key=lambda row: row["seed"])
    require([r["seed"] for r in rows] == metadata["seeds"][:len(rows)], "Committed seeds are not the expected prefix")
    return rows, kept


def write_indexes(out, rows, kept, metadata, instruction=""):
    if not instruction and rows:
        instruction = rows[0].get("instruction", "")
    summary = {"task": metadata["task"], "instruction": instruction,
               "policy_path": metadata["policy_path"], "episodes": len(rows),
               "successes": sum(r["success"] for r in rows), "horizon_steps": metadata["horizon_steps"],
               "seeds": [metadata["seeds"][0], metadata["seeds"][-1]], "videos": kept,
               "chunk_size": PREDICTION_STEPS, "n_action_steps": EXECUTION_STEPS, "smoke_only": metadata["smoke_only"],
               "preflight_only": metadata["preflight_only"], "evaluation_mode": metadata["evaluation_mode"],
               "execution_policy": EXECUTION_POLICY, "checkpoint_n_action_steps": PREDICTION_STEPS,
               "complete": len(rows) == len(metadata["seeds"]), "diagnostic_schema": "success-snapshot-v1",
               "joint_delta_metadata": metadata,
               "episodes_with_self_contact": sum(bool(r["self_contact_frames"]) for r in rows),
               "wall_minutes": round(sum(r["wall_seconds"] for r in rows)/60, 1),
               "wall_minutes_basis": "sum of committed episode timings; excludes reset/startup overhead",
               "inference_count": sum(r["inference_count"] for r in rows),
               "select_action_wall_seconds": sum(r["select_action_wall_seconds"] for r in rows)}
    # These are derived indexes. A crash between the two replaces is recoverable
    # from immutable per-episode receipts, which are the sole commit authority.
    atomic_json(out / "episodes.json", rows); atomic_json(out / "summary.json", summary)
    return summary


def quarantine_uncommitted(out, seed):
    paths = [p for pattern in (f"episode_seed{seed}.npz*", f"_tmp_seed{seed}.mp4",
             f"*_success_seed{seed}.mp4", f"*_failure_seed{seed}.mp4") for p in out.glob(pattern)]
    if paths:
        backup = out / "interrupted" / str(time.time_ns()); backup.mkdir(parents=True)
        for path in paths:
            path.replace(backup / path.name)
        sync_directory(out)


def commit_episode(out, record, arrays, metadata, video):
    import numpy as np
    archive = out / f"episode_seed{record['seed']}.npz"
    receipt = out / "_commits" / f"episode_seed{record['seed']}.json"
    require(not receipt.exists(), "Refuse to overwrite a committed episode")
    temporary = archive.with_name(archive.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays); stream.flush(); os.fsync(stream.fileno())
    validate_archive(temporary, record, metadata)
    temporary.replace(archive); sync_directory(out)
    artifacts = {archive.name: sha(archive)}
    if video is not None:
        require((out / video).is_file() and (out / video).stat().st_size > 0, "Empty outcome video")
        with (out / video).open("rb") as stream:
            os.fsync(stream.fileno())
        artifacts[video] = sha(out / video)
    atomic_json(receipt, {"schema": "joint-delta-action15-episode-commit-v1", "protocol_sha256": identity(metadata),
                         "record": record, "artifact_sha256": artifacts, "video": video})


def prepare(args):
    policy = args.policy_path.expanduser().resolve(strict=True)
    smoke = args.smoke_steps is not None
    require(args.n_action_steps == EXECUTION_STEPS and args.episodes == (1 if smoke else 25),
            "Execution15 requires 25 official seeds or exactly one preflight seed")
    require(not smoke or 1 <= args.smoke_steps <= 31, "Preflight steps must be in 1..31")
    seeds = read(args.seeds_dir / f"{args.task}.json")["seeds"][:args.episodes]
    require(seeds == SEEDS[:args.episodes], "Evaluation seed protocol differs")
    horizon = int(read(args.horizons)[args.task])
    require(not smoke or args.smoke_steps < horizon, "Preflight horizon must be strictly shorter than official horizon")
    manifest = validate_checkpoint(policy, args.delta_manifest.expanduser().resolve(strict=True), smoke)
    source_paths = [SCRIPT, SCRIPT.parent / "eval_smolvla_joint_delta.py",
                    ROOT / "vla/joint_delta.py", ROOT / "vla/joint_delta_action15.py", SCRIPT.parent / "sim_env.py",
                    SCRIPT.parent / "eval_diagnostics.py", PROJECT / "scripts/rby1_format.py",
                    PROJECT / "scripts/success_original.py", PROJECT / "scripts/vendor/original_predicates.py"]
    metadata = {"schema": "joint-delta-action15-evaluation-v1", "action_representation": REPRESENTATION,
                "task": args.task, "seeds": seeds, "policy_path": str(policy), "model_sha256": manifest["model_sha256"],
                "policy_config_sha256": sha(policy / "config.json"),
                "training_config_sha256": manifest["training_config_sha256"], "device": args.device,
                "delta_manifest_sha256": sha(policy / "joint_delta_manifest.json"),
                "stats_sha256": manifest["stats_sha256"], "processor_sha256": manifest["processor_sha256"],
                "completed_training_steps": manifest["completed_steps"], "training_mode": manifest["training_mode"],
                "checkpoint_n_action_steps": 50, "execution_policy": EXECUTION_POLICY,
                "evaluation_mode": "preflight" if smoke else "official",
                "preflight_only": smoke, "preflight_steps": args.smoke_steps,
                "chunk_size": PREDICTION_STEPS, "n_action_steps": EXECUTION_STEPS, "fps": 15, "horizon_steps": horizon,
                "horizons_sha256": sha(args.horizons), "seed_file_sha256": sha(args.seeds_dir / f"{args.task}.json"),
                "smoke_only": smoke, "smoke_steps": args.smoke_steps, "video_enabled": not args.no_video,
                "source_sha256": {str(p): sha(p) for p in source_paths}}
    out = args.output.expanduser().resolve() / args.task
    require(not out.is_relative_to(policy) and not policy.is_relative_to(out), "Output overlaps checkpoint")
    if (out / "run_metadata.json").exists():
        require(args.resume and read(out / "run_metadata.json") == metadata, "Resume required or immutable protocol changed")
    else:
        require(not out.exists() or not any(out.iterdir()), "Refuse nonempty output without ownership metadata")
        out.mkdir(parents=True, exist_ok=True); atomic_json(out / "run_metadata.json", metadata)
    rows, kept = inspect_commits(out, metadata)
    write_indexes(out, rows, kept, metadata)
    return out, metadata, rows, kept


def simulate(args, out, metadata, results, kept):
    import project_paths as paths
    paths.prepare_assets()
    import pinocchio  # noqa: F401; required before Isaac Sim, as in the original evaluator
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "width": 1440, "height": 900, "renderer": "RayTracedLighting"})
    import numpy as np
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from joint_delta_action15 import DeltaAction15Policy
    import rby1_format as R
    import sim_env
    from eval_diagnostics import capture_success, capture_success_metadata
    from video import Mp4Writer

    env = sim_env.TaskEnv(app, args.task, front_video_size=None if args.no_video else (960, 540))
    instruction = env.meta["Language Instruction"]; arm_idx, fingers = R._idx(env.names)
    require(sim_env.FPS == 15, "Control frequency changed")
    base = SmolVLAPolicy.from_pretrained(metadata["policy_path"]).to(args.device).eval()
    pre, post = make_pre_post_processors(base.config, pretrained_path=metadata["policy_path"],
                        preprocessor_overrides={"device_processor": {"device": args.device}})
    policy = DeltaAction15Policy(base, pre, post)
    horizon = metadata["smoke_steps"] or metadata["horizon_steps"]

    def observation():
        images, _ = env.capture(); q = env.get_q()
        batch = {"observation.state": torch.from_numpy(R.state16(q[None], env.names)).float(), "task": [instruction]}
        for cam, key in R.CAMERA_KEYS.items():
            batch[f"observation.images.{key}"] = torch.from_numpy(np.ascontiguousarray(images[cam])).permute(2, 0, 1).float()[None] / 255.
        return batch, q

    def trace_row(q):
        env.fk(q)
        row = {"tcp_left": env.tcp("left")[0].tolist(), "tcp_right": env.tcp("right")[0].tolist(),
               "open_right": float(R.opening(q, fingers, "right")), "open_left": float(R.opening(q, fingers, "left"))}
        for obj in env.meta["objects"]:
            try: row[obj["name"]] = env.object_center(obj["name"])[:3].round(4).tolist()
            except Exception: pass
        for key in env.success.arts:
            for name, value in env.fixture_joints(key).items():
                if abs(value) > 1e-4 or "Drawer" in name or "micro" in name or "knob" in name:
                    row[name] = round(float(value), 4)
        return row

    def landmarks():
        links = {"T4": "Drawer001", "T7": "Drawer001", "T9": "Drawer003", "T5": "Microwave089_door"}
        if args.task in links: return {"handle": env.handle_point(links[args.task]).round(4).tolist()}
        if args.task == "T6": return {"knob": env.knob_center().round(4).tolist()}
        return {}

    for seed in metadata["seeds"][len(results):]:
        quarantine_uncommitted(out, seed)
        env.reset(seed); marks = landmarks(); diagnostic_metadata = capture_success_metadata(env.success)
        policy.reset(); torch.manual_seed(seed)
        writer = Mp4Writer(out / f"_tmp_seed{seed}.mp4", sim_env.FPS) if not args.no_video and None in kept.values() else None
        started = time.monotonic(); success = False; self_contact = {}; diagnostic_seconds = 0.
        actions, trace, diagnostics, replans, latency = [], [], [], [], []
        raw_delta, anchors, states, applied, chunks, offsets = [], [], [], [], [], []
        prediction_lengths, retained_lengths = [], []
        for steps in range(1, horizon + 1):
            env.success.update(); before = time.perf_counter()
            diagnostics.append(capture_success(env.success, steps, "post_update_pre_action"))
            diagnostic_seconds += time.perf_counter() - before
            if env.success.success_original:
                success = True; diagnostics[-1]["phase"] = "post_update_terminal_success"; break
            batch, q = observation(); states.append(batch["observation.state"].numpy()[0].copy())
            trace.append(trace_row(q)); replans.append(bool(policy.needs_replan())); before = time.perf_counter()
            with torch.inference_mode():
                act = policy.select_action(batch)
            act = act.detach().float().cpu().numpy().reshape(-1)
            require(act.shape == (16,) and np.isfinite(act).all(), "Nonfinite/wrong delta reconstruction")
            latency.append((time.perf_counter() - before) * 1000)
            detail = policy.last_delta
            raw_delta.append(detail["executed_delta"].detach().cpu().numpy().reshape(16).copy())
            anchors.append(detail["chunk_anchor"].detach().cpu().numpy().reshape(14).copy())
            chunks.append(int(detail["chunk_index"])); offsets.append(int(detail["chunk_offset"]))
            prediction_lengths.append(int(detail["predicted_chunk_length"]))
            retained_lengths.append(int(detail["retained_chunk_length"]))
            actions.append(act.copy())
            env.target[arm_idx] = act[:14]
            env.grip_open["right"], env.grip_open["left"] = bool(act[14] > .5), bool(act[15] > .5)
            env.finger_step(); applied.append(env.target[arm_idx].copy())
            if writer is not None:
                writer.frame(env.front_image(), f"{args.task} seed {seed} | step {steps}/{horizon} | t={env.time:5.1f}s")
            env.apply(env.target.copy())
            for pair in env.self_contact:
                if pair not in (("ee_finger_l1", "ee_finger_l2"), ("ee_finger_r1", "ee_finger_r2")):
                    self_contact["|".join(pair)] = self_contact.get("|".join(pair), 0) + 1
        if success: terminal = diagnostics[-1]
        else:
            env.success.refresh(); terminal = capture_success(env.success, steps, "post_action_refresh_only")
        record = {"task": args.task, "instruction": instruction, "seed": seed, "success": success, "steps": steps,
                  "sim_seconds": round(steps / sim_env.FPS, 2), "wall_seconds": round(time.monotonic()-started, 1),
                  "self_contact_frames": self_contact, "chunk_size": PREDICTION_STEPS, "n_action_steps": EXECUTION_STEPS,
                  "smoke_only": metadata["smoke_only"], "preflight_only": metadata["preflight_only"],
                  "execution_policy": EXECUTION_POLICY, "action_representation": REPRESENTATION,
                  "action_count": len(actions), "inference_count": sum(replans),
                  "select_action_wall_seconds": round(sum(latency)/1000, 6),
                  "diagnostic_capture_seconds": round(diagnostic_seconds, 6),
                  "raw_predicate_true_frames": sum(bool(d.get("raw_predicate")) for d in diagnostics)}
        video = None
        if writer is not None:
            writer.close(); kind = "success" if success else "failure"
            if kept[kind] is None:
                video = f"{args.task}_{kind}_seed{seed}.mp4"; writer.path.replace(out / video)
            elif writer.path.exists(): writer.path.unlink()
        arrays = dict(actions=np.array(actions, dtype=np.float32), raw_delta_actions=np.array(raw_delta, dtype=np.float32),
                      chunk_anchors=np.array(anchors, dtype=np.float32), measured_states=np.array(states, dtype=np.float32),
                      applied_arm_targets=np.array(applied, dtype=np.float64), arm_joint_limits=env.limits[arm_idx].copy(),
                      chunk_indices=np.array(chunks, dtype=np.int64), chunk_offsets=np.array(offsets, dtype=np.int64),
                      predicted_chunk_lengths=np.array(prediction_lengths, dtype=np.int64),
                      retained_chunk_lengths=np.array(retained_lengths, dtype=np.int64),
                      action_replan=np.array(replans, dtype=bool), select_action_wall_ms=np.array(latency, dtype=np.float64),
                      trace=np.array([json.dumps(x) for x in trace]), landmarks=json.dumps(marks), success=success,
                      diagnostics=np.array([json.dumps(x, allow_nan=False) for x in diagnostics]),
                      terminal_diagnostics=json.dumps(terminal, allow_nan=False),
                      diagnostic_metadata=json.dumps(diagnostic_metadata, allow_nan=False),
                      joint_delta_metadata=json.dumps(metadata, allow_nan=False))
        commit_episode(out, record, arrays, metadata, video)
        results.append(record)
        if video: kept["success" if success else "failure"] = video
        write_indexes(out, results, kept, metadata, instruction)
        print(f"[{args.task}] episode {len(results)}/{len(metadata['seeds'])} seed {seed}: "
              f"{'SUCCESS' if success else 'fail'} ({steps} steps) | {sum(r['success'] for r in results)}/{len(results)}", flush=True)
    # Validate and publish before app.close(), which can terminate the process.
    results, kept = inspect_commits(out, metadata)
    summary = write_indexes(out, results, kept, metadata, instruction)
    print("TASK_SUMMARY", json.dumps(summary), flush=True)
    app.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-path", type=Path, required=True)
    parser.add_argument("--delta-manifest", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--seeds-dir", type=Path, default=PROJECT / "vla_lab/eval_seeds")
    parser.add_argument("--horizons", type=Path, default=PROJECT / "vla_lab/eval_horizons.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n-action-steps", type=int, default=EXECUTION_STEPS)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight-steps", type=int, dest="smoke_steps",
                        help="Separate short evaluation of the SAME official checkpoint, at most 31 steps")
    args = parser.parse_args()
    out, metadata, rows, kept = prepare(args)
    if len(rows) == len(metadata["seeds"]):
        print("TASK_ALREADY_COMPLETE", json.dumps(write_indexes(out, rows, kept, metadata)), flush=True)
        return
    simulate(args, out, metadata, rows, kept)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush()
        # Do not call SimulationApp.close() on the error path: it may exit with
        # code zero and hide a failed validation. Supervisor owns process cleanup.
        os._exit(1)
