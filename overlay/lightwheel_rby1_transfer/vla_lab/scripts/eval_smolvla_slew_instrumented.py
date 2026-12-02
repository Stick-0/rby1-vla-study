"""Evaluate a SmolVLA checkpoint on one RB-Y1 task in Isaac Sim (headless), in the oracle's environment.

  ./vla_lab/eval_smolvla.sh --policy-path <RUN_FOLDER>/checkpoints/last/pretrained_model --output <EVAL_DIR>

Same scene, cameras, 15 fps control and success_original as collection. Each episode starts from a
fixed layout seed (vla_lab/eval_seeds/Txx.json) and ends at success_original or at the task horizon
(vla_lab/eval_horizons.json: 2 x the longest oracle demonstration). The policy sees the three camera
images, the 16-D RB-Y1 state and the task's language instruction, exactly like the training data, and
its 16-D action is applied with an arm target slew limit relative to the previous applied target.
Only the arm target adapter changes: default 0.8 rad/s at 15 Hz. Raw policy actions are preserved
for audit. Gripper commands, finger slew, cameras, physics, success checks and action chunks stay unchanged.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import project_paths as paths

TASKS = [f"T{i}" for i in range(1, 11)]
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--policy-path", type=Path, required=True, help="<RUN_FOLDER>/checkpoints/<step|last>/pretrained_model")
p.add_argument("--task", choices=TASKS, required=True)
p.add_argument("--output", type=Path, required=True, help="evaluation folder (one subfolder per task)")
p.add_argument("--episodes", type=int, default=50, help="first N seeds of the task's seed list")
p.add_argument("--seeds-dir", type=Path, default=paths.ROOT / "vla_lab/eval_seeds")
p.add_argument("--horizons", type=Path, default=paths.ROOT / "vla_lab/eval_horizons.json")
p.add_argument("--device", default="cuda")
p.add_argument("--no-video", action="store_true", help="do not keep one success and one failure video")
p.add_argument("--n-action-steps", type=int, help="execute this many actions of each 50-step chunk before re-planning (default: checkpoint config)")
p.add_argument("--joint-target-speed", type=float, default=0.8, help="maximum arm target change in rad/s, relative to previous applied target")
a = p.parse_args()
if not 0 < a.joint_target_speed < float("inf"):
    p.error("--joint-target-speed must be finite and positive")

seeds = json.loads((a.seeds_dir / f"{a.task}.json").read_text())["seeds"][: a.episodes]
horizon = int(json.loads(a.horizons.read_text())[a.task])
out = (a.output.expanduser().resolve() / a.task)
out.mkdir(parents=True, exist_ok=True)
paths.prepare_assets()

import pinocchio  # noqa: F401  (import before Isaac Sim, as in the collector)
from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "width": 1440, "height": 900, "renderer": "RayTracedLighting"})
import numpy as np
import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
import rby1_format as R
import sim_env
from eval_diagnostics import capture_success, capture_success_metadata
from video import Mp4Writer
from joint_target_slew import checked_limits, check_previous_target, limit_arm_target, step_limit, validate_applied_target

env = sim_env.TaskEnv(app, a.task, front_video_size=None if a.no_video else (960, 540))
instruction = env.meta["Language Instruction"]
arm_idx, _ = R._idx(env.names)
arm_joint_limits = checked_limits(env.limits[arm_idx]).copy()
arm_step_limit = step_limit(a.joint_target_speed, sim_env.FPS)
t_load = time.monotonic()
policy = SmolVLAPolicy.from_pretrained(str(a.policy_path))
policy.to(a.device).eval()
if a.n_action_steps is not None:
    if not 1 <= a.n_action_steps <= policy.config.chunk_size:
        raise ValueError("n_action_steps must be between 1 and chunk_size")
    policy.config.n_action_steps = a.n_action_steps
if policy.config.chunk_size != 50 or policy.config.n_action_steps != 50:
    raise ValueError("The slew experiment must preserve chunk_size=50 and n_action_steps=50")
pre, post = make_pre_post_processors(policy.config, pretrained_path=str(a.policy_path),
                                     preprocessor_overrides={"device_processor": {"device": a.device}})
print(f"POLICY {a.policy_path} loaded in {time.monotonic() - t_load:.1f} s; chunk {policy.config.chunk_size}, "
      f"n_action_steps {policy.config.n_action_steps}; horizon {horizon} steps", flush=True)


def observation():
    images, _ = env.capture()
    q = env.get_q()
    batch = {"observation.state": torch.from_numpy(R.state16(q[None], env.names)).float(), "task": [instruction]}
    for cam, key in R.CAMERA_KEYS.items():
        img = torch.from_numpy(np.ascontiguousarray(images[cam])).permute(2, 0, 1).float() / 255.0
        batch[f"observation.images.{key}"] = img[None]
    return batch, q


def trace_row(q):
    """Observable signals for the failure analysis: TCPs, gripper openings, object centres, fixture joints."""
    env.fk(q)
    row = {"tcp_left": env.tcp("left")[0].tolist(), "tcp_right": env.tcp("right")[0].tolist(),
           "open_right": float(R.opening(q, R._idx(env.names)[1], "right")), "open_left": float(R.opening(q, R._idx(env.names)[1], "left"))}
    for o in env.meta["objects"]:
        try:
            row[o["name"]] = env.object_center(o["name"])[:3].round(4).tolist()
        except Exception:
            pass
    for k in env.success.arts:
        for n, v in env.fixture_joints(k).items():
            if abs(v) > 1e-4 or "Drawer" in n or "micro" in n or "knob" in n:
                row[n] = round(float(v), 4)
    return row


LANDMARKS = {"T4": [("handle", "Drawer001")], "T7": [("handle", "Drawer001")], "T9": [("handle", "Drawer003")],
             "T5": [("handle", "Microwave089_door")]}


def landmarks():
    """Ground-truth targets at reset (robot frame) used by the failure analysis."""
    out = {}
    for name, link in LANDMARKS.get(a.task, []):
        out[name] = env.handle_point(link).round(4).tolist()
    if a.task == "T6":
        out["knob"] = env.knob_center().round(4).tolist()
    return out


results = []
kept = {"success": None, "failure": None}
t_all = time.monotonic()
for i, seed in enumerate(seeds):
    env.reset(seed)
    initial_arm_targets = check_previous_target(env.target[arm_idx], arm_joint_limits).copy()
    marks = landmarks()
    diagnostic_metadata = capture_success_metadata(env.success)
    policy.reset()
    torch.manual_seed(seed)
    writer = None
    if not a.no_video and (kept["success"] is None or kept["failure"] is None):
        writer = Mp4Writer(out / f"_tmp_seed{seed}.mp4", sim_env.FPS)
    t0 = time.monotonic()
    success, steps, trace, actions = False, 0, [], []
    diagnostics, replans, action_wall_ms = [], [], []
    previous_arm_targets, applied_actions, observed_arm_positions = [], [], []
    applied_arm_target_deltas, slew_limited_joints, joint_limit_clipped_joints = [], [], []
    slew_diagnostics = []
    diagnostic_seconds = 0.0
    self_contact = {}  # "link|link" -> frames in contact (PhysX contact report; fingers of one hand excluded)
    for steps in range(1, horizon + 1):
        env.success.update()
        diagnostic_t0 = time.perf_counter()
        diagnostics.append(capture_success(env.success, steps, "post_update_pre_action"))
        diagnostic_seconds += time.perf_counter() - diagnostic_t0
        if env.success.success_original:
            success = True
            diagnostics[-1]["phase"] = "post_update_terminal_success"
            break
        batch, q = observation()
        trace.append(trace_row(q))
        replans.append(bool(policy._check_get_actions_condition()))
        action_t0 = time.perf_counter()
        with torch.inference_mode():
            act = post(policy.select_action(pre(batch)))
        act = act.float().cpu().numpy().reshape(-1)
        action_wall_ms.append((time.perf_counter() - action_t0) * 1000)
        if act.shape != (16,) or not np.isfinite(act).all():
            raise ValueError("Policy must produce 16 finite unnormalized action values")
        actions.append(act.tolist())  # Preserve existing field as RAW policy outputs.
        previous_target = check_previous_target(env.target[arm_idx], arm_joint_limits).copy()
        limited_arm = limit_arm_target(act[:14], previous_target, a.joint_target_speed, sim_env.FPS)
        env.target[arm_idx] = limited_arm
        env.grip_open["right"], env.grip_open["left"] = bool(act[14] > 0.5), bool(act[15] > 0.5)
        env.finger_step()  # Unchanged; also clips all joint targets to physical joint limits.
        actual_arm = np.asarray(env.target[arm_idx], dtype=np.float64).copy()
        slew_diagnostic = validate_applied_target(act[:14], previous_target, limited_arm, actual_arm,
                                                  arm_joint_limits, a.joint_target_speed, sim_env.FPS)
        previous_arm_targets.append(previous_target)
        observed_arm_positions.append(np.asarray(q[arm_idx], dtype=np.float64).copy())
        applied_actions.append(np.r_[actual_arm, act[14:16].astype(np.float64)])
        applied_arm_target_deltas.append(actual_arm - previous_target)
        slew_limited_joints.append(np.asarray(act[:14], dtype=np.float64) != limited_arm)
        joint_limit_clipped_joints.append(limited_arm != actual_arm)
        slew_diagnostics.append(slew_diagnostic)
        if writer is not None:
            writer.frame(env.front_image(), f"{a.task} seed {seed} | step {steps}/{horizon} | t={env.time:5.1f}s")
        env.apply(env.target.copy())
        for pair in env.self_contact:
            if pair not in (("ee_finger_l1", "ee_finger_l2"), ("ee_finger_r1", "ee_finger_r2")):
                self_contact["|".join(pair)] = self_contact.get("|".join(pair), 0) + 1
    # Read final physical state without advancing simulation or the success latch.
    if success:
        terminal_diagnostics = diagnostics[-1]
    else:
        env.success.refresh()
        terminal_diagnostics = capture_success(env.success, steps, "post_action_refresh_only")
    wall = time.monotonic() - t0
    rec = {"task": a.task, "seed": seed, "success": success, "steps": steps, "sim_seconds": round(steps / sim_env.FPS, 2),
           "wall_seconds": round(wall, 1), "self_contact_frames": self_contact,
           "chunk_size": policy.config.chunk_size, "n_action_steps": policy.config.n_action_steps,
           "action_count": len(actions), "inference_count": sum(replans),
           "select_action_wall_seconds": round(sum(action_wall_ms) / 1000, 6),
           "diagnostic_capture_seconds": round(diagnostic_seconds, 6),
           "raw_predicate_true_frames": sum(bool(d.get("raw_predicate", False)) for d in diagnostics),
           "control_adapter": "joint-target-slew-v1", "joint_target_speed_rad_s": a.joint_target_speed,
           "control_fps": sim_env.FPS, "max_joint_target_delta_rad": arm_step_limit,
           "slew_reference": "previous_applied_arm_target", "slew_cap_verified": True,
           "slew_limited_frames": sum(bool(np.any(mask)) for mask in slew_limited_joints),
           "joint_limit_clipped_frames": sum(bool(np.any(mask)) for mask in joint_limit_clipped_joints),
           "max_applied_arm_delta_rad": max((d["applied_delta_max_rad"] for d in slew_diagnostics), default=0.0),
           "max_raw_arm_delta_rad": max((d["raw_delta_max_rad"] for d in slew_diagnostics), default=0.0)}
    results.append(rec)
    np.savez_compressed(out / f"episode_seed{seed}.npz", actions=np.array(actions, dtype=np.float32),
                        trace=np.array([json.dumps(r) for r in trace]), landmarks=json.dumps(marks), success=success,
                        diagnostics=np.array([json.dumps(d, allow_nan=False) for d in diagnostics]),
                        terminal_diagnostics=json.dumps(terminal_diagnostics, allow_nan=False),
                        diagnostic_metadata=json.dumps(diagnostic_metadata, allow_nan=False),
                        action_replan=np.array(replans, dtype=bool),
                        select_action_wall_ms=np.array(action_wall_ms, dtype=np.float64),
                        applied_actions=np.asarray(applied_actions, dtype=np.float64).reshape(-1, 16),
                        previous_arm_targets=np.asarray(previous_arm_targets, dtype=np.float64).reshape(-1, 14),
                        observed_arm_positions=np.asarray(observed_arm_positions, dtype=np.float64).reshape(-1, 14),
                        initial_arm_targets=initial_arm_targets, arm_joint_limits=arm_joint_limits,
                        applied_arm_target_deltas=np.asarray(applied_arm_target_deltas, dtype=np.float64).reshape(-1, 14),
                        slew_limited_joints=np.asarray(slew_limited_joints, dtype=bool).reshape(-1, 14),
                        joint_limit_clipped_joints=np.asarray(joint_limit_clipped_joints, dtype=bool).reshape(-1, 14),
                        slew_diagnostics=np.array([json.dumps(d, allow_nan=False) for d in slew_diagnostics]),
                        joint_target_speed_rad_s=np.float64(a.joint_target_speed), control_fps=np.float64(sim_env.FPS),
                        slew_reference="previous_applied_arm_target", control_adapter="joint-target-slew-v1")
    temporary = out / "episodes.json.tmp"
    temporary.write_text(json.dumps(results, indent=2))
    temporary.replace(out / "episodes.json")
    if writer is not None:
        writer.close()
        key = "success" if success else "failure"
        if kept[key] is None and writer.path.exists():
            dest = out / f"{a.task}_{key}_seed{seed}.mp4"
            writer.path.replace(dest)
            kept[key] = dest.name
        elif writer.path.exists():
            writer.path.unlink()
    done = sum(r["success"] for r in results)
    print(f"[{a.task}] episode {i + 1}/{len(seeds)} seed {seed}: {'SUCCESS' if success else 'fail'} "
          f"({steps} steps, {wall:.0f} s) | {done}/{i + 1}", flush=True)

summary = {"task": a.task, "instruction": instruction, "policy_path": str(a.policy_path), "episodes": len(results),
           "successes": sum(r["success"] for r in results),
           "episodes_with_self_contact": sum(bool(r["self_contact_frames"]) for r in results), "horizon_steps": horizon, "seeds": [seeds[0], seeds[-1]],
           "wall_minutes": round((time.monotonic() - t_all) / 60, 1), "videos": kept,
           "chunk_size": policy.config.chunk_size, "n_action_steps": policy.config.n_action_steps,
           "diagnostic_schema": "success-snapshot-v1",
           "inference_count": sum(r["inference_count"] for r in results),
           "select_action_wall_seconds": sum(r["select_action_wall_seconds"] for r in results),
           "control_adapter": "joint-target-slew-v1", "joint_target_speed_rad_s": a.joint_target_speed,
           "control_fps": sim_env.FPS, "max_joint_target_delta_rad": arm_step_limit,
           "slew_reference": "previous_applied_arm_target", "slew_cap_verified": True,
           "slew_limited_frames": sum(r["slew_limited_frames"] for r in results),
           "joint_limit_clipped_frames": sum(r["joint_limit_clipped_frames"] for r in results),
           "max_applied_arm_delta_rad": max((r["max_applied_arm_delta_rad"] for r in results), default=0.0)}
(out / "episodes.json").write_text(json.dumps(results, indent=2))
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print("TASK_SUMMARY", json.dumps(summary), flush=True)
app.close()
