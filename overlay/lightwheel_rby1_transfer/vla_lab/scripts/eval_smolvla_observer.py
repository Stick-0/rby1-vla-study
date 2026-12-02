"""Evaluate a SmolVLA observer checkpoint (C0/C1; causal RGB/joint history only).

Evaluate a SmolVLA checkpoint on one RB-Y1 task in Isaac Sim (headless), in the oracle's environment.

  ./run_python.sh vla_lab/scripts/eval_smolvla_observer.py --policy-path <OBSERVER_MODEL> --task T1 --episodes 25 --output <EVAL_DIR>

Same scene, cameras, 15 fps control and success_original as collection. Each episode starts from a
fixed layout seed (vla_lab/eval_seeds/Txx.json) and ends at success_original or at the task horizon
(vla_lab/eval_horizons.json: 2 x the longest oracle demonstration). The policy sees the three camera
images, the 16-D RB-Y1 state and the task's language instruction, exactly like the training data, and
its 16-D action is applied as in the collector: arm joint targets directly, gripper 0/1 as the
open/close command of the slew-limited fingers.
"""
import argparse
from collections import deque
import hashlib
import json
import sys
import time
from pathlib import Path

class ObservationHistory:
    """An episode-local ring buffer; accepts only RGB tensors and normalized q16."""
    offsets = (-10, -5, 0)

    def __init__(self, image_preprocessor):
        self.image_preprocessor = image_preprocessor
        self.reset()

    def reset(self):
        self.frames, self.states = deque(maxlen=11), deque(maxlen=11)
        self.count = 0

    def append(self, processed_batch):
        import torch
        allowed = [f"observation.images.camera{i}" for i in (1, 2, 3)]
        frames = self.image_preprocessor({key: processed_batch[key] for key in allowed}, image_size=96)
        state = processed_batch["observation.state"]
        if frames.shape != (1, 3, 3, 96, 96) or state.shape != (1, 16):
            raise ValueError(f"Observer accepts RGB3/q16 only: {frames.shape}, {state.shape}")
        if not torch.isfinite(frames).all() or not torch.isfinite(state).all():
            raise ValueError("Non-finite observer input")
        self.frames.append(frames.detach().clone())
        self.states.append(state.detach().clone())
        self.count += 1
        t, start = self.count - 1, self.count - len(self.frames)
        indices = [max(t + lag, 0) for lag in self.offsets]
        valid = torch.tensor([[t + lag >= 0 for lag in self.offsets]], dtype=torch.bool, device=state.device)
        images = torch.stack([self.frames[i-start] for i in indices], dim=1)
        states = torch.stack([self.states[i-start] for i in indices], dim=1)
        return images, states, valid, indices


def observer_history_self_test():
    import torch
    def fake_image(data, image_size):
        assert set(data) == {f"observation.images.camera{i}" for i in (1, 2, 3)}
        return torch.zeros(1, 3, 3, image_size, image_size)
    history = ObservationHistory(fake_image)
    for t in range(21):
        batch = {"observation.state": torch.full((1, 16), float(t)),
                 **{f"observation.images.camera{i}": torch.zeros(1, 3, 96, 96) for i in (1, 2, 3)}}
        images, states, valid, indices = history.append(batch)
        assert images.shape == (1, 3, 3, 3, 96, 96)
        assert indices == [max(t+d, 0) for d in history.offsets]
        assert states[0, :, 0].tolist() == indices
        assert valid.tolist() == [[t+d >= 0 for d in history.offsets]]
    history.reset()
    images, states, valid, indices = history.append(batch)
    assert history.count == 1 and indices == [0, 0, 0] and valid.tolist() == [[False, False, True]]
    assert states[0, :, 0].tolist() == [20., 20., 20.]
    return {"status": "PASS", "checks": 22, "gpu_used": False}


if "--self-test" in sys.argv:
    print(json.dumps(observer_history_self_test()))
    raise SystemExit(0)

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
a = p.parse_args()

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
# Prefer the frozen sibling module, then the workspace implementation.
_here = Path(__file__).resolve().parent
_observer_dir = next((p for p in [_here, *[x / "vla" for x in (_here, *_here.parents)]]
                      if (p / "state_observer_policy.py").is_file()), None)
if _observer_dir is None:
    raise RuntimeError("Missing state_observer_policy.py")
sys.path.insert(0, str(_observer_dir))
from state_observer_policy import history_image_tensor, load_observer_policy
import rby1_format as R
import sim_env
from eval_diagnostics import capture_success, capture_success_metadata
from video import Mp4Writer

env = sim_env.TaskEnv(app, a.task, front_video_size=None if a.no_video else (960, 540))
instruction = env.meta["Language Instruction"]
arm_idx, _ = R._idx(env.names)
t_load = time.monotonic()
policy, observer_manifest = load_observer_policy(a.policy_path, device=a.device)
if a.n_action_steps not in (None, 50) or policy.config.chunk_size != 50 or policy.config.n_action_steps != 50:
    raise ValueError("The controlled observer experiment requires chunk50/action50")
# The observer loader verifies checkpoint hashes; processors remain the original ones.
processor_path = a.policy_path.expanduser().resolve()
pre, post = make_pre_post_processors(policy.base_policy.config, pretrained_path=str(processor_path),
                                     preprocessor_overrides={"device_processor": {"device": a.device}})
training_path = a.policy_path.expanduser().resolve() / "training_manifest.json"
training_manifest = json.loads(training_path.read_text())
with training_path.open("rb") as stream:
    training_manifest_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
observer_enabled = bool(training_manifest["conditioning_enabled"])
if type(training_manifest["conditioning_enabled"]) is not bool or int(observer_enabled) != policy.observer_config.conditioning_gate:
    raise ValueError("Training receipt conditioning gate differs from the loaded observer")
observer_metadata = {**training_manifest, "history_offsets": [-10, -5, 0], "image_size": 96,
                     "input_state_dim": 16, "input_allowlist": ["camera1", "camera2", "camera3", "normalized_state16"],
                     "proxy_names": list(policy.observer_config.target_names),
                     "training_manifest_sha256": training_manifest_sha256,
                     "observer_manifest": observer_manifest,
                     "label_interpretation": "observation-derived proxies; not physical grasp ground truth"}
history = ObservationHistory(history_image_tensor)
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
    marks = landmarks()
    diagnostic_metadata = capture_success_metadata(env.success)
    policy.reset()
    history.reset()
    torch.manual_seed(seed)
    writer = None
    if not a.no_video and (kept["success"] is None or kept["failure"] is None):
        writer = Mp4Writer(out / f"_tmp_seed{seed}.mp4", sim_env.FPS)
    t0 = time.monotonic()
    success, steps, trace, actions = False, 0, [], []
    diagnostics, replans, action_wall_ms = [], [], []
    observer_probs, observer_wall_ms, history_valid, history_indices, history_counts = [], [], [], [], []
    observer_updates, observer_condition_l2 = [], []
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
            # Only this allowlisted batch reaches the policy/observer. GT traces
            # above are retained for post-hoc analysis and never passed here.
            processed = pre(batch)
            hist_images, hist_states, hist_valid, hist_indices = history.append(processed)
            act = post(policy.select_action(processed, history_images=hist_images,
                                           history_states=hist_states, history_valid=hist_valid))
        auxiliary = policy.last_observer
        if bool(auxiliary["conditioning_gate"]) != observer_enabled:
            raise ValueError("Runtime observer gate differs from training manifest")
        observer_probs.append(auxiliary["probabilities"].reshape(-1).tolist())
        observer_wall_ms.append(float(auxiliary["observer_wall_ms"]))
        observer_updates.append(bool(auxiliary["updated"]))
        observer_condition_l2.append(float(auxiliary["condition_l2"].reshape(-1)[0]))
        history_valid.append(hist_valid.cpu().numpy().reshape(-1).tolist())
        history_indices.append(hist_indices)
        history_counts.append(history.count)
        act = act.float().cpu().numpy().reshape(-1)
        action_wall_ms.append((time.perf_counter() - action_t0) * 1000)
        actions.append(act.tolist())
        env.target[arm_idx] = act[:14]
        env.grip_open["right"], env.grip_open["left"] = bool(act[14] > 0.5), bool(act[15] > 0.5)
        env.finger_step()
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
           "observer_conditioning_enabled": observer_enabled, "observer_frame_count": history.count,
           "observer_inference_count": sum(observer_updates),
           "observer_wall_seconds": round(sum(observer_wall_ms) / 1000, 6)}
    results.append(rec)
    np.savez_compressed(out / f"episode_seed{seed}.npz", actions=np.array(actions, dtype=np.float32),
                        trace=np.array([json.dumps(r) for r in trace]), landmarks=json.dumps(marks), success=success,
                        diagnostics=np.array([json.dumps(d, allow_nan=False) for d in diagnostics]),
                        terminal_diagnostics=json.dumps(terminal_diagnostics, allow_nan=False),
                        diagnostic_metadata=json.dumps(diagnostic_metadata, allow_nan=False),
                        action_replan=np.array(replans, dtype=bool),
                        select_action_wall_ms=np.array(action_wall_ms, dtype=np.float64),
                        observer_probabilities=np.array(observer_probs, dtype=np.float32),
                        observer_wall_ms=np.array(observer_wall_ms, dtype=np.float64),
                        observer_updated=np.array(observer_updates, dtype=bool),
                        observer_condition_l2=np.array(observer_condition_l2, dtype=np.float64),
                        observer_history_valid=np.array(history_valid, dtype=bool),
                        observer_history_indices=np.array(history_indices, dtype=np.int64),
                        observer_frame_count=np.array(history_counts, dtype=np.int64),
                        observer_conditioning_enabled=np.bool_(observer_enabled),
                        observer_metadata=json.dumps(observer_metadata, allow_nan=False))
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
           "observer_conditioning_enabled": observer_enabled,
           "observer_metadata": observer_metadata,
           "observer_inference_count": sum(r["observer_inference_count"] for r in results),
           "observer_wall_seconds": sum(r["observer_wall_seconds"] for r in results)}
(out / "episodes.json").write_text(json.dumps(results, indent=2))
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print("TASK_SUMMARY", json.dumps(summary), flush=True)
app.close()
