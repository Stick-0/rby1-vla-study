"""One-task live GT schema preflight, or CPU aggregation of three receipts.

Each task uses its own simulator process. This check captures one current RGB/q/GT
frame after reset and applies no policy action. It is not an evaluation episode.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
HELPER = next((p for p in [HERE, *[x / "vla" for x in (HERE, *HERE.parents)]]
               if (p / "gt_pose_features.py").is_file()), None)
if HELPER is None:
    raise RuntimeError("Cannot find frozen or workspace GT feature helper")
sys.path.insert(0, str(HELPER))
from gt_pose_features import extract_features, FEATURE_NAMES, FEATURE_SCHEMA_SHA256, feature_schema, quaternion_matrix


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, result):
    path = Path(path).expanduser().resolve()
    require(not path.exists(), f"Refuse to replace existing preflight receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def pose(data):
    return (np.asarray(data["body_com_pos_w"], dtype=float)[0, 0],
            np.asarray(data["body_com_quat_w"], dtype=float)[0, 0])


def check_snapshot(task, snapshot, metadata):
    """Independently index the documented live slots and reconstruct 21 inputs."""
    ee = snapshot["ee_frame"]["data"]
    left_index = ee["target_frame_names"].index("left")
    tcp = np.asarray(ee["target_pos_w"], dtype=float)[0, left_index]
    if task == "T3":
        obj_root = np.asarray(snapshot["root_states"]["articulation"]["ketchup_island_group_1"]["root_pose"], dtype=float)
        require(obj_root.shape == (1, 7), "Unexpected T3 articulation-root pose shape")
        obj, obj_q = obj_root[0, :3], obj_root[0, 3:]
        goal, goal_q = pose(snapshot["rigid_objects"]["basket"]["data"])
    else:
        obj, obj_q = pose(snapshot["rigid_objects"]["akita_black_bowl"]["data"])
        if task == "T1":
            goal, goal_q = pose(snapshot["rigid_objects"]["plate"]["data"])
        else:
            goal, goal_q = pose(snapshot["articulations"]["storage_furniture_right_group_1"]["data"])
    drawer, joint_index = 0., None
    if task == "T7":
        art = snapshot["articulations"]["storage_furniture_right_group_1"]["data"]
        joint_index = art["joint_names"].index("StorageFurniture136_Drawer001_joint")
        drawer = float(np.asarray(art["joint_pos"], dtype=float)[0, joint_index])
    yaw = metadata["robot_yaw_rad"]
    c, s = np.cos(yaw), np.sin(yaw)
    transform = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    direct = np.r_[transform @ (obj-tcp) / .5,
                   (transform @ quaternion_matrix(obj_q))[:, :2].T.reshape(-1),
                   transform @ (goal-obj) / .5,
                   (transform @ quaternion_matrix(goal_q))[:, :2].T.reshape(-1),
                   drawer/.25, float(task == "T7"), 1.].astype(np.float32)
    features = extract_features(task, snapshot, metadata)
    require(features.dtype == np.float32 and features.shape == (21,) and np.isfinite(features).all(), "Invalid live GT features")
    require(np.array_equal(features, direct), "Live source-index reconstruction differs from shared offline/live helper")
    journal_snapshot = json.loads(json.dumps(snapshot))
    require(np.array_equal(extract_features(task, journal_snapshot, metadata), features), "Journal JSON round trip changed features")
    return {"features": features.tolist(), "documented_slots": feature_schema()["slots"][task],
            "left_tcp_target_index": left_index, "left_tcp_world": tcp.tolist(),
            "object_position_world": obj.tolist(), "object_quaternion_wxyz": obj_q.tolist(),
            "goal_position_world": goal.tolist(), "goal_quaternion_wxyz": goal_q.tolist(),
            "goal_body_index": 0, "top_drawer_joint_index": joint_index,
            "top_drawer_joint_m": drawer, "live_indices_match_shared_schema": True,
            "journal_roundtrip_exact": True}


def aggregate(paths):
    rows = [json.loads(Path(p).read_text()) for p in paths]
    require(len(rows) == 3 and {r["task"] for r in rows} == {"T1", "T3", "T7"}, "Need one T1/T3/T7 receipt")
    for row in rows:
        require(row["status"] == "PASS" and row["seed"] == 100000
                and row["feature_schema_sha256"] == FEATURE_SCHEMA_SHA256
                and row["feature_source_sha256"] == sha(HELPER / "gt_pose_features.py")
                and row["checker_source_sha256"] == sha(__file__)
                and row["no_policy_actions_applied"] is True, "Live preflight receipt differs from approved protocol")
    return {"status": "PASS", "tasks": sorted(rows, key=lambda r: int(r["task"][1:])),
            "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
            "receipt_sha256": {str(Path(p).resolve()): sha(p) for p in paths},
            "note": "Live schema preflight only; no rollout success or policy quality claim."}


def live(task, output):
    sys.path.insert(0, str(HERE))
    import project_paths as paths
    paths.prepare_assets()
    import pinocchio  # noqa: F401; preserve evaluator import order
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "width": 1440, "height": 900, "renderer": "RayTracedLighting"})
    try:
        import sim_env
        import rby1_format as R
        env = sim_env.TaskEnv(app, task, front_video_size=None)
        env.reset(100000)
        env.success.update()
        before = float(env.time)
        images, camera_times = env.capture()
        state = R.state16(env.get_q()[None], env.names)
        captured = float(env.time)
        snapshot = env.success.snapshot()
        checked = check_snapshot(task, snapshot, env.meta)
        after = float(env.time)
        require(before == captured == after, "Physics advanced between RGB/state/GT capture")
        require(set(images) == set(R.CAMERA_KEYS) and all(v.ndim == 3 and v.shape[-1] == 3 and v.dtype == np.uint8 for v in images.values()), "Invalid RGB frame")
        require(state.shape == (1, 16) and np.isfinite(state).all(), "Invalid q16 state")
        require(np.isfinite(camera_times).all() and np.allclose(camera_times, after, rtol=0, atol=1e-5), "RGB/state/GT clock mismatch")
        result = {"status": "PASS", "task": task, "seed": 100000, "privileged_input_diagnostic": True,
                  "feature_schema_sha256": FEATURE_SCHEMA_SHA256, "feature_names": FEATURE_NAMES,
                  "feature_source_sha256": sha(HELPER / "gt_pose_features.py"),
                  "checker_source_sha256": sha(__file__), "sim_env_sha256": sha(sim_env.__file__),
                  "simulation_time": after, "camera_times": np.asarray(camera_times).tolist(),
                  "image_shapes": {k: list(v.shape) for k, v in images.items()}, "state16_shape": list(state.shape),
                  "no_policy_actions_applied": True, "same_pre_action_capture_order_as_evaluator": True, **checked}
        if task == "T7":
            result["goal_body_prim_path"] = env.success.bodies["storage_furniture_right_group_1"][0].prim_path
        # Isaac's framework shutdown may exit this process rather than return.
        # Commit the receipt first, and never let that exit hide a failed check.
        write(output, result)
        print(json.dumps({"status": "PASS", "output": str(output), "task": task}), flush=True)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    app.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--task", choices=["T1", "T3", "T7"])
    group.add_argument("--aggregate", type=Path, nargs=3, metavar="RECEIPT")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.aggregate:
        write(args.output, aggregate(args.aggregate))
        print(json.dumps({"status": "PASS", "output": str(args.output), "task": None}), flush=True)
    else:
        live(args.task, args.output)


if __name__ == "__main__":
    main()
