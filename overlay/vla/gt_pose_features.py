"""Privileged geometric inputs shared by original journals and live simulation.

Only current poses, the measured left TCP position, and the top-drawer joint
are read. Success predicates, contacts, oracle phases and timestamps are not
features. This is an explicit GT-input diagnostic experiment.
"""
from __future__ import annotations
import hashlib
import json
import numpy as np

SCHEMA_VERSION = 1
SUPPORTED_TASKS = ("T1", "T3", "T7")
FEATURE_NAMES = (
    [f"object_minus_left_tcp_robot_{axis}_per_0.5m" for axis in "xyz"]
    + [f"object_rotation_robot_column{col}_{axis}" for col in (0, 1) for axis in "xyz"]
    + [f"goal_minus_object_robot_{axis}_per_0.5m" for axis in "xyz"]
    + [f"goal_rotation_robot_column{col}_{axis}" for col in (0, 1) for axis in "xyz"]
    + ["top_drawer_joint_per_0.25m", "drawer_present", "gt_supported_task"]
)


def feature_schema():
    return {
        "version": SCHEMA_VERSION, "feature_names": FEATURE_NAMES,
        "supported_tasks": list(SUPPORTED_TASKS), "dimension": 21,
        "coordinate_frame": "robot base axes; offsets only for positions; rotation is world-to-robot times body quaternion rotation",
        "rotation_encoding": "first column xyz then second column xyz; quaternion wxyz normalized",
        "position_scale_m": 0.5, "drawer_scale_m": 0.25,
        "left_tcp_source": "ee_frame.data.target_pos_w indexed by target_frame_names=left; measured current physical frame",
        "slots": {
            "T1": {"object": "rigid_objects.akita_black_bowl.data.body_com_pose[0]", "goal": "rigid_objects.plate.data.body_com_pose[0]"},
            "T3": {"object": "root_states.articulation.ketchup_island_group_1.root_pose[0]", "goal": "rigid_objects.basket.data.body_com_pose[0]"},
            "T7": {"object": "rigid_objects.akita_black_bowl.data.body_com_pose[0]", "goal": "articulations.storage_furniture_right_group_1.data.body_com_pose[0]", "joint": "StorageFurniture136_Drawer001_joint"},
        },
        "unsupported_tasks": "T2,T4,T5,T6,T8,T9,T10 retain original action rehearsal with all 21 features zero",
        "information_boundary": "Explicit simulator privileged input; no success flag, contact force, oracle phase, future state or scene seed",
    }


FEATURE_SCHEMA_SHA256 = hashlib.sha256(json.dumps(feature_schema(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def quaternion_matrix(value):
    q = np.asarray(value, dtype=np.float64).reshape(4)
    norm = np.linalg.norm(q)
    if not np.isfinite(q).all() or not .99 <= norm <= 1.01:
        raise ValueError("Invalid physical quaternion")
    w, x, y, z = q / norm
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def _body_pose(snapshot, kind, name, index=0):
    data = snapshot[kind][name]["data"]
    position = np.asarray(data["body_com_pos_w"], dtype=float)[0, index]
    quaternion = np.asarray(data["body_com_quat_w"], dtype=float)[0, index]
    return position, quaternion_matrix(quaternion)


def extract_features(task, snapshot, env_metadata):
    if task not in [f"T{i}" for i in range(1, 11)]:
        raise ValueError(f"Unknown task {task}")
    if task not in SUPPORTED_TASKS:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    yaw = float(env_metadata["robot_yaw_rad"])
    c, s = np.cos(yaw), np.sin(yaw)
    world_to_robot = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    ee = snapshot["ee_frame"]["data"]
    left_index = ee["target_frame_names"].index("left")
    left_tcp = np.asarray(ee["target_pos_w"], dtype=float)[0, left_index]
    if task == "T3":
        root = np.asarray(snapshot["root_states"]["articulation"]["ketchup_island_group_1"]["root_pose"], dtype=float)[0]
        obj, obj_rotation = root[:3], quaternion_matrix(root[3:])
        goal, goal_rotation = _body_pose(snapshot, "rigid_objects", "basket")
    else:
        obj, obj_rotation = _body_pose(snapshot, "rigid_objects", "akita_black_bowl")
        if task == "T1":
            goal, goal_rotation = _body_pose(snapshot, "rigid_objects", "plate")
        else:
            goal, goal_rotation = _body_pose(snapshot, "articulations", "storage_furniture_right_group_1", 0)
    drawer = 0.
    if task == "T7":
        art = snapshot["articulations"]["storage_furniture_right_group_1"]["data"]
        joint_index = art["joint_names"].index("StorageFurniture136_Drawer001_joint")
        drawer = float(np.asarray(art["joint_pos"], dtype=float)[0, joint_index]) / .25
    result = np.r_[world_to_robot @ (obj-left_tcp) / .5,
                   (world_to_robot @ obj_rotation)[:, :2].T.reshape(-1),
                   world_to_robot @ (goal-obj) / .5,
                   (world_to_robot @ goal_rotation)[:, :2].T.reshape(-1),
                   drawer, float(task == "T7"), 1.].astype(np.float32)
    if result.shape != (21,) or not np.isfinite(result).all():
        raise ValueError("Missing/nonfinite GT geometry")
    return result
