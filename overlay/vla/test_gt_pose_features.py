"""CPU checks of the shared privileged pose schema against real training snapshots."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from gt_pose_features import FEATURE_SCHEMA_SHA256, extract_features
from prepare_gt_pose_data import ROOT, REPO, RUN, write_json


def run_checks():
    checks = []
    for task in ("T1", "T3", "T7"):
        history_path = ROOT / f"vla/datasets/vla_lab/{task}/oracle/meta/keyboard_episodes.json"
        history = json.loads(history_path.read_text())[0]
        journal = Path(history["raw_directory"]) / "success_state.jsonl"
        snapshot = json.loads(journal.read_text().splitlines()[100])
        environment = json.loads((REPO / f"environments/T{int(task[1:]):02d}.json").read_text())
        original = extract_features(task, snapshot, environment)

        transformed = copy.deepcopy(snapshot)
        angle = .63
        rotation = Rotation.from_euler("z", angle)
        translation = np.array([3.1, -2.7, .9])

        def transform_quaternions(quaternions):
            array = np.asarray(quaternions, dtype=float)
            result = rotation * Rotation.from_quat(array.reshape(-1, 4)[:, [1, 2, 3, 0]])
            return result.as_quat()[:, [3, 0, 1, 2]].reshape(array.shape).tolist()

        for kind in ("rigid_objects", "articulations"):
            for obj in transformed[kind].values():
                data = obj["data"]
                position = np.asarray(data["body_com_pos_w"])
                data["body_com_pos_w"] = (rotation.apply(position.reshape(-1, 3)).reshape(position.shape) + translation).tolist()
                data["body_com_quat_w"] = transform_quaternions(data["body_com_quat_w"])
        for obj in transformed["root_states"]["articulation"].values():
            pose = np.asarray(obj["root_pose"])
            pose[:, :3] = rotation.apply(pose[:, :3]) + translation
            pose[:, 3:] = transform_quaternions(pose[:, 3:])
            obj["root_pose"] = pose.tolist()
        tcp = np.asarray(transformed["ee_frame"]["data"]["target_pos_w"])
        transformed["ee_frame"]["data"]["target_pos_w"] = (rotation.apply(tcp.reshape(-1, 3)).reshape(tcp.shape) + translation).tolist()
        moved = extract_features(task, transformed, {**environment, "robot_yaw_rad": environment["robot_yaw_rad"] + angle})
        assert np.allclose(original, moved, atol=1e-6), task
        checks.append({"check": task + " world translation and robot-yaw coordinate invariance", "status": "PASS",
                       "max_abs_difference": float(np.max(np.abs(original - moved)))})

        signed = copy.deepcopy(snapshot)
        for kind in ("rigid_objects", "articulations"):
            for obj in signed[kind].values():
                obj["data"]["body_com_quat_w"] = (-np.asarray(obj["data"]["body_com_quat_w"])).tolist()
        for obj in signed["root_states"]["articulation"].values():
            pose = np.asarray(obj["root_pose"])
            pose[:, 3:] *= -1
            obj["root_pose"] = pose.tolist()
        assert np.array_equal(original, extract_features(task, signed, environment))
        checks.append({"check": task + " quaternion q/-q invariance", "status": "PASS"})

        forbidden = copy.deepcopy(snapshot)
        forbidden.update({"predicate": not snapshot["predicate"], "success_original": not snapshot["success_original"],
                          "step": 999999, "oracle_phase": "wrong", "sensors": {"arbitrary_contact": 999999},
                          "future_state": "not consumed", "scene_seed": 100000})
        assert np.array_equal(original, extract_features(task, forbidden, environment))
        checks.append({"check": task + " success/contact/phase/seed/future fields ignored", "status": "PASS"})

        for label, bad in (("missing", {}), ("NaN", copy.deepcopy(snapshot)), ("zero quaternion", copy.deepcopy(snapshot))):
            if label == "NaN":
                bad["ee_frame"]["data"]["target_pos_w"][0][0][0] = float("nan")
            if label == "zero quaternion":
                if task == "T3":
                    bad["root_states"]["articulation"]["ketchup_island_group_1"]["root_pose"][0][3:] = [0, 0, 0, 0]
                else:
                    bad["rigid_objects"]["akita_black_bowl"]["data"]["body_com_quat_w"][0][0] = [0, 0, 0, 0]
            try:
                extract_features(task, bad, environment)
            except (KeyError, ValueError):
                checks.append({"check": task + " " + label + " rejected", "status": "PASS"})
            else:
                raise AssertionError(task + " malformed GT accepted: " + label)
    return {"status": "PASS", "feature_schema_sha256": FEATURE_SCHEMA_SHA256, "check_count": len(checks), "checks": checks}


if __name__ == "__main__":
    result = run_checks()
    write_json(RUN / "gt_pose_features_cpu_checks.json", result)
    print(json.dumps(result, indent=2))
