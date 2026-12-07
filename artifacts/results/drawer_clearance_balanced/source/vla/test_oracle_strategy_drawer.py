"""CPU-only authored-geometry and kinematic checks; never starts Isaac Sim."""
from pathlib import Path
import json
import math
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "lightwheel_rby1_transfer"
sys.path[:0] = [str(PROJECT / "vla_lab/scripts"), str(PROJECT / "scripts"), str(PROJECT / "usd_deps")]
from oracle_strategy_drawer import (HandleGeometry, StrategyRejected, bounds, convex_edges,
    geometry_evidence, insertion_target, plan_kinematic_corridor, slab_points,
    usd_collision_meshes, INSERT_CLEARANCE_M, UP)


def fixture(task):
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(PROJECT / f"environments/T{int(task[1:]):02}.usd"))
    metadata = json.loads((PROJECT / f"environments/T{int(task[1:]):02}.json").read_text())
    yaw = metadata["robot_yaw_rad"]
    Rbase = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    base = np.array(metadata["robot_base_world"])
    drawer = "/World/Scene/storage_furniture_right_group_1/StorageFurniture136_Drawer001"
    geometry = HandleGeometry.from_meshes(usd_collision_meshes(stage, drawer, lambda points: (points-base)@Rbase))
    side, prefix = "right", "r"
    body = f"/World/Robot/{side}_gripper/ee_{side}"
    M = np.array(UsdGeom.Xformable(stage.GetPrimAtPath(body)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), float).T
    inv = np.linalg.inv(M)
    points = usd_collision_meshes(stage, f"/World/Robot/{side}_gripper",
        lambda values: values@inv[:3, :3].T+inv[:3, 3]+np.array([0., 0., .1045]))
    fingers, palm = {}, []
    for path, vertices in points.items():
        if f"ee_finger_{prefix}1/" in path:
            fingers[1] = vertices+np.array([.045, 0., 0.])
        elif f"ee_finger_{prefix}2/" in path:
            fingers[2] = vertices-np.array([.045, 0., 0.])
        elif f"/ee_{side}/" in path:
            palm.append((vertices, convex_edges(vertices)))
    selected, other = 2, 1
    fp = (fingers[selected], fingers[other]); edges = tuple(convex_edges(p) for p in fp)
    p, R = insertion_target(geometry, y_offset=-.015, mirrored=True)
    clouds = tuple(value@R.T+p for value in fp)
    palm = [(values@R.T+p, edge) for values, edge in palm]
    return geometry, clouds, edges, palm, p, R, side


def check_original_dls(model, side, q_current, initial_arm, target, R, pull):
    """Original lambda=.03 DLS + .8rad/s slew with ideal joint tracking.

This only screens controller kinematics; the real simulator pilot must still
establish tracking under contact, inertial loads and self collisions.
"""
    import pinocchio as pin
    m = model.model; data = m.createData(); fid = model.frame[side]
    ids = np.array([m.joints[m.getJointId(f"{side}_arm_{i}")].idx_q for i in range(7)])
    q = q_current.copy(); q[ids] = initial_arm; previous = initial_arm.copy()
    max_axis = 0.; max_insert_xy = 0.; errors = []
    for phase, a, b, speed, settle in (
            ("insert", target+.065*UP, target, .025, 3.),
            ("pull", target, target-np.array([pull, 0., 0.]), .04, 2.)):
        n = math.ceil(np.linalg.norm(b-a)/speed*15)
        goals = []
        for i in range(1, n+1):
            t = i/n; smooth = t*t*(3-2*t); goals.append(a+smooth*(b-a))
        goals += [b]*int(settle*15)
        for goal in goals:
            pin.computeJointJacobians(m, data, q); pin.updateFramePlacements(m, data)
            pose = data.oMf[fid]
            error = np.r_[goal-pose.translation, pin.log3(R@pose.rotation.T)]
            J = pin.getFrameJacobian(m, data, fid, pin.LOCAL_WORLD_ALIGNED)[:, ids]
            candidate = q[ids]+J.T@np.linalg.solve(J@J.T+np.eye(6)*.03**2, error)
            q[ids] = np.clip(np.clip(candidate, previous-.8/15, previous+.8/15),
                            m.lowerPositionLimit[ids], m.upperPositionLimit[ids])
            previous = q[ids].copy()
            pin.framesForwardKinematics(m, data, q); pose = data.oMf[fid]
            max_axis = max(max_axis, math.degrees(math.acos(np.clip(pose.rotation[2, 2], -1, 1))))
            if phase == "insert":
                max_insert_xy = max(max_insert_xy, float(np.linalg.norm(pose.translation[:2]-target[:2])))
        errors.append(float(np.linalg.norm(pose.translation-b)))
    assert errors[0] <= .0015 and errors[1] <= .005 and max_axis <= 10 and max_insert_xy <= .003
    return dict(position_errors_m=errors, maximum_axis_degrees=max_axis,
                maximum_insertion_xy_drift_m=max_insert_xy,
                limitation="Ideal joint tracking; real contact dynamics remain untested.")


def run_checks():
    checks = []; details = {}
    assert issubclass(StrategyRejected, ValueError)
    checks.append("method_rejection_is_per_seed_value_error")
    # A slab can pass through a solid while none of its original vertices lies in it.
    cube = np.array([[x, y, z] for x in (0., 1.) for y in (0., 1.) for z in (-1., 1.)])
    clipped = slab_points(cube, convex_edges(cube), -.1, .1)
    assert len(clipped) and np.allclose(bounds(clipped), [[0, 0, -.1], [1, 1, .1]])
    checks.append("convex_hull_edge_intersections_cover_vertex_free_slab")
    from kinematics import READY, build_rby
    model = build_rby(); q = model.q_from_dict(READY)
    for task in ("T4", "T7"):
        geometry, fingers, edges, palm, p, R, side = fixture(task)
        evidence = geometry_evidence(geometry, fingers, edges, palm)
        assert evidence["single_finger_inside_hole"], (task, evidence)
        assert abs(math.degrees(math.acos(R[2, 2]))-8) < 1e-6
        checks.append(task+"_full_mesh_single_open_finger_clearance")
        for dz in np.linspace(0., INSERT_CLEARANCE_M, 33):
            shift = UP*dz
            assert geometry_evidence(geometry, tuple(x+shift for x in fingers), edges,
                                     [(x+shift, e) for x, e in palm])["collision_free"]
        checks.append(task+"_vertical_insertion_swept_geometry")
        for shift in (np.array([-.005, 0., 0.]), np.array([.020, 0., 0.])):
            assert not geometry_evidence(geometry, tuple(x+shift for x in fingers), edges,
                                         [(x+shift, e) for x, e in palm])["single_finger_inside_hole"]
        checks.append(task+"_misaligned_finger_rejected")
        assert not geometry_evidence(geometry, (fingers[0], fingers[0]), edges, palm)["single_finger_inside_hole"]
        checks.append(task+"_two_fingers_in_aperture_rejected")
        arm_goal, corridor = plan_kinematic_corridor(model, side, q, p, R, .14 if task == "T4" else .225)
        assert corridor["status"] == "PASS" and corridor["maximum_position_error_m"] < .0005
        assert corridor["maximum_orientation_error_rad"] < .005
        checks.append(task+"_bounded_continuous_IK_insertion_pull_withdraw")
        dls = check_original_dls(model, side, q, arm_goal, p, R, .14 if task == "T4" else .225)
        checks.append(task+"_original_DLS_slew_ideal_tracking")
        details[task] = dict(geometry=geometry.as_dict(), tcp=p.tolist(), rotation=R.tolist(),
                             geometry_evidence=evidence, kinematic_corridor=corridor, dls_kinematics=dls)
    try:
        insertion_target(geometry, pitch_deg=11.)
    except ValueError:
        pass
    else:
        raise AssertionError("out-of-range inclination accepted")
    checks.append("upright_inclination_bound_enforced")
    return dict(status="PASS", checks=checks, count=len(checks), details=details,
                limitation="CPU geometry and IK only; live contact, self-collision, controller tracking and official success require pilot validation.")


if __name__ == "__main__":
    print(json.dumps(run_checks(), ensure_ascii=False, indent=2))
