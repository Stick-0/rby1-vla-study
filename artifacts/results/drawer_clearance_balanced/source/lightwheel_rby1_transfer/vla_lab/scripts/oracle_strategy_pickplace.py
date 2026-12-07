"""T3 horizontal-side and T10 oblique-side grasp plans, using the original control.

Importing this module needs only NumPy. Instantiate PickPlaceStrategyOracle after
the simulator has been initialized, as for the original oracle. No source registry,
physics, IK, success predicate, layout RNG or gripper controller is changed.

All positions/rotations are in robot-base axes. TCP +x closes the fingers and -z
points along the fingers. Geometry is a proposal, not proof of a stable grasp;
strategy_report() separately requires measured approach, orientation and co-lift.
There is no top-down grasp fallback. Placement releases above the basket rim to
avoid inserting a horizontal wrist/camera into the basket.
"""
from __future__ import annotations

import math

import numpy as np

SCHEMA = "side-grasp-strategy-v1"
STRATEGIES = {"T3": "horizontal_side_ketchup", "T10": "oblique_side_cans"}
UP = np.array([0., 0., 1.])
T10_PITCH_DEG = 35.
APPROACH_DISTANCE = .10
MIN_LIFT_M = .045
MAX_HOLD_OFFSET_CHANGE_M = .035
MIN_HELD_FRAMES = 8


def require(value, message):
    if not value:
        raise ValueError(message)


def vector(value, length, name):
    result = np.asarray(value, dtype=float)
    require(result.shape == (length,) and np.isfinite(result).all(), f"Invalid {name}")
    return result


def unit(value):
    value = vector(value, 3, "direction")
    length = np.linalg.norm(value)
    require(length > 1e-9, "Degenerate direction")
    return value / length


def rotation(value):
    result = np.asarray(value, dtype=float)
    require(result.shape == (3, 3) and np.isfinite(result).all()
            and np.allclose(result.T @ result, np.eye(3), atol=1e-6)
            and abs(np.linalg.det(result)-1.) < 1e-6, "Invalid rotation")
    return result


def grasp_frame(approach, closing, side):
    require(side in ("left", "right"), "Invalid arm")
    z = -unit(approach)
    closing = vector(closing, 3, "closing axis")
    x = unit(closing - np.dot(closing, z)*z)
    candidates = [np.column_stack([sign*x, np.cross(z, sign*x), z]) for sign in (1., -1.)]
    # The left camera mount is on TCP +y, the right camera mount on TCP -y.
    sign = 1. if side == "left" else -1.
    return max(candidates, key=lambda result: sign*result[2, 1])


def downward_pitch_deg(approach):
    return math.degrees(math.asin(float(np.clip(-unit(approach)[2], -1., 1.))))


def plan_grasp_geometry(task, side, center, object_rotation, size, home_position, basket_center):
    """Pure geometry for a settled upright object; never chooses a vertical pinch.

    center/basket_center are live [x,y,z,top_z], object_rotation is the original
    success body's robot-frame rotation, and size is the scene metadata AABB size.
    The front-facing horizontal approach avoids unreachable side orientations at
    randomized bottle yaw. The planar diagonal conservatively bounds its width.
    """
    require(task in STRATEGIES and (task != "T3" or side == "left"), "Unsupported task/arm")
    center = vector(center, 4, "object center")
    basket = vector(basket_center, 4, "basket center")
    size = vector(size, 3, "object size")
    home = vector(home_position, 3, "home position")
    obj_R = rotation(object_rotation)
    require((size > 0).all() and center[3] > center[2], "Invalid upright object geometry")
    require(abs(float(obj_R[2, 2])) > .9, "Object is not upright; no top-down or fallen-object fallback")
    grasp = center[:3].copy()
    grasp[2] += .01 if task == "T3" else .008
    if task == "T3":
        # TCP is the middle of 6.2cm finger depth. This 1.5cm front bias keeps
        # contact around the bottle centre while avoiding full arm extension.
        grasp[0] -= .015
    horizontal_width_bound = float(np.linalg.norm(size[:2]) if task == "T3" else max(size[:2]))
    require(horizontal_width_bound <= .085, "Object exceeds 9cm opening with 5mm clearance")
    if task == "T3":
        # Following the bottle's narrow axis makes sideways yaw poses unreachable.
        # A fixed front approach remains a genuine horizontal side pinch; even the
        # bottle's planar diagonal fits the original 9cm open gripper.
        approach = np.array([1., 0., 0.])
        close = np.array([0., 1., 0.])
    else:
        require(side in ("left", "right"), "Invalid arm")
        pitch = math.radians(T10_PITCH_DEG)
        # Approach from the robot-facing side. Closing is horizontal across the can.
        approach = np.array([math.cos(pitch), 0., -math.sin(pitch)])
        close = np.array([0., 1., 0.])
    hand_R = grasp_frame(approach, close, side)
    pregrasp = grasp - APPROACH_DISTANCE*approach
    safe = pregrasp + .12*UP
    pitch = downward_pitch_deg(approach)
    require(abs(pitch) < 1e-7 if task == "T3" else 20. <= pitch <= 50., "Requested side-grasp angle violated")
    return {"task": task, "side": side, "strategy": STRATEGIES[task],
            "object_initial_center": center[:3], "size": size, "grasp": grasp,
            "pregrasp": pregrasp, "safe": safe, "rotation": hand_R,
            "approach": approach, "closing_axis": hand_R[:, 0], "downward_pitch_deg": pitch,
            "approach_distance_m": APPROACH_DISTANCE, "horizontal_width_bound_m": horizontal_width_bound,
            "open_gripper_width_m": .09, "grasp_front_bias_m": .015 if task == "T3" else 0.,
            "top_down_fallback": False}


def lift_geometry(grasp):
    """Retreat from near-full extension before the vertical lift."""
    grasp = vector(grasp, 3, "grasp position")
    return {"back": grasp + np.array([-.06, 0., .03]),
            "lift": grasp + np.array([-.06, 0., .16])}


def basket_release_geometry(basket, object_size, object_minus_tcp, current_tcp, dy=0.):
    """Keep the entire object and side-facing wrist above the rim before opening."""
    basket = vector(basket, 4, "basket center")
    size = vector(object_size, 3, "object size")
    offset = vector(object_minus_tcp, 3, "held offset")
    current = vector(current_tcp, 3, "current TCP")
    require((size > 0).all() and math.isfinite(dy), "Invalid release geometry")
    # Half the bounding-box diagonal bounds rotated object height conservatively.
    radius = float(np.linalg.norm(size)/2)
    object_goal = np.array([basket[0], basket[1]+dy, basket[3]+radius+.035])
    release = object_goal-offset
    release[2] = max(release[2], basket[3]+.075)
    high = max(current[2], release[2]+.04)
    return {"lift": np.array([current[0], current[1], high]),
            "carry": np.array([release[0], release[1], high]), "release": release,
            "object_goal": release+offset, "object_radius_bound_m": radius,
            "rim_top_z": float(basket[3])}


def plain(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)): return [plain(item) for item in value]
    return value


class PickPlaceStrategyOracle:
    """Drop-in original oracle interface plus auditable measured strategy evidence.

    step() does not advance physics; env.action(q, goals) and env.apply(action)
    remain the collector's responsibility. metadata() is a lightweight phase row.
    strategy_report() refreshes kinematics only and requires the original success
    latch as well as per-object measured side-grasp/co-lift evidence for PASS.
    """
    def __init__(self, env):
        require(env.task in STRATEGIES, "Only T3 and T10 use this pick/place strategy")
        # Imported only after SimulationApp, exactly like the original collector.
        import oracle
        self._base = oracle.Oracle(env)
        self._base.plan = self._plan()
        self._geometry = {}
        self._evidence = {}
        self._last_time = None
        self._last_sample = None
        self._object = None
        self._side = None
        self._base.notes["strategy_schema"] = SCHEMA
        self._base.notes["strategy"] = STRATEGIES[env.task]
        self._base.notes["top_down_grasp_fallback"] = False

    def __getattr__(self, name):
        if name == "_base": raise AttributeError(name)
        return getattr(self._base, name)

    def _size(self, name):
        entry = next(item for item in self.env.meta["objects"] if item["name"] == name)
        return np.asarray(entry["aabb"][1])-np.asarray(entry["aabb"][0])

    def _prepare(self, side, name):
        center = self.env.object_center(name)
        _, object_R = self.env.object_pose(self.env.success_key(name))
        geometry = plan_grasp_geometry(self.task, side, center, object_R, self._size(name),
                                       self.env.home_pose[side][0], self.env.object_center("basket"))
        self._geometry[name] = geometry
        self._evidence[name] = {"side": side, "initial_center": center[:3].copy(),
            "insert_positions": [], "close_pitches": [], "close_axis_alignment": [],
            "close_tcp": None, "close_object": None, "max_object_lift_m": 0.,
            "held_frames": 0, "held_consecutive": 0, "max_held_consecutive": 0,
            "release_observed": False, "release_above_rim": False, "last_phase": None}
        self._object, self._side = name, side
        self._base.notes["grasp_geometry"] = plain(self._geometry)
        return geometry

    def _plan(self):
        objects = [("left", "ketchup", 0.)] if self.task == "T3" else [
            ("left", "alphabet_soup", .035), ("right", "tomato_sauce", -.035)]
        o = self._base
        for side, name, dy in objects:
            geometry = self._prepare(side, name)
            R = geometry["rotation"]
            # Open-hand approach has a high transit then a separate straight side insertion.
            yield from o.grip(side, False, .3, stage=f"{name}:open")
            yield from o.move(side, geometry["safe"], R, speed=.10, wspeed=.65, settle=1., stage=f"{name}:approach_high")
            yield from o.move(side, geometry["pregrasp"], R, speed=.07, tol=.006, settle=1.5, stage=f"{name}:align_side")
            yield from o.move(side, geometry["grasp"], R, speed=.04, tol=.005, settle=1.5, stage=f"{name}:insert_side")
            yield from o.grip(side, True, 1.2, stage=f"{name}:grasp_side")
            # Keep the requested grasp orientation until sustained lift is observed.
            lift = lift_geometry(geometry["grasp"])
            yield from o.move(side, lift["back"], R, speed=.04, tol=.006, settle=.5, stage=f"{name}:lift_back")
            yield from o.move(side, lift["lift"], R, speed=.06, tol=.008, settle=1., stage=f"{name}:lift")
            yield from o.wait(.6)
            # Side orientations cannot reach every basket pose. Return through the
            # original joint-space READY controller while holding the object; this
            # happens after the side grasp/lift and never introduces a new grasp.
            yield from o.joint_home(side, speed=.45, stage=f"{name}:carry_ready", settle=.6)
            R = self.env.home_pose[side][1]
            basket = self.env.object_center("basket")
            release = basket_release_geometry(basket, self._size(name), o.carry_offset(side, name), o.desired[side][0], dy)
            self._base.notes.setdefault("release_geometry", {})[name] = plain(release)
            yield from o.move(side, release["lift"], R, speed=.07, settle=.5, stage=f"{name}:lift_clear")
            yield from o.move(side, release["carry"], R, speed=.10, settle=1., stage=f"{name}:carry")
            yield from o.move(side, release["release"], R, speed=.04, settle=.8, stage=f"{name}:place_above_rim")
            yield from o.grip(side, False, 1.2, stage=f"{name}:release")
            yield from o.move(side, release["release"]+.12*UP, R, speed=.08, stage=f"{name}:release_up")
            home = self.env.home_pose[side][0]
            retreat = np.r_[home[:2], max(o.desired[side][0][2], home[2]+.1)]
            yield from o.move(side, retreat, R, speed=.10, stage=f"{name}:retreat_high")
            yield from o.joint_home(side, stage=f"{name}:retreat")
        yield from o.wait(2.)

    def _observe(self):
        # FK is read-only physics-wise; it also makes terminal reporting safe when
        # the collector breaks on success before its usual next FK call.
        self.env.fk(self.env.get_q())
        stamp = float(self.env.time)
        if self._object is None or stamp == self._last_time: return
        self._last_time = stamp
        name, side = self._object, self._side
        p, R = self.env.tcp(side)
        center = self.env.object_center(name)[:3]
        geometry, evidence = self._geometry[name], self._evidence[name]
        phase = self.stage.split(":", 1)[-1]
        pitch = downward_pitch_deg(-R[:, 2])
        self._last_sample = {"schema": SCHEMA, "strategy": STRATEGIES[self.task], "phase": self.stage,
            "object": name, "side": side, "time": stamp, "tcp_robot": p.copy(), "tcp_rotation_robot": R.copy(),
            "object_center_robot": center.copy(), "actual_approach_pitch_deg": pitch,
            "requested_approach_pitch_deg": geometry["downward_pitch_deg"],
            "gripper_open_command": bool(self.env.grip_open[side])}
        if phase == "insert_side": evidence["insert_positions"].append(p.copy())
        if phase == "grasp_side":
            evidence["close_pitches"].append(pitch)
            evidence["close_axis_alignment"].append(abs(float(np.dot(R[:, 0], geometry["closing_axis"]))))
            evidence["close_tcp"], evidence["close_object"] = p.copy(), center.copy()
        lift = float(center[2]-evidence["initial_center"][2])
        evidence["max_object_lift_m"] = max(evidence["max_object_lift_m"], lift)
        if phase in ("lift_back", "lift", "lift_clear", "carry", "place_above_rim") and evidence["close_tcp"] is not None:
            offset_change = np.linalg.norm((center-p)-(evidence["close_object"]-evidence["close_tcp"]))
            held = lift >= MIN_LIFT_M and offset_change <= MAX_HOLD_OFFSET_CHANGE_M and not self.env.grip_open[side]
            evidence["held_consecutive"] = evidence["held_consecutive"]+1 if held else 0
            evidence["held_frames"] += int(held)
            evidence["max_held_consecutive"] = max(evidence["max_held_consecutive"], evidence["held_consecutive"])
        if phase == "release" and self.env.grip_open[side]:
            evidence["release_observed"] = True
            rim = self.env.object_center("basket")[3]
            evidence["release_above_rim"] |= bool(p[2] >= rim+.045)
        evidence["last_phase"] = phase

    def step(self):
        self._observe()
        return self._base.step()

    def command_vector(self):
        return self._base.command_vector()

    def metadata(self):
        """Latest measured pre-action sample, with current command phase separately."""
        return {"schema": SCHEMA, "strategy": STRATEGIES[self.task], "command_phase": self.stage,
                "sample": plain(self._last_sample), "top_down_grasp_fallback": False}

    def strategy_report(self):
        self._observe()
        expected = ["ketchup"] if self.task == "T3" else ["alphabet_soup", "tomato_sauce"]
        reports = {}
        for name in expected:
            if name not in self._evidence:
                reports[name] = {"status": "FAIL", "reason": "object plan never started"}; continue
            value, geometry = self._evidence[name], self._geometry[name]
            samples = value["insert_positions"]
            displacement = samples[-1]-samples[0] if len(samples) >= 2 else np.zeros(3)
            distance = float(np.linalg.norm(displacement))
            alignment = float(np.dot(displacement, geometry["approach"])/distance) if distance > 1e-9 else 0.
            measured_pitch = downward_pitch_deg(displacement) if distance > 1e-9 else None
            angles = value["close_pitches"]
            median_pitch = float(np.median(angles)) if angles else None
            angle_error = max(abs(float(x)-geometry["downward_pitch_deg"]) for x in angles) if angles else None
            approach_ok = distance >= .04 and alignment >= math.cos(math.radians(25))
            orientation_ok = (len(angles) >= 6 and angle_error <= 20.
                              and min(value["close_axis_alignment"]) >= math.cos(math.radians(25)))
            held_ok = value["max_held_consecutive"] >= MIN_HELD_FRAMES
            release_ok = value["release_observed"] and value["release_above_rim"]
            reports[name] = {"status": "PASS" if all((approach_ok, orientation_ok, held_ok, release_ok)) else "FAIL",
                "side": value["side"], "approach_pass": approach_ok, "grasp_orientation_pass": orientation_ok,
                "held_evidence_pass": held_ok, "release_pass": release_ok, "approach_distance_m": distance,
                "approach_alignment_cos": alignment, "measured_insertion_pitch_deg": measured_pitch,
                "requested_pitch_deg": geometry["downward_pitch_deg"], "grasp_pitch_median_deg": median_pitch,
                "grasp_pitch_max_error_deg": angle_error, "grasp_orientation_frames": len(angles),
                "max_object_lift_m": value["max_object_lift_m"], "held_frames": value["held_frames"],
                "max_held_consecutive": value["max_held_consecutive"], "geometry": plain(geometry)}
        success = bool(self.env.success.success_original)
        passed = success and all(r["status"] == "PASS" for r in reports.values())
        return {"schema": SCHEMA, "task": self.task, "strategy": STRATEGIES[self.task], "passed": passed,
                "status": "PASS" if passed else "FAIL",
                "success_original": success, "objects": reports, "top_down_grasp_fallback": False,
                "evidence": "Measured TCP insertion/orientation and sustained object-to-TCP co-lift; command-close alone is not held evidence.",
                "thresholds": {"minimum_insertion_m": .04, "maximum_direction_error_deg": 25.,
                    "maximum_grasp_pitch_error_deg": 20., "minimum_lift_m": MIN_LIFT_M,
                    "maximum_hold_offset_change_m": MAX_HOLD_OFFSET_CHANGE_M, "minimum_consecutive_held_frames": MIN_HELD_FRAMES}}


# Collector-friendly explicit factory; the original oracle.PLANS is never modified.
def make_oracle(env):
    return PickPlaceStrategyOracle(env)
