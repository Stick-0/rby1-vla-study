"""T4/T7: one open finger descends into the drawer-handle gap, then pulls.

This module changes the oracle arm choice and motion waypoints. It never edits the scene,
joint controller, joint limits, success predicate or gripper action encoding.
The nominal insertion axis is vertical; a documented 8-degree wrist inclination
is allowed within a measured 10-degree upright bound. The insertion trajectory
itself is vertical. Both fingers stay fully open throughout the drawer phase.
Actual collision geometry, measured joints and finger-specific contact reports
gate acceptance; failed gates stop this attempt without a pinch fallback.

Import is CPU-safe. Isaac/Oracle dependencies are loaded only by construction.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

STRATEGY = "single-open-finger-vertical-insertion-pull-v1"
UP = np.array([0., 0., 1.])
OPEN_M = .045
TCP_Z = -.1045
MAX_AXIS_DEG = 10.
INSERT_DEPTH_M = .008
INSERT_CLEARANCE_M = .065
GEOMETRY_MARGIN_M = .0005
POSITION_TOL_M = .0015
PATH_XY_TOL_M = .003


def require(value, message):
    if not value:
        raise ValueError(message)


def rotation_y(degrees):
    a = math.radians(degrees); c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def bounds(points):
    points = np.asarray(points, dtype=float)
    require(points.ndim == 2 and points.shape[1] == 3 and len(points) > 0 and np.isfinite(points).all(),
            "Invalid collision vertices")
    return points.min(0), points.max(0)


def box_corners(low, high):
    return np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1])
                     for z in (low[2], high[2])], dtype=float)


def convex_edges(points):
    from scipy.spatial import ConvexHull
    hull = ConvexHull(np.asarray(points, dtype=float))
    return np.array(sorted({tuple(sorted((int(face[i]), int(face[j]))))
                            for face in hull.simplices for i, j in ((0, 1), (1, 2), (0, 2))}), dtype=int)


def slab_points(points, edges, z_low, z_high):
    """Vertices of the conservative finger convex hull clipped to a z slab.

The entire collision mesh participates. Including intersections with convex
hull edges avoids a vertex-only test missing collisions between mesh vertices.
Parts above the bar need not fit its horizontal aperture, but must still clear
the taller panel and supports in their respective vertical slabs.
"""
    points = np.asarray(points, float); z = points[:, 2]
    chunks = [points[(z >= z_low) & (z <= z_high)]]
    a, b = points[edges[:, 0]], points[edges[:, 1]]
    for plane in (z_low, z_high):
        crossing = ((a[:, 2] < plane) & (b[:, 2] > plane)) | ((b[:, 2] < plane) & (a[:, 2] > plane))
        aa, bb = a[crossing], b[crossing]
        if len(aa):
            alpha = (plane - aa[:, 2]) / (bb[:, 2] - aa[:, 2])
            chunks.append(aa + alpha[:, None] * (bb - aa))
    return np.concatenate(chunks)


@dataclass
class HandleGeometry:
    bar: np.ndarray
    panel: np.ndarray
    supports: tuple
    mesh_paths: dict

    @classmethod
    def from_meshes(cls, meshes):
        found = {}
        for number in (1, 2, 3, 4):
            matches = [(path, vertices) for path, vertices in meshes.items()
                       if path.endswith(f"_Collider{number}_m")]
            require(len(matches) == 1, f"Expected exactly one authored drawer collider {number}")
            path, vertices = matches[0]
            found[number] = (path, np.array(bounds(vertices)))
        bar, panel = found[1][1], found[4][1]
        supports = tuple(sorted((found[2][1], found[3][1]), key=lambda value: value[0, 1]))
        geometry = cls(bar, panel, supports, {str(k): value[0] for k, value in found.items()})
        require(.08 < bar[1, 1]-bar[0, 1] < .18 and .01 < bar[1, 0]-bar[0, 0] < .035,
                "Unexpected horizontal handle bar geometry")
        require(.018 < geometry.gap_x[1]-geometry.gap_x[0] < .04
                and .05 < geometry.gap_y[1]-geometry.gap_y[0] < .12,
                "Unexpected aperture; do not silently apply another grasp")
        return geometry

    @property
    def gap_x(self):
        return np.array([self.bar[1, 0], self.panel[0, 0]])

    @property
    def gap_y(self):
        return np.array([self.supports[0][1, 1], self.supports[1][0, 1]])

    def as_dict(self):
        return dict(bar_bounds=self.bar.tolist(), panel_bounds=self.panel.tolist(),
                    support_bounds=[x.tolist() for x in self.supports], gap_x=self.gap_x.tolist(),
                    gap_y=self.gap_y.tolist(), gap_width_m=float(np.diff(self.gap_x)[0]),
                    gap_length_m=float(np.diff(self.gap_y)[0]), mesh_paths=self.mesh_paths)


def insertion_target(geometry, pitch_deg=-8., y_offset=.015, mirrored=False):
    """One open finger occupies the aperture; the other stays in front.

Open l1's authored finger collision box is x=[.045,.061], z=[-.031,.031]
relative to TCP. Place its distal centre below the bar top, then derive TCP.
All actual mesh vertices are verified again before descending and pulling.
"""
    require(abs(pitch_deg) <= MAX_AXIS_DEG, "Finger inclination exceeds upright bound")
    require(abs(y_offset) <= .015, "Unreviewed side offset")
    R = rotation_y(pitch_deg) @ (np.diag([-1., -1., 1.]) if mirrored else np.eye(3))
    distal = np.array([geometry.gap_x.mean(), geometry.gap_y.mean()+y_offset,
                       geometry.bar[1, 2]-INSERT_DEPTH_M])
    tcp = distal - R @ np.array([(-1 if mirrored else 1)*(OPEN_M+.008), 0., -.031])
    return tcp, R


def geometry_evidence(geometry, finger_points, finger_edges, palm_points=None, margin=GEOMETRY_MARGIN_M):
    """Conservative mesh/slab clearance for one finger, without centre-only claims."""
    selected, other = finger_points
    edges, other_edges = finger_edges
    bar = slab_points(selected, edges, geometry.bar[0, 2]-margin, geometry.bar[1, 2]+margin)
    panel = slab_points(selected, edges, geometry.panel[0, 2]-margin, geometry.panel[1, 2]+margin)
    support_low = min(x[0, 2] for x in geometry.supports)-margin
    support_high = max(x[1, 2] for x in geometry.supports)+margin
    support = slab_points(selected, edges, support_low, support_high)
    bar_min_x = float(bar[:, 0].min()-geometry.gap_x[0]) if len(bar) else None
    panel_clearance = float(geometry.gap_x[1]-panel[:, 0].max()) if len(panel) else None
    bar_y = min(float(bar[:, 1].min()-geometry.gap_y[0]), float(geometry.gap_y[1]-bar[:, 1].max())) if len(bar) else None
    support_y = min(float(support[:, 1].min()-geometry.gap_y[0]), float(geometry.gap_y[1]-support[:, 1].max())) if len(support) else None
    other_slab = slab_points(other, other_edges, geometry.bar[0, 2]-margin, geometry.panel[1, 2]+margin)
    other_front = float(geometry.bar[0, 0]-other_slab[:, 0].max()) if len(other_slab) else None
    tip_depth = float(geometry.bar[1, 2]-selected[:, 2].min())
    clearances = [x for x in (bar_min_x, panel_clearance, bar_y, support_y, other_front) if x is not None]
    palm_clear = True
    for points, pedges in palm_points or []:
        # All palm/camera geometry must be above or in front of each solid.
        for solid in (geometry.bar, geometry.panel, *geometry.supports):
            part = slab_points(points, pedges, solid[0, 2]-margin, solid[1, 2]+margin)
            if len(part):
                low, high = bounds(part)
                separated = high[0] <= solid[0, 0]-margin or low[0] >= solid[1, 0]+margin or high[1] <= solid[0, 1]-margin or low[1] >= solid[1, 1]+margin
                palm_clear &= bool(separated)
    collision_free = bool(all(x >= margin for x in clearances) and palm_clear)
    passed = bool(len(bar) and .004 <= tip_depth <= .016 and collision_free
                  and other_front is not None and palm_clear)
    return dict(single_finger_inside_hole=passed, collision_free=collision_free, tip_depth_below_bar_top_m=tip_depth,
                bar_rear_clearance_m=bar_min_x, panel_front_clearance_m=panel_clearance,
                aperture_lateral_clearance_m=bar_y, support_clearance_m=support_y,
                other_finger_front_clearance_m=other_front, palm_camera_clear=palm_clear,
                clearance_margin_m=margin, collision_geometry="full-mesh conservative convex-hull slab intersections")


def usd_collision_meshes(stage, root_path, transform=lambda value: value):
    from pxr import Usd, UsdGeom, UsdPhysics
    result = {}
    prim = stage.GetPrimAtPath(root_path)
    require(bool(prim), f"Missing USD body {root_path}")
    for child in Usd.PrimRange(prim):
        if child.IsA(UsdGeom.Mesh) and child.HasAPI(UsdPhysics.CollisionAPI):
            points = np.asarray(UsdGeom.Mesh(child).GetPointsAttr().Get(), dtype=float)
            if len(points):
                M = np.array(UsdGeom.Xformable(child).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), float).T
                result[str(child.GetPath())] = transform(points @ M[:3, :3].T + M[:3, 3])
    return result


class StrategyRejected(ValueError):
    pass


def plan_kinematic_corridor(model, side, q_current, target_p, target_R, pull, attempts=12):
    """CPU-only bounded IK, including a continuous insertion/pull/withdraw path.

This is a kinematic precheck, not a claim of physical collision freedom. A
joint-space approach places the arm on a reachable branch before the unchanged
Cartesian controller executes the vertical insertion and horizontal pull.
"""
    import pinocchio as pin
    from scipy.optimize import least_squares
    m = model.model; data = m.createData(); fid = model.frame[side]
    ids = np.array([m.joints[m.getJointId(f"{side}_arm_{i}")].idx_q for i in range(7)])
    lo, hi = m.lowerPositionLimit[ids]+.001, m.upperPositionLimit[ids]-.001
    q = np.asarray(q_current, float).copy()
    above = np.asarray(target_p)+INSERT_CLEARANCE_M*UP
    end = np.asarray(target_p)-np.array([pull, 0., 0.])
    points = [*np.linspace(above, target_p, 12), *np.linspace(target_p, end, 24)[1:],
              *np.linspace(end, end+.075*UP, 10)[1:]]
    def solve(start, point):
        def residual(arm):
            q[ids] = arm
            pin.framesForwardKinematics(m, data, q)
            pose = data.oMf[fid]
            return np.r_[pose.translation-point, .3*pin.log3(target_R.T@pose.rotation)]
        fit = least_squares(residual, np.clip(start, lo+1e-7, hi-1e-7), bounds=(lo, hi),
                            max_nfev=220, ftol=1e-10, xtol=1e-10, gtol=1e-10)
        error = residual(fit.x)
        return fit.x.copy(), float(np.linalg.norm(error[:3])), float(np.linalg.norm(error[3:])/.3)
    rng = np.random.default_rng(7047)
    initial = q_current[ids].copy()
    best_error = None
    for attempt in range(attempts):
        start = initial if attempt == 0 else rng.uniform(lo, hi)
        arm, ep, er = solve(start, above)
        if ep > .0005 or er > .005:
            best_error = ("above", ep, er); continue
        first = arm.copy(); path = [first.copy()]; errors = [(ep, er)]
        for point_index, point in enumerate(points[1:], 1):
            following, ep, er = solve(arm, point)
            if ep > .0005 or er > .005 or np.abs(following-arm).max() > .4:
                best_error = (point_index, ep, er); break
            arm = following; path.append(arm.copy()); errors.append((ep, er))
        if len(path) == len(points):
            path = np.asarray(path)
            return first, dict(status="PASS", arm=side, sampled_poses=len(points),
                deterministic_attempt=attempt, maximum_position_error_m=float(max(x[0] for x in errors)),
                maximum_orientation_error_rad=float(max(x[1] for x in errors)),
                minimum_joint_limit_margin_rad=float(np.minimum(path-lo, hi-path).min()),
                initial_arm_goal=first.tolist(), limitation="Kinematic screening only; physical contact gates remain mandatory.")
    raise StrategyRejected(f"No continuous upright insertion/pull IK corridor; best residual={best_error}")


class DrawerStrategyOracle:
    """Collector-compatible Oracle adapter; call observe() after every env.apply()."""

    def __init__(self, env):
        import oracle as original
        from pxr import Usd, UsdGeom
        require(env.task in ("T4", "T7"), "Drawer strategy is defined only for T4 and T7")
        self.env = env; self.original = original; self._oracle = original.Oracle(env)
        # The right r2 / 180-degree roll branch reaches the complete upright
        # corridor on both fixtures; the left branch does not on both tasks.
        self.side = "right"
        self.selected_finger = "ee_finger_r2"
        self.other_finger = "ee_finger_r1"
        self._oracle.plan = self._plan()
        self.phase = "initial"; self.failure_reason = None; self.samples = []
        self.insert_verified = False; self.pull_verified = False
        self._insert_start = None; self._pull_start = None; self._pending_contacts = {}
        self._contact_counts = {}; self._contact_max = {}; self._open_violations = 0
        self._max_axis = 0.; self._max_insert_xy = 0.; self._max_insert_drawer = 0.
        self._contact_subscription = None; self._closed = False
        self.key, self.drawer_body = env._fixture_body("Drawer001")
        self.body_index = env.success.bodies[self.key].index(self.drawer_body)
        self._drawer_meshes = usd_collision_meshes(env.stage, self.drawer_body.prim_path)
        self._clouds = []
        for name in (self.selected_finger, self.other_finger, f"ee_{self.side}"):
            path = f"/World/Robot/{self.side}_gripper/{name}"
            M = np.array(UsdGeom.Xformable(env.stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), float).T
            inv = np.linalg.inv(M)
            clouds = usd_collision_meshes(env.stage, path, lambda points, inv=inv: points @ inv[:3, :3].T + inv[:3, 3])
            frame_path = f"/RBY1/{self.side}_gripper/{name}"
            require(frame_path in env.model.frame, "Finger FK frame missing")
            for mesh_path, points in clouds.items():
                self._clouds.append((name, frame_path, mesh_path, points, convex_edges(points)))
        require(sum(name == self.selected_finger for name, *_ in self._clouds) == 1
                and sum(name == self.other_finger for name, *_ in self._clouds) == 1, "Unexpected finger collision layout")
        self.initial_geometry = self._geometry()
        self.target_p, self.target_R = insertion_target(self.initial_geometry, pitch_deg=-8.,
                y_offset=-.015, mirrored=True)
        self.approach_arm_goal, self.kinematic_report = plan_kinematic_corridor(env.model, self.side,
                env.model.q_from_dict(dict(zip(env.names, env.get_q()))), self.target_p, self.target_R,
                .14 if env.task == "T4" else .225)
        self.initial_travel = float(env.drawer_travel("Drawer001"))
        self._subscribe_contacts()
        self.notes["drawer_strategy"] = self.metadata()

    def __getattr__(self, name):
        return getattr(self._oracle, name)

    def metadata(self):
        return dict(strategy=STRATEGY, task=self.env.task, arm=self.side, inserted_finger=self.selected_finger,
                    other_finger=self.other_finger, gripper_command="fully_open_throughout_drawer_phase",
                    insertion_path="constant robot-frame x/y, decreasing z", nominal_axis_degrees=0.,
                    commanded_axis_degrees=8., maximum_measured_axis_degrees=MAX_AXIS_DEG,
                    insertion_depth_m=INSERT_DEPTH_M, insertion_clearance_m=INSERT_CLEARANCE_M,
                    position_tolerance_m=POSITION_TOL_M,
                    insertion_xy_tolerance_m=PATH_XY_TOL_M, geometry_margin_m=GEOMETRY_MARGIN_M,
                    target_tcp=self.target_p.tolist(), target_rotation=self.target_R.tolist(),
                    physics_controller="unchanged TaskEnv.action / finger_step / apply",
                    fallback="none", geometry=self.initial_geometry.as_dict(), kinematic_precheck=self.kinematic_report)

    def _geometry(self):
        p, R = self.env.object_pose(self.key, self.body_index)
        meshes = {path: self.env._mesh_points_local(self.key, self.body_index, path) @ R.T + p
                  for path in self._drawer_meshes}
        return HandleGeometry.from_meshes(meshes)

    def _measured_clouds(self):
        fingers, edges, palm = {}, {}, []
        for name, frame_path, _, local, connectivity in self._clouds:
            pose = self.env.model.data.oMf[self.env.model.frame[frame_path]]
            points = local @ pose.rotation.T + pose.translation
            if name.startswith("ee_finger"):
                fingers[name] = points; edges[name] = connectivity
            else:
                palm.append((points, connectivity))
        return (fingers[self.selected_finger], fingers[self.other_finger]), (edges[self.selected_finger], edges[self.other_finger]), palm

    def _subscribe_contacts(self):
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools
        def callback(headers, data):
            for header in headers:
                a, b = [str(PhysicsSchemaTools.intToSdfPath(value)) for value in (header.actor0, header.actor1)]
                for robot, drawer in ((a, b), (b, a)):
                    if robot.startswith("/World/Robot/") and drawer == self.drawer_body.prim_path:
                        impulse = max((float(np.linalg.norm(np.asarray(data[i].impulse)))
                                       for i in range(header.contact_data_offset, header.contact_data_offset+header.num_contact_data)), default=0.)
                        if impulse > 0:
                            link = robot.rsplit("/", 1)[-1]
                            self._pending_contacts[link] = max(self._pending_contacts.get(link, 0.), impulse)
        self._contact_subscription = get_physx_simulation_interface().subscribe_contact_report_events(callback)

    def close(self):
        self._contact_subscription = None
        self._closed = True

    def _measurement(self):
        q = self.env.get_q(); self.env.fk(q)
        p, R = self.env.tcp(self.side)
        fingers, edges, palm = self._measured_clouds()
        geometry = self._geometry()
        evidence = geometry_evidence(geometry, fingers, edges, palm)
        angle = math.degrees(math.acos(float(np.clip(R[2, 2], -1., 1.))))
        ids = self.env.fingers[self.side]
        opened = bool(self.env.grip_open[self.side] and abs(q[ids[0]]+OPEN_M) <= .0015 and abs(q[ids[1]]-OPEN_M) <= .0015)
        return dict(time=float(self.env.time), phase=self.phase, stage=self._oracle.stage,
                    tcp=p.tolist(), rotation=R.tolist(), finger_axis_degrees=angle, fingers_open=opened,
                    finger_joint_positions=q[ids].tolist(), drawer_travel_m=float(self.env.drawer_travel("Drawer001")),
                    **evidence), (fingers, edges, palm, geometry)

    def observe(self):
        """Read-only post-action measurement; returned record can be journaled by collector."""
        measured, _ = self._measurement()
        measured["drawer_contact_impulses_ns"] = dict(self._pending_contacts)
        monitored = self.phase in ("insert", "insert_settle", "pull", "pull_settle")
        if monitored:
            self._max_axis = max(self._max_axis, measured["finger_axis_degrees"])
            self._open_violations += int(not measured["fingers_open"])
            for link, impulse in self._pending_contacts.items():
                key = self.phase.split("_")[0] + ":" + link
                self._contact_counts[key] = self._contact_counts.get(key, 0) + 1
                self._contact_max[key] = max(self._contact_max.get(key, 0.), impulse)
            if self.phase.startswith("insert") and self._insert_start is not None:
                self._max_insert_xy = max(self._max_insert_xy, float(np.linalg.norm(np.asarray(measured["tcp"])[:2]-self._insert_start["tcp"][:2])))
                self._max_insert_drawer = max(self._max_insert_drawer, abs(measured["drawer_travel_m"]-self._insert_start["travel"]))
        self._pending_contacts.clear()
        self.samples.append(measured)
        return measured

    def _reject(self, message):
        raise StrategyRejected(message)

    def _gate(self, condition, message):
        if not condition:
            self._reject(message)

    def _aligned_sweep_gate(self):
        measured, (fingers, edges, palm, geometry) = self._measurement()
        p = np.asarray(measured["tcp"])
        self._gate(np.linalg.norm(p-(self.target_p+INSERT_CLEARANCE_M*UP)) <= POSITION_TOL_M,
                   "pre-insertion measured TCP did not reach the tight alignment goal")
        self._gate(measured["finger_axis_degrees"] <= MAX_AXIS_DEG and measured["fingers_open"],
                   "pre-insertion finger axis/opening gate failed")
        shift = self.target_p-p
        self._gate(np.linalg.norm(shift[:2]) <= POSITION_TOL_M, "pre-insertion XY alignment failed")
        # The final aperture gate is evaluated on full measured mesh geometry
        # translated vertically only, not on the ideal target orientation.
        dz = np.array([0., 0., shift[2]])
        projected = geometry_evidence(geometry, tuple(x+dz for x in fingers), edges,
                                      [(x+dz, e) for x, e in palm])
        self._gate(projected["single_finger_inside_hole"], "vertical projection does not fit the actual handle aperture")
        for fraction in np.linspace(0., 1., 33):
            sweep = geometry_evidence(geometry, tuple(x+fraction*dz for x in fingers), edges,
                                      [(x+fraction*dz, e) for x, e in palm])
            self._gate(sweep["collision_free"], "vertical insertion sweep intersects an authored handle solid")
        self._insert_start = dict(tcp=p.copy(), travel=measured["drawer_travel_m"])
        return measured

    def _insertion_gate(self):
        measured, _ = self._measurement()
        self._gate(np.linalg.norm(np.asarray(measured["tcp"])-self.target_p) <= POSITION_TOL_M,
                   "measured inserted TCP misses tight target")
        self._gate(measured["single_finger_inside_hole"] and measured["fingers_open"],
                   "one open finger is not geometrically inside the handle gap")
        self._gate(self._max_axis <= MAX_AXIS_DEG and self._max_insert_xy <= PATH_XY_TOL_M
                   and self._max_insert_drawer <= .008 and self._open_violations == 0,
                   "vertical insertion/opening invariants failed")
        self.insert_verified = True
        self._pull_start = dict(tcp=np.asarray(measured["tcp"]), travel=measured["drawer_travel_m"])

    def _pull_gate(self):
        measured, _ = self._measurement()
        minimum = .10 if self.env.task == "T4" else .18
        self.pull_delta = measured["drawer_travel_m"]-self._pull_start["travel"]
        self.pull_tcp_delta = float(self._pull_start["tcp"][0]-measured["tcp"][0])
        non_hook = sum(count for key, count in self._contact_counts.items()
                       if key.split(":", 1)[1] != self.selected_finger)
        self._gate(self.pull_delta >= minimum and self.pull_tcp_delta >= minimum-.02,
                   "drawer did not open during the measured outward pull")
        self._gate(self._contact_counts.get("pull:"+self.selected_finger, 0) > 0 and non_hook == 0,
                   "pull lacks exclusive selected-finger contact evidence")
        self._gate(self._max_axis <= MAX_AXIS_DEG and self._open_violations == 0,
                   "drawer pull used a closed or non-upright gripper")
        self.pull_verified = True

    def _drawer_plan(self):
        o = self._oracle; side = self.side
        if self.env.task == "T7":
            # Original T7_CLEAR keeps the inactive left hand outside the opened drawer.
            self.phase = "park_other_arm"
            yield from o.move("left", self.original.T7_CLEAR, speed=.10, stage="drawer:park_left_hand")
        self.phase = "open"
        yield from o.grip(side, False, .5, stage="drawer:open_fingers")
        self.phase = "approach"
        # Select a bounded IK branch without changing the original joint controller.
        o.stage = "drawer:joint_approach_above_hole"; o.active[side] = True; o.last_side = side
        q0 = self.env.target[self.env.arms[side]].copy()
        n = max(1, int(math.ceil(np.abs(self.approach_arm_goal-q0).max()/.6*self.original.FPS)))
        for k in range(1, n+1):
            o.joint_goal[side] = q0+self.original.smooth(k/n)*(self.approach_arm_goal-q0)
            o.desired[side] = o.pose_at(side, o.joint_goal[side])
            yield
        yield from o.wait(.5)
        o.joint_goal[side] = None
        yield from o.move(side, self.target_p+INSERT_CLEARANCE_M*UP, self.target_R,
                          speed=.045, tol=POSITION_TOL_M, settle=3., stage="drawer:align_above_hole")
        self._aligned_sweep_gate()
        self.phase = "insert"
        yield from o.move(side, self.target_p, self.target_R, speed=.025, tol=POSITION_TOL_M,
                          settle=3., stage="drawer:single_finger_vertical_insert")
        self.phase = "insert_settle"
        yield from o.wait(.2)
        self._insertion_gate()
        self.phase = "pull"
        pull = .14 if self.env.task == "T4" else .225
        yield from o.move(side, self.target_p-np.array([pull, 0., 0.]), self.target_R,
                          speed=.04, tol=.005, settle=2., stage="drawer:single_finger_pull")
        self.phase = "pull_settle"
        yield from o.wait(.2)
        self._pull_gate()
        self.phase = "withdraw"
        yield from o.move(side, o.desired[side][0]+.075*UP, self.target_R,
                          speed=.035, tol=.004, settle=2., stage="drawer:vertical_withdraw_open")

    def _plan(self):
        yield from self._drawer_plan()
        o, original, side = self._oracle, self.original, "left"
        if self.env.task == "T4":
            self.phase = "retreat"
            yield from o.joint_home(self.side)
        else:
            self.phase = "retreat_hook_arm"
            yield from o.joint_home("right", stage="drawer:right_arm_retreat")
            # Original plan_T7 bowl sequence, unchanged after drawer opening.
            self.phase = "bowl"
            p = o.desired[side][0]
            yield from o.move(side, np.r_[p[:2], 1.15], stage="drawer:up")
            _, R = original.tilt_frame(o, side, 30, -15, 0)
            rim = original.size_of(o, "bowl")[0] / 2 - .006
            bowl = o.env.object_center("bowl")
            g = np.array([bowl[0]-rim, bowl[1], bowl[3]-.02])
            yield from o.move(side, np.r_[g[:2], 1.15], R, stage="bowl:approach")
            yield from o.move(side, g+.06*UP, R, stage="bowl:approach")
            yield from o.move(side, g, R, speed=.06, tol=.005, settle=1.5, stage="bowl:pregrasp")
            yield from o.grip(side, True, 1.2, stage="bowl:grasp")
            yield from o.move(side, np.r_[g[:2], 1.15], R, speed=.08, stage="bowl:lift")
            r = original.size_of(o, "bowl")[0] / 2
            x = o.env.handle_point("Drawer001")[0]+o.env.drawer_travel("Drawer001")+.045-r-.007
            inside = o.env.drawer_inside("Drawer001")
            rest = np.array([x, inside[1], inside[2]+(bowl[3]-bowl[2])])
            yield from original.place_held(o, side, "bowl", rest, R, clearance=.13, place_dz=.015, stage_prefix="bowl:")
            yield from o.move(side, original.T7_CLEAR, stage="retreat")
        self.phase = "finished"

    def step(self):
        try:
            return self._oracle.step()
        except StrategyRejected as error:
            self.failure_reason = str(error); self.phase = "rejected"
            self._oracle.done = True; self._oracle.stage = "drawer:method_rejected"
            self.notes["strategy_failure"] = self.failure_reason
            return {"left": None, "right": None}

    def strategy_report(self):
        return dict(strategy=STRATEGY, passed=bool(self.insert_verified and self.pull_verified and self.failure_reason is None),
                    failure_reason=self.failure_reason, phase=self.phase,
                    criteria=dict(measured_single_finger_insertion=self.insert_verified,
                                  opening_during_exclusive_finger_pull=self.pull_verified,
                                  fully_open_drawer_phase=self._open_violations == 0,
                                  measured_axis_within_10deg=self._max_axis <= MAX_AXIS_DEG,
                                  vertical_insertion_xy_within_3mm=self._max_insert_xy <= PATH_XY_TOL_M),
                    metrics=dict(observed_frames=len(self.samples), maximum_finger_axis_degrees=self._max_axis,
                                 maximum_insertion_xy_drift_m=self._max_insert_xy,
                                 maximum_opening_during_insertion_m=self._max_insert_drawer,
                                 gripper_open_violations=self._open_violations,
                                 opening_during_pull_m=getattr(self, "pull_delta", None),
                                 outward_tcp_pull_m=getattr(self, "pull_tcp_delta", None),
                                 contact_frames=self._contact_counts, contact_max_impulse_ns=self._contact_max),
                    geometry=self.initial_geometry.as_dict(), parameters=self.metadata(),
                    limitation="Geometric and contact-based method evidence; official task success is checked separately.")


def make_oracle(env):
    return DrawerStrategyOracle(env)
