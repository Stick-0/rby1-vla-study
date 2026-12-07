"""CPU-only geometry, measured-gate and authored-USD kinematic checks."""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "lightwheel_rby1_transfer/vla_lab/scripts"),
               str(ROOT / "lightwheel_rby1_transfer/scripts")]
import oracle_strategy_pickplace as strategy

HOME = {"left": np.array([.3661053, .3028291, .9539786]),
        "right": np.array([.3661053, -.3028291, .9539786])}
BASKET = np.array([.60, .08, .83266, .94332])
SIZES = {"ketchup": np.array([.0674969, .0448566, .1576692]),
         "alphabet_soup": np.array([.0607632, .0657704, .0741232]),
         "tomato_sauce": np.array([.056, .056, .072])}


def geometry(task="T3", side="left", x=.5, y=.32, yaw=0.):
    name = "ketchup" if task == "T3" else "alphabet_soup" if side == "left" else "tomato_sauce"
    size = SIZES[name]
    center = np.array([x, y, .722+size[2]/2, .722+size[2]])
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    return strategy.plan_grasp_geometry(task, side, center, R, size, HOME[side], BASKET)


class FakeEnv:
    def __init__(self):
        self.task = "T3"
        self.time = 0.
        self.grip_open = {"left": True, "right": True}
        self.home_pose = {s: (p, np.eye(3)) for s, p in HOME.items()}
        self.meta = {"objects": [{"name": "ketchup", "aabb": [np.zeros(3), SIZES["ketchup"]]}]}
        self.success = SimpleNamespace(success_original=True)
        self.center = np.array([.5, .32, .8008346, .8796692])
        self.p = HOME["left"].copy()
        self.R = np.eye(3)
        self.fk_calls = 0

    def get_q(self): return np.zeros(18)
    def fk(self, q): self.fk_calls += 1
    def tcp(self, side): return self.p.copy(), self.R.copy()
    def object_center(self, name): return BASKET.copy() if name == "basket" else self.center.copy()
    def object_pose(self, key): return self.center[:3].copy(), np.eye(3)
    def success_key(self, name): return name


def measured_fixture(*, lift=True, correct_direction=True, correct_pitch=True):
    env = FakeEnv()
    o = strategy.PickPlaceStrategyOracle.__new__(strategy.PickPlaceStrategyOracle)
    o._base = SimpleNamespace(env=env, task="T3", notes={}, stage="start")
    o._geometry, o._evidence = {}, {}
    o._last_time = o._last_sample = o._object = o._side = None
    g = o._prepare("left", "ketchup")
    env.R = g["rotation"].copy()
    initial = env.center.copy()

    def sample(phase, p, center=None, opened=False):
        env.time += 1/15
        o._base.stage = "ketchup:"+phase
        env.p = np.array(p)
        if center is not None: env.center[:3] = center
        env.grip_open["left"] = opened
        o._observe()

    for a in np.linspace(0, 1, 16):
        p = g["pregrasp"] + a*(g["grasp"]-g["pregrasp"])
        if not correct_direction: p = g["pregrasp"] + np.array([0, 0, -.1*a])
        sample("insert_side", p, opened=True)
    if not correct_pitch: env.R = strategy.grasp_frame([0, 0, -1], [1, 0, 0], "left")
    for _ in range(18): sample("grasp_side", g["grasp"])
    if correct_pitch: env.R = g["rotation"].copy()
    for z in np.linspace(0, .16, 20):
        shift = np.array([0., 0., z])
        sample("lift", g["grasp"]+shift, initial[:3]+shift if lift else initial[:3])
    sample("release", [BASKET[0], BASKET[1], BASKET[3]+.10], opened=True)
    return o


class GeometryTests(unittest.TestCase):
    def test_yaw_bounds_and_requested_angles(self):
        for task, side, ys in [("T3", "left", [.28, .36]), ("T10", "left", [.26, .34]),
                               ("T10", "right", [-.34, -.26])]:
            for x, y, yaw in product([.46, .54], ys, np.linspace(-np.pi, np.pi, 17)):
                g = geometry(task, side, x, y, yaw)
                np.testing.assert_allclose(g["rotation"].T @ g["rotation"], np.eye(3), atol=1e-12)
                np.testing.assert_allclose(-g["rotation"][:, 2], g["approach"])
                np.testing.assert_allclose(g["grasp"]-g["pregrasp"], .1*g["approach"])
                self.assertAlmostEqual(g["downward_pitch_deg"], 0. if task == "T3" else 35.)
                self.assertGreater((1 if side == "left" else -1)*g["rotation"][2, 1], .5)
                self.assertLessEqual(g["horizontal_width_bound_m"], .085)
                self.assertFalse(g["top_down_fallback"])

    def test_release_clears_full_rotated_object(self):
        for size in SIZES.values():
            for offset in ([0., 0., -.02], [.03, -.01, .04]):
                r = strategy.basket_release_geometry(BASKET, size, offset, [.4, .3, .96])
                self.assertGreaterEqual(r["object_goal"][2]-np.linalg.norm(size)/2, BASKET[3]+.035-1e-9)
                self.assertGreaterEqual(r["release"][2], BASKET[3]+.075)
                np.testing.assert_allclose(r["release"]+offset, r["object_goal"])

    def test_reject_malformed_fallen_or_oversized_geometry(self):
        args = ["T3", "left", [.5, .32, .8, .88], np.eye(3), SIZES["ketchup"], HOME["left"], BASKET]
        for index, bad in [(0, "T1"), (1, "right"), (2, [np.nan]*4),
                           (3, np.ones((3, 3))), (4, [.1, .1, .2])]:
            changed = args.copy(); changed[index] = bad
            with self.assertRaises(ValueError): strategy.plan_grasp_geometry(*changed)
        args[3] = strategy.grasp_frame([1, 0, 0], [0, 1, 0], "left")
        with self.assertRaises(ValueError): strategy.plan_grasp_geometry(*args)

    def test_measured_success_requires_all_gates(self):
        o = measured_fixture()
        report = o.strategy_report()
        self.assertTrue(report["passed"])
        self.assertEqual(report["status"], "PASS")
        json.dumps(o.metadata(), allow_nan=False)
        json.dumps(report, allow_nan=False)
        stamp = o.env.time
        count = o._evidence["ketchup"]["held_frames"]
        o.strategy_report()
        self.assertEqual(o.env.time, stamp)
        self.assertEqual(o._evidence["ketchup"]["held_frames"], count)
        o.env.success.success_original = False
        self.assertFalse(o.strategy_report()["passed"])

    def test_close_command_or_success_alone_is_not_grasp(self):
        o = measured_fixture(lift=False)
        self.assertFalse(o.strategy_report()["passed"])
        self.assertFalse(o.strategy_report()["objects"]["ketchup"]["held_evidence_pass"])

    def test_wrong_motion_and_vertical_grasp_rejected(self):
        self.assertFalse(measured_fixture(correct_direction=False).strategy_report()["passed"])
        self.assertFalse(measured_fixture(correct_pitch=False).strategy_report()["passed"])

    def test_missing_second_can_rejected(self):
        o = measured_fixture()
        o._base.task = "T10"
        o._last_time = o.env.time
        self.assertFalse(o.strategy_report()["passed"])


class KinematicBoundsTests(unittest.TestCase):
    def test_authored_usd_full_route_at_layout_bounds(self):
        """Pose feasibility only: does not certify contact, physics, or success."""
        import pinocchio as pin
        from kinematics import READY, build_rby, solve_arm
        r = build_rby(); ready = r.q_from_dict(READY); r.fk(ready)
        homes = {side: r.pose(side).copy() for side in ("left", "right")}
        max_position = max_angle = 0.
        routes = samples = 0
        for task, side, ys, bxs, bys in [
            ("T3", "left", [.28, .36], [.56, .64], [.04, .12]),
            ("T10", "left", [.26, .34], [.58, .66], [-.04, .04]),
            ("T10", "right", [-.34, -.26], [.58, .66], [-.04, .04])]:
            for x, y, bx, by in product([.46, .54], ys, bxs, bys):
                routes += 1
                g = geometry(task, side, x, y)
                q = ready.copy(); p0 = homes[side].translation.copy(); R0 = homes[side].rotation.copy()

                def move(p, R):
                    nonlocal q, p0, R0, max_position, max_angle, samples
                    w = pin.log3(R @ R0.T)
                    for alpha in np.linspace(0, 1, 61)[1:]:
                        q, ep, er = solve_arm(r, side, pin.SE3(pin.exp3(alpha*w) @ R0,
                            p0+alpha*(p-p0)), q, max_iters=100)
                        samples += 1
                        max_position, max_angle = max(max_position, ep), max(max_angle, er)
                        self.assertLess(ep, .005, (task, side, x, y, bx, by, p.tolist(), ep))
                        self.assertLess(er, .02)
                    p0, R0 = p.copy(), R.copy()

                for key in ("safe", "pregrasp", "grasp"): move(g[key], g["rotation"])
                lift = strategy.lift_geometry(g["grasp"])
                for key in ("back", "lift"): move(lift[key], g["rotation"])
                # Original joint_home interpolation, still holding. Ensure the
                # object bounding sphere remains above the tabletop throughout.
                for alpha in np.linspace(0, 1, 61):
                    r.fk(q*(1-alpha)+ready*alpha)
                    self.assertGreater(r.pose(side).translation[2]-np.linalg.norm(g["size"])/2-.03, .72)
                q = ready.copy(); p0 = homes[side].translation.copy(); R0 = homes[side].rotation.copy()
                original_offset = g["object_initial_center"]-g["grasp"]
                offset = R0 @ g["rotation"].T @ original_offset
                basket = np.array([bx, by, .83266, .94332])
                release = strategy.basket_release_geometry(basket, g["size"], offset, p0,
                    0. if task == "T3" else .035 if side == "left" else -.035)
                for key in ("lift", "carry", "release"): move(release[key], R0)
                move(release["release"]+np.array([0., 0., .12]), R0)
                retreat = np.r_[homes[side].translation[:2], max(p0[2], homes[side].translation[2]+.1)]
                move(retreat, R0)
        print(json.dumps({"cpu_ik": "PASS", "routes": routes, "pose_samples": samples,
                          "max_position_error_m": max_position, "max_rotation_error_rad": max_angle,
                          "scope": "Authored USD pose feasibility; no simulator/contact validation"}))


if __name__ == "__main__": unittest.main(verbosity=2)
