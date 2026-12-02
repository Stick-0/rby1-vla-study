"""Feedback and same-scene recovery for articulated oracle tasks.

All motions are ordinary yielding Cartesian/gripper commands. This module never
resets the environment, moves props directly, changes a success criterion, or
advances physics/success counters. The collector owns those operations and
records every failed and corrective motion in the same episode.
"""
import math

import numpy as np

from oracle import (
    BAR_XSHIFT, T7_CLEAR, UP, bar_grasp_frame, door_angle, ready_R,
    rot_about, size_of, tilt_frame, vertical,
)
from oracle_recovery_pickplace import RecoveryUnreachable, recover_rim_place
from vendor import original_predicates as predicates


def _attempts(o, override=None):
    count = getattr(o, "max_skill_attempts", 8) if override is None else override
    if int(count) < 1:
        raise ValueError("max_skill_attempts must be positive")
    return int(count)


def _sync_command_to_measured(o, side):
    """Change a future command start, never the physical state."""
    p, R = o.tcp(side)
    o.desired[side] = (np.asarray(p).copy(), np.asarray(R).copy())


def drawer_state(o, body):
    """Unrounded live displacement and cached authored limits for one drawer."""
    suffix = f"{body}_joint"
    for key in o.env.success.arts:
        joints = o.env.fixture_joints(key)
        for name, value in joints.items():
            if name.endswith(suffix):
                data = o.env.success.scene.articulations[key].data
                index = data.joint_names.index(name)
                lower, upper = [float(v) for v in data.joint_pos_limits[0, index]]
                if not math.isfinite(value) or not upper > lower:
                    raise RecoveryUnreachable(f"Invalid drawer state for {body}")
                return float(value), lower, upper
    raise RecoveryUnreachable(f"Missing live drawer joint: {body}")


def bowl_inside(o):
    """Pinned bounding-box containment, from this control tick's success cache."""
    success = o.env.success
    return bool(predicates.obj_inside_of(
        success.env, o.env.success_key("bowl"), success.context.drawer
    ).item())


def bowl_placed_and_released(o):
    success = o.env.success
    return bowl_inside(o) and bool(predicates.gripper_obj_far(
        success.env, o.env.success_key("bowl")
    ).item())


def bowl_ready_for_drawer_close(o):
    """Physical pre-close gate in the moving drawer, not cabinet containment.

    The official T9 containment region is fixed inside the closed cabinet. A
    bowl resting on its open drawer reaches that region only during closing.
    Read the live collision bounds and this tick's cached object state without
    advancing physics or changing the official final success predicate.
    """
    success = o.env.success
    key = o.env.success_key("bowl")
    data = success.scene.rigid_objects[key].data
    pos = np.asarray(data.body_com_pos_w[0, 0], dtype=float)
    quat = np.asarray(data.body_com_quat_w[0, 0], dtype=float)
    velocity = np.asarray(data.body_com_vel_w[0, 0], dtype=float)
    world_points = success.geometry[key].get_bbox_points(
        trans=pos, rot=quat[[1, 2, 3, 0]])
    points = np.asarray([o.env.to_robot(p) for p in world_points])
    lo, hi = [np.asarray(p, dtype=float) for p in o.env.link_box("Drawer003")]
    bowl_lo, bowl_hi = points.min(axis=0), points.max(axis=0)
    floor = lo[2] + .012  # Same authored drawer-floor offset as drawer_inside().
    # Keep the whole bowl footprint inside the drawer walls; allow a small
    # contact/geometry tolerance vertically, but reject a bowl suspended above.
    footprint_inside = bool(np.all(bowl_lo[:2] >= lo[:2] + .008)
                            and np.all(bowl_hi[:2] <= hi[:2] - .008))
    supported_height = floor - .015 <= bowl_lo[2] <= floor + .035
    settled = (np.linalg.norm(velocity[:3]) < .03
               and np.linalg.norm(velocity[3:]) < .3)
    released = bool(predicates.gripper_obj_far(success.env, key).item())
    return bool(footprint_inside and supported_height and settled and released)


def _withdraw_drawer(o, side, a, R, prefix):
    yield from o.grip(side, False, .8, stage=prefix + "release")
    _sync_command_to_measured(o, side)
    p = o.desired[side][0].copy()
    # The original release route clears the rear finger before backing out.
    yield from o.move(side, p + .06 * UP, R, speed=.05, stage=prefix + "release_up")
    yield from o.move(side, p + .06 * UP - .06 * np.r_[a[:2], 0.], R,
                      speed=.08, stage=prefix + "release_back")


def recover_drawer_open(o, body="Drawer001", *, side="left", target=.16,
                        beta=60., gamma=40., stage_prefix="drawer:", max_attempts=None):
    """Re-grasp the current handle until released opening has a useful margin.

    Each pull is computed from the remaining joint travel, so recovery never
    replays a full initial-state stroke against an already-open joint stop.
    """
    for attempt in range(_attempts(o, max_attempts)):
        q0, lower, upper = drawer_state(o, body)
        goal = min(float(target), upper - .004)
        if goal <= lower:
            raise RecoveryUnreachable(f"Invalid opening goal for {body}: {goal}")
        if q0 >= goal:
            o.event("drawer_open_verified", body=body, displacement=q0, target=goal,
                    attempt=attempt, already_satisfied=True)
            return True
        o.event("drawer_open_attempt", body=body, attempt=attempt + 1,
                displacement=q0, target=goal)
        yield from o.grip(side, False, .4, stage=stage_prefix + "open_fingers")
        _sync_command_to_measured(o, side)
        # Use the proven handle orientation and re-read its live pose each try.
        a, R = bar_grasp_frame(o, side, np.radians(beta), np.radians(gamma))
        h = o.env.handle_point(body) + np.array([BAR_XSHIFT, -.01 if side == "left" else .01, 0.])
        p = o.desired[side][0]
        yield from o.move(side, np.r_[p[:2], max(p[2], h[2] + .13)],
                          speed=.08, stage=stage_prefix + "clear_for_regrasp")
        yield from o.move(side, h - .10 * a + .02 * UP, R,
                          stage=stage_prefix + "approach")
        yield from o.move(side, h, R, speed=.05, tol=.005, settle=1.5,
                          stage=stage_prefix + "pregrasp")
        yield from o.grip(side, True, 1., stage=stage_prefix + "grasp")
        q_grasp, _, _ = drawer_state(o, body)
        # Add 12 mm release margin without deliberately driving past the stop.
        command_goal = min(goal + .012, upper - .001)
        remaining = max(0., command_goal - q_grasp)
        p0 = o.tcp(side)[0].copy()
        for distance in np.linspace(0., remaining, max(2, int(math.ceil(remaining / .025)) + 1))[1:]:
            if drawer_state(o, body)[0] >= command_goal:
                break
            yield from o.move(side, p0 - np.array([distance, 0., 0.]), R,
                              speed=.06, tol=.007, settle=.4, stage=stage_prefix + "pull")
        yield from _withdraw_drawer(o, side, a, R, stage_prefix)
        yield from o.wait(.5)
        q1 = drawer_state(o, body)[0]
        o.event("drawer_open_result", body=body, attempt=attempt + 1,
                before=q0, after=q1, target=goal, verified=q1 >= goal)
        if q1 >= goal:
            return True
        o.event("recovery_retry", skill="drawer_open", body=body,
                reason="opening_margin_missing_after_release", attempt=attempt + 1)
    raise RecoveryUnreachable(f"{body} opening margin not reached after {_attempts(o, max_attempts)} attempts")


def recover_drawer_close(o, *, side="left", target=.0007, max_attempts=None):
    """Push the bottom drawer from its current pose; verify after withdrawing."""
    body, prefix = "Drawer003", "drawer:"
    for attempt in range(_attempts(o, max_attempts)):
        q0, lower, upper = drawer_state(o, body)
        goal = max(lower, float(target))
        official_closed = lower + .005 * (upper - lower)
        if q0 <= official_closed:
            o.event("drawer_close_verified", displacement=q0, target=goal,
                    attempt=attempt, already_satisfied=True)
            return True
        o.event("drawer_close_attempt", attempt=attempt + 1, displacement=q0, target=goal)
        _sync_command_to_measured(o, side)
        yield from o.grip(side, True, .5, stage=prefix + "close_fingers")
        # Original two-stage push. Skip its first stage if less than 6 cm remain;
        # replaying that absolute stage then would move away from a closed joint.
        if q0 > .065:
            R = ready_R(o, side)
            a = -R[:, 2]
            h = o.env.handle_point(body)
            bar = h[0] - .006
            tip = lambda x: np.array([x, h[1] + .03, .777]) - .031 * a
            yield from o.move(side, tip(bar - .04) + .08 * UP, R, stage=prefix + "approach")
            yield from o.move(side, tip(bar - .04), R, speed=.06, stage=prefix + "prepush")
            closed = bar + drawer_state(o, body)[0]
            yield from o.move(side, tip(closed - .06), R, speed=.06, settle=.5, stage=prefix + "push_coarse")
            _sync_command_to_measured(o, side)
            p = o.desired[side][0].copy()
            yield from o.move(side, p + np.array([-.04, 0., 0.]), R, speed=.06, stage=prefix + "regrip_pose")
            yield from o.move(side, p + np.array([-.04, 0., .05]), R, speed=.08, stage=prefix + "regrip_pose")
        a, R = tilt_frame(o, side, 70, 45, 0)
        h = o.env.handle_point(body)
        bar = h[0] - .006
        tip = lambda x: np.array([x, h[1], .777]) - .031 * a
        yield from o.move(side, tip(bar - .03) + .04 * UP, R, stage=prefix + "regrip_pose")
        yield from o.move(side, tip(bar - .03), R, speed=.06, stage=prefix + "prepush")
        stalled = 0
        for _ in range(20):
            q = drawer_state(o, body)[0]
            if q <= goal:
                break
            h = o.env.handle_point(body)
            bar = h[0] - .006
            # Small strokes follow actual progress instead of repeatedly pushing
            # a fixed terminal target while the handle is elsewhere.
            advance = min(q + .004, .020)
            p = np.array([bar + advance, h[1], .777]) - .031 * a
            yield from o.move(side, p, R, speed=.04, tol=.006, settle=.5,
                              stage=prefix + "push_fine")
            q_after = drawer_state(o, body)[0]
            stalled = stalled + 1 if q - q_after < .0005 else 0
            if stalled >= 3:
                o.event("drawer_push_stalled", attempt=attempt + 1, displacement=q_after)
                break
        _sync_command_to_measured(o, side)
        p = o.desired[side][0].copy()
        yield from o.move(side, p + np.array([-.07, 0., .06]), R, speed=.08, stage=prefix + "back")
        yield from o.move(side, p + np.array([-.07, 0., .16]), R, speed=.08, stage=prefix + "back_up")
        yield from o.move(side, np.array([.38, .30, .98]), R, speed=.10, stage="retreat")
        yield from o.home(side)
        yield from o.wait(.5)
        q1 = drawer_state(o, body)[0]
        o.event("drawer_close_result", attempt=attempt + 1, before=q0, after=q1,
                target=goal, margin_met=q1 <= goal, verified=q1 <= official_closed)
        if q1 <= official_closed:
            return True
        o.event("recovery_retry", skill="drawer_close", attempt=attempt + 1,
                reason="closure_margin_missing_after_withdrawal")
    raise RecoveryUnreachable(f"Bottom drawer did not close after {_attempts(o, max_attempts)} attempts")


def plan_T4(o):
    yield from recover_drawer_open(o, target=.16)
    yield from o.home("left")
    yield from o.wait(.5)
    # Returning home can drag a marginal handle; recheck after that motion too.
    q, lower, upper = drawer_state(o, "Drawer001")
    if q < lower + .5 * (upper - lower):
        yield from recover_drawer_open(o, target=.16)
        yield from o.home("left")


def plan_T6(o):
    side = "left"
    for attempt in range(_attempts(o)):
        current = door_angle(o, "knob_center_joint") % (2 * np.pi)
        if .65 <= current <= 2 * np.pi - .65:
            yield from o.grip(side, False, .5, stage="release")
            yield from o.home(side)
            yield from o.wait(.5)
            final = door_angle(o, "knob_center_joint") % (2 * np.pi)
            if .65 <= final <= 2 * np.pi - .65:
                o.event("knob_verified", angle=final, attempt=attempt, already_satisfied=True)
                return
        o.event("knob_attempt", attempt=attempt + 1, angle=current)
        yield from o.grip(side, False, .4, stage="open_fingers")
        _sync_command_to_measured(o, side)
        knob = o.env.knob_center()
        R = vertical(o, side, [0., 1., 0.])
        g = np.array([knob[0], knob[1], knob[2] + .031 - .012])
        yield from o.move(side, g + .10 * UP, R, stage="approach")
        yield from o.move(side, g, R, speed=.05, tol=.005, settle=1.5, stage="pregrasp")
        yield from o.grip(side, True, 1., stage="grasp")
        current = door_angle(o, "knob_center_joint") % (2 * np.pi)
        delta = float(np.clip(math.remainder(.95 - current, 2 * np.pi), -.9, .9))
        yield from o.move(side, g, rot_about(UP, delta) @ R, wspeed=.6, stage="turn")
        yield from o.grip(side, False, .8, stage="release")
        _sync_command_to_measured(o, side)
        yield from o.move(side, o.desired[side][0] + .10 * UP, stage="release_up")
        yield from o.home(side)
        yield from o.wait(.5)
        final = door_angle(o, "knob_center_joint") % (2 * np.pi)
        verified = .65 <= final <= 2 * np.pi - .65
        o.event("knob_result", attempt=attempt + 1, before=current, after=final, verified=verified)
        if verified:
            return
        o.event("recovery_retry", skill="knob_turn", attempt=attempt + 1,
                reason="knob_margin_missing_after_release")
    raise RecoveryUnreachable("Knob did not retain its on-state after release")


def _t7_retreat(o, side, R):
    yield from o.move(side, T7_CLEAR, R, stage="bowl:retreat")
    yield from o.wait(.5)


def _t9_retreat(o, side, R):
    # The original plan goes directly from release-up to the drawer. Lift first
    # and retreat to its own side before checking containment/re-grasping.
    p = o.desired[side][0]
    yield from o.move(side, np.r_[p[:2], max(p[2], 1.02)], R, stage="bowl:clear")
    yield from o.home(side, stage="bowl:retreat")
    yield from o.wait(.5)


def plan_T7(o):
    for phase_attempt in range(_attempts(o)):
        yield from recover_drawer_open(o, target=.215, beta=40., gamma=60.)
        if not bowl_placed_and_released(o):
            p = o.desired["left"][0]
            yield from o.move("left", np.r_[p[:2], 1.15], stage="drawer:up")
            bowl_now = o.env.object_center("bowl")
            rim = size_of(o, "bowl")[0] / 2 - .006
            # Preserve the original horizontal route above the cabinet before
            # descending at the bowl; do not cut diagonally through its edge.
            bowl_R = tilt_frame(o, "left", 30, -15, 0)[1]
            yield from o.move("left", np.array([bowl_now[0] - rim, bowl_now[1], 1.15]),
                              bowl_R, stage="bowl:approach_high")

            def rest(current):
                bowl = current.env.object_center("bowl")
                radius = size_of(current, "bowl")[0] / 2
                x = (current.env.handle_point("Drawer001")[0]
                     + current.env.drawer_travel("Drawer001") + .045 - radius - .007)
                inside = current.env.drawer_inside("Drawer001")
                return np.array([x, inside[1], inside[2] + bowl[3] - bowl[2]])

            yield from recover_rim_place(
                o, "left", "bowl", rest, lambda: bowl_placed_and_released(o),
                rim=size_of(o, "bowl")[0] / 2 - .006, depth=.02, lift_to=1.15,
                clearance=.13, place_dz=.015,
                R=lambda current: tilt_frame(current, "left", 30, -15, 0)[1],
                stage_prefix="bowl:", retreat_fn=_t7_retreat,
                max_attempts=_attempts(o),
            )
        yield from _t7_retreat(o, "left", o.desired["left"][1])
        opened, lower, upper = drawer_state(o, "Drawer001")
        verified = opened >= lower + .3 * (upper - lower) and bowl_placed_and_released(o)
        o.event("compound_phase_check", task="T7", attempt=phase_attempt + 1,
                drawer_open=opened, bowl_placed=bowl_placed_and_released(o), verified=verified)
        if verified:
            return
        o.event("recovery_retry", skill="T7_phases", attempt=phase_attempt + 1)
    raise RecoveryUnreachable("T7 lost drawer opening or bowl placement during the phase transition")


def plan_T9(o):
    for phase_attempt in range(_attempts(o)):
        if not bowl_ready_for_drawer_close(o):
            yield from recover_drawer_open(o, "Drawer003", target=.17,
                                          stage_prefix="drawer:reopen:")

            def rest(current):
                bowl = current.env.object_center("bowl")
                inside = current.env.drawer_inside("Drawer003")
                front = current.env.handle_point("Drawer003")[0] + .017
                return np.array([front + .095, inside[1], inside[2] + bowl[3] - bowl[2]])

            yield from recover_rim_place(
                o, "left", "bowl", rest, lambda: bowl_ready_for_drawer_close(o),
                rim=size_of(o, "bowl")[0] / 2 - .006, depth=.012, lift=.14,
                clearance=.12, place_dz=.015,
                R=lambda current: vertical(current, "left", [1., 0., 0.]),
                stage_prefix="bowl:", retreat_fn=_t9_retreat,
                max_attempts=_attempts(o),
            )
        # Never deliberately close an empty drawer after a failed bowl pickup.
        if not bowl_ready_for_drawer_close(o):
            raise RecoveryUnreachable("T9 bowl placement was not verified before drawer closing")
        yield from recover_drawer_close(o)
        placed = bowl_placed_and_released(o)
        closed, lower, upper = drawer_state(o, "Drawer003")
        verified = placed and closed <= lower + .005 * (upper - lower)
        o.event("compound_phase_check", task="T9", attempt=phase_attempt + 1,
                drawer_open=closed, bowl_placed=placed, verified=verified)
        if verified:
            return
        o.event("recovery_retry", skill="T9_phases", attempt=phase_attempt + 1)
    raise RecoveryUnreachable("T9 lost bowl placement while closing the drawer")


PLANS = {"T4": plan_T4, "T6": plan_T6, "T7": plan_T7, "T9": plan_T9}
