"""Additive drawer-oracle revision: distinguish inward closing from outward load.

The frozen v1 motion plan, controller, geometry/contact gates and official
success predicate are unchanged. Only the measured open-gripper criterion is
direction-aware: commanded open, with each finger at least 43.5 mm outward.
Outward contact deflection is measured and reported, not mistaken for closing.
"""
from __future__ import annotations

import numpy as np

from oracle_strategy_drawer import DrawerStrategyOracle as FrozenDrawerStrategyOracle, OPEN_M

MEASUREMENT_REVISION = "open-gripper-directional-clearance-v2"
INWARD_TOLERANCE_M = .0015
MONITORED_PHASES = frozenset(("insert", "insert_settle", "pull", "pull_settle"))


def measure_open_gripper(finger_joint_positions, command_open):
    """Return finite measurements; q1 opens negative, q2 opens positive."""
    q = np.asarray(finger_joint_positions, dtype=float)
    if q.shape != (2,) or not np.isfinite(q).all():
        raise ValueError("Open-gripper measurement requires two finite finger positions")
    if not isinstance(command_open, (bool, np.bool_)):
        raise ValueError("Gripper command must be an explicit open/closed boolean")
    outward_positions = q * np.array([-1., 1.])
    inward_closure = np.maximum(OPEN_M-outward_positions, 0.)
    outward_deflection = np.maximum(outward_positions-OPEN_M, 0.)
    return dict(
        fingers_open=bool(command_open and np.all(outward_positions >= OPEN_M-INWARD_TOLERANCE_M)),
        gripper_command_open=bool(command_open),
        finger_outward_positions_m=outward_positions.tolist(),
        finger_inward_closure_m=inward_closure.tolist(),
        finger_outward_deflection_m=outward_deflection.tolist(),
        maximum_finger_inward_closure_m=float(inward_closure.max()),
        maximum_finger_outward_deflection_m=float(outward_deflection.max()),
        measured_gripper_opening_m=float(outward_positions.sum()),
        minimum_finger_outward_position_m=float(outward_positions.min()),
        gripper_measurement_revision=MEASUREMENT_REVISION,
    )


class DrawerStrategyOracle(FrozenDrawerStrategyOracle):
    def __init__(self, env):
        self._v2_max_inward_closure = np.zeros(2, dtype=float)
        self._v2_max_outward_deflection = np.zeros(2, dtype=float)
        self._v2_min_outward_position = None
        self._v2_command_closed_frames = 0
        self._v2_measured_frames = 0
        super().__init__(env)

    def _measurement(self):
        measured, geometry = super()._measurement()
        measured.update(measure_open_gripper(measured["finger_joint_positions"], self.env.grip_open[self.side]))
        return measured, geometry

    def observe(self):
        # The inherited implementation consumes this revision's measurement and
        # retains every original axis/path/contact/open-violation accumulator.
        measured = super().observe()
        if self.phase in MONITORED_PHASES:
            self._v2_max_inward_closure = np.maximum(self._v2_max_inward_closure, measured["finger_inward_closure_m"])
            self._v2_max_outward_deflection = np.maximum(self._v2_max_outward_deflection, measured["finger_outward_deflection_m"])
            value = measured["minimum_finger_outward_position_m"]
            self._v2_min_outward_position = value if self._v2_min_outward_position is None else min(self._v2_min_outward_position, value)
            self._v2_command_closed_frames += int(not measured["gripper_command_open"])
            self._v2_measured_frames += 1
        return measured

    def metadata(self):
        result = super().metadata()
        result.update(measurement_revision=MEASUREMENT_REVISION,
            gripper_open_measurement="command open and each signed outward finger position >= nominal minus inward tolerance",
            nominal_finger_outward_position_m=OPEN_M,
            inward_closure_tolerance_m=INWARD_TOLERANCE_M,
            minimum_finger_outward_position_m=OPEN_M-INWARD_TOLERANCE_M,
            outward_deflection_handling="reported separately; does not constitute an inward closing action",
            motion_and_physics_revision="unchanged frozen v1")
        return result

    def strategy_report(self):
        result = super().strategy_report()
        result["measurement_revision"] = MEASUREMENT_REVISION
        result["metrics"].update(
            gripper_measurement_frames=self._v2_measured_frames,
            command_closed_frames=self._v2_command_closed_frames,
            maximum_inward_closure_per_finger_m=self._v2_max_inward_closure.tolist(),
            maximum_outward_deflection_per_finger_m=self._v2_max_outward_deflection.tolist(),
            maximum_finger_inward_closure_m=float(self._v2_max_inward_closure.max()),
            maximum_finger_outward_deflection_m=float(self._v2_max_outward_deflection.max()),
            minimum_measured_finger_outward_position_m=self._v2_min_outward_position)
        return result


def make_oracle(env):
    return DrawerStrategyOracle(env)
