"""T7 route revision: cache fixture geometry while closed and pull 20 cm.

T4 stays on the validated v2 route. T7 keeps the open-finger insertion and
original bowl plan; a shorter pull avoids the observed forearm/torso contact.
Warm the body-root mesh cache before motion, just as original pull_drawer does,
so later handle_point/drawer_inside calls do not apply drawer travel twice.
"""
import math
import numpy as np

from oracle_strategy_drawer_v2 import DrawerStrategyOracle as PreviousOracle
from oracle_strategy_drawer import (plan_kinematic_corridor, UP, INSERT_CLEARANCE_M,
                                   POSITION_TOL_M, require)

T7_PULL_M = .20
REVISION = 't7-closed-fixture-cache-and-20cm-pull-v3'


class DrawerStrategyOracle(PreviousOracle):
    def __init__(self, env):
        self._v3_initial_handle = None
        self._v3_initial_travel = None
        self._v3_max_handle_identity_error = 0.
        if env.task == 'T7':
            self._v3_initial_travel = float(env.drawer_travel('Drawer001'))
            require(abs(self._v3_initial_travel) < .005, 'T7 geometry must be cached before opening')
            self._v3_initial_handle = env.handle_point('Drawer001').copy()
        super().__init__(env)
        if env.task == 'T7':
            self.approach_arm_goal, self.kinematic_report = plan_kinematic_corridor(
                env.model, self.side, env.model.q_from_dict(dict(zip(env.names, env.get_q()))),
                self.target_p, self.target_R, T7_PULL_M)
        self.notes['drawer_strategy'] = self.metadata()

    def metadata(self):
        result = super().metadata()
        result.update(route_revision=REVISION,
                      motion_and_physics_revision='T7 pull endpoint 20cm; original controller/physics and T4 motion unchanged',
                      requested_pull_m=T7_PULL_M if self.env.task == 'T7' else .14,
                      body_root_mesh_cached_before_opening=self._v3_initial_handle is not None,
                      initial_handle_robot=None if self._v3_initial_handle is None else self._v3_initial_handle.tolist(),
                      original_bowl_plan_unchanged=True)
        return result

    def observe(self):
        measured = super().observe()
        if self.env.task == 'T7':
            handle = self.env.handle_point('Drawer001')
            travel = float(self.env.drawer_travel('Drawer001'))
            restored = handle + np.array([travel-self._v3_initial_travel, 0., 0.])
            error = float(np.linalg.norm(restored-self._v3_initial_handle))
            self._v3_max_handle_identity_error = max(self._v3_max_handle_identity_error, error)
            measured.update(handle_robot=handle.tolist(), handle_translation_identity_error_m=error)
            require(error < .002, 'Drawer geometry applies travel inconsistently')
        return measured

    def strategy_report(self):
        result = super().strategy_report()
        result['route_revision'] = REVISION
        result['metrics']['maximum_handle_translation_identity_error_m'] = self._v3_max_handle_identity_error
        return result

    def _drawer_plan(self):
        if self.env.task != 'T7':
            yield from super()._drawer_plan()
            return
        # Same sequence/speeds/gates as v1; only the T7 pull endpoint changes.
        o, side = self._oracle, self.side
        self.phase = 'park_other_arm'
        yield from o.move('left', self.original.T7_CLEAR, speed=.10, stage='drawer:park_left_hand')
        self.phase = 'open'
        yield from o.grip(side, False, .5, stage='drawer:open_fingers')
        self.phase = 'approach'
        o.stage = 'drawer:joint_approach_above_hole'; o.active[side] = True; o.last_side = side
        q0 = self.env.target[self.env.arms[side]].copy()
        n = max(1, int(math.ceil(np.abs(self.approach_arm_goal-q0).max()/.6*self.original.FPS)))
        for k in range(1, n+1):
            o.joint_goal[side] = q0+self.original.smooth(k/n)*(self.approach_arm_goal-q0)
            o.desired[side] = o.pose_at(side, o.joint_goal[side])
            yield
        yield from o.wait(.5)
        o.joint_goal[side] = None
        yield from o.move(side, self.target_p+INSERT_CLEARANCE_M*UP, self.target_R,
                          speed=.045, tol=POSITION_TOL_M, settle=3., stage='drawer:align_above_hole')
        self._aligned_sweep_gate()
        self.phase = 'insert'
        yield from o.move(side, self.target_p, self.target_R, speed=.025, tol=POSITION_TOL_M,
                          settle=3., stage='drawer:single_finger_vertical_insert')
        self.phase = 'insert_settle'
        yield from o.wait(.2)
        self._insertion_gate()
        self.phase = 'pull'
        yield from o.move(side, self.target_p-np.array([T7_PULL_M, 0., 0.]), self.target_R,
                          speed=.04, tol=.005, settle=2., stage='drawer:single_finger_pull')
        self.phase = 'pull_settle'
        yield from o.wait(.2)
        self._pull_gate()
        self.phase = 'withdraw'
        yield from o.move(side, o.desired[side][0]+.075*UP, self.target_R,
                          speed=.035, tol=.004, settle=2., stage='drawer:vertical_withdraw_open')


def make_oracle(env):
    return DrawerStrategyOracle(env)
