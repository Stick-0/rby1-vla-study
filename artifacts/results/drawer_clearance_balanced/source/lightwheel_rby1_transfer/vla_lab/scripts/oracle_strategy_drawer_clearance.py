"""T4/T7 clearance routes with whole-episode, collider-specific contact rejection.

Physics, cameras, original success predicates and controller are unchanged.
Only the selected finger contacting the handle bar during pull/unloading is
intentional. Every other robot contact with the entire cabinet rejects a demo.
"""
from __future__ import annotations

import math
import numpy as np

from oracle_strategy_drawer_v3 import DrawerStrategyOracle as PreviousOracle
from oracle_strategy_drawer import UP, POSITION_TOL_M, INSERT_CLEARANCE_M, require

REVISION = 'drawer-clearance-routes-v2'
HOOK_PHASES = frozenset(('pull', 'pull_settle', 'hook_release'))
WITHDRAW_HEIGHT_M = .14
UNLOAD_M = 0.
HOOK_RELEASE_HEIGHT_M = .03
HOOK_RELEASE_MAX_IMPULSE_NS = .20


def contact_allowed(link, actor, collider, phase, selected_finger, drawer_body, handle_bar):
    """Only a physical handle-bar hook contact is intentional, never a palm hit."""
    return bool(link == selected_finger and actor == drawer_body
                and collider == handle_bar and phase in HOOK_PHASES)


def solve_pose(model, side, q_current, point, rotation, initial_arm):
    import pinocchio as pin
    from scipy.optimize import least_squares
    m = model.model; data = m.createData(); q = np.asarray(q_current).copy()
    ids = np.array([m.joints[m.getJointId(f'{side}_arm_{i}')].idx_q for i in range(7)])
    low, high = m.lowerPositionLimit[ids]+.001, m.upperPositionLimit[ids]-.001
    def residual(arm):
        q[ids] = arm
        pin.framesForwardKinematics(m, data, q)
        pose = data.oMf[model.frame[side]]
        return np.r_[pose.translation-point, .3*pin.log3(rotation.T@pose.rotation)]
    fit = least_squares(residual, np.clip(initial_arm, low+1e-7, high-1e-7),
                        bounds=(low,high),max_nfev=400,ftol=1e-10,xtol=1e-10,gtol=1e-10)
    error = residual(fit.x)
    require(np.linalg.norm(error[:3]) < .001 and np.linalg.norm(error[3:]) < .003,
            f'Clearance staging IK failed: {error}')
    return fit.x.copy()


class DrawerStrategyOracle(PreviousOracle):
    def __init__(self, env):
        self._clearance_pending = []
        self._unexpected = []
        self._clearance_frames = 0
        self._allowed_frames = 0
        self._clearance_contact_counts = {}
        self._clearance_subscription_error = None
        self._release_start_tcp = None
        self._maximum_release_impulse = 0.
        super().__init__(env)
        self.fixture_root = '/'.join(self.drawer_body.prim_path.split('/')[:4])
        self.handle_bar_path = self.initial_geometry.mesh_paths['1']
        self.front_staging = self.target_p + np.array([-.12, 0., .16])
        q = env.model.q_from_dict(dict(zip(env.names, env.get_q())))
        self.staging_arm_goal = solve_pose(env.model, self.side, q, self.front_staging,
                                           self.target_R, self.approach_arm_goal)
        self.notes['drawer_strategy'] = self.metadata()

    def metadata(self):
        result = super().metadata()
        result.update(route_revision=REVISION,
                      whole_episode_cabinet_contact_filter=True,
                      original_bowl_plan_unchanged=False,
                      intended_contact='right r2 on Drawer001 handle bar during pull and bounded vertical hook extraction',
                      forbidden_contact='all other robot/cabinet contact, including fingers, approach, bowl placement and retreat',
                      withdrawal_height_m=.075 if self.env.task=='T7' else WITHDRAW_HEIGHT_M, hook_unload_m=UNLOAD_M,
                      hook_release_height_m=HOOK_RELEASE_HEIGHT_M,
                      hook_release_max_impulse_ns=HOOK_RELEASE_MAX_IMPULSE_NS,
                      front_staging_robot=getattr(self,'front_staging',np.zeros(3)).tolist())
        return result

    def _subscribe_contacts(self):
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools
        fixture_root = '/'.join(self.drawer_body.prim_path.split('/')[:4])
        def callback(headers, data):
            try:
                for h in headers:
                    actors = [str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.actor0,h.actor1)]
                    colliders = [str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.collider0,h.collider1)]
                    for i,j in ((0,1),(1,0)):
                        if not actors[i].startswith('/World/Robot/') or not (actors[j] == fixture_root or actors[j].startswith(fixture_root+'/')):
                            continue
                        values = [data[k] for k in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data)]
                        require(all(np.isfinite(np.asarray(v.impulse,dtype=float)).all()
                                    and np.isfinite(np.asarray(v.position,dtype=float)).all() for v in values),
                                'Nonfinite PhysX contact data')
                        impulse = max((float(np.linalg.norm(np.asarray(v.impulse))) for v in values),default=0.)
                        require(np.isfinite(impulse), 'Nonfinite PhysX contact impulse')
                        if impulse <= 0: continue
                        link = actors[i].rsplit('/',1)[-1]
                        record = dict(link=link,actor=actors[j],collider=colliders[j],robot_collider=colliders[i],
                                      max_impulse_ns=impulse,phase=self.phase,stage=self._oracle.stage,
                                      contact_point_count=len(values),
                                      points_world=[np.asarray(v.position,dtype=float).tolist() for v in values[:8]])
                        self._clearance_pending.append(record)
                        if actors[j] == self.drawer_body.prim_path:
                            self._pending_contacts[link] = max(self._pending_contacts.get(link,0.),impulse)
            except BaseException as error:
                self._clearance_subscription_error = repr(error)
        self._contact_subscription = get_physx_simulation_interface().subscribe_contact_report_events(callback)

    def observe(self):
        measured = super().observe()
        self._clearance_frames += 1
        allowed, unexpected = [], []
        for r in self._clearance_pending:
            ok = contact_allowed(r['link'],r['actor'],r['collider'],r['phase'],
                                 self.selected_finger,self.drawer_body.prim_path,self.handle_bar_path)
            if r['phase']=='hook_release':
                self._maximum_release_impulse=max(self._maximum_release_impulse,r['max_impulse_ns'])
                delta=np.asarray(measured['tcp'])-self._release_start_tcp if self._release_start_tcp is not None else np.full(3,np.inf)
                ok=bool(ok and measured['fingers_open'] and measured['finger_axis_degrees']<=10.
                        and np.linalg.norm(delta[:2])<=.003 and -.001<=delta[2]<=.02
                        and r['max_impulse_ns']<=HOOK_RELEASE_MAX_IMPULSE_NS)
            (allowed if ok else unexpected).append(r)
            key = '|'.join((r['phase'],r['link'],r['collider'],'intentional' if ok else 'unexpected'))
            self._clearance_contact_counts[key] = self._clearance_contact_counts.get(key,0)+1
        self._allowed_frames += bool(allowed)
        if unexpected:
            self._unexpected.append(dict(frame=self._clearance_frames,contacts=unexpected))
            self.failure_reason = 'Unexpected robot/cabinet contact: '+str(unexpected[0])
        if self._clearance_subscription_error:
            self.failure_reason = 'Contact instrumentation failed: '+self._clearance_subscription_error
        measured['cabinet_contacts'] = list(self._clearance_pending)
        measured['unexpected_cabinet_contacts'] = unexpected
        measured['clearance_observed_frames'] = self._clearance_frames
        measured['tcp_left'] = self.env.tcp('left')[0].tolist()
        measured['tcp_right'] = self.env.tcp('right')[0].tolist()
        self._clearance_pending.clear()
        return measured

    def _joint_stage(self, goal, stage):
        o, side = self._oracle, self.side
        o.stage=stage; o.active[side]=True; o.last_side=side
        q0=self.env.target[self.env.arms[side]].copy()
        n=max(1,int(math.ceil(np.abs(goal-q0).max()/.6*self.original.FPS)))
        for k in range(1,n+1):
            o.joint_goal[side]=q0+self.original.smooth(k/n)*(goal-q0)
            o.desired[side]=o.pose_at(side,o.joint_goal[side])
            yield
        yield from o.wait(.3)
        o.joint_goal[side]=None

    def _drawer_plan(self):
        o, side=self._oracle,self.side
        if self.env.task=='T7':
            self.phase='park_other_arm'
            yield from o.move('left',self.original.T7_CLEAR,speed=.10,stage='drawer:park_left_hand')
        self.phase='open'
        yield from o.grip(side,False,.5,stage='drawer:open_fingers')
        self.phase='approach'
        yield from self._joint_stage(self.staging_arm_goal,'drawer:high_front_staging')
        yield from o.move(side,self.target_p+.16*UP,self.target_R,speed=.10,tol=.003,
                          stage='drawer:high_clearance_cross')
        yield from o.move(side,self.target_p+INSERT_CLEARANCE_M*UP,self.target_R,speed=.06,
                          tol=POSITION_TOL_M,settle=2.,stage='drawer:align_above_hole')
        self._aligned_sweep_gate()
        self.phase='insert'
        yield from o.move(side,self.target_p,self.target_R,speed=.025,tol=POSITION_TOL_M,
                          settle=3.,stage='drawer:single_finger_vertical_insert')
        self.phase='insert_settle'; yield from o.wait(.2); self._insertion_gate()
        self.phase='pull'
        pull=.14 if self.env.task=='T4' else .20
        yield from o.move(side,self.target_p-np.array([pull,0.,0.]),self.target_R,
                          speed=.04,tol=.005,settle=2.,stage='drawer:single_finger_pull')
        self.phase='pull_settle'; yield from o.wait(.2); self._pull_gate()
        # Contact while extracting the already hooked finger is intentional,
        # but only on the bar, at low impulse and in the first 20mm of rise.
        self.phase='hook_release'
        self._release_start_tcp=self.env.tcp(side)[0].copy()
        release=self._release_start_tcp.copy()
        yield from o.move(side,release+HOOK_RELEASE_HEIGHT_M*UP,self.target_R,speed=.035,tol=.002,
                          settle=1.,stage='drawer:bounded_vertical_hook_release')
        measured,_=self._measurement()
        self._gate(measured['tip_depth_below_bar_top_m'] < -.005,
                   'Hook finger not fully above bar before contact-free withdrawal')
        self.phase='withdraw'
        height=.075 if self.env.task=='T7' else WITHDRAW_HEIGHT_M
        yield from o.move(side,release+height*UP,self.target_R,speed=.08,
                          tol=.003,settle=1.,stage='drawer:vertical_clearance_withdraw')
        self.phase='retreat_hook_arm'
        if self.env.task=='T7':
            front=np.array([.48,release[1],release[2]+height])
            yield from o.move(side,front,self.target_R,speed=.10,tol=.005,
                              stage='drawer:forward_clearance_exit')
            outside=np.array([front[0],-.32,front[2]])
        else:
            outside=np.array([min(release[0]-.04,.34),-.32,release[2]+height])
        yield from o.move(side,outside,self.target_R,speed=.13,tol=.006,
                          stage='drawer:lateral_clearance_exit')
        yield from o.joint_home(side,stage='drawer:right_arm_clear_retreat')

    def _plan(self):
        yield from self._drawer_plan()
        if self.env.task=='T7':
            yield from self._bowl_plan()
        self.phase='finished'

    def _bowl_plan(self):
        # Keep the already successful near-rim grasp; placement is shifted away
        # from the front panel, with release above the rim rather than palm entry.
        o, original, side=self._oracle,self.original,'left'
        self.phase='bowl'
        p=o.desired[side][0]
        yield from o.move(side,np.r_[p[:2],1.15],stage='bowl:clearance_up')
        _,R=original.tilt_frame(o,side,30,-15,0)
        rim=original.size_of(o,'bowl')[0]/2-.006
        bowl=o.env.object_center('bowl')
        g=np.array([bowl[0]-rim,bowl[1],bowl[3]-.02])
        yield from o.move(side,np.r_[g[:2],1.15],R,stage='bowl:approach')
        yield from o.move(side,g+.06*UP,R,stage='bowl:approach')
        yield from o.move(side,g,R,speed=.06,tol=.005,settle=1.5,stage='bowl:pregrasp')
        yield from o.grip(side,True,1.2,stage='bowl:grasp')
        yield from o.move(side,np.r_[g[:2],1.15],R,speed=.08,stage='bowl:lift')
        radius=original.size_of(o,'bowl')[0]/2
        x=self.env.handle_point('Drawer001')[0]+self.env.drawer_travel('Drawer001')+.045-radius-.007
        inside=self.env.drawer_inside('Drawer001')
        rest=np.array([x,inside[1],inside[2]+(bowl[3]-bowl[2])])
        self.notes['clearance_bowl_placement']=dict(rest_robot=rest.tolist(),release_height_above_rest_m=.055)
        offset=o.carry_offset(side,'bowl')
        drop=rest-offset+.055*UP
        p_now=o.desired[side][0]
        z=max(p_now[2],drop[2]+.13)
        if z>p_now[2]+.005:
            yield from o.move(side,np.r_[p_now[:2],z],R,speed=.08,settle=.3,stage='bowl:lift')
        yield from o.move(side,np.r_[drop[:2],z],R,stage='bowl:carry')
        yield from o.move(side,drop,R,speed=.05,tol=.005,settle=1.5,stage='bowl:place_above_front_wall')
        self.phase='bowl_release'
        # Fully opening at the low placement pose swept l1 into the front wall.
        # Rise as the binary open command takes effect, before its outer sweep.
        yield from o.moves(o.grip(side,False,1.,stage='bowl:release'),
                           o.move(side,drop+.12*UP,R,speed=.08,tol=.006,stage='bowl:release_and_rise'))
        self.phase='bowl_retreat'
        yield from o.move(side,original.T7_CLEAR,stage='bowl:clear_retreat')

    def strategy_report(self):
        result=super().strategy_report()
        clear=bool(self._clearance_frames>0 and not self._unexpected and not self._clearance_subscription_error)
        result['route_revision']=REVISION
        result['clearance']=dict(passed=clear,unexpected_contact_frames=len(self._unexpected),
            allowed_hook_contact_frames=self._allowed_frames,observed_frames=self._clearance_frames,
            contact_counts=self._clearance_contact_counts,unexpected_contacts=self._unexpected,
            instrumentation_error=self._clearance_subscription_error,
            maximum_hook_release_impulse_ns=self._maximum_release_impulse,
            scope='whole episode, all robot links against all cabinet actors; selected r2 / handle bar pull and bounded vertical extraction only')
        result['passed']=bool(result['passed'] and clear and self.phase=='finished')
        return result


def make_oracle(env):
    return DrawerStrategyOracle(env)
