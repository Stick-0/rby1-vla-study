"""Same-scene oracle recovery for T1/T2/T3/T5/T8/T10.

Generators consume the original Oracle interface. Optional extension attributes:
``max_skill_attempts`` (default 8), ``recovery_options`` dict, ``recovery_counts``
dict and ``event(name, **fields)``. No generator resets the scene, teleports a body,
advances physics, or updates the official success latch. The collector owns those
operations and records every yielded frame, including failed grasp prefixes.

Shared articulated-task API: recover_rim_place(...), documented below.
Exhaustion raises RecoveryUnreachable; callers must preserve the recording.
"""
from __future__ import annotations

import math
import numpy as np

FPS = 15
UP = np.array([0., 0., 1.])


class RecoveryUnreachable(RuntimeError):
    """Recovery cannot safely continue; preserve the entire current attempt."""


def _base():
    # Lazy import permits CPU-only fake-environment checks without Isaac Sim.
    import oracle
    return oracle


def _event(o, name, **fields):
    callback = getattr(o, 'event', None)
    if callable(callback):
        callback(name, **fields)


def _options(o):
    return getattr(o, 'recovery_options', {}) or {}


def _limit(o, explicit=None):
    value = explicit if explicit is not None else getattr(o, 'max_skill_attempts', _options(o).get('max_attempts', 8))
    if not isinstance(value, int) or value < 1:
        raise ValueError('max_skill_attempts must be a positive integer')
    return value


def _attempt(o, skill, attempt):
    if not hasattr(o, 'recovery_counts'):
        o.recovery_counts = {}
    o.recovery_counts[skill] = o.recovery_counts.get(skill, 0) + 1
    _event(o, 'skill_attempt', skill=skill, attempt=attempt,
           total_skill_attempts=o.recovery_counts[skill])


def _quat_matrix(q):
    w, x, y, z = np.asarray(q, dtype=float)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def live_bounds(o, obj):
    """Current center and rotated initial bounding-box envelope (robot frame).

    TaskEnv.object_center()[3] adds the *initial* half-height even after a bottle
    tips. Rotate the initial scene envelope to obtain a usable current top/bottom.
    The envelope is a grasp-planning approximation, not a success predicate.
    """
    center = np.asarray(o.env.object_center(obj)[:3], dtype=float)
    entry = next(row for row in o.env.meta['objects'] if row['name'] == obj)
    half0 = (np.asarray(entry['aabb'][1]) - np.asarray(entry['aabb'][0])) / 2
    key = o.env.success_key(obj)
    _, rotation = o.env.object_pose(key)
    initial_q = o.env.success.initial_bodies[key][0][0][1]
    delta = np.asarray(rotation) @ _quat_matrix(initial_q).T
    half = np.abs(delta) @ half0
    return center, center-half, center+half, delta


def _reachable(o, obj):
    center, lo, hi, rotation = live_bounds(o, obj)
    opts = _options(o)
    # Deliberately broad workspace checks. Actual IK reachability is verified by
    # observed lift and bounded retries, not inferred from this bounding box.
    if (not np.isfinite(center).all() or center[2] < opts.get('min_object_center_z', .64)
            or center[0] < .05 or center[0] > 1.05 or abs(center[1]) > .80):
        _event(o, 'recovery_unreachable', object=obj, position=center.tolist(), reason='object_outside_recovery_workspace')
        raise RecoveryUnreachable(f'{obj}: object outside recovery workspace at {center.tolist()}')
    return center, lo, hi, rotation


def _sync(o, side):
    p, rotation = o.tcp(side)
    o.desired[side] = (np.asarray(p).copy(), np.asarray(rotation).copy())
    o.joint_goal[side] = None


def _rotation(o, side, value):
    if callable(value):
        return np.asarray(value(o))
    return _base().ready_R(o, side) if value is None else np.asarray(value)


def _raw_success(o):
    success = o.env.success
    success.refresh()  # Read live PhysX state; do not advance the success latch.
    return bool(success.context._check_success(success.env).item())


def _object_placed(o, obj):
    from vendor import original_predicates as original
    success = o.env.success
    success.refresh()
    ctx = success.context
    source = ctx.ketchup if obj == 'ketchup' else getattr(ctx, obj)
    return bool(original.check_place_obj1_on_obj2(
        success.env, source, ctx.basket, th_z_axis_cos=0,
        th_xy_dist=.4, th_xyz_vel=.5).item())


def _verified(o, check, seconds=None):
    """Require the actual requested predicate throughout a short settling window."""
    seconds = _options(o).get('verify_seconds', .4) if seconds is None else seconds
    for _ in range(max(1, math.ceil(seconds*FPS))):
        if not bool(check()):
            return False
        yield
    return bool(check())


def _verified_after_settle(o, check, timeout_seconds, prefix=''):
    """Hold the current safe pose while a placement settles, with a finite wait.

    The official predicate remains unchanged. A transient false tick restarts
    the short verification window instead of immediately touching the object
    again. Persistent failure still returns False and triggers a physical retry.
    """
    required = max(1, math.ceil(_options(o).get('verify_seconds', .4)*FPS))
    consecutive = 0
    _event(o, 'goal_settle_wait', timeout_seconds=float(timeout_seconds))
    for _ in range(max(required, math.ceil(timeout_seconds*FPS))):
        consecutive = consecutive+1 if bool(check()) else 0
        if consecutive >= required:
            return True
        o.stage = prefix+'verify_goal'
        yield
    _event(o, 'goal_settle_timeout', timeout_seconds=float(timeout_seconds))
    return False


def _lift_verified(o, side, obj, initial_z, prefix):
    min_lift = float(_options(o).get('min_lift_m', .025))
    positions = []
    for _ in range(max(2, math.ceil(.25*FPS))):
        center = np.asarray(o.env.object_center(obj)[:3])
        tcp = np.asarray(o.tcp(side)[0])
        if center[2]-initial_z < min_lift or np.linalg.norm(center-tcp) > .24:
            _event(o, 'lift_failed', object=obj, side=side,
                   rise_m=float(center[2]-initial_z), tcp_distance_m=float(np.linalg.norm(center-tcp)))
            return False
        positions.append(center)
        o.stage = prefix+'verify_lift'
        yield
    if positions[-1][2] < positions[0][2]-.015:
        _event(o, 'lift_failed', object=obj, side=side, reason='object_falling_after_lift')
        return False
    _event(o, 'lift_verified', object=obj, side=side, rise_m=float(positions[-1][2]-initial_z))
    return True


def _clear_after_miss(o, side, prefix):
    _sync(o, side)
    yield from o.grip(side, False, .7, stage=prefix+'recover_open')
    p, rotation = o.tcp(side)
    yield from o.move(side, np.asarray(p)+.10*UP, rotation, speed=.07, stage=prefix+'recover_up')


def _retreat(o, side, rotation, custom=None):
    if custom is not None:
        yield from custom(o, side, rotation)
    else:
        yield from o.home(side)


def recover_rim_place(o, side, obj, rest_fn, success_fn, *, rim=.085, depth=.012,
                      lift=.12, lift_to=None, clearance=.10, place_dz=.01,
                      R=None, stage_prefix='', retreat_fn=None, max_attempts=None,
                      goal_settle_seconds=0.):
    """Retry one bowl transfer in the current scene until success_fn() is true.

    rest_fn(o) recomputes the desired resting center; R is a matrix or R(o).
    retreat_fn(o, side, R) may replace home(). The return value is True; bounded
    failure raises RecoveryUnreachable. No carry occurs without verified lift.
    """
    base = _base()
    skill = f'{obj}:rim_place'
    if (yield from _verified(o, success_fn)):
        _event(o, 'goal_already_complete', object=obj)
        return True
    for attempt in range(1, _limit(o,max_attempts)+1):
        _attempt(o, skill, attempt)
        center, lo, hi, delta = _reachable(o, obj)
        _sync(o, side)
        rotation = _rotation(o, side, R)
        yield from o.grip(side, False, .5, stage=stage_prefix+'open')
        # Preserve original successful geometry for the initial attempt. Later
        # grasps re-read the physical bowl and adjust only after observed failure.
        lateral = [0., 0., .008, -.008][(attempt-1)%4]
        depth_adjust = [0., .003, 0., .003][(attempt-1)%4]
        if abs(delta[2,2]) < .65:
            _event(o,'recovery_unreachable',object=obj,reason='bowl_tipped_beyond_rim_grasp')
            raise RecoveryUnreachable(f'{obj}: bowl tipped beyond supported rim grasp')
        grasp = np.array([center[0]-rim, center[1]+lateral, hi[2]-depth-depth_adjust])
        yield from o.move(side,grasp+clearance*UP,rotation,stage=stage_prefix+'approach')
        yield from o.move(side,grasp,rotation,speed=.06,tol=.005,settle=1.5,stage=stage_prefix+'pregrasp')
        before_z = float(o.env.object_center(obj)[2])
        yield from o.grip(side,True,1.2,stage=stage_prefix+'grasp')
        target = grasp.copy(); target[2] = grasp[2]+lift if lift_to is None else lift_to
        yield from o.move(side,target,rotation,speed=.08,stage=stage_prefix+'lift')
        if not (yield from _lift_verified(o,side,obj,before_z,stage_prefix)):
            yield from _clear_after_miss(o,side,stage_prefix)
            continue
        rest = np.asarray(rest_fn(o),dtype=float)
        yield from base.place_held(o,side,obj,rest,rotation,clearance=clearance,
                                   place_dz=place_dz,stage_prefix=stage_prefix)
        yield from _retreat(o,side,rotation,retreat_fn)
        verified = (yield from _verified_after_settle(o,success_fn,goal_settle_seconds,stage_prefix)) if goal_settle_seconds > 0 else (yield from _verified(o,success_fn))
        if verified:
            _event(o,'goal_verified',object=obj,skill=skill,attempt=attempt)
            return True
        _event(o,'placement_failed',object=obj,skill=skill,attempt=attempt,
               position=np.asarray(o.env.object_center(obj)[:3]).tolist())
    _event(o,'recovery_exhausted',skill=skill,object=obj)
    raise RecoveryUnreachable(f'{obj}: rim transfer exhausted {_limit(o,max_attempts)} same-scene attempts')


def _top_orientation(o, side, obj, delta, center, basket, initial_attempt):
    base = _base()
    if abs(delta[2,2]) < .65:
        # A tipped can/bottle is grasped across its lying long axis. The rotated
        # height envelope prevents aiming at the old upright top above empty air.
        long_axis = delta[:,2].copy(); long_axis[2]=0
        if np.linalg.norm(long_axis) < 1e-6:
            close = np.array([1.,0.,0.])
        else:
            close = np.cross(UP,long_axis)
    elif obj == 'ketchup':
        _, object_R = o.env.object_pose(o.env.success_key(obj))
        sizes=base.size_of(o,obj)
        close=object_R[:,1] if sizes[1]<sizes[0] else object_R[:,0]
        close=np.r_[close[:2],0.]
    else:
        close=np.array([1.,0.,0.])
    return base.vertical_mount_clear(o,side,close,center,basket,
        base.size_of(o,'basket')[:2].max()/2+.01) if obj=='ketchup' else base.vertical(o,side,close)


def _t3_empty_retreat(o, side, prefix):
    """Physically return an empty hand via clearance, avoiding a stale IK goal."""
    _sync(o,side)
    yield from o.grip(side,False,.7,stage=prefix+'recover_open')
    p,rotation=o.tcp(side)
    home=o.env.home_pose[side][0]
    basket=o.env.object_center('basket')
    height=max(p[2]+.10,home[2]+.10,basket[3]+.15)
    yield from o.move(side,np.r_[p[:2],height],rotation,speed=.07,stage=prefix+'recover_up')
    yield from o.move(side,np.r_[home[:2],height],rotation,speed=.10,stage=prefix+'recover_back')
    yield from o.joint_home(side,speed=.5,stage=prefix+'recover_ready')


def _t3_retry_orientation(o, side, rotation, center, basket, attempt):
    """Try a different feasible top-down yaw after observed approach failure.

    Rank alternative yaws by the existing wrist-camera keep-out geometry instead
    of assuming that a failed narrow-axis grasp can be reached on every layout.
    The live reach and lift checks still reject unsuccessful alternatives,
    rather than repeatedly
    driving the same blocked hand pose into the basket wall.
    """
    if attempt==1:
        return rotation
    candidates=[]
    camera_side=1. if side=='left' else -1.
    for degrees in (45.,-45.,90.,-90.,180.,135.,-135.):
        angle=math.radians(degrees)
        yaw=np.array([[math.cos(angle),-math.sin(angle),0.],
                      [math.sin(angle),math.cos(angle),0.],[0.,0.,1.]])
        candidate=yaw@rotation
        camera=np.asarray(center)[:2]+.089*camera_side*candidate[:2,1]
        clearance=float(np.linalg.norm(camera-np.asarray(basket)[:2]))
        candidates.append((clearance,degrees,candidate))
    candidates.sort(key=lambda row:row[0],reverse=True)
    clearance,degrees,chosen=candidates[(attempt-2)%len(candidates)]
    _event(o,'grasp_yaw_retry',object='ketchup',attempt=attempt,yaw_delta_deg=degrees,
           wrist_camera_distance_to_basket_m=clearance)
    return chosen


def _t3_checked_approach(o, side, obj, grasp, rotation, center, hi, prefix):
    """Clear the bottle before rotating, then verify the live pregrasp state.

    A diagonal READY-to-grasp rotation can knock a nearby bottle over before
    grasping it. Moving above both objects first avoids sweeping the fingers
    through the bottle. Failed reach or displaced objects must be replanned.
    """
    p,actual_R=o.tcp(side)
    basket=o.env.object_center('basket')
    height=max(p[2]+.12,hi[2]+.16,basket[3]+.16)
    yield from o.move(side,np.r_[p[:2],height],actual_R,speed=.08,stage=prefix+'approach_up')
    if o.tcp(side)[0][2]<max(hi[2],basket[3])+.10:
        _event(o,'pregrasp_failed',object=obj,side=side,reason='clearance_height_not_reached')
        return False
    _sync(o,side)
    yield from o.move(side,o.tcp(side)[0],rotation,wspeed=.6,stage=prefix+'approach_turn')
    yield from o.move(side,np.r_[grasp[:2],height],rotation,speed=.08,stage=prefix+'approach')
    yield from o.move(side,grasp,rotation,speed=.05,tol=.005,settle=1.5,stage=prefix+'pregrasp')
    actual,actual_R=o.tcp(side)
    position_error=float(np.linalg.norm(np.asarray(actual)-grasp))
    orientation_error=float(np.arccos(np.clip((np.trace(np.asarray(actual_R).T@rotation)-1)/2,-1,1)))
    live=np.asarray(o.env.object_center(obj)[:3])
    object_shift=float(np.linalg.norm(live-center))
    if position_error>.025 or orientation_error>.35 or object_shift>.025:
        _event(o,'pregrasp_failed',object=obj,side=side,position_error_m=position_error,
               orientation_error_rad=orientation_error,object_displacement_m=object_shift)
        return False
    _event(o,'pregrasp_verified',object=obj,side=side,position_error_m=position_error,
           orientation_error_rad=orientation_error,object_displacement_m=object_shift)
    return True


def _t3_prepare_carry_height(o, side, obj, rotation, prefix):
    """Reach a rim-clearing height vertically before crossing toward the basket.

    A recovered bottle can be held much higher than the original grasp. Keeping
    that height during the cross-body carry can make an otherwise reachable XY
    target unreachable. Use the live oriented bottle envelope, retain the grip,
    and verify the physical result before any horizontal motion.
    """
    _sync(o,side)
    tcp=np.asarray(o.tcp(side)[0]).copy()
    center,lo,_,_=live_bounds(o,obj)
    _,_,basket_hi,_=live_bounds(o,'basket')
    reference_off=center-tcp
    half=float(center[2]-lo[2])
    rim_top=float(basket_hi[2])
    target=tcp.copy()
    # The original vertical-hand geometry puts the lowest gripper-body part
    # 2.26 cm above TCP. Keep that body, as well as the object, above the rim.
    target[2]=max(rim_top+half+.04-reference_off[2],rim_top+.04-.0226)
    if abs(target[2]-tcp[2])>.005:
        _event(o,'carry_height_adjust',object=obj,side=side,
               initial_tcp_z_m=float(tcp[2]),target_tcp_z_m=float(target[2]),
               object_half_height_m=half,basket_rim_z_m=rim_top)
        yield from o.move(side,target,rotation,speed=.06,tol=.008,settle=1.5,
                          stage=prefix+'carry_height')
    actual_tcp=np.asarray(o.tcp(side)[0])
    center,lo,_,_=live_bounds(o,obj)
    _,_,basket_hi,_=live_bounds(o,'basket')
    off=center-actual_tcp
    tcp_error=float(np.linalg.norm(actual_tcp-target))
    held_offset_error=float(np.linalg.norm(off-reference_off))
    bottom_clearance=float(lo[2]-basket_hi[2])
    body_clearance=float(actual_tcp[2]+.0226-basket_hi[2])
    fields=dict(object=obj,side=side,tcp_error_m=tcp_error,
                held_offset_error_m=held_offset_error,
                object_bottom_above_live_rim_m=bottom_clearance,
                gripper_body_above_live_rim_m=body_clearance)
    if (not np.isfinite([tcp_error,held_offset_error,bottom_clearance,body_clearance]).all()
            or tcp_error>.035 or held_offset_error>.05
            or bottom_clearance<.025 or body_clearance<.02):
        _event(o,'carry_height_failed',**fields,reason='no_horizontal_carry_before_height_verified')
        raise RecoveryUnreachable('T3: safe carry height not reached; no horizontal carry or release commanded')
    _event(o,'carry_height_verified',**fields)
    # Re-plan XY from the actual held offset after lowering. The later drift
    # guard still compares against reference_off, bounding cumulative slip.
    return off,reference_off,float(center[2]-lo[2]),float(actual_tcp[2])


def _t3_checked_basket_drop(o, side, obj, basket, rotation, prefix):
    """Verify height and carry arrival before lowering into the basket/releasing."""
    off,reference_off,half,carry_z=yield from _t3_prepare_carry_height(o,side,obj,rotation,prefix)
    basket=np.asarray(o.env.object_center('basket'))
    _,_,basket_hi,_=live_bounds(o,'basket')
    rim_top=float(basket_hi[2])
    centre=np.array([basket[0],basket[1],0.])
    above=centre-np.r_[off[:2],0.]+np.array([0.,0.,carry_z])
    _sync(o,side)
    yield from o.move(side,above,rotation,stage=prefix+'carry')
    actual_tcp=np.asarray(o.tcp(side)[0])
    actual_object,object_lo,_,_=live_bounds(o,obj)
    live_basket=np.asarray(o.env.object_center('basket'))
    _,_,live_basket_hi,_=live_bounds(o,'basket')
    tcp_error=float(np.linalg.norm(actual_tcp-above))
    object_xy_error=float(np.linalg.norm(actual_object[:2]-live_basket[:2]))
    held_offset_error=float(np.linalg.norm((actual_object-actual_tcp)-reference_off))
    above_live_rim=float(actual_object[2]-live_basket[3])
    bottom_clearance=float(object_lo[2]-live_basket_hi[2])
    if (not np.isfinite([tcp_error,object_xy_error,held_offset_error,bottom_clearance]).all()
            or tcp_error>.035 or object_xy_error>.05 or held_offset_error>.05
            or above_live_rim<.025 or bottom_clearance<.025):
        _event(o,'carry_failed',object=obj,tcp_error_m=tcp_error,object_xy_error_m=object_xy_error,
               held_offset_error_m=held_offset_error,object_above_live_rim_m=above_live_rim,
               object_bottom_above_live_rim_m=bottom_clearance,
               reason='no_lower_or_release_before_arrival')
        raise RecoveryUnreachable('T3: carry target not reached; held object was not deliberately released')
    _event(o,'carry_verified',object=obj,tcp_error_m=tcp_error,object_xy_error_m=object_xy_error,
           held_offset_error_m=held_offset_error,object_above_live_rim_m=above_live_rim,
           object_bottom_above_live_rim_m=bottom_clearance)
    inside=above.copy()
    inside[2]=max(basket[2]-(basket[3]-basket[2])+.05+half-off[2],rim_top+.02-.0226)
    yield from o.move(side,inside,rotation,speed=.06,stage=prefix+'place')
    tcp_error=float(np.linalg.norm(np.asarray(o.tcp(side)[0])-inside))
    object_xy_error=float(np.linalg.norm(np.asarray(o.env.object_center(obj))[:2]-np.asarray(o.env.object_center('basket'))[:2]))
    if tcp_error>.035 or object_xy_error>.05:
        _event(o,'placement_failed',object=obj,tcp_error_m=tcp_error,object_xy_error_m=object_xy_error,
               reason='no_release_before_arrival')
        raise RecoveryUnreachable('T3: placement target not reached; no release commanded')
    _event(o,'placement_arrival_verified',object=obj,tcp_error_m=tcp_error,object_xy_error_m=object_xy_error)
    yield from o.grip(side,False,1.,stage=prefix+'release')
    yield from o.move(side,np.r_[inside[:2],rim_top+.12],rotation,speed=.08,stage=prefix+'release_up')


def recover_top_basket(o, side, obj, *, dy=0., stage_prefix='', max_attempts=None):
    base=_base(); skill=f'{obj}:basket_place'
    check=lambda: _object_placed(o,obj)
    if (yield from _verified(o,check)):
        _event(o,'goal_already_complete',object=obj)
        return True
    for attempt in range(1,_limit(o,max_attempts)+1):
        _attempt(o,skill,attempt)
        center,lo,hi,delta=_reachable(o,obj)
        basket=o.env.object_center('basket')
        rotation=_top_orientation(o,side,obj,delta,center,basket,attempt==1)
        if obj=='ketchup':
            rotation=_t3_retry_orientation(o,side,rotation,center,basket,attempt)
        _sync(o,side)
        yield from o.grip(side,False,.5,stage=stage_prefix+'open')
        # Keep fingers above the support while pinching a fallen object.
        depth=.03 if abs(delta[2,2])>=.65 else min(.025,(hi[2]-lo[2])*.5)
        grasp=np.array([center[0],center[1],max(hi[2]-depth,lo[2]+.014)])
        if obj=='ketchup':
            if not (yield from _t3_checked_approach(o,side,obj,grasp,rotation,center,hi,stage_prefix)):
                yield from _t3_empty_retreat(o,side,stage_prefix)
                continue
        else:
            yield from o.move(side,grasp+.10*UP,rotation,stage=stage_prefix+'approach')
            yield from o.move(side,grasp,rotation,speed=.06,tol=.005,settle=1.5,stage=stage_prefix+'pregrasp')
        before_z=float(o.env.object_center(obj)[2])
        yield from o.grip(side,True,1.2,stage=stage_prefix+'grasp')
        lift_z=max(grasp[2]+.10,basket[3]+base.size_of(o,obj)[2]+.06)
        yield from o.move(side,np.array([grasp[0],grasp[1],lift_z]),rotation,speed=.08,stage=stage_prefix+'lift')
        if not (yield from _lift_verified(o,side,obj,before_z,stage_prefix)):
            if obj=='ketchup':
                yield from _t3_empty_retreat(o,side,stage_prefix)
            else:
                yield from _clear_after_miss(o,side,stage_prefix)
            continue
        basket=o.env.object_center('basket')
        if obj=='ketchup':
            yield from _t3_checked_basket_drop(o,side,obj,basket,rotation,stage_prefix)
        else:
            yield from base.basket_drop(o,side,obj,basket,rotation,dy=dy,stage_prefix=stage_prefix)
        yield from base.vertical_retreat(o,side,rotation,stage=stage_prefix+'retreat')
        if (yield from _verified(o,check)):
            _event(o,'goal_verified',object=obj,skill=skill,attempt=attempt)
            return True
        _event(o,'placement_failed',object=obj,skill=skill,attempt=attempt,
               position=np.asarray(o.env.object_center(obj)[:3]).tolist())
    _event(o,'recovery_exhausted',skill=skill,object=obj)
    raise RecoveryUnreachable(f'{obj}: basket transfer exhausted {_limit(o,max_attempts)} same-scene attempts')


def plan_T1(o):
    def rest(current):
        plate=current.env.object_center('plate'); bowl=current.env.object_center('bowl')
        return np.array([plate[0],plate[1],plate[3]+bowl[3]-bowl[2]])
    yield from recover_rim_place(o,'left','bowl',rest,lambda:_raw_success(o),
        R=lambda current:_base().vertical(current,'left',[1.,0.,0.]))


def plan_T2(o):
    # A completed placement may briefly miss T2's 6D speed threshold. The core
    # can re-enter this plan on that one false tick. If COM geometry and both
    # gripper distances already match T2, hold before touching the bowl again.
    # This gate only selects a bounded wait; completion still requires the full
    # unchanged official predicate, including speed/contact and the outer latch.
    bowl_com=np.asarray(o.env.object_com(o.env.success_key('bowl')))
    plate_com=np.asarray(o.env.object_com(o.env.success_key('plate')))
    delta=bowl_com-plate_com
    geometry_ready=(np.linalg.norm(delta[:2])<.08 and .01<delta[2]<.15 and
                    all(np.linalg.norm(np.asarray(o.tcp(side)[0])-bowl_com)>.25
                        for side in ('left','right')))
    if geometry_ready:
        _event(o,'goal_geometry_wait',task='T2',reason='placement_geometry_already_satisfied')
        if (yield from _verified_after_settle(o,lambda:_raw_success(o),4.)):
            _event(o,'goal_already_complete',object='bowl',task='T2')
            return
    def rest(current):
        plate=current.env.object_center('plate'); bowl=current.env.object_center('bowl')
        return np.array([plate[0],plate[1],plate[3]+bowl[3]-bowl[2]])
    yield from recover_rim_place(o,'left','bowl',rest,lambda:_raw_success(o),
        rim=_base().size_of(o,'bowl')[0]/2-.006,depth=.003,
        goal_settle_seconds=4.)


def plan_T3(o):
    yield from recover_top_basket(o,'left','ketchup')


def plan_T8(o):
    def rest(current):
        back=current.env.object_center('back_bowl'); mid=current.env.object_center('middle_bowl')
        return np.array([back[0],back[1],back[3]+.5*(mid[3]-mid[2])])
    yield from recover_rim_place(o,'left','middle_bowl',rest,lambda:_raw_success(o),
        rim=_base().size_of(o,'middle_bowl')[0]/2-.006,place_dz=.015,
        R=lambda current:_base().vertical(current,'left',[1.,0.,0.]))


def plan_T10(o):
    # Recheck both completed subgoals after each full pass: moving the basket or
    # the second can can disturb the first. Already-complete objects are skipped.
    for cycle in range(1,_limit(o)+1):
        for side,obj,dy in [('left','alphabet_soup',.035),('right','tomato_sauce',-.035)]:
            yield from recover_top_basket(o,side,obj,dy=dy,stage_prefix=f'{obj}:')
        if (yield from _verified(o,lambda:_raw_success(o))):
            _event(o,'compound_goal_verified',task='T10',cycle=cycle)
            return
        _event(o,'compound_goal_disturbed',task='T10',cycle=cycle)
    raise RecoveryUnreachable('T10: subgoals repeatedly disturbed after placement')


def plan_T5(o):
    """Keep the successful initial plan, then resume pushing the *current* door."""
    base=_base(); side='right'; skill='microwave:open'
    if (yield from _verified(o,lambda:_raw_success(o))):
        _event(o,'goal_already_complete',object='microwave')
        return
    initial_angle=base.door_angle(o)
    if abs(initial_angle)<=.04:
        hinge,handle,_=o.env.microwave_geometry()
        lo,hi=o.env.link_box('Microwave089_door')
        edge=np.array([hi[0]-.005,lo[1]])
        u=edge-hinge[:2]; radius=np.linalg.norm(u)-.03; u=u/np.linalg.norm(u)
        normal=np.array([-u[1],u[0]]); normal=normal if normal[0]>0 else -normal
        z=hi[2]-.006
        o._microwave_recovery_geometry={
            'hinge':np.asarray(hinge).copy(),'u':u.copy(),'normal':normal.copy(),
            'radius':float(radius),'z':float(z)}
        _event(o,'door_geometry_cached',object='microwave',angle_rad=initial_angle)
    else:
        geometry=getattr(o,'_microwave_recovery_geometry',None)
        if geometry is None:
            raise RecoveryUnreachable('T5 partial door has no cached closed geometry; preserve the scene for diagnosis')
        hinge,u,normal,radius,z=(geometry[key] for key in ('hinge','u','normal','radius','z'))
        _event(o,'door_geometry_reused',object='microwave',angle_rad=initial_angle)
    def post(angle,offset):
        return np.r_[hinge[:2]+base.rot_about(UP,-angle)[:2,:2]@(radius*u+offset*normal),z]
    for attempt in range(1,_limit(o)+1):
        _attempt(o,skill,attempt)
        if attempt==1 and abs(initial_angle)<=.04:
            yield from base.plan_T5(o)
        else:
            _sync(o,side)
            current=base.door_angle(o)
            _event(o,'door_resume',object='microwave',angle_rad=current)
            if current<.08:
                # Near-closed door: re-grasp the live handle using the original
                # pull plan; geometry is still within its original local basin.
                yield from base.plan_T5(o)
            else:
                rotation=base.vertical(o,side,[0.,1.,0.])
                p=o.tcp(side)[0]
                yield from o.move(side,np.r_[p[:2],max(p[2],z+.12)],speed=.08,stage='microwave:recover_up')
                yield from o.grip(side,True,.6,stage='microwave:push_close')
                yield from o.move(side,o.desired[side][0],rotation,wspeed=.6,stage='microwave:push_turn')
                current=base.door_angle(o)
                yield from o.move(side,post(current,.026)+.12*UP,rotation,stage='microwave:push_approach')
                yield from o.move(side,post(current,.026),rotation,speed=.06,tol=.006,stage='microwave:push_insert')
                target=min(math.radians(88),max(math.radians(82),current+.10))
                # Never reverse the door arc when it is already farther open.
                if target>current:
                    for angle in np.linspace(current,target,7)[1:]:
                        yield from o.move(side,post(angle,.016),rotation,speed=.06,settle=.1,stage='microwave:push')
                yield from o.wait(.4)
                yield from o.move(side,o.desired[side][0]+.12*UP,rotation,speed=.08,stage='microwave:push_up')
                yield from o.home(side)
        if (yield from _verified(o,lambda:_raw_success(o))):
            _event(o,'goal_verified',object='microwave',skill=skill,attempt=attempt)
            return
        _event(o,'door_open_failed',object='microwave',angle_rad=base.door_angle(o),attempt=attempt)
    raise RecoveryUnreachable('T5: microwave opening exhausted same-scene attempts')


PLANS={'T1':plan_T1,'T2':plan_T2,'T3':plan_T3,'T5':plan_T5,'T8':plan_T8,'T10':plan_T10}
