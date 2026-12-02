"""CPU-only, evidence-derived failure prefixes for T4/T5/T6/T7/T9.

Evaluation seeds identify audit sources ONLY. Replay their actions in fresh,
disjoint training layouts; never restore evaluation state. actions[:N] ends at
trace[N] because evaluation traces are pre-action observations. Only a passing
live failure gate authorizes the corrective suffix as recovery training data.
The failed prefix is audit-only, not a BC target. This module never simulates.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

RUNS = Path('/home/jm/robot_sim/vla/runs')
RUN50 = RUNS / 'eval_smolvla_t1_t10'
RUN10 = RUNS / 'eval_smolvla_action10_n25_20261127'
DRAWER = 'StorageFurniture136_Drawer001_joint'
BOTTOM = 'StorageFurniture136_Drawer003_joint'
T4_LIMIT = .11481428146362305
T7_LIMIT = .06888856887817382
T5_LIMIT = .942479953237421
T9_LIMIT = .0011481428146362304


def evaluate_case(case: dict, trace: list[dict]) -> dict:
    """Apply identical numeric/event gates to source evidence and live replay.

    Rows must be full initial-to-current history from one physical episode.
    No predicate update, state mutation, RNG, or simulator dependency. Bounds
    are inclusive; None is unbounded. Pass is a failure-state gate, NOT success.
    The collector separately rejects any prior official success, catastrophic
    state, reset, or self-contact, and requires final unchanged official success.
    """
    if len(trace) < 2:
        return {'passed': False, 'metrics': {}, 'reasons': ['need initial and post-action state']}
    side = case.get('side', 'left')
    tcp = np.asarray([r['tcp_' + side] for r in trace], dtype=float)
    opening = np.asarray([r['open_' + side] for r in trace], dtype=float)
    m = {'gripper_final': float(opening[-1]), 'gripper_min': float(opening.min()),
         'frames_applied': len(trace) - 1}
    if case.get('joint'):
        q = np.asarray([r[case['joint']] for r in trace], dtype=float)
        closing = case.get('joint_direction') == 'close'
        peak = int(q.argmin() if closing else q.argmax())
        m.update(joint_initial=float(q[0]), joint_final=float(q[-1]),
                 joint_min=float(q.min()), joint_max=float(q.max()),
                 joint_progress=float(q[0]-q.min() if closing else q.max()-q[0]),
                 joint_regression=float(q[-1]-q.min() if closing else q.max()-q[-1]),
                 joint_last30_range=float(np.ptp(q[-30:])),
                 tcp_retreat_from_joint_peak=float(np.linalg.norm(tcp[-1]-tcp[peak])))
    obj = case.get('object')
    if obj:
        p = np.asarray([r[obj] for r in trace], dtype=float)
        dist = np.linalg.norm(tcp-p, axis=1)
        rise = p[:, 2] - p[0, 2]
        close = np.flatnonzero((opening < .5) & (dist < .10))
        # A close command near the object followed by actual TCP ascent is an
        # attempted pickup, unlike an ordinary incomplete pregrasp approach.
        lift_after_close = max((tcp[-1, 2]-tcp[i, 2] for i in close), default=0.)
        m.update(object_rise_max=float(rise.max()), object_rise_final=float(rise[-1]),
                 object_drop_from_peak=float(p[:, 2].max()-p[-1, 2]),
                 object_xy_shift=float(np.linalg.norm(p[-1, :2]-p[0, :2])),
                 tcp_object_final=float(dist[-1]), tcp_object_min=float(dist.min()),
                 tcp_lift_after_close=float(lift_after_close),
                 closed_near_object_frames=int(len(close)),
                 object_final_z=float(p[-1, 2]), object_min_z=float(p[:, 2].min()))
        goal = case.get('goal_object')
        if goal:
            m['object_goal_xy'] = float(np.linalg.norm(p[-1, :2]-np.asarray(trace[-1][goal])[:2]))
    reasons = []
    for metric, (lo, hi) in case['gate'].items():
        value = m.get(metric)
        if value is None or not np.isfinite(value):
            reasons.append(f'{metric}: missing or nonfinite')
        elif (lo is not None and value < lo) or (hi is not None and value > hi):
            reasons.append(f'{metric}={value:.8g} outside [{lo}, {hi}]')
    return {'passed': not reasons, 'metrics': m, 'reasons': reasons}


def _definitions():
    stable = {'joint_last30_range': [0., .001], 'tcp_retreat_from_joint_peak': [.10, None]}
    missed = {'object_rise_max': [0., .025], 'tcp_object_final': [.14, None],
              'gripper_final': [0., .5], 'closed_near_object_frames': [1, None],
              'tcp_lift_after_close': [.08, None], 'object_min_z': [.68, None]}
    lost = {'object_rise_max': [.08, None], 'object_drop_from_peak': [.06, None],
            'object_rise_final': [-.02, .025], 'tcp_object_final': [.14, None],
            'gripper_final': [0., .5], 'object_min_z': [.68, None],
            'closed_near_object_frames': [1, None]}
    # N is chosen after observed failure, before the unnecessary later actions.
    return [
        ('T4_short_margin', 'T4', RUN10, 100000, 240, 'fixture_shortfall', DRAWER, None, 'left',
         {**stable, 'joint_progress': [.025, None], 'joint_final': [.025, T4_LIMIT-.0005], 'gripper_final': [.8, None]},
         'Released and retreated after a real pull; 30-frame opening plateau remains below threshold.'),
        ('T4_release_regression', 'T4', RUN10, 100018, 225, 'fixture_regression', DRAWER, None, 'left',
         {**stable, 'joint_max': [T4_LIMIT+.003, None], 'joint_regression': [.005, None], 'joint_final': [0., T4_LIMIT-.001], 'gripper_final': [.8, None]},
         'Opening crossed the joint threshold then lost margin during release/retreat; this alone never proves whole-predicate success.'),
        ('T5_partial_open_stall', 'T5', RUN10, 100017, 400, 'fixture_shortfall', 'microjoint', None, 'right',
         {'joint_progress': [.45, None], 'joint_final': [.45, T5_LIMIT-.01], 'joint_last30_range': [0., .005], 'tcp_retreat_from_joint_peak': [.12, None]},
         'Door remains partially open after the hand leaves its manipulation pose; not an unfinished approach.'),
        ('T5_lost_opening', 'T5', RUN10, 100001, 200, 'fixture_regression', 'microjoint', None, 'right',
         {'joint_max': [.12, None], 'joint_regression': [.04, None], 'joint_final': [0., .10], 'joint_last30_range': [0., .005], 'tcp_retreat_from_joint_peak': [.12, None], 'gripper_final': [.8, None]},
         'Initial opening is lost after opening the fingers; stop before subsequent repeated door contacts.'),
        ('T6_release_regression_a', 'T6', RUN10, 100017, 210, 'fixture_regression', 'knob_center_joint', None, 'left',
         {**stable, 'joint_max': [.5, None], 'joint_regression': [.25, None], 'joint_final': [0., .25], 'gripper_final': [.8, None]},
         'Knob rotated past the .35rad on boundary then returned below it before withdrawal completed.'),
        ('T6_release_regression_b', 'T6', RUN10, 100011, 240, 'fixture_regression', 'knob_center_joint', None, 'left',
         {**stable, 'joint_max': [.5, None], 'joint_regression': [.25, None], 'joint_final': [0., .25], 'gripper_final': [.8, None]},
         'Second action10 regression example; baseline action50 has only one failed seed100001, so do not claim broad T6 failure diversity.'),
        ('T7_empty_lift_a', 'T7', RUN50, 100000, 400, 'missed_grasp', DRAWER, 'bowl', 'left', missed,
         'Near-object finger closure and TCP ascent occur, while bowl never rises 2.5cm and separates from the closed hand.'),
        ('T7_empty_lift_b', 'T7', RUN50, 100001, 385, 'missed_grasp', DRAWER, 'bowl', 'left', missed,
         'A second genuine bowl pickup attempt fails after the drawer phase; cut before repeated transport/place motions.'),
        ('T7_slip_during_carry', 'T7', RUN50, 100010, 450, 'lost_grasp', DRAWER, 'bowl', 'left', lost,
         'Bowl first rises >8cm then falls back to the table while fingers remain closed; object remains recoverable.'),
        ('T9_empty_lift', 'T9', RUN10, 100002, 120, 'missed_grasp', BOTTOM, 'bowl', 'left', missed,
         'Failed bowl pickup is detectable before empty-drawer closure; avoid the later high-force closing tail.'),
        ('T9_slip_a', 'T9', RUN10, 100005, 120, 'lost_grasp', BOTTOM, 'bowl', 'left', lost,
         'Bowl rises about9.6cm then drops while fingers stay closed; handover after settling on the table.'),
        ('T9_slip_b', 'T9', RUN10, 100012, 150, 'lost_grasp', BOTTOM, 'bowl', 'left', lost,
         'Independent bowl slip after about9.3cm lift; stop before the policy tries to close the empty drawer.'),
    ]


def build_cases() -> list[dict]:
    """Read immutable actual inference files; verify every chosen source gate."""
    cases = []
    for cid, task, run, seed, n, kind, joint, obj, side, gate, event in _definitions():
        path = run / task / f'episode_seed{seed}.npz'
        with np.load(path, allow_pickle=False) as z:
            trace = [json.loads(str(v)) for v in z['trace']]
            if bool(z['success']) or not 0 < n < len(trace) or len(z['actions']) < n:
                raise ValueError(f'{cid}: not a failed source with a recorded post-prefix state')
            case = {'id': cid, 'task': task, 'source_path': str(path),
                    'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'source_seed': seed, 'source_n_action_steps': 10 if run == RUN10 else 50,
                    'kind': kind, 'joint': joint, 'object': obj, 'side': side,
                    'prefix_frames': n, 'gate': gate, 'failure_event': event,
                    'gate_formula': ' AND '.join(f'{lo} <= {key} <= {hi}' for key, (lo, hi) in gate.items()),
                    'required_outer_checks': ['no_prior_official_success', 'no_scene_reset_or_teleport',
                                              'recoverable_workspace', 'live_gate_passes_after_prefix'],
                    'bc_prefix_policy': 'audit_only; export corrective suffix starting at trace[N]'}
            result = evaluate_case(case, trace[:n+1])
            if not result['passed']:
                raise ValueError(f'{cid}: source gate failed: {result["reasons"]}')
            evidence = {**result['metrics'], 'source_episode_success': False,
                        'trace_numeric_precision': 'object/joint rounded to1e-4; TCP full precision',
                        'prefix_seconds': n/15., 'gate_passed_on_source': True}
            if 'diagnostics' in z:
                # Exact state is supporting evidence; evaluate_case intentionally
                # uses the same trace schema the live collector will supply.
                d = json.loads(str(z['diagnostics'][n]))
                evidence['raw_predicate_at_cut'] = d['raw_predicate']
                evidence['ever_success_at_cut'] = d['ever_success']
                if d['raw_predicate'] or d['ever_success']:
                    raise ValueError(f'{cid}: chosen cut is not a pre-success failure')
                if joint:
                    for art in d['snapshot']['articulations'].values():
                        data = art['data']
                        if joint in data['joint_names']:
                            evidence['joint_final_full_precision'] = data['joint_pos'][0][data['joint_names'].index(joint)]
                evidence['gripper_contact_force_N_at_cut'] = {
                    s: float(np.linalg.norm(d['snapshot']['sensors'][s+'_gripper_contact']['_data']['net_forces_w']))
                    for s in ('left', 'right')}
            case['source_metrics'] = evidence
            cases.append(case)
    return cases


if __name__ == '__main__':
    print(json.dumps(build_cases(), ensure_ascii=False, indent=2))
