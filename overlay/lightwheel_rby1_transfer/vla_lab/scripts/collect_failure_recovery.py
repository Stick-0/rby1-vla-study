"""Replay logged failure actions on new layouts, then record expert correction.

The failed-action prefix is audit-only. A demonstration is admitted only when
the measured failure gate passes, the unchanged official task succeeds, and the
exportable suffix contains exclusively corrective expert commands. This is a
new experiment; the cancelled natural-retry collection is never resumed.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
import project_paths as paths

VLA = paths.ROOT.parent / 'vla'
sys.path.insert(0, str(VLA))
from failure_recovery_io import read, write, sha, evaluate, extract_suffix, validate_raw, reconcile_committed_suffixes, choose_case
from failure_replay_window import source_window

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--task', required=True, choices=[f'T{i}' for i in range(1, 11)])
p.add_argument('--catalog', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--target-recovery', type=int, default=25)
p.add_argument('--max-candidates', type=int, default=125)
p.add_argument('--seed-start', type=int, default=2000)
p.add_argument('--max-seconds', type=float, default=180.)
p.add_argument('--max-skill-attempts', type=int, default=4)
p.add_argument('--min-free-gib', type=float, default=30.)
a = p.parse_args()
assert 1 <= a.target_recovery <= 25 and 0 <= a.seed_start < a.seed_start + a.max_candidates < 10000
output = a.output.expanduser().resolve()
raw = output.with_name(output.name + '_raw')
raw.mkdir(parents=True, exist_ok=True)
lock = (raw / '.collection.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
task_root = raw.parent
journal = task_root / 'failure_recovery_attempts.jsonl'
rows = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
if list(raw.glob('pending-*')):
    p.error('Pending suffix exists; inspect before resuming')
audit_root = task_root / 'failure_audit_raw'
archive_root = task_root / 'failure_audit_incomplete'
audit_root.mkdir(exist_ok=True)
if list(audit_root.glob('pending-*')):
    p.error('Pending audit recording exists; inspect before resuming')
catalog = read(a.catalog)
cases = [row for row in catalog['cases'] if row['task'] == a.task]
assert cases and len({r['id'] for r in cases}) == len(cases)
for case in cases:
    assert sha(case['source_path']) == case['source_sha256'], case['id']
baseline = [x for x in raw.glob('episode-*') if read(x / 'episode.json').get('mix_origin') == 'baseline']
accepted = [x for x in raw.glob('episode-*') if read(x / 'episode.json').get('mix_origin') == 'induced_recovery']
rows = reconcile_committed_suffixes(raw, journal, rows, a.seed_start)
assert len(baseline) == 25, f'Expected exactly 25 preserved baseline samples, got {len(baseline)}'
assert len(accepted) == sum(bool(row['saved']) for row in rows)
assert len(accepted) <= a.target_recovery
assert [r['training_seed'] for r in rows] == list(range(a.seed_start, a.seed_start + len(rows)))
assert not ({read(x / 'initial_state.json')['layout']['seed'] for x in baseline} &
            set(range(a.seed_start, a.seed_start + a.max_candidates)))

paths.prepare_assets()
import pinocchio  # noqa: F401; must precede Isaac Sim.
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'width': 1440, 'height': 900, 'renderer': 'RayTracedLighting'})
import numpy as np
import sim_env
import rby1_format as R
from oracle_recovery import RecoveryOracle
from recovery_recorder import RecoveryRecorder

env = sim_env.TaskEnv(app, a.task, joint_speed=.8)
arm_idx, fingers = R._idx(env.names)
sources = [Path(__file__), VLA / 'failure_recovery_io.py', VLA / 'failure_replay_window.py', VLA / 'build_failure_catalog_pickplace.py',
           VLA / 'build_failure_catalog_articulated.py']
sources += [Path(__file__).with_name(name) for name in (
    'oracle_recovery.py', 'oracle_recovery_pickplace.py', 'oracle_recovery_articulated.py',
    'oracle.py', 'recovery_recorder.py', 'sim_env.py')]
source_hashes = {str(path): sha(path) for path in sources}
metadata = env.recorder_metadata(extra={
    'mix_origin': 'failure_reproduction_audit', 'eligible_for_training': False,
    'collection_protocol': 'logged_actions_on_new_training_layout_then_expert_v1',
    'source_sha256': source_hashes, 'catalog_sha256': sha(a.catalog),
    'failed_actions_training_policy': 'audit_only; never exported in mixed training data',
    'reset_within_episode': False,
})
rec = RecoveryRecorder(audit_root, metadata, archive_root)
allowed_contacts = {('ee_finger_l1', 'ee_finger_l2'), ('ee_finger_r1', 'ee_finger_r2')}
contacts = {}
started = time.monotonic()
oracle = None
stop_requested = False
current_audit = None


def interrupted(signum, _frame):
    global stop_requested
    stop_requested = True
    raise KeyboardInterrupt(f'signal {signum}')


signal.signal(signal.SIGINT, interrupted)
signal.signal(signal.SIGTERM, interrupted)


def progress(status, **kwargs):
    write(task_root / 'progress.json', {
        'status': status, 'task': a.task, 'pid': os.getpid(), 'updated_unix': time.time(),
        'baseline': 25, 'recovery_saved': sum(row['saved'] for row in rows),
        'recovery_target': a.target_recovery, 'candidates': len(rows), **kwargs,
    })


def guard():
    if shutil.disk_usage(task_root).free < a.min_free_gib * 1024**3:
        raise OSError('Global disk guard: insufficient space')


def trace_row():
    q = env.get_q()
    env.fk(q)
    row = {'tcp_left': env.tcp('left')[0].tolist(), 'tcp_right': env.tcp('right')[0].tolist(),
           'open_right': float(R.opening(q, fingers, 'right')),
           'open_left': float(R.opening(q, fingers, 'left'))}
    for item in env.meta['objects']:
        row[item['name']] = env.object_center(item['name'])[:3].tolist()
    for key in env.success.arts:
        row.update({name: float(value) for name, value in env.fixture_joints(key).items()})
    return row


def closed_microwave_geometry():
    if a.task != 'T5':
        return None
    hinge, _, _ = env.microwave_geometry()
    lo, hi = env.link_box('Microwave089_door')
    edge = np.array([hi[0] - .005, lo[1]])
    u = edge - hinge[:2]
    radius = np.linalg.norm(u) - .03
    u /= np.linalg.norm(u)
    normal = np.array([-u[1], u[0]])
    if normal[0] < 0:
        normal = -normal
    return {'hinge': np.asarray(hinge).copy(), 'u': u, 'normal': normal,
            'radius': float(radius), 'z': float(hi[2] - .006)}


def prewarm_fixture_geometry():
    # sim_env converts the first USD mesh sample with the authored body pose.
    # Cache it before a policy can displace the body, avoiding double motion.
    if a.task in {'T4', 'T7'}:
        env.handle_point('Drawer001')
        env.link_box('Drawer001')
    elif a.task == 'T9':
        env.handle_point('Drawer003')
        env.link_box('Drawer003')
    elif a.task == 'T6':
        env.knob_center()
    return closed_microwave_geometry()


def record_apply(action, expert, command=None):
    q = env.get_q()
    ee = env.fk(q)
    images, camera_times = env.capture()
    rec.append({
        'success_original': np.array([env.success.success_original], dtype=np.int64),
        'observation.state': q.astype(np.float32),
        'observation.velocity': np.asarray(env.robot.get_joint_velocities(), dtype=np.float32),
        'action': np.asarray(action, dtype=np.float32), 'observation.ee_pose': ee,
        'teleop.command': np.zeros(8, dtype=np.float32) if command is None else command,
        'observation.sim_time': np.array([env.time], dtype=np.float64),
        'observation.camera_time': camera_times,
        'recovery.is_expert': np.array([expert], dtype=np.int64),
        'action.gripper_command': np.array([env.grip_open['right'], env.grip_open['left']], dtype=np.float32),
    }, images, env.success.snapshot())
    env.apply(action)
    for pair, impulse in env.self_contact.items():
        if pair not in allowed_contacts:
            key = '|'.join(pair)
            event = contacts.setdefault(key, {'frames': 0, 'max_impulse': 0.})
            event['frames'] += 1
            event['max_impulse'] = max(event['max_impulse'], float(impulse))
    if contacts:
        raise ValueError('Self-contact quality gate failed; trajectory archived')
    if rec.count % 150 == 0:
        guard()
        progress('collecting', training_seed=env.seed, frames=rec.count,
                 stage=getattr(oracle, 'stage', 'failure_replay'))
    if rec.count % 300 == 0:
        rec.checkpoint()


def collect(case, seed):
    global oracle, current_audit
    current_audit = None
    guard()
    assert {str(path): sha(path) for path in sources} == source_hashes
    assert sha(case['source_path']) == case['source_sha256']
    env.reset(seed)
    geometry = prewarm_fixture_geometry()
    rec.start(env.initial_state())
    write(rec.path / 'failure_case.json', case)
    contacts.clear()
    oracle = None
    history = [trace_row()]
    recorded = np.load(case['source_path'])
    window = source_window(case, recorded)
    actions = recorded['actions'][:window['maximum_frame']]
    assert len(actions) == window['maximum_frame'] and actions.shape[1:] == (16,)
    assert np.isfinite(actions).all()
    gate = None
    selected = None
    # State M follows exactly M actions. Update the evaluator once per state;
    # the chosen state's update is reused by the first corrective expert tick.
    for frame in range(len(actions) + 1):
        env.success.update()
        latch = bool(env.success.context._success_flag.item()) or bool(env.success.context._success_cache.item())
        if env.success.raw_predicate or env.success.success_original or latch:
            raise ValueError('Failure replay reached task success; not a recovery example')
        if frame in window['eligible_states']:
            gate = evaluate(case, history)
            if gate['passed']:
                selected = frame
                break
        if frame == len(actions):
            break
        action = actions[frame]
        env.target[arm_idx] = action[:14]
        env.grip_open['right'], env.grip_open['left'] = bool(action[14] > .5), bool(action[15] > .5)
        env.finger_step()
        record_apply(env.target.copy(), expert=False)
        history.append(trace_row())
    if gate is None:
        gate = evaluate(case, history)
    write(rec.path / 'reproduction_gate.json', gate)
    (rec.path / 'reproduction_trace.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in history))
    if selected is None or not gate['passed'] or env.success.raw_predicate or env.success.success_original or latch:
        raise ValueError('Measured failure reproduction gate did not pass, or success latch is active')
    replay_window = {key: value for key, value in window.items() if key != 'eligible_states'}
    replay_window.update(selected_frame=selected, **window['eligible_states'][selected])
    handoff = {'frame': rec.count, 'raw_predicate': bool(env.success.raw_predicate),
               'success_latch_active': latch, 'initial_state': env.initial_state(),
               'training_seed': seed, 'case_id': case['id'], 'gate': gate,
               'correction_initial_states': {}, 'replay_window': replay_window,
               'fixture_geometry_cached_before_replay': True}
    write(rec.path / 'handoff_state.json', handoff)
    # The expert begins from measured joints and current target/gripper commands.
    oracle = RecoveryOracle(env, a.max_skill_attempts, rec.event)
    if geometry is not None:
        oracle._microwave_recovery_geometry = geometry
    oracle.frame_index = rec.count
    oracle.event('failure_handoff', case_id=case['id'], measured_failure=gate, training_seed=seed)
    first = True
    while True:
        if not first:
            env.success.update()
        first = False
        oracle.frame_index = rec.count
        if rec.count - handoff['frame'] < 16:
            handoff['correction_initial_states'][str(rec.count)] = env.initial_state()
        complete = bool(env.success.success_original and env.success.raw_predicate)
        q = env.get_q()
        env.fk(q)
        goals = {'left': None, 'right': None} if complete else oracle.step()
        action = env.action(q, goals)
        record_apply(action, expert=True, command=oracle.command_vector())
        if complete:
            env.success.refresh()
            final = bool(env.success.context._check_success(env.success.env).item())
            if final:
                break
        if rec.count - handoff['frame'] >= a.max_seconds * sim_env.FPS:
            raise ValueError('Expert recovery watchdog exhausted')
    write(rec.path / 'handoff_state.json', handoff)
    write(rec.path / 'recovery_summary.json', {
        'training_seed': seed, 'case': case, 'gate': gate,
        'handoff_frame': handoff['frame'], 'expert_frames': rec.count - handoff['frame'],
        'recovery_counts': oracle.recovery_counts, 'self_contacts': contacts,
        'final_raw_predicate': True, 'resets_within_episode': 0,
    })
    audit = rec.save(success_original=True)
    current_audit = audit
    suffix = extract_suffix(audit, raw, handoff, case, gate)
    return audit, suffix, handoff, gate


exit_code = 0
try:
    for path in accepted:
        validate_raw(path, 'induced_recovery')
    while len(rows) < a.max_candidates and sum(row['saved'] for row in rows) < a.target_recovery:
        seed = a.seed_start + len(rows)
        case = choose_case(cases, rows, a.target_recovery, source_hashes)
        t0 = time.monotonic()
        progress('collecting', training_seed=seed, case_id=case['id'])
        entry = {'task': a.task, 'training_seed': seed, 'case_id': case['id'], 'saved': False,
                 'source_path': case['source_path'], 'source_sha256': case['source_sha256']}
        oracle = None
        try:
            audit, suffix, handoff, gate = collect(case, seed)
            entry.update(saved=True, audit=str(audit), raw=str(suffix), gate=gate,
                         prefix_frames=handoff['frame'], frames=read(suffix / 'episode.json')['frames'])
        except BaseException as error:
            traceback.print_exc()
            entry.update(error=repr(error), handoff_reached=oracle is not None,
                         failure_stage=getattr(oracle, 'stage', 'failure_replay'))
            if current_audit is not None:
                entry['audit'] = str(current_audit)
            if rec.active:
                entry['archive'] = str(rec.archive(repr(error)))
            if isinstance(error, (KeyboardInterrupt, OSError, AssertionError)):
                stop_requested = True
        entry.update(wall_seconds=round(time.monotonic() - t0, 3), self_contacts=dict(contacts),
                     source_sha256_collection=source_hashes, resets_within_episode=0)
        with journal.open('a') as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        rows.append(entry)
        print(f"{a.task} seed={seed} case={case['id']} saved={entry['saved']} "
              f"recovery={sum(row['saved'] for row in rows)}/{a.target_recovery}", flush=True)
        if stop_requested:
            raise RuntimeError('Collection interrupted or global integrity guard failed')
    if sum(row['saved'] for row in rows) != a.target_recovery:
        raise RuntimeError('Candidate limit reached before recovery quota; diagnosis required')
except BaseException as error:
    exit_code = 1
    progress('needs_diagnosis', error=repr(error))
    traceback.print_exc()
finally:
    rec.close()
    summary = {'task': a.task, 'baseline': 25, 'recovery_saved': sum(row['saved'] for row in rows),
               'target': a.target_recovery, 'candidates': len(rows),
               'status': 'complete' if exit_code == 0 else 'needs_diagnosis',
               'catalog_sha256': sha(a.catalog), 'source_sha256': source_hashes,
               'wall_seconds': time.monotonic() - started}
    write(task_root / 'collection_summary.json', summary)
    progress(summary['status'])
    print('SUMMARY', json.dumps(summary), flush=True)
    if exit_code:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)
    app.close()
