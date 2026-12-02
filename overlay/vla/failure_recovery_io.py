"""CPU-side provenance and strict corrective-suffix extraction for the new mix."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
import uuid

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def evaluate(case, trace):
    if case['task'] in {'T1', 'T2', 'T3', 'T8', 'T10'}:
        from build_failure_catalog_pickplace import evaluate_case
    else:
        from build_failure_catalog_articulated import evaluate_case
    result = evaluate_case(case, trace)
    if type(result.get('passed')) is not bool:
        raise ValueError('Failure gate must return an explicit boolean passed')
    return result


def choose_case(cases, rows, target, source_hashes=None):
    """Rotate source cases and balance T10's two object failure quotas.

    Do not starve a productive source until every less reproducible case has
    succeeded: unseen layouts can legitimately fail to reproduce a given trace.
    """
    counts = {case['id']: sum(bool(r['saved']) and r['case_id'] == case['id'] for r in rows) for case in cases}
    groups = sorted({case.get('object') for case in cases}) if cases[0]['task'] == 'T10' else []
    group_counts = {obj: sum(counts[c['id']] for c in cases if c.get('object') == obj) for obj in groups}
    # A one-example smoke test cannot cover both objects; the full 25 has13+12.
    quota = {obj: target // len(groups) + (i < target % len(groups)) for i, obj in enumerate(groups)} if groups and target >= len(groups) else {}
    eligible = []
    for offset in range(len(cases)):
        case = cases[(len(rows) + offset) % len(cases)]
        # A reviewed collector/expert revision may fix an earlier failed recovery.
        # Keep all attempts, seeds and accepted quotas. Quarantine persistent
        # expert failures in this implementation, resetting on a saved success.
        # A failure to reproduce the source tells us nothing about the expert.
        bad = 0
        for row in rows:
            if row['case_id'] != case['id']:
                continue
            if source_hashes is not None and row.get('source_sha256_collection') != source_hashes:
                continue
            if row['saved']:
                bad = 0
            elif row.get('handoff_reached', False):
                bad += 1
        if bad >= 3:
            continue
        if quota and group_counts[case['object']] >= quota[case['object']]:
            continue
        eligible.append(case)
    if not eligible:
        raise RuntimeError('Remaining source cases/object quotas need diagnosis after recovery failures')
    return min(eligible, key=lambda c: group_counts.get(c.get('object'), 0))


def reconcile_committed_suffixes(raw_root, journal, rows, seed_start):
    """Recover a published suffix if interruption preceded its journal commit."""
    known = {str(Path(row['raw']).resolve()) for row in rows if row.get('saved')}
    orphans = []
    for path in Path(raw_root).glob('episode-*'):
        m = read(path / 'episode.json')
        if m.get('mix_origin') == 'induced_recovery' and str(path.resolve()) not in known:
            h = read(path / 'handoff_state.json')
            orphans.append((h['training_seed'], path, h))
    for seed, path, h in sorted(orphans):
        if seed != seed_start + len(rows):
            raise ValueError('Unjournaled suffix is not the next candidate; manual inspection required')
        validate_raw(path, 'induced_recovery')
        p = read(path / 'failure_recovery_provenance.json')
        case = p['case']
        if sha(case['source_path']) != case['source_sha256']:
            raise ValueError('Orphan source provenance changed')
        entry = {'task': case['task'], 'training_seed': seed, 'case_id': case['id'],
                 'saved': True, 'raw': str(path.resolve()), 'audit': p['full_audit'],
                 'gate': p['gate'], 'prefix_frames': p['expert_handoff_frame'],
                 'frames': read(path / 'episode.json')['frames'],
                 'source_path': case['source_path'], 'source_sha256': case['source_sha256'],
                 'resets_within_episode': 0, 'journal_reconciled_after_interruption': True}
        with Path(journal).open('a') as stream:
            stream.write(json.dumps(entry) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        rows.append(entry)
    return rows


def extract_suffix(audit, raw_root, handoff, case, gate):
    """Publish only verified expert actions, preserving the full audit recording.

    Existing RB-Y1 export infers binary gripper commands from target differences.
    At a cut through a finger slew its first inferred command can be ambiguous.
    At most one second of the initial opening correction may remain audit-only;
    the published suffix must exactly reproduce both recorded binary commands.
    No physical state, control action or success label is fabricated or changed.
    """
    import rby1_format as R
    from replay_success_original import replay

    audit, raw_root = Path(audit), Path(raw_root)
    metadata = read(audit / 'episode.json')
    arrays = dict(np.load(audit / 'trajectory.npz'))
    n, start = metadata['frames'], int(handoff['frame'])
    if not gate['passed'] or handoff['raw_predicate'] or handoff['success_latch_active']:
        raise ValueError('Missing clean failure handoff')
    if not 0 < start < n - 30:
        raise ValueError('Insufficient corrective trajectory')
    if not np.all(arrays['recovery.is_expert'][start:] == 1):
        raise ValueError('Failed policy actions leaked into corrective suffix')
    chosen = None
    for cut in range(start, min(start + 16, n - 30)):
        inferred = R.action16(arrays['action'][cut:], metadata['joint_names'])[:, -2:]
        if np.array_equal(inferred, arrays['action.gripper_command'][cut:]):
            chosen = cut
            break
    if chosen is None:
        raise ValueError('Binary gripper commands cannot be exported exactly')
    snapshots = [json.loads(line) for line in (audit / 'success_state.jsonl').read_text().splitlines()]
    if any(row.get('predicate', False) for row in snapshots[:chosen + 1]):
        raise ValueError('Predicate was true before the corrective suffix start')
    cut, count = chosen, n - chosen
    identifier = uuid.uuid4().hex
    pending = raw_root / ('pending-' + identifier)
    pending.mkdir()
    try:
        for key, values in arrays.items():
            if len(values) != n or not np.isfinite(values).all():
                raise ValueError(f'Invalid full-audit array: {key}')
        subset = {key: values[cut:] for key, values in arrays.items()}
        np.savez_compressed(pending / 'trajectory.npz', **subset)
        for camera in metadata['cameras']:
            (pending / camera).mkdir()
            for local, source in enumerate(range(cut, n)):
                os.link(audit / camera / f'{source:06d}.png', pending / camera / f'{local:06d}.png')
        (pending / 'success_state.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in snapshots[cut:]))
        initial = dict(handoff['correction_initial_states'][str(cut)])
        initial.update(physical_initial_state_source='measured at suffix start; use full audit prefix for dynamic replay',
                       physical_handoff_frame=start, suffix_start_frame=cut)
        write(pending / 'initial_state.json', initial)
        write(pending / 'handoff_state.json', handoff)
        provenance = {
            'case': case, 'gate': gate, 'full_audit': str(audit),
            'full_trajectory_sha256': sha(audit / 'trajectory.npz'),
            'expert_handoff_frame': start, 'training_start_frame': cut,
            'audit_only_initial_correction_frames': cut - start,
            'training_end_exclusive': n, 'resets_within_episode': 0,
            'failed_policy_actions_in_training': 0, 'binary_gripper_commands_exact': True,
        }
        write(pending / 'failure_recovery_provenance.json', provenance)
        metadata.update(episode_id=identifier, frames=count, saved_time_unix=time.time(),
                        mix_origin='induced_recovery', eligible_for_training=True,
                        training_segment='expert_corrective_suffix', failure_recovery=provenance)
        write(pending / 'episode.json', metadata)
        # Re-evaluate the original predicates/latch from every recorded state.
        replay(pending)
        validate_raw(pending, expected_origin='induced_recovery')
        destination = raw_root / ('episode-' + identifier)
        pending.rename(destination)
        return destination
    except BaseException:
        # Incomplete derived data stays outside the exportable episode-* set.
        destination = raw_root.parent / 'suffix_quarantine' / pending.name
        destination.parent.mkdir(exist_ok=True)
        pending.rename(destination)
        raise


def validate_raw(path, expected_origin=None):
    path = Path(path)
    m = read(path / 'episode.json')
    a = dict(np.load(path / 'trajectory.npz'))
    n = m['frames']
    assert n > 1 and m['success_original'] and m['success'] and m['status'] == 'saved'
    assert m['success_label_source'] == 'success_original' and not m.get('is_smoke_test', False)
    if expected_origin:
        assert m['mix_origin'] == expected_origin
    assert all(len(v) == n and np.isfinite(v).all() for v in a.values())
    assert a['action'].shape == a['observation.state'].shape == (n, 18)
    assert np.allclose(np.diff(a['observation.sim_time'][:, 0]), 1 / 15, atol=1e-7)
    assert np.max(np.abs(a['observation.camera_time'] - a['observation.sim_time'])) < 1e-5
    assert bool(a['success_original'][-1, 0])
    for camera in m['cameras']:
        assert len(list((path / camera).glob('*.png'))) == n
    if m.get('mix_origin') == 'induced_recovery':
        import rby1_format as R
        p = read(path / 'failure_recovery_provenance.json')
        assert p['gate']['passed'] and p['failed_policy_actions_in_training'] == 0
        assert p['resets_within_episode'] == 0
        assert np.all(a['recovery.is_expert'] == 1)
        assert np.array_equal(R.action16(a['action'], m['joint_names'])[:, -2:], a['action.gripper_command'])
        audit = Path(p['full_audit'])
        full = dict(np.load(audit / 'trajectory.npz'))
        cut = p['training_start_frame']
        assert sha(audit / 'trajectory.npz') == p['full_trajectory_sha256']
        assert all(np.array_equal(value, full[key][cut:]) for key, value in a.items())
    return {'frames': n, 'origin': m.get('mix_origin'), 'episode': str(path)}
