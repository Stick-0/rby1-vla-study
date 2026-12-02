"""Bounded source-validated handoff times, without weakening failure gates."""
import json

from failure_recovery_io import evaluate


def source_window(case, recording, margin=45):
    """Eligible states M after exactly M logged actions, within N..N+margin.

    Raw-success diagnostic absence in the old action50 logs remains explicit.
    The collector independently requires an entirely pre-success live prefix.
    """
    trace = [json.loads(str(x)) for x in recording['trace']]
    start = int(case['prefix_frames'])
    end = min(start + margin, len(trace) - 1, len(recording['actions']))
    if not 0 < start <= end:
        raise ValueError('Invalid observed replay window')
    diagnostics = [json.loads(str(x)) for x in recording['diagnostics']] if 'diagnostics' in recording else None
    prior_success = False
    states = {}
    for frame in range(end + 1):
        if diagnostics is not None:
            d = diagnostics[frame]
            if d.get('capture_errors') or d['control_step'] != frame + 1:
                raise ValueError('Source diagnostics are missing or misaligned')
            prior_success |= bool(d['raw_predicate'] or d['success_original'] or d['ever_success'])
            prior_success |= any(bool(x) for key in ('_success_flag', '_success_cache') for x in d['latch'][key])
            trace[frame]['raw_predicate'] = bool(d['raw_predicate'])
            trace[frame]['success_original'] = bool(d['success_original'])
        if frame >= start and not prior_success:
            result = evaluate(case, trace[:frame + 1])
            if result['passed']:
                states[frame] = {'source_gate': result, 'source_raw_diagnostics_available': diagnostics is not None,
                                 'source_has_no_prior_success': True if diagnostics is not None else None}
    if start not in states:
        raise ValueError('Original catalog cut fails its unchanged source gate or prior-success check')
    return {'catalog_frame': start, 'maximum_frame': max(states), 'requested_bound_frame': end, 'eligible_states': states,
            'source_raw_diagnostics_available': diagnostics is not None}
