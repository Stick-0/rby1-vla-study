"""Freeze inference-derived curriculum evidence; no simulator or training."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import sys

import build_failure_catalog_articulated as articulated
import build_failure_catalog_pickplace as pickplace
from failure_recovery_io import write, sha


def build(output):
    cases = pickplace.build_cases() + articulated.build_cases()
    assert {c['task'] for c in cases} == {f'T{i}' for i in range(1, 11)}
    assert len({c['id'] for c in cases}) == len(cases)
    data = {
        'schema': 'inference-failure-recovery-v1',
        'created_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'composition': {'baseline_per_task': 25, 'corrective_per_task': 25, 'tasks': 10, 'total': 500},
        'training_seed_start': 2000,
        'protocol': 'Replay recorded failed policy action prefixes in new training layouts; admit only measured matching failures, then same-scene expert correction to official success.',
        'training_label_policy': 'Failed-action prefix is audit-only; all new BC targets are corrective expert actions.',
        'selection_policy': 'Balance accepted source cases; failed inductions and failed recoveries remain audit-only.',
        'evaluation_limitation': 'Existing evaluation logs informed curriculum design. Their seeds/layouts and failed action labels are not training examples, but those evaluation results are no longer an untouched holdout; use fresh held-out seeds for a future final comparison.',
        'automatic_training': False,
        'source_sha256': {str(Path(m.__file__)): sha(m.__file__) for m in (pickplace, articulated)},
        'case_counts': dict(Counter(c['task'] for c in cases)), 'cases': cases,
    }
    write(output, data)
    return data


if __name__ == '__main__':
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / 'runs/failure_recovery_20261128/catalog.json'
    data = build(output)
    print({'catalog': str(output), 'cases': len(data['cases']), 'counts': data['case_counts']})
