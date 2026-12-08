"""Durable receipts for 500 additional demonstrations; old receipts stay unchanged."""
from __future__ import annotations
from pathlib import Path
from strategy_replacement_io import (ROOT, PROJECT, read, write, now, require, sha,
    owned, cancelled, disk_guard, inventory, clean_raw_pngs)

TASKS = tuple(f'T{i}' for i in range(1, 11))
ORIGINAL_TASKS = frozenset(('T1', 'T2', 'T5', 'T6', 'T8', 'T9'))
OFFICIAL_SEEDS = range(100, 400)
PILOT_SEEDS = range(9000, 9015)


def allowed_seed(seed, pilot=False):
    return type(seed) is int and seed in (PILOT_SEEDS if pilot else OFFICIAL_SEEDS)


def validate_strategy(task, report):
    require(task in TASKS and report.get('passed') is True, 'Unproven collection strategy')
    if task in ORIGINAL_TASKS:
        require(report.get('strategy') == 'original_oracle_unchanged'
                and report.get('method_gate') == 'not_applicable_original_oracle'
                and report.get('task') == task, 'Original planner identity changed')
    elif task in ('T3', 'T10'):
        expected = {'T3':'horizontal_side_ketchup', 'T10':'oblique_side_cans'}[task]
        require(report.get('schema') == 'side-grasp-strategy-v1'
                and report.get('task') == task and report.get('strategy') == expected
                and report.get('top_down_grasp_fallback') is False,
                'Requested side-grasp strategy changed')
    else:
        from prepare_drawer_clearance_balanced import validate_clearance_report
        validate_clearance_report(report)


def check_commit(path):
    path = Path(path); commit = read(path); base = path.parent
    require(commit['status'] == 'PASS', 'Invalid demonstration commit')
    task, seed = commit['task'], commit['seed']
    validate_strategy(task, commit['strategy_report'])
    phase = base.parents[2].name
    require(phase in ('oracles', 'preflight_oracles')
            and allowed_seed(seed, phase == 'preflight_oracles'), 'Wrong phase/seed in committed demonstration')
    require(base.name == f'seed{seed:06d}' and base.parent.name == 'episodes'
            and base.parents[1].name == task, 'Committed task/seed differs from directory')
    for relative, expected in commit['artifact_sha256'].items():
        require(sha(owned(base / relative, base)) == expected, 'Committed artifact changed')
    require(sha(base / 'validation.json') == commit['validation_sha256'], 'Validation receipt changed')
    raw = owned(commit['raw_directory'], base); dataset = owned(commit['dataset_directory'], base)
    for p in dataset.rglob('*'):
        if p.is_file(): require(str(p.relative_to(base)) in commit['artifact_sha256'], 'Uncommitted dataset file')
    episode = read(raw / 'episode.json')
    require(episode['success_original'] is True and episode['status'] == 'saved'
            and episode['task'] == task and episode['is_smoke_test'] is False, 'Raw success/task differs')
    validation = read(base/'validation.json')
    require(validation['episodes'] == 1 and validation['frames'] == commit['frames'] == episode['frames']
            and validation['numeric_arrays_exact_to_raw'] is True
            and validation['all_video_frame_counts_match'] is True
            and validation['max_raw_to_video_mse'] < 50, 'Original validation did not pass')
    history = read(dataset/'meta/keyboard_episodes.json')
    require(len(history) == 1 and history[0]['raw_episode_id'] == episode['episode_id']
            and history[0]['initial_layout']['seed'] == seed, 'Recorded layout seed/raw ID differs')
    attempt = read(base / 'attempt.json')
    require(attempt['task'] == task and attempt['seed'] == seed
            and attempt['status'] == 'ready_to_export' and attempt['final_raw_predicate'] is True
            and not attempt['self_contacts'] and attempt['strategy_report'] == commit['strategy_report'],
            'Accepted attempt differs from commit')
    require('attempt.json' in commit['artifact_sha256'] and str((raw/'episode.json').relative_to(base))
            in commit['artifact_sha256'], 'Acceptance/raw metadata must be committed')
    return dict(seed=seed, raw_episode_id=episode['episode_id'], success_original=True,
                strategy_valid=True, dataset_directory=str(dataset), raw_directory=str(raw),
                validation_receipt=dict(path=str(base/'validation.json'), sha256=commit['validation_sha256']),
                commit_path=str(path.resolve()), commit_sha256=sha(path))


def task_manifest(task_root, task, target):
    task_root = Path(task_root); phase = task_root.parent.name
    require(task_root.name == task and task in TASKS, 'Unexpected collection task directory')
    require(phase in ('oracles', 'preflight_oracles'), 'Unexpected collection phase')
    require(target == (1 if phase == 'preflight_oracles' else 50), 'Wrong collection target')
    episodes = [check_commit(p) for p in sorted(task_root.glob('episodes/seed*/commit.json'))]
    require(all(allowed_seed(r['seed'], phase == 'preflight_oracles') for r in episodes), 'Wrong collection seed')
    require(len(episodes) <= target and len({r['seed'] for r in episodes}) == len(episodes)
            and len({r['raw_episode_id'] for r in episodes}) == len(episodes), 'Collection overfilled/duplicate')
    value = dict(status='complete' if len(episodes) == target else 'collecting', task=task,
                 target=target, saved=len(episodes), episodes=episodes, updated_at=now(),
                 seed_policy='pilot9000..9014 excluded; official100..399, one attempt per seed')
    write(task_root/'collection_manifest.json', value)
    return value
