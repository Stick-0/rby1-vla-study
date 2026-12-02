#!/usr/bin/env python3
"""Validate a complete 25-seed action10 evaluation and append its paired comparison.

No evaluation, policy, baseline analysis, or existing report body is modified.
Run with --self-test for small, isolated validation/publication tests in /tmp.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
from html import escape
from html.parser import HTMLParser
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import quote, unquote, urlparse

import numpy as np

WORKSPACE = Path('/home/jm/robot_sim')
REPORT_DIR = WORKSPACE / 'vla/reports/failure_analysis_20261127'
BASELINE = WORKSPACE / 'vla/runs/eval_smolvla_t1_t10'
CANDIDATE = WORKSPACE / 'vla/runs/eval_smolvla_action10_n25_20261127'
BASELINE_RUN = WORKSPACE / 'vla/runs/eval_smolvla_20261126/run.json'
CLASSIFIER = WORKSPACE / 'lightwheel_rby1_transfer/vla_lab/scripts/failure_analysis.py'
TASKS = [f'T{i}' for i in range(1, 11)]
SEEDS = list(range(100000, 100025))
HORIZONS = dict(zip(TASKS, [542, 528, 760, 516, 812, 428, 1254, 594, 1044, 1296]))
STAGES = {'approach': '접근', 'grasp': '파지·들기', 'transport': '운반', 'place': '배치·조작', 'timeout': '종료 판정 후보'}
START = '<!-- ACTION10_N25_START -->'
END = '<!-- ACTION10_N25_END -->'
SECTION_ID = 'action10-n25'
DRAWER_THRESHOLD = .3 * .2296285629272461


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    require(path.is_file(), f'Missing required file: {path}')
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def resolved(value):
    return Path(value).expanduser().resolve()


def validate_manifest(run, name, episodes, action_steps):
    expected = {'checkpoint_step': 25000, 'episodes_per_task': episodes,
                'seed_start': 100000, 'seed_end': 100000 + episodes - 1,
                'chunk_size': 50, 'n_action_steps': action_steps}
    for key, value in expected.items():
        require(run.get(key) == value, f'{name} manifest {key}: expected {value}, got {run.get(key)!r}')
    require(run.get('tasks') == TASKS, f'{name} manifest must include ordered T1–T10')
    require(run.get('horizons') == HORIZONS, f'{name} manifest horizons differ from pinned values')
    require(isinstance(run.get('model_sha256'), str) and re.fullmatch(r'[0-9a-f]{64}', run['model_sha256']), f'{name} model SHA256 missing/invalid')
    policy = resolved(run.get('resolved_policy', ''))
    require(policy.name == 'pretrained_model' and policy.parent.name == '025000', f'{name} is not resolved checkpoint 025000')
    return policy


def validate_runs(baseline_run, candidate_run):
    bp = validate_manifest(baseline_run, 'baseline', 50, 50)
    cp = validate_manifest(candidate_run, 'candidate', 25, 10)
    require(bp == cp, 'Candidate uses a different resolved policy path')
    require(baseline_run['model_sha256'] == candidate_run['model_sha256'], 'Checkpoint hashes differ')
    config = read_json(cp / 'config.json')
    require(config.get('chunk_size') == 50 and config.get('n_action_steps') == 50,
            'Saved checkpoint configuration changed; expected chunk_size=50 and n_action_steps=50 before override')
    require(sha256(cp / 'model.safetensors') == candidate_run['model_sha256'], 'Current checkpoint weights do not match run manifest')
    return cp


def load_classifier():
    spec = importlib.util.spec_from_file_location('action10_failure_classifier', CLASSIFIER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def optional_diagnostics(ep):
    """Preserve measured counters/timers, including a nested diagnostics dict."""
    output = {}
    def visit(prefix, value):
        if isinstance(value, dict):
            for key, child in value.items():
                visit(f'{prefix}.{key}' if prefix else key, child)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            if prefix.split('.')[-1] not in ('chunk_size','n_action_steps') and any(word in prefix.lower() for word in ('infer', 'replan', 'select_action', 'policy', 'cuda', 'diagnostic')):
                require(math.isfinite(value), f'Non-finite diagnostic {prefix}')
                output[prefix] = value
    visit('', ep)
    return output


def mechanism_features(task, trace):
    features = {}
    if task not in ('T3', 'T7', 'T10'):
        return features
    require(bool(trace), f'{task} mechanism trace is empty')
    objects = {'T3': ['ketchup'], 'T7': ['bowl'], 'T10': ['alphabet_soup', 'tomato_sauce']}[task]
    for obj in objects:
        pos = np.array([row[obj] for row in trace], dtype=float)
        require(pos.shape == (len(trace), 3) and np.isfinite(pos).all(), f'{task}/{obj} invalid positions')
        lift = float(pos[:, 2].max() - pos[0, 2])
        features[obj + '_lift_m'] = lift
        features[obj + '_no_lift_3cm'] = lift < .03
        if task in ('T3', 'T10'):
            basket = np.array(trace[-1]['basket'], dtype=float)
            distance = float(np.linalg.norm(pos[-1, :2] - basket[:2]))
            features[obj + '_final_goal_xy_m'] = distance
            features[obj + '_near_goal_10cm'] = distance <= .1
    if task == 'T7':
        q = np.array([row['StorageFurniture136_Drawer001_joint'] for row in trace])
        require(np.isfinite(q).all(), 'T7 invalid drawer trace')
        features.update(drawer_final_m=float(q[-1]), drawer_max_m=float(q.max()),
                        drawer_final_below=float(q[-1]) < DRAWER_THRESHOLD,
                        drawer_final_definitely_below=float(q[-1]) + .00005 < DRAWER_THRESHOLD,
                        drawer_final_ambiguous=abs(float(q[-1]) - DRAWER_THRESHOLD) <= .00005)
    if task == 'T10':
        features['any_object_no_lift_3cm'] = any(features[o + '_no_lift_3cm'] for o in objects)
        features['both_objects_no_lift_3cm'] = all(features[o + '_no_lift_3cm'] for o in objects)
        features['exactly_one_near_goal_10cm'] = sum(features[o + '_near_goal_10cm'] for o in objects) == 1
        features['both_near_goal_10cm'] = all(features[o + '_near_goal_10cm'] for o in objects)
    return features


def diagnostic_features(z, ep, path, action_n, action_steps):
    required = {'diagnostics', 'terminal_diagnostics', 'diagnostic_metadata', 'action_replan', 'select_action_wall_ms'}
    require(required <= set(z.files), f'{path}: missing diagnostic arrays')
    require(z['diagnostics'].shape == (ep['steps'],), f'{path}: diagnostic tick length mismatch')
    replans, latency = z['action_replan'], z['select_action_wall_ms']
    require(replans.shape == latency.shape == (action_n,), f'{path}: diagnostic action length mismatch')
    require(np.isfinite(latency).all() and (latency >= 0).all(), f'{path}: invalid action timer')
    expected = math.ceil(action_n/action_steps)
    require(int(replans.sum()) == ep.get('inference_count') == expected, f'{path}: inference count mismatch')
    require(ep.get('action_count') == action_n, f'{path}: episode action_count mismatch')
    require(abs(float(latency.sum()/1000) - ep.get('select_action_wall_seconds', -1)) < .00001, f'{path}: inference timing mismatch')
    true_frames, first_true_step, max_cache, cache_required, errors = 0, None, 0, None, 0
    for index, value in enumerate(z['diagnostics']):
        row = json.loads(str(value))
        require(row.get('control_step') == index+1, f'{path}: diagnostic step mismatch')
        require(row.get('phase') in ('post_update_pre_action','post_update_terminal_success'), f'{path}: stale phase in regular diagnostic ticks')
        if row.get('raw_predicate'):
            true_frames += 1
            first_true_step = first_true_step or index+1
        latch = row.get('latch', {})
        cache = latch.get('_success_cache', [0])
        max_cache = max(max_cache, int(cache[0] if isinstance(cache,list) else cache))
        cache_required = latch.get('_success_count', cache_required)
        errors += len(row.get('capture_errors', []))
    require(true_frames == ep.get('raw_predicate_true_frames'), f'{path}: raw predicate count mismatch')
    terminal = json.loads(str(z['terminal_diagnostics']))
    require(ep['success'] or terminal.get('phase') == 'post_action_refresh_only', f'{path}: failed terminal state is not marked refresh-only')
    return {'raw_true_frames':true_frames,'ever_raw_true':bool(true_frames),'first_raw_true_step':first_true_step,
            'max_latch_cache':max_cache,'latch_required':cache_required,'capture_errors':errors,
            'failed_with_started_incomplete_latch':bool(not ep['success'] and max_cache > 0 and cache_required is not None and max_cache < cache_required),
            'terminal_phase':terminal.get('phase'),
            'terminal_cached_predicate_matches_snapshot':terminal.get('cached_predicate_matches_snapshot')}


def load_evaluation(root, run, policy, classifier, total_per_task, action_steps):
    records, summaries = [], {}
    source_seeds = list(range(100000, 100000 + total_per_task))
    for task in TASKS:
        folder = root / task
        summary = read_json(folder / 'summary.json')
        eps = read_json(folder / 'episodes.json')
        require(summary.get('task') == task, f'{task}: summary task mismatch')
        require(summary.get('episodes') == total_per_task and len(eps) == total_per_task,
                f'{task}: incomplete episode count, expected {total_per_task}')
        require([ep.get('seed') for ep in eps] == source_seeds, f'{task}: wrong, duplicated, or unordered seeds')
        require(summary.get('seeds') == [source_seeds[0], source_seeds[-1]], f'{task}: wrong summary seed range')
        require(summary.get('horizon_steps') == HORIZONS[task], f'{task}: horizon changed')
        require(resolved(summary.get('policy_path', '')) == policy, f'{task}: different policy in summary')
        require(summary.get('successes') == sum(ep['success'] for ep in eps), f'{task}: summary success mismatch')
        for field, target in [('chunk_size', 50), ('n_action_steps', action_steps)]:
            if field in summary or total_per_task == 25:
                require(summary[field] == target, f'{task}: recorded {field} differs from requested config')
        if total_per_task == 25:
            expected_files = {f'episode_seed{seed}.npz' for seed in SEEDS}
            require({p.name for p in folder.glob('episode_seed*.npz')} == expected_files, f'{task}: missing/extra NPZ files')
        summaries[task] = summary
        for ep in eps[:25]:
            require(ep.get('task') == task and isinstance(ep.get('success'), bool), f'{task}: invalid episode task/success')
            steps = ep.get('steps')
            require(isinstance(steps, int) and 1 <= steps <= HORIZONS[task], f'{task}/{ep["seed"]}: invalid steps')
            require(ep['success'] or steps == HORIZONS[task], f'{task}/{ep["seed"]}: failure terminated before horizon')
            require(abs(ep.get('sim_seconds', -1) - steps / 15) <= .011, f'{task}/{ep["seed"]}: sim time differs from 15Hz')
            require(isinstance(ep.get('wall_seconds'), (int, float)) and math.isfinite(ep['wall_seconds']) and ep['wall_seconds'] > 0,
                    f'{task}/{ep["seed"]}: invalid wall time')
            if total_per_task == 25:
                require(ep.get('chunk_size') == 50 and ep.get('n_action_steps') == 10, f'{task}/{ep["seed"]}: recorded episode policy configuration mismatch')
            path = folder / f'episode_seed{ep["seed"]}.npz'
            with np.load(path, allow_pickle=False) as z:
                require({'actions', 'trace', 'success', 'landmarks'} <= set(z.files), f'{path}: incomplete NPZ')
                require(z['success'].shape == () and bool(z['success']) == ep['success'], f'{path}: success mismatch')
                actions = z['actions']
                action_n = steps - int(ep['success'])
                require(actions.shape == (action_n, 16) and np.isfinite(actions).all(), f'{path}: malformed or non-finite actions')
                require(z['trace'].shape == (action_n,), f'{path}: trace/action length mismatch')
                trace = [json.loads(str(value)) for value in z['trace']]
                marks = json.loads(str(z['landmarks']))
                diagnostic = diagnostic_features(z, ep, path, action_n, action_steps) if total_per_task == 25 else None
            stage, reason = ('success', '') if ep['success'] else classifier.classify(task, trace, marks)
            require(stage in STAGES or stage == 'success', f'{path}: unknown failure stage {stage}')
            records.append({**ep, 'stage': stage, 'reason': reason, 'npz': str(path.resolve()),
                            'action_count': action_n, 'expected_chunk_inferences': math.ceil(action_n / action_steps),
                            'measured_diagnostics': optional_diagnostics(ep), 'features': mechanism_features(task, trace), 'predicate_diagnostics':diagnostic})
    result = read_json(root / 'results.json')
    require([row.get('task') for row in result.get('tasks', [])] == TASKS, f'{root}: incomplete results.json')
    for row in result['tasks']:
        require(row.get('episodes') == total_per_task and row.get('successes') == summaries[row['task']]['successes'],
                f'{root}/{row["task"]}: results.json disagrees with summary')
    require(len(records) == 250, 'Paired comparison requires exactly 250 records in each condition')
    return records, summaries


def exact_mcnemar(gains, losses):
    discordant = gains + losses
    if not discordant:
        return 1.0
    return min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(gains, losses) + 1)) / (2 ** discordant))


def paired_counts(pairs):
    n = len(pairs)
    base = sum(pair['baseline']['success'] for pair in pairs)
    cand = sum(pair['candidate']['success'] for pair in pairs)
    gains = sum(not pair['baseline']['success'] and pair['candidate']['success'] for pair in pairs)
    losses = sum(pair['baseline']['success'] and not pair['candidate']['success'] for pair in pairs)
    stable_success = sum(pair['baseline']['success'] and pair['candidate']['success'] for pair in pairs)
    stable_failure = n - gains - losses - stable_success
    return {'episodes': n, 'baseline_successes': base, 'candidate_successes': cand,
            'baseline_rate': base/n, 'candidate_rate': cand/n, 'delta_pp': 100*(cand-base)/n,
            'gains': gains, 'losses': losses, 'both_success': stable_success, 'both_failure': stable_failure,
            'mcnemar_exact_two_sided_p': exact_mcnemar(gains, losses)}


def timing_summary(records):
    diagnostic_keys = sorted(set().union(*(record['measured_diagnostics'] for record in records)))
    measured = {key: {'available_episodes': sum(key in r['measured_diagnostics'] for r in records),
                      'sum': sum(r['measured_diagnostics'].get(key, 0) for r in records),
                      'median': float(np.median([r['measured_diagnostics'][key] for r in records if key in r['measured_diagnostics']]))}
                for key in diagnostic_keys}
    actions = sum(record['action_count'] for record in records)
    wall = sum(record['wall_seconds'] for record in records)
    return {'episode_wall_seconds': wall, 'simulated_seconds': sum(r['steps']/15 for r in records),
            'action_count': actions, 'wall_seconds_per_action': wall/actions,
            'expected_chunk_inferences': sum(r['expected_chunk_inferences'] for r in records),
            'measured_diagnostics': measured}


def build_comparison(baseline, candidate, baseline_root, candidate_root, baseline_manifest, candidate_manifest):
    by_key = {(row['task'], row['seed']): row for row in baseline}
    pairs = [{'task': row['task'], 'seed': row['seed'], 'baseline': by_key[(row['task'], row['seed'])], 'candidate': row} for row in candidate]
    tasks = {task: paired_counts([pair for pair in pairs if pair['task'] == task]) for task in TASKS}
    stages = {name: dict(Counter(row['stage'] for row in records if not row['success'])) for name, records in [('baseline', baseline), ('candidate', candidate)]}
    specifications = [
        ('T3', 'ketchup_no_lift_3cm', '케첩 들기 미달'),
        ('T7', 'bowl_no_lift_3cm', '그릇 들기 미달'),
        ('T7', 'drawer_final_below', '마지막 서랍 열림 기준 미달'),
        ('T7', 'drawer_final_ambiguous', '서랍 기준 반올림 경계'),
        ('T10', 'alphabet_soup_no_lift_3cm', '수프 들기 미달'),
        ('T10', 'tomato_sauce_no_lift_3cm', '토마토소스 들기 미달'),
        ('T10', 'any_object_no_lift_3cm', '적어도 한 물체 들기 미달'),
        ('T10', 'exactly_one_near_goal_10cm', '한 물체만 목표 XY 10cm 이내'),
        ('T10', 'both_near_goal_10cm', '두 물체 모두 목표 XY 10cm 이내')]
    mechanisms = []
    for task, key, label in specifications:
        row = {'task': task, 'metric': key, 'label': label, 'denominator_each': 25}
        for condition, records in [('baseline', baseline), ('candidate', candidate)]:
            row[condition] = sum(record['features'][key] for record in records if record['task'] == task)
        row['delta_count'] = row['candidate'] - row['baseline']
        mechanisms.append(row)
    result = {'schema_version': 1, 'created_at': datetime.now(timezone.utc).astimezone().isoformat(),
              'design': {'baseline_action_steps': 50, 'candidate_action_steps': 10, 'chunk_size': 50,
                         'checkpoint_step': 25000, 'episodes_each': 250, 'episodes_per_task': 25,
                         'seeds': SEEDS, 'horizons': HORIZONS, 'fps': 15,
                         'baseline_source_episodes_per_task': 50, 'baseline_comparison_subset': 'first 25, seeds 100000–100024'},
              'sources': {'baseline': str(baseline_root), 'candidate': str(candidate_root),
                          'classifier': str(CLASSIFIER), 'classifier_sha256': sha256(CLASSIFIER),
                          'baseline_manifest': baseline_manifest, 'candidate_manifest': candidate_manifest},
              'overall': paired_counts(pairs), 'tasks': tasks, 'failure_stages': stages,
              'mechanisms': mechanisms, 'timing': {'baseline': timing_summary(baseline), 'candidate': timing_summary(candidate)},
              'pairs': pairs,
              'limitations': ['Single training seed and single evaluation realization; 25 seeds per task.',
                              'Repeated planning also changes the number/order of random-number draws; paired layout seeds do not isolate feedback frequency from noise realization.',
                              'Candidate instrumentation may add runtime overhead. Episode wall time also changes with early success; it is not a controlled latency benchmark.',
                              'Trace-based stage, lift and geometry indicators are proxies; contact forces, full orientation and predicate history may be unavailable.',
                              'Final trace precedes final applied action; joint/object centers rounded to four decimals.',
                              'Exact two-sided McNemar p-values are exploratory, unadjusted for multiple comparisons, and not proof of a mechanism.']}
    failures = [row for row in candidate if not row['success']]
    result['candidate_predicate_diagnostics'] = {
        'failures': len(failures), 'ever_raw_true': sum(row['predicate_diagnostics']['ever_raw_true'] for row in failures),
        'never_raw_true': sum(not row['predicate_diagnostics']['ever_raw_true'] for row in failures),
        'started_incomplete_latch':sum(row['predicate_diagnostics']['failed_with_started_incomplete_latch'] for row in failures),
        'capture_errors':sum(row['predicate_diagnostics']['capture_errors'] for row in candidate)}
    return result


def signed(value, digits=1):
    return f'{value:+.{digits}f}'


def link(path, label, report):
    relative = os.path.relpath(Path(path), report.parent)
    return f'<a href="{escape(quote(relative, safe="/._-"), quote=True)}">{escape(label)}</a>'


def outcome_text(data):
    total = data['overall']
    delta = total['candidate_successes'] - total['baseline_successes']
    improved = [task for task, row in data['tasks'].items() if row['delta_pp'] > 0]
    worsened = [task for task, row in data['tasks'].items() if row['delta_pp'] < 0]
    if delta > 0:
        main = f'동일한 250개 초기 배치에서 action10의 성공이 {delta}회 늘었습니다. 관측된 성공률 차이는 {signed(total["delta_pp"])}%p입니다.'
        next_step = '실행 10개 설정은 후속 검증 후보입니다. 나머지 seed 100025–100049를 두 조건에서 비교하고, 감소한 과제의 회귀 사례를 먼저 확인한 뒤 기본 설정 채택 여부를 판단합니다.'
    elif delta < 0:
        main = f'동일한 250개 초기 배치에서 action10의 성공이 {-delta}회 줄었습니다. 관측된 성공률 차이는 {signed(total["delta_pp"])}%p입니다.'
        next_step = '현재 결과로 실행 10개를 기본 설정으로 채택할 근거가 없습니다. 성공→실패 사례에서 재계획 경계의 동작 변화·잡기/놓기 시점을 확인하고, 필요하면 25개 실행 조건을 별도로 검증합니다.'
    else:
        main = '동일한 250개 초기 배치에서 두 조건의 총 성공 수가 같습니다. 총합이 같아도 개별 seed의 결과 전환과 과제별 변화는 확인해야 합니다.'
        next_step = '총 성공률만으로 설정 변경의 이득이 확인되지 않았습니다. 성공↔실패 사례와 추론 비용을 함께 검토하고, 다음 실험은 가장 큰 잔여 실패 기전을 겨냥합니다.'
    balance = f'과제별 상승: {", ".join(improved) or "없음"}. 하락: {", ".join(worsened) or "없음"}.'
    return main, balance, next_step


def bar_chart(tasks):
    lines = ['<svg viewBox="0 0 740 490" role="img" aria-labelledby="action10-chart-title"><title id="action10-chart-title">동일 seed 25회씩 과제별 action50과 action10 성공률</title>',
             '<rect width="740" height="490" fill="white"/><text x="70" y="24" fill="#607d8b" font-size="13">■ 기존 action50</text><text x="225" y="24" fill="#237e80" font-size="13">■ 재평가 action10</text>']
    for i, (task, row) in enumerate(tasks.items()):
        y = 48 + 42*i
        lines.append(f'<text x="5" y="{y+17}" fill="#18293c" font-size="14">{task}</text>')
        for offset, key, color in [(0, 'baseline_rate', '#607d8b'), (17, 'candidate_rate', '#237e80')]:
            rate = row[key]
            lines.append(f'<rect x="70" y="{y+offset}" width="{500*rate:.1f}" height="13" rx="2" fill="{color}"/><text x="{77+500*rate:.1f}" y="{y+offset+11}" font-size="12" fill="#18293c">{rate:.0%}</text>')
        lines.append(f'<text x="635" y="{y+19}" fill="#18293c" font-size="14">{signed(row["delta_pp"],0)}%p</text>')
    lines.append('<text x="70" y="483" fill="#5c6b7c" font-size="12">과제당 25회: 성공 1회 = 4%p. 막대는 관측 비율이며 오차범위를 나타내지 않습니다.</text></svg>')
    return ''.join(lines)


def render_section(data, report, comparison_path):
    overall = data['overall']
    main, balance, next_step = outcome_text(data)
    task_rows = []
    for task, row in data['tasks'].items():
        task_rows.append(f'<tr data-action10-task="{task}"><th>{task}</th><td class="num">{row["baseline_successes"]}/25 · {row["baseline_rate"]:.0%}</td><td class="num">{row["candidate_successes"]}/25 · {row["candidate_rate"]:.0%}</td><td class="num">{signed(row["delta_pp"],0)}%p</td><td class="num">{row["gains"]}</td><td class="num">{row["losses"]}</td><td class="num">{row["both_failure"]}</td></tr>')
    stage_rows = ''.join(f'<tr><th>{label}</th><td>{data["failure_stages"]["baseline"].get(stage,0)}</td><td>{data["failure_stages"]["candidate"].get(stage,0)}</td></tr>' for stage,label in STAGES.items())
    mechanism_rows = ''.join(f'<tr><th>{row["task"]}</th><td>{escape(row["label"])}</td><td>{row["baseline"]}/25</td><td>{row["candidate"]}/25</td><td>{signed(row["delta_count"],0)}회</td></tr>' for row in data['mechanisms'])
    changes = []
    for pair in data['pairs']:
        b, c = pair['baseline'], pair['candidate']
        if b['success'] != c['success']:
            changes.append(f'<tr><th>{pair["task"]}</th><td>{pair["seed"]}</td><td>{"실패 → 성공" if c["success"] else "성공 → 실패"}</td><td>{escape(STAGES.get(b["stage"],"성공"))} → {escape(STAGES.get(c["stage"],"성공"))}</td><td>{link(b["npz"],"action50 NPZ",report)} · {link(c["npz"],"action10 NPZ",report)}</td></tr>')
    changed_rows = ''.join(changes) or '<tr><td colspan="5">성공/실패가 전환된 seed가 없습니다.</td></tr>'
    timings = data['timing']
    timing_rows = ''.join(f'<tr><th>{label}</th><td>{timings[condition]["episode_wall_seconds"]/60:.1f}분</td><td>{timings[condition]["action_count"]:,}</td><td>{timings[condition]["wall_seconds_per_action"]:.3f}초</td><td>{timings[condition]["expected_chunk_inferences"]:,}</td></tr>' for condition,label in [('baseline','기존 action50 · 같은 25개 seed'),('candidate','재평가 action10 · 25개 seed')])
    measured = timings['candidate']['measured_diagnostics']
    diagnostic_rows = ''.join(f'<tr><th><code>{escape(key)}</code></th><td>{row["available_episodes"]}/250</td><td>{row["sum"]:.4g}</td><td>{row["median"]:.4g}</td></tr>' for key,row in measured.items())
    diagnostics_html = ('<details><summary>재평가에서 추가 저장된 계측값</summary><p class="caption">키 이름에 표시된 원래 단위를 유지합니다. 합계가 의미 있는 카운터·누적 시간과 설정값·평균값을 구분해서 해석해야 합니다.</p><div class="scroll"><table><thead><tr><th>원래 기록 키</th><th>기록 에피소드</th><th>합계</th><th>에피소드 중앙값</th></tr></thead><tbody>'+diagnostic_rows+'</tbody></table></div></details>') if measured else '<p class="caption">에피소드 기록에서 별도의 추론 카운터/시간 계측값을 찾지 못했습니다. 표의 청크 추론 수는 action 수와 실행 길이에서 계산한 기대값이며 실측값으로 부르지 않습니다.</p>'
    pvalue = overall['mcnemar_exact_two_sided_p']
    predicates = data['candidate_predicate_diagnostics']
    mechanism_text = []
    for task,key in [('T3','ketchup_no_lift_3cm'),('T7','drawer_final_below'),('T10','any_object_no_lift_3cm')]:
        row = next(r for r in data['mechanisms'] if r['task']==task and r['metric']==key)
        verb = '줄었습니다' if row['delta_count'] < 0 else '늘었습니다' if row['delta_count'] > 0 else '같습니다'
        mechanism_text.append(f'{task} {row["label"]}: {row["baseline"]} → {row["candidate"]}회로 {verb}.')
    sources = ''.join('<li>'+link(path,label,report)+'</li>' for path,label in [
        (comparison_path,'비교 수치·250개 seed 쌍 전체 JSON'),
        (data['sources']['candidate']+'/run.json','action10 실행 설정과 모델 해시'),
        (data['sources']['candidate']+'/results.json','action10 평가 결과'),
        (data['sources']['baseline']+'/results.json','원래 action50 평가 결과 (50회/과제, 본 비교는 첫 25회만 사용)'),
        (data['sources']['classifier'],'양쪽 조건에 동일 적용한 단계 분류기'),
        (Path(__file__),'추가 분석·검증·HTML 삽입 스크립트')])
    return f'''{START}
<section id="{SECTION_ID}" class="panel" data-paired-episodes="250" data-baseline-successes="{overall['baseline_successes']}" data-candidate-successes="{overall['candidate_successes']}">
<div class="eyebrow" style="color:#237e80">FOLLOW-UP EXPERIMENT · SAME CHECKPOINT</div>
<h2>8. 후속 평가: 실행 길이 50 → 10</h2>
<p class="lede">{escape(main)}</p><p>{escape(balance)}</p>
<p>25,000 step 가중치와 <code>chunk_size=50</code>을 유지하고 <code>n_action_steps</code>만 50에서 10으로 바꿨습니다. 15Hz 기준 재계획 간격은 약 3.33초에서 0.67초로 줄었습니다. T1–T10 각 25회, <b>seed 100000–100024</b>를 기존 평가의 같은 seed와 비교했습니다.</p>
<div class="callout"><b>비교 분모를 맞췄습니다.</b> 앞부분의 54.8%(274/500)는 원래 전체 50회/과제 결과입니다. 아래 비교 기준은 그중 첫 25회/과제인 <b>{overall['baseline_successes']}/250 ({overall['baseline_rate']:.1%})</b>이며, action10은 <b>{overall['candidate_successes']}/250 ({overall['candidate_rate']:.1%})</b>입니다. 원래 보고서 본문은 보존했습니다.</div>
<div class="cards"><div class="card"><div class="label">기존 action50 · 같은 seed</div><div class="metric">{overall['baseline_rate']:.1%}</div><small>{overall['baseline_successes']}/250</small></div><div class="card"><div class="label">재평가 action10</div><div class="metric">{overall['candidate_rate']:.1%}</div><small>{overall['candidate_successes']}/250</small></div><div class="card"><div class="label">관측 성공률 차이</div><div class="metric">{signed(overall['delta_pp'])}%p</div><small>같은 task·seed 쌍</small></div><div class="card"><div class="label">실패→성공 / 성공→실패</div><div class="metric">{overall['gains']} / {overall['losses']}</div><small>둘 다 성공 {overall['both_success']} · 둘 다 실패 {overall['both_failure']}</small></div></div>
<h3 style="margin-top:28px">과제별 짝 비교</h3><div class="chart">{bar_chart(data['tasks'])}</div>
<div class="scroll"><table><thead><tr><th>과제</th><th>action50</th><th>action10</th><th>차이</th><th>실패→성공</th><th>성공→실패</th><th>둘 다 실패</th></tr></thead><tbody>{''.join(task_rows)}<tr class="total"><th>합계</th><td>{overall['baseline_successes']}/250</td><td>{overall['candidate_successes']}/250</td><td>{signed(overall['delta_pp'])}%p</td><td>{overall['gains']}</td><td>{overall['losses']}</td><td>{overall['both_failure']}</td></tr></tbody></table></div>
<p class="caption">전체 250쌍의 양측 exact McNemar p={pvalue:.4g}. 불일치 쌍 {overall['gains']+overall['losses']}개에 대한 탐색적 통계이며, 단일 실행의 인과 증명이나 여러 과제 비교의 보정된 검정으로 해석하지 않습니다. 과제별 성공 1회는 4%p입니다.</p>
<h3>실패 양상은 어떻게 달라졌나</h3><p>{escape(' '.join(mechanism_text))}</p>
<div class="grid2"><div class="scroll"><table><thead><tr><th>실패 단계 근사 분류</th><th>action50</th><th>action10</th></tr></thead><tbody>{stage_rows}<tr class="total"><th>실패 합계</th><td>{250-overall['baseline_successes']}</td><td>{250-overall['candidate_successes']}</td></tr></tbody></table><p class="caption">동일한 자료 분류기를 두 조건의 실패에 적용했습니다. 조건별 실패 수가 다르므로 절대 횟수를 표시합니다.</p></div><div class="scroll"><table><thead><tr><th>과제</th><th>추적 지표</th><th>action50</th><th>action10</th><th>차이</th></tr></thead><tbody>{mechanism_rows}</tbody></table></div></div>
<p class="caption">추적 지표 분모는 성공을 포함한 과제별 동일 25회입니다. 들기 미달은 초기 중심 대비 최대 상승 &lt;3cm. 목표 근접은 마지막 중심 XY 거리 ≤10cm이며 실제 성공의 충분조건이 아닙니다. T7 서랍 기준은 {DRAWER_THRESHOLD*1000:.3f}mm이고, ±0.05mm의 기록 반올림 경계를 별도 표시했습니다. 마지막 상태는 최종 동작 적용 전 기록입니다.</p>
<p><b>재평가의 직접 판정 계측:</b> 실패 {predicates['failures']}회 중 raw predicate가 한 번도 참이 아니었던 경우 {predicates['never_raw_true']}회, 한 번 이상 참이었던 경우 {predicates['ever_raw_true']}회입니다. 래치 카운트가 시작됐으나 필요 카운트에 미달한 실패는 {predicates['started_incomplete_latch']}회입니다. 이 수치는 기존 평가에는 없는 추가 계측이므로 조건 간 직접 차이로 계산하지 않습니다.</p><p class="caption">일반 diagnostic tick의 update 직후 값만 집계했습니다. 실패 후 refresh-only 최종 스냅샷의 캐시된 predicate는 새 물리 상태의 판정값으로 사용하지 않았습니다. 캡처 오류 항목 총 {predicates['capture_errors']}개. raw predicate 참은 카운트 시작 허용 시점 등과 구분해야 하며, 최종 성공의 충분조건이 아닙니다.</p>
<details><summary>성공/실패가 전환된 {len(changes)}개 task·seed 쌍</summary><div class="scroll"><table><thead><tr><th>과제</th><th>seed</th><th>전환</th><th>기존 → 재평가 분류</th><th>동작 원자료</th></tr></thead><tbody>{changed_rows}</tbody></table></div></details>
<h3>실행 시간과 추론 비용</h3><div class="scroll"><table><thead><tr><th>조건</th><th>episode wall time 합계</th><th>실행 action 수</th><th>wall/action</th><th>기대 청크 추론 수</th></tr></thead><tbody>{timing_rows}</tbody></table></div>{diagnostics_html}
<p class="caption">wall time은 episode 기록의 합계로 초기화·정책 로딩 시간을 제외합니다. 성공 시 조기 종료되므로 전체 시간 차이는 성공률 변화도 반영합니다. 재평가의 계측 오버헤드, GPU 부하와 시뮬레이터 변동 때문에 순수 추론 지연 벤치마크로 해석하지 않습니다. 기대 추론 수=각 에피소드 ceil(실행 action 수 / 실행 길이)의 합입니다.</p>
<h3>해석과 다음 확인</h3><p><span class="badge">관측</span>{escape(main)} {escape(' '.join(mechanism_text))}</p>
<p><span class="badge hypo">한계</span>실행 길이를 줄이면 피드백 반영 주기뿐 아니라 노이즈 샘플링 횟수와 난수 소비 순서도 달라집니다. 같은 초기 배치 seed를 사용해도 변화 전체를 “피드백 빈도만의 효과”로 분리할 수 없습니다. 과제당 25개 seed·학습 seed 하나·평가 실행 한 번의 결과입니다.</p>
<div class="callout"><b>권장 다음 단계</b><br>{escape(next_step)} 이번 변경만으로 모든 파지·복구 원인 가설이 검증된 것은 아닙니다.</div>
<h3>추가 결과의 출처와 검증</h3><p>250개 재평가 에피소드, 250개 대응 baseline 에피소드의 NPZ·성공 플래그·seed·horizon·action 유한값을 확인했습니다. 두 실행의 체크포인트 SHA256과 현재 모델 파일이 일치하며 저장된 모델 설정은 변경되지 않았습니다. 분석 시각: {escape(data['created_at'])}.</p><ul class="sources">{sources}</ul>
</section>
{END}
'''


def strip_appendix(document):
    require(document.count(START) == document.count(END) and document.count(START) <= 1, 'Appendix markers are missing or duplicated')
    if START not in document:
        require(f'id="{SECTION_ID}"' not in document, 'Existing appendix has no recognized preservation markers')
        return document
    start = document.index(START)
    end = document.index(END, start) + len(END)
    if document[end:end+1] == '\n':
        end += 1
    return document[:start] + document[end:]


def append_document(document, section):
    original = strip_appendix(document)
    require(original.count('<footer>') == 1, 'Expected exactly one original <footer> insertion point')
    updated = original.replace('<footer>', section + '<footer>', 1)
    require(strip_appendix(updated) == original, 'Original report body changed')
    require(updated.count(f'id="{SECTION_ID}"') == 1, 'Appendix section id must be unique')
    return original, updated


class SectionValidator(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.tasks = []
        self.section = None
    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == 'a' and 'href' in values:
            self.links.append(values['href'])
        if 'data-action10-task' in values:
            self.tasks.append(values['data-action10-task'])
        if tag == 'section' and values.get('id') == SECTION_ID:
            self.section = values


def validate_section(section, data, report, planned_json):
    parser = SectionValidator()
    parser.feed(section)
    require(parser.tasks == TASKS, 'Appended table must have exactly ten ordered task rows')
    require(parser.section is not None, 'Appended section missing')
    expected = {'data-paired-episodes': '250', 'data-baseline-successes': str(data['overall']['baseline_successes']),
                'data-candidate-successes': str(data['overall']['candidate_successes'])}
    require(all(parser.section.get(k) == v for k,v in expected.items()), 'Static appendix count attributes disagree with JSON')
    for href in parser.links:
        parsed = urlparse(href)
        require(not parsed.scheme and not parsed.netloc, f'Unexpected remote link in generated appendix: {href}')
        target = (report.parent / unquote(parsed.path)).resolve()
        require(target == planned_json.resolve() or target.is_file(), f'Broken appendix link: {href}')
    return {'ten_task_rows': True, 'static_counts_match': True, 'local_links_checked': len(parser.links), 'original_body_preserved': True}


def atomic_write(path, content):
    descriptor, name = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def publish(report, section, data, comparison_path):
    lock_path = report.with_name('.action10_n25_append.lock')
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = report.read_text(encoding='utf-8')
        original, updated = append_document(old, section)
        validation = validate_section(section, data, report, comparison_path)
        backup = report.with_name(report.stem + '.before_action10_n25.html')
        if not backup.exists():
            with backup.open('x', encoding='utf-8') as stream:
                stream.write(original)
                stream.flush()
                os.fsync(stream.fileno())
        validation.update(original_body_sha256=hashlib.sha256(original.encode()).hexdigest(),
                          backup=str(backup), backup_sha256=sha256(backup), report=str(report))
        data['publication_validation'] = validation
        require(report.read_text(encoding='utf-8') == old, 'Report changed concurrently; refusing to replace it')
        atomic_write(comparison_path, json.dumps(data, ensure_ascii=False, indent=2) + '\n')
        atomic_write(report.parent/'action10_n25_section.html', section)
        atomic_write(report, updated)
        require(strip_appendix(report.read_text(encoding='utf-8')) == original, 'Post-write preservation verification failed')
        validation.update(status='complete', report_updated=True, section_id=SECTION_ID,
                          section_file=str(report.parent/'action10_n25_section.html'),
                          report_sha256=sha256(report), episodes_per_condition=250)
        atomic_write(comparison_path, json.dumps(data,ensure_ascii=False,indent=2)+'\n')
        atomic_write(report.parent/'comparison_action10_n25_validation.json', json.dumps(validation,ensure_ascii=False,indent=2)+'\n')
    return validation


def self_test():
    require(exact_mcnemar(0,0) == 1 and exact_mcnemar(5,0) == .0625 and exact_mcnemar(3,3) == 1, 'McNemar unit failure')
    pairs = [{'baseline': {'success': b}, 'candidate': {'success': c}} for b,c in [(0,1),(0,1),(1,0),(1,1),(0,0)]]
    counts = paired_counts(pairs)
    require((counts['gains'],counts['losses'],counts['delta_pp']) == (2,1,20), 'Paired comparison unit failure')
    original = '<!doctype html><html><body><main><p>Original 54.8%</p><footer>Keep me</footer></main></body></html>'
    section = START+'\n<section id="action10-n25">Test</section>\n'+END+'\n'
    _, one = append_document(original, section)
    _, twice = append_document(one, section)
    require(one == twice and strip_appendix(twice) == original, 'Idempotence/preservation failure')
    with tempfile.TemporaryDirectory(prefix='action10-report-test-', dir='/tmp') as temporary:
        report = Path(temporary)/'report.html'
        report.write_text(original)
        atomic_write(report, one)
        require(report.read_text() == one, 'Atomic publication failure')
        failed = False
        try:
            validate_manifest({'episodes_per_task': 24}, 'incomplete-test', 25,10)
        except ValueError:
            failed = True
        require(failed and report.read_text() == one, 'Incomplete manifest should reject without changing report')
        # Synthetic completed-record objects exercise rendering and publication,
        # including the paired-change links, without touching real run artifacts.
        root = Path(temporary)
        for condition in ('baseline','candidate'):
            (root/condition).mkdir()
            (root/condition/'results.json').write_text('{}')
            (root/condition/'run.json').write_text('{}')
        dummy = root/'dummy.npz'
        dummy.write_bytes(b'Synthetic link-validation fixture; not a real trajectory.')
        feature_keys = ['ketchup_no_lift_3cm','bowl_no_lift_3cm','drawer_final_below','drawer_final_ambiguous',
                        'alphabet_soup_no_lift_3cm','tomato_sauce_no_lift_3cm','any_object_no_lift_3cm',
                        'both_objects_no_lift_3cm','exactly_one_near_goal_10cm','both_near_goal_10cm']
        baseline, candidate = [], []
        for task in TASKS:
            for index, seed in enumerate(SEEDS):
                success = index%2 == 0
                row = {'task':task,'seed':seed,'success':success,'stage':'success' if success else 'grasp',
                       'npz':str(dummy),'wall_seconds':1.,'steps':10,'action_count':10,
                       'expected_chunk_inferences':1,'measured_diagnostics':{},
                       'features':dict.fromkeys(feature_keys,False),
                       'predicate_diagnostics':{'ever_raw_true':success,'failed_with_started_incomplete_latch':False,'capture_errors':0}}
                baseline.append(row)
                changed = dict(row)
                if index == 1:
                    changed.update(success=True,stage='success',predicate_diagnostics={'ever_raw_true':True,'failed_with_started_incomplete_latch':False,'capture_errors':0})
                candidate.append(changed)
        data = build_comparison(baseline,candidate,root/'baseline',root/'candidate',{}, {})
        require(data['overall']['gains'] == 10 and data['overall']['delta_pp'] == 4, 'Synthetic aggregate comparison failure')
        report.write_text(original)
        comparison = root/'comparison_action10_n25.json'
        rendered = render_section(data,report,comparison)
        first_validation = publish(report,rendered,data,comparison)
        first = report.read_text()
        publish(report,rendered,data,comparison)
        require(report.read_text() == first and strip_appendix(first) == original, 'Full publication idempotence failure')
        require((root/'report.before_action10_n25.html').read_text() == original, 'Original backup mismatch')
        require(first_validation['local_links_checked'] == 26, 'Synthetic paired-change links missing')
        require(read_json(root/'comparison_action10_n25_validation.json')['report_updated'], 'Publication status missing')
        require(read_json(comparison)['overall']['gains'] == 10, 'Published JSON differs from rendered totals')
    print(json.dumps({'self_test': 'PASS', 'checks': ['exact paired statistics','idempotent append','original body preservation','atomic file write','incomplete manifest rejection','synthetic 250-pair full rendering','26 local links','original backup','published JSON and validation status']}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=BASELINE)
    parser.add_argument('--candidate', type=Path, default=CANDIDATE)
    parser.add_argument('--baseline-run', type=Path, default=BASELINE_RUN)
    parser.add_argument('--report', type=Path, default=REPORT_DIR/'failure_analysis.html')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    baseline_root, candidate_root, report = args.baseline.expanduser().resolve(), args.candidate.expanduser().resolve(), args.report.expanduser().resolve()
    baseline_manifest = read_json(args.baseline_run.expanduser().resolve())
    candidate_manifest = read_json(candidate_root/'run.json')
    policy = validate_runs(baseline_manifest, candidate_manifest)
    classifier = load_classifier()
    baseline, _ = load_evaluation(baseline_root, baseline_manifest, policy, classifier, 50, 50)
    candidate, _ = load_evaluation(candidate_root, candidate_manifest, policy, classifier, 25, 10)
    data = build_comparison(baseline, candidate, baseline_root, candidate_root, baseline_manifest, candidate_manifest)
    comparison_path = report.parent/'comparison_action10_n25.json'
    section = render_section(data, report, comparison_path)
    validation = publish(report, section, data, comparison_path)
    print(json.dumps({'status':'complete','report':str(report),'comparison':str(comparison_path),
                      'overall':data['overall'],'validation':validation},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
