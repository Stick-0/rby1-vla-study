#!/usr/bin/env python3
"""Validate recovery-data training/evaluation and append a matched-seed HTML report.

Only this report's own marked appendix is replaced. --self-test creates all inputs
under /tmp, exercises validation through publication, and never touches real data.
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
from pathlib import Path
import re
import tempfile
from urllib.parse import unquote, urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('recovery_report_common', HERE / 'append_action10_report.py')
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)
TASKS, SEEDS, HORIZONS = common.TASKS, common.SEEDS, common.HORIZONS
require, read_json, sha256 = common.require, common.read_json, common.sha256
START, END = '<!-- RECOVERY_ACTION50_N25_START -->', '<!-- RECOVERY_ACTION50_N25_END -->'
SECTION_ID = 'recovery-action50-n25'
STEM = 'comparison_recovery_action50_n25'
FRAGMENT = 'recovery_action50_n25_section.html'


def jsonl(path):
    require(path.is_file(), f'Missing journal: {path}')
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def manifest_path(root):
    own = root / 'run.json'
    if own.exists():
        return own
    legacy = root.parent / 'eval_smolvla_20261126/run.json'
    require(legacy.is_file(), f'No evaluation manifest found for {root}')
    return legacy


def load_evaluation(root, count, action_steps, classifier):
    """Validate all source summaries; read exactly the matched first 25 traces/task."""
    manifest = manifest_path(root)
    run = read_json(manifest)
    policy = common.validate_manifest(run, str(root), count, action_steps)
    config = read_json(policy / 'config.json')
    require(config.get('chunk_size') == config.get('n_action_steps') == 50,
            f'{policy}: saved policy must retain chunk/action length 50')
    require(sha256(policy / 'model.safetensors') == run['model_sha256'], f'{policy}: model hash mismatch')
    rows, summaries = [], {}
    for task in TASKS:
        folder = root / task
        summary, episodes = read_json(folder / 'summary.json'), read_json(folder / 'episodes.json')
        require(summary.get('task') == task and summary.get('episodes') == len(episodes) == count, f'{task}: incomplete count')
        require([e.get('seed') for e in episodes] == list(range(100000,100000+count)), f'{task}: missing/duplicate/unordered seeds')
        require(summary.get('seeds') == [100000,100000+count-1], f'{task}: wrong seed range')
        require(summary.get('horizon_steps') == HORIZONS[task], f'{task}: horizon mismatch')
        require(common.resolved(summary.get('policy_path','')) == policy, f'{task}: wrong policy path')
        require(all(isinstance(e.get('success'),bool) for e in episodes), f'{task}: invalid success flags')
        require(summary.get('successes') == sum(e['success'] for e in episodes), f'{task}: success count mismatch')
        if count == 25:
            require(summary.get('chunk_size') == 50 and summary.get('n_action_steps') == action_steps, f'{task}: summary action configuration')
            require({p.name for p in folder.glob('episode_seed*.npz')} == {f'episode_seed{s}.npz' for s in SEEDS}, f'{task}: extra/missing NPZ')
        for ep in episodes[:25]:
            steps, success = ep.get('steps'), ep['success']
            require(ep.get('task') == task and isinstance(steps,int) and 1 < steps <= HORIZONS[task], f'{task}: invalid task/steps')
            require(success or steps == HORIZONS[task], f'{task}/{ep["seed"]}: early failed termination')
            require(abs(ep.get('sim_seconds',-1)-steps/15) <= .011, f'{task}: wrong simulation time')
            require(isinstance(ep.get('wall_seconds'),(float,int)) and math.isfinite(ep['wall_seconds']) and ep['wall_seconds'] > 0, f'{task}: invalid wall time')
            if count == 25:
                require(ep.get('chunk_size') == 50 and ep.get('n_action_steps') == action_steps, f'{task}: episode action configuration')
            path = folder / f'episode_seed{ep["seed"]}.npz'
            action_n = steps-int(success)
            with np.load(path,allow_pickle=False) as z:
                require({'actions','trace','success','landmarks'} <= set(z.files), f'{path}: missing arrays')
                require(z['success'].shape == () and bool(z['success']) == success, f'{path}: success flag mismatch')
                require(z['actions'].shape == (action_n,16) and np.isfinite(z['actions']).all(), f'{path}: action shape/finite values')
                require(z['trace'].shape == (action_n,), f'{path}: trace/action mismatch')
                trace = [json.loads(str(x)) for x in z['trace']]
                marks = json.loads(str(z['landmarks']))
                diag = common.diagnostic_features(z,ep,path,action_n,action_steps) if count == 25 else None
            stage, reason = ('success','') if success else classifier.classify(task,trace,marks)
            require(stage in common.STAGES or stage == 'success', f'{path}: unknown failure stage')
            rows.append({**ep,'npz':str(path),'stage':stage,'reason':reason,'action_count':action_n,
                         'expected_chunk_inferences':math.ceil(action_n/action_steps),
                         'measured_diagnostics':common.optional_diagnostics(ep),
                         'features':common.mechanism_features(task,trace),'predicate_diagnostics':diag})
        summaries[task] = summary
    result = read_json(root/'results.json')
    require([r.get('task') for r in result.get('tasks',[])] == TASKS, f'{root}: incomplete results.json')
    for row in result['tasks']:
        require(row.get('episodes') == count and row.get('successes') == summaries[row['task']]['successes'], f'{root}: results disagree')
    require(len(rows) == 250, 'Expected exactly 250 matched episodes')
    return rows, run, manifest


def load_collection(root, run_folder):
    manifest = read_json(run_folder/'run.json')
    require(manifest.get('training_layout_seeds') == [1000,1049], 'Unexpected recovery training seed range')
    require(manifest.get('target_per_task') == 50 and not manifest.get('noise_injection'), 'Collection configuration differs')
    tasks, all_rows = {}, []
    for task in TASKS:
        raw = root/task/'oracle_raw'
        journal = jsonl(raw/'oracle_attempts.jsonl')
        saved = [r for r in journal if r.get('saved')]
        require([r.get('seed') for r in saved] == list(range(1000,1050)), f'{task}: expected 50 completed collection seeds')
        require(len(list(raw.glob('episode-*'))) == 50 and not list(raw.glob('pending-*')), f'{task}: raw episode folder mismatch')
        counts, records = Counter(), []
        for row in saved:
            require(row.get('task') == task and row.get('resets_within_episode') == 0 and not row.get('self_contacts'), f'{task}: reset/contact/task invalid')
            epdir = raw/row['raw']
            meta, final = read_json(epdir/'episode.json'), read_json(epdir/'recovery_summary.json')
            require(meta.get('success') is True and meta.get('success_original') is True and meta.get('frames') == row['frames'], f'{epdir}: invalid final label')
            require(final.get('final_raw_predicate') is True, f'{epdir}: final raw predicate false')
            events = jsonl(epdir/'recovery_events.jsonl')
            require(events == row.get('events'), f'{epdir}: journal/events mismatch')
            require(all(isinstance(e.get('frame'),int) and 0 <= e['frame'] <= row['frames'] for e in events), f'{epdir}: event frames invalid')
            failure_events = [e for e in events if 'failed' in e['event'].lower()]
            retry_events = [e for e in events if 'retry' in e['event'].lower()]
            multi_attempt = any(e.get('attempt',1)>1 or e.get('cycle',1)>1 for e in events)
            recovery = bool(failure_events or retry_events or multi_attempt)
            counts.update(e['event'] for e in failure_events+retry_events)
            records.append({'seed':row['seed'],'frames':row['frames'],'has_recovery_evidence':recovery,
                            'has_explicit_failure':bool(failure_events),'has_retry_event':bool(retry_events),
                            'has_repeated_attempt':multi_attempt,'failure_event_count':len(failure_events),
                            'retry_event_count':len(retry_events),'episode':str(epdir)})
        tasks[task] = {'episodes':50,'frames':sum(r['frames'] for r in records),
                       'recovered_episodes':sum(r['has_recovery_evidence'] for r in records),
                       'explicit_failure_episodes':sum(r['has_explicit_failure'] for r in records),
                       'retry_event_episodes':sum(r['has_retry_event'] for r in records),
                       'repeated_attempt_episodes':sum(r['has_repeated_attempt'] for r in records),
                       'recovery_event_counts':dict(counts),'archived_journal_attempts':sum(not r.get('saved') for r in journal),
                       'records':records}
        all_rows.extend(records)
    return {'manifest':manifest,'root':str(root),'run':str(run_folder),'tasks':tasks,'episodes':len(all_rows),
            'frames':sum(r['frames'] for r in all_rows),
            'recovered_episodes':sum(r['has_recovery_evidence'] for r in all_rows),
            'explicit_failure_episodes':sum(r['has_explicit_failure'] for r in all_rows),
            'archived_attempts':sum(t['archived_journal_attempts'] for t in tasks.values())}


def load_training(folder, collection, candidate_run):
    path = folder/'run.json'
    run = read_json(path)
    require(run.get('steps') == candidate_run['checkpoint_step'] == 25000, 'Training/checkpoint step mismatch')
    require(run.get('padding_mask_fix_applied',False) is False, 'This report design assumes unchanged padding mask behavior')
    dataset = common.resolved(run['dataset'])
    info = read_json(dataset/'meta/info.json')
    require(info.get('total_episodes') == run.get('dataset_episodes') == collection['episodes'] == 500, 'Merged dataset episode mismatch')
    require(info.get('total_frames') == run.get('dataset_frames') == collection['frames'], 'Raw/merged/training frame mismatch')
    require(info.get('fps') == 15 and info.get('total_tasks') == 10, 'Merged dataset FPS/task mismatch')
    output = common.resolved(run.get('physical_output_directory',run.get('output_directory','')))
    policy = common.resolved(candidate_run['resolved_policy'])
    require(output in policy.parents, 'Candidate checkpoint does not belong to recorded training output')
    batch = run.get('batch_size')
    require(isinstance(batch,int) and batch>0, 'Missing training batch size')
    logfile = common.resolved(run.get('log',folder/'train.log'))
    lines = logfile.read_text(errors='replace').splitlines() if logfile.is_file() else []
    metrics = []
    for line in lines:
        match = re.search(r'\bstep:(\S+).*?epch:([\d.]+)\s+loss:([\d.eE+\-]+)',line)
        if match:
            metrics.append({'logged_step':match[1],'logged_epochs':float(match[2]),'loss':float(match[3])})
    old_run_path = common.WORKSPACE/'vla/runs/train_smolvla_20261126/run.json'
    old = read_json(old_run_path) if old_run_path.is_file() else None
    return {'manifest_path':str(path),'manifest':run,'dataset':str(dataset),'info_path':str(dataset/'meta/info.json'),
            'frames':info['total_frames'],'episodes':info['total_episodes'],'batch_size':batch,'steps':run['steps'],
            'nominal_frame_sampling_epochs':run['steps']*batch/info['total_frames'],
            'last_logged_metrics':metrics[-1] if metrics else None,'log':str(logfile) if logfile.is_file() else None,
            'original_training':old,'original_training_manifest':str(old_run_path) if old else None}


def build_data(baseline, action10, candidate, paths, manifests, collection, training):
    data = common.build_comparison(baseline,candidate,paths['baseline'],paths['candidate'],manifests['baseline'],manifests['candidate'])
    data['design'].update(candidate_action_steps=50,comparison='new training on recovery collection vs original training; both execute 50 actions',
                          training_seed_range_new=[1000,1049],single_factor_experiment=False)
    data['schema_version'] = 1
    data['sources'].update({k:str(v) for k,v in paths.items()})
    data['sources']['manifests'] = manifests
    data['collection'], data['training'] = collection, training
    data['reference_action10'] = {'successes':sum(r['success'] for r in action10),'episodes':250,
                                  'rate':sum(r['success'] for r in action10)/250,
                                  'tasks':{t:sum(r['success'] for r in action10 if r['task']==t) for t in TASKS},
                                  'role':'historical reference; different n_action_steps, not the main training comparison'}
    data['limitations'] = [
        'One trained model per condition and one evaluation run; 25 layout seeds per task, each success is 4 percentage points.',
        'New collection changes training layouts to 1000–1049, expert feedback, placement/opening margins, retries, and sequence lengths; this is not an isolated recovery-data causal experiment.',
        'The known action_is_pad / actions_id_pad mismatch remains unchanged; this experiment does not test a padding-mask fix.',
        'Identical 25000 updates can represent different nominal epochs when dataset frame counts change. Training loss does not establish the cause of rollout failures.',
        'Failure stages, lift and XY-distance features are trace proxies. The final trace is before the last action and is rounded; near goal is not task success.',
        'Candidate diagnostic predicate counts use update-time ticks only, not the stale cached predicate in refresh-only terminal snapshots.',
        'Training/model changes and sampling may change stochastic trajectories even with matched initial layout seeds.',
        'McNemar statistics are exploratory and unadjusted for multiple task comparisons. Wall time is affected by early success, diagnostic overhead and load.']
    return data


def interpretation(data):
    row = data['overall']
    diff = row['candidate_successes']-row['baseline_successes']
    change = f'{abs(diff)}회 {"늘었습니다" if diff>0 else "줄었습니다"}' if diff else '같습니다'
    observation = f'동일한 250개 task·seed 쌍에서 새 학습 모델의 성공 수는 기존보다 {change}. 성공률 차이는 {row["delta_pp"]:+.1f}%p입니다.'
    failures = data['failure_stages']['candidate']
    biggest = max(failures,key=failures.get) if failures else None
    stage = f'남은 실패의 가장 큰 근사 분류는 {common.STAGES[biggest]}({failures[biggest]}회)입니다.' if biggest else '이번 250회 평가에서 실패가 관측되지 않았습니다.'
    if diff>0:
        next_step = '추가 평가 seed와 독립 학습 seed로 재현성을 확인합니다. 개선이 재현되면 같은 학습 배치·expert 조건에서 실패 후 구간의 포함 여부만 바꾼 실험으로 복구 자료의 기여를 분리합니다.'
    elif diff<0:
        next_step = '새 모델을 기본 모델로 채택하기 전에 성공→실패 쌍과 해당 과제의 수집 분포를 확인합니다. 복구 사례의 실제 비율과 접촉·놓기 구간을 검토하고, 동일 seed·expert 조건의 통제 실험 및 별도의 padding mask 수정 실험을 진행합니다.'
    else:
        next_step = '전체 성공 수의 이득은 확인되지 않았습니다. 과제별 상쇄와 전환 사례를 검토한 뒤, 같은 seed·expert 조건으로 복구 구간 포함 효과를 분리하거나 padding mask 수정을 별도로 검증합니다.'
    return observation, stage, next_step


def chart(data):
    parts = ['<svg viewBox="0 0 760 570" role="img" aria-labelledby="recovery-chart-title"><title id="recovery-chart-title">동일 25개 seed 과제별 성공 수: 기존 action50, 새 학습 action50, 기존 action10 참고</title>',
             '<rect width="760" height="570" fill="white"/><text x="65" y="20" font-size="13" fill="#607d8b">■ 기존 action50</text><text x="230" y="20" font-size="13" fill="#167e68">■ 새 학습 action50</text><text x="425" y="20" font-size="13" fill="#b98b45">■ 기존 action10 참고</text>']
    for i,task in enumerate(TASKS):
        y = 40+i*50
        parts.append(f'<text x="8" y="{y+24}" font-size="14">{task}</text>')
        values = [data['tasks'][task]['baseline_successes'],data['tasks'][task]['candidate_successes'],data['reference_action10']['tasks'][task]]
        for offset,value,color in zip([0,14,28],values,['#607d8b','#167e68','#b98b45']):
            parts.append(f'<rect x="65" y="{y+offset}" width="{value*20}" height="11" rx="2" fill="{color}"/><text x="{72+value*20}" y="{y+offset+10}" font-size="11">{value}/25</text>')
    return ''.join(parts)+'<text x="65" y="560" font-size="12">관측 비율이며 오차범위를 표시하지 않습니다. 성공 1회 = 4%p.</text></svg>'


def render_section(data,report,comparison):
    o, c, tr = data['overall'],data['collection'],data['training']
    observation, stage, next_step = interpretation(data)
    taskrows = ''.join(f'<tr data-recovery-task="{t}"><th>{t}</th><td>{r["baseline_successes"]}/25 ({r["baseline_rate"]:.0%})</td><td>{r["candidate_successes"]}/25 ({r["candidate_rate"]:.0%})</td><td>{r["delta_pp"]:+.0f}%p</td><td>{r["gains"]} / {r["losses"]}</td><td>{data["reference_action10"]["tasks"][t]}/25</td></tr>' for t,r in data['tasks'].items())
    collectionrows = ''.join(f'<tr><th>{t}</th><td>{r["frames"]:,}</td><td>{r["recovered_episodes"]}/50</td><td>{r["explicit_failure_episodes"]}/50</td><td>{r["retry_event_episodes"]}/50</td><td>{r["repeated_attempt_episodes"]}/50</td></tr>' for t,r in c['tasks'].items())
    stages = ''.join(f'<tr><th>{label}</th><td>{data["failure_stages"]["baseline"].get(key,0)}</td><td>{data["failure_stages"]["candidate"].get(key,0)}</td></tr>' for key,label in common.STAGES.items())
    mechanisms = ''.join(f'<tr><th>{r["task"]}</th><td>{escape(r["label"])}</td><td>{r["baseline"]}/25</td><td>{r["candidate"]}/25</td><td>{r["delta_count"]:+d}</td></tr>' for r in data['mechanisms'])
    changes = []
    for pair in data['pairs']:
        b,n = pair['baseline'],pair['candidate']
        if b['success'] != n['success']:
            changes.append(f'<tr><th>{pair["task"]}</th><td>{pair["seed"]}</td><td>{"실패 → 성공" if n["success"] else "성공 → 실패"}</td><td>{escape(common.STAGES.get(b["stage"],"성공"))} → {escape(common.STAGES.get(n["stage"],"성공"))}</td><td>{common.link(b["npz"],"기존 NPZ",report)} · {common.link(n["npz"],"새 모델 NPZ",report)}</td></tr>')
    diag = data['candidate_predicate_diagnostics']
    old = tr.get('original_training') or {}
    oldframes = old.get('dataset_frames')
    oldepochs = old.get('steps',0)*old.get('batch_size',0)/oldframes if oldframes else None
    oldtext = f'{oldframes:,}프레임, 명목상 {oldepochs:.3f} epoch' if oldframes else '이전 학습 메타데이터 없음'
    loss = tr['last_logged_metrics']
    losstext = f'마지막 로그: step {escape(loss["logged_step"])}, epch {loss["logged_epochs"]:.2f}, loss {loss["loss"]:.6g}.' if loss else '학습 로그에서 epoch/loss 기록을 찾지 못했습니다.'
    timingrows = ''.join(f'<tr><th>{label}</th><td>{data["timing"][k]["episode_wall_seconds"]/60:.1f}분</td><td>{data["timing"][k]["action_count"]:,}</td><td>{data["timing"][k]["expected_chunk_inferences"]:,}</td></tr>' for k,label in [('baseline','기존 action50'),('candidate','새 학습 action50')])
    sourceitems = [(comparison,'250쌍 비교·수집 집계 JSON'),(Path(data['sources']['candidate'])/'run.json','새 모델 평가 설정'),(Path(data['sources']['candidate'])/'results.json','새 모델 평가 결과'),(Path(data['sources']['baseline'])/'results.json','기존 action50 결과 (원본은 과제당 50회)'),(Path(data['sources']['action10'])/'results.json','기존 action10 참고 결과'),(Path(c['run'])/'run.json','수집 계획·변경 기록'),(Path(tr['manifest_path']),'새 학습 설정'),(Path(tr['info_path']),'병합 데이터셋 메타데이터'),(Path(__file__),'분석·검증·삽입 스크립트'),(common.CLASSIFIER,'동일 실패 분류기')]
    if tr['log']:
        sourceitems.append((Path(tr['log']),'학습 로그'))
    sources = ''.join('<li>'+common.link(p,label,report)+'</li>' for p,label in sourceitems)
    return f'''{START}
<section id="{SECTION_ID}" class="panel" data-paired-episodes="250" data-baseline-successes="{o['baseline_successes']}" data-candidate-successes="{o['candidate_successes']}" data-action10-reference-successes="{data['reference_action10']['successes']}">
<div class="eyebrow" style="color:#167e68">FOLLOW-UP · RECOVERY COLLECTION AND RETRAINING</div>
<h2>9. 복구 시연 수집 후 재학습: action50 평가</h2>
<p class="lede">{escape(observation)}</p>
<p>주 비교는 <b>기존 학습 action50 ↔ 새 수집 자료로 재학습한 action50</b>입니다. 양쪽 모두 25,000 step, chunk_size=50, n_action_steps=50이며 T1–T10 각 25회, seed 100000–100024, 같은 horizon을 사용했습니다. 기존 action10은 참고값입니다.</p>
<div class="callout">앞부분의 기존 500회 전체 수치와 분모를 구분합니다. 여기서는 기존 평가의 첫 25회/과제만 사용해 <b>{o['baseline_successes']}/250 ({o['baseline_rate']:.1%}) → {o['candidate_successes']}/250 ({o['candidate_rate']:.1%})</b>를 비교합니다. 기존 action10 참고: {data['reference_action10']['successes']}/250 ({data['reference_action10']['rate']:.1%}).</div>
<div class="cards"><div class="card"><div class="label">기존 action50</div><div class="metric">{o['baseline_rate']:.1%}</div><small>{o['baseline_successes']}/250</small></div><div class="card"><div class="label">새 학습 action50</div><div class="metric">{o['candidate_rate']:.1%}</div><small>{o['candidate_successes']}/250</small></div><div class="card"><div class="label">차이</div><div class="metric">{o['delta_pp']:+.1f}%p</div><small>같은 평가 seed</small></div><div class="card"><div class="label">실패→성공 / 성공→실패</div><div class="metric">{o['gains']} / {o['losses']}</div><small>둘 다 성공 {o['both_success']} · 둘 다 실패 {o['both_failure']}</small></div></div>
<h3>과제별 결과</h3><div class="chart">{chart(data)}</div><div class="scroll"><table><thead><tr><th>과제</th><th>기존 action50</th><th>새 학습 action50</th><th>차이</th><th>실패→성공 / 성공→실패</th><th>기존 action10 참고</th></tr></thead><tbody>{taskrows}</tbody></table></div>
<p class="caption">과제당 25회이므로 성공 1회가 4%p입니다. 전체 exact McNemar 양측 p={o['mcnemar_exact_two_sided_p']:.4g}, 불일치 쌍 {o['gains']+o['losses']}개. 한 번의 학습·평가 결과이고 다중 비교 보정이 없는 탐색적 통계입니다.</p>
<h3>실제로 복구 사례가 얼마나 포함됐나</h3>
<p>성공으로 끝난 500개 연속 시연 중 실패/재시도 근거가 있는 시연은 <b>{c['recovered_episodes']}/500 ({c['recovered_episodes']/500:.1%})</b>, 명시적 failed 이벤트가 있는 시연은 {c['explicit_failure_episodes']}/500입니다. 별도 보관된 미완료 시도 {c['archived_attempts']}개는 이 학습 집계에 포함하지 않았습니다. 수집 journal과 각 에피소드 이벤트 파일을 대조했습니다.</p>
<div class="scroll"><table><thead><tr><th>과제</th><th>프레임</th><th>복구 근거 있음</th><th>명시적 failed</th><th>retry 이벤트</th><th>attempt/cycle &gt;1</th></tr></thead><tbody>{collectionrows}</tbody></table></div>
<p class="caption">복구 근거는 이벤트 이름의 failed/retry 또는 attempt/cycle&gt;1 중 하나라도 있는 경우입니다. 여러 열에 중복 포함될 수 있습니다. 복구 가능한 expert로 수집한 모든 시연을 실제 실패 복구 시연으로 부르지 않습니다. 최종 성공·raw 판정, 에피소드 내 reset=0, 자기충돌 없음, seed1000–1049를 검증했습니다.</p>
<h3>학습 자료와 학습량</h3><p>새 병합 자료: {tr['episodes']}개 에피소드, <b>{tr['frames']:,}프레임</b>. {tr['steps']:,} update × batch {tr['batch_size']}는 프레임 수 기준 명목상 <b>{tr['nominal_frame_sampling_epochs']:.3f} epoch</b>입니다. 기존 자료는 {oldtext}입니다. 명목 epoch는 샘플 수/전체 프레임 수이며 모든 프레임을 균일하게 한 번씩 방문했다는 뜻은 아닙니다. {losstext} loss 감소만으로 실행 실패 원인이나 일반화 개선을 판단할 수 없습니다.</p>
<h3>실패 경향과 직접 계측</h3><p>{escape(stage)}</p><div class="grid2"><div class="scroll"><table><thead><tr><th>실패 단계 근사</th><th>기존</th><th>새 모델</th></tr></thead><tbody>{stages}</tbody></table></div><div class="scroll"><table><thead><tr><th>과제</th><th>추적 지표</th><th>기존</th><th>새 모델</th><th>횟수 차이</th></tr></thead><tbody>{mechanisms}</tbody></table></div></div>
<p class="caption">동일 분류기를 적용했습니다. 추적 지표 분모는 성공 포함 25회/과제입니다. 들기 미달은 초기 중심 대비 최대 상승 &lt;3cm, 목표 근접은 최종 기록 XY 거리 ≤10cm로 실제 성공과 다릅니다. T7 기준은 {common.DRAWER_THRESHOLD*1000:.3f}mm, ±0.05mm 반올림 경계를 별도 표시합니다. 마지막 trace는 마지막 action 적용 전이므로 최종 물리 상태와 다를 수 있습니다.</p>
<p>새 모델 실패 {diag['failures']}회 중 update 시점 raw predicate가 한 번도 참이 아니었던 경우 {diag['never_raw_true']}회, 한 번 이상 참이었던 경우 {diag['ever_raw_true']}회입니다. 래치 카운트가 시작됐으나 기준에 못 미친 실패는 {diag['started_incomplete_latch']}회, 진단 캡처 오류 항목은 {diag['capture_errors']}개입니다. baseline에는 이 계측이 없으므로 직접 조건 차이를 계산하지 않습니다. refresh-only 최종 스냅샷의 오래된 캐시 판정은 집계하지 않았습니다.</p>
<details><summary>결과가 전환된 {len(changes)}개 task·seed 쌍과 원자료</summary><div class="scroll"><table><thead><tr><th>과제</th><th>seed</th><th>전환</th><th>근사 분류</th><th>원자료</th></tr></thead><tbody>{''.join(changes) or '<tr><td colspan="5">전환 없음</td></tr>'}</tbody></table></div></details>
<h3>실행 비용</h3><div class="scroll"><table><thead><tr><th>조건</th><th>episode wall 합계</th><th>실행 action 수</th><th>기대 청크 추론 수</th></tr></thead><tbody>{timingrows}</tbody></table></div><p class="caption">기대 추론 수는 에피소드별 ceil(action 수/50)의 합이며 새 모델 실측 카운터와 대조했습니다. wall time은 조기 종료와 진단 계측·GPU 부하의 영향을 받으므로 순수 모델 지연 비교가 아닙니다.</p>
<h3>해석의 범위와 다음 확인</h3><p><span class="badge">관측</span>{escape(observation)} {escape(stage)}</p>
<p><span class="badge hypo">인과 한계</span>새 학습 자료의 배치 seed는 1000–1049이며 이전 수집 seed와 다릅니다. expert의 상태 피드백·배치/열림 여유·재시도, 시연 길이와 전체 프레임 수도 함께 달라졌습니다. 따라서 성공률 변화 전체를 복구 구간만의 효과로 분리할 수 없습니다. 과제당 25개 초기 배치와 학습 모델 하나의 결과입니다. 알려진 <code>action_is_pad</code>/<code>actions_id_pad</code> padding mask 불일치는 그대로 두었으므로 이 결과는 해당 버그 수정 효과를 검증하지 않습니다.</p>
<div class="callout"><b>권장 다음 단계</b><br>{escape(next_step)}</div>
<h3>출처와 검증</h3><p>새 평가 250개와 대응 baseline 250개 및 action10 참고 250개의 seed·성공 플래그·NPZ action·horizon을 검증했습니다. 각 모델 파일 해시를 실행 manifest와 대조했습니다. 원래 보고서와 action10 부록을 보존하고 이 절만 추가합니다. 분석 시각: {escape(data['created_at'])}.</p><ul class="sources">{sources}</ul>
</section>
{END}
'''


def strip_section(document):
    require(document.count(START) == document.count(END) and document.count(START)<=1, 'Malformed/duplicate recovery appendix markers')
    if START not in document:
        require(f'id="{SECTION_ID}"' not in document, 'Unmarked existing recovery section')
        return document
    first,last = document.index(START),document.index(END)+len(END)
    if document[last:last+1]=='\n':
        last += 1
    return document[:first]+document[last:]


class Validator(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tasks,self.links,self.sections = [],[],[]
    def handle_starttag(self,tag,attrs):
        a = dict(attrs)
        if 'data-recovery-task' in a:
            self.tasks.append(a['data-recovery-task'])
        if tag=='a':
            self.links.append(a['href'])
        if tag=='section' and a.get('id')==SECTION_ID:
            self.sections.append(a)


def validate_section(section,data,report,comparison):
    v = Validator()
    v.feed(section)
    require(v.tasks==TASKS and len(v.sections)==1, 'Section task rows/id invalid')
    expected = {'data-paired-episodes':'250','data-baseline-successes':str(data['overall']['baseline_successes']),
                'data-candidate-successes':str(data['overall']['candidate_successes']),
                'data-action10-reference-successes':str(data['reference_action10']['successes'])}
    require(all(v.sections[0].get(k)==value for k,value in expected.items()), 'HTML/JSON count mismatch')
    for href in v.links:
        u = urlparse(href)
        require(not u.scheme and not u.netloc, f'Unexpected external link: {href}')
        p = (report.parent/unquote(u.path)).resolve()
        require(p==comparison.resolve() or p.is_file(), f'Broken link: {href}')
    return {'ten_ordered_task_rows':True,'static_counts_match':True,'local_links_checked':len(v.links)}


def publish(report,section,data):
    comparison = report.parent/(STEM+'.json')
    with (report.parent/'.recovery_action50_append.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        old = report.read_text(encoding='utf-8')
        original = strip_section(old)
        require(original.count('<footer>')==1, 'Expected one footer insertion point')
        updated = original.replace('<footer>',section+'<footer>',1)
        require(strip_section(updated)==original, 'Original body preservation failure')
        validation = validate_section(section,data,report,comparison)
        backup = report.with_name(report.stem+'.before_recovery_action50_n25.html')
        if not backup.exists():
            with backup.open('x',encoding='utf-8') as stream:
                stream.write(original)
                stream.flush()
                common.os.fsync(stream.fileno())
        require(report.read_text(encoding='utf-8')==old, 'Report changed concurrently')
        validation.update(status='complete',episodes_per_condition=250,report_updated=True,
                          original_body_preserved=True,original_body_sha256=hashlib.sha256(original.encode()).hexdigest(),
                          backup=str(backup),backup_sha256=sha256(backup),section_id=SECTION_ID,
                          section_file=str(report.parent/FRAGMENT),report=str(report))
        data['publication_validation'] = validation
        common.atomic_write(comparison,json.dumps(data,ensure_ascii=False,indent=2)+'\n')
        common.atomic_write(report.parent/FRAGMENT,section)
        common.atomic_write(report,updated)
        require(strip_section(report.read_text())==original, 'Post-write preservation check failed')
        validation['report_sha256'] = sha256(report)
        common.atomic_write(comparison,json.dumps(data,ensure_ascii=False,indent=2)+'\n')
        common.atomic_write(report.parent/(STEM+'_validation.json'),json.dumps(validation,ensure_ascii=False,indent=2)+'\n')
        return validation


def run(args):
    paths = {key:common.resolved(getattr(args,key)) for key in ['baseline','action10','candidate','collection_run','dataset_root','training_run']}
    report = common.resolved(args.report)
    classifier = common.load_classifier()
    base,bm,bp = load_evaluation(paths['baseline'],50,50,classifier)
    ref,rm,rp = load_evaluation(paths['action10'],25,10,classifier)
    new,nm,np_ = load_evaluation(paths['candidate'],25,50,classifier)
    require(bm['model_sha256']==rm['model_sha256'] and bm['resolved_policy']==rm['resolved_policy'], 'Historical action10 does not use baseline model')
    require(nm['model_sha256']!=bm['model_sha256'], 'Candidate still uses old model weights')
    collection = load_collection(paths['dataset_root'],paths['collection_run'])
    training = load_training(paths['training_run'],collection,nm)
    paths.update(baseline_manifest=bp,action10_manifest=rp,candidate_manifest=np_)
    data = build_data(base,ref,new,paths,{'baseline':bm,'action10':rm,'candidate':nm},collection,training)
    section = render_section(data,report,report.parent/(STEM+'.json'))
    validation = publish(report,section,data)
    return {'status':'complete','overall':data['overall'],'validation':validation}


def self_test():
    spec = importlib.util.spec_from_file_location('recovery_report_test',HERE/'test_append_recovery_report.py')
    require(spec is not None and spec.loader is not None, 'Self-test module missing')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.run_test(__import__(__name__))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,default=common.BASELINE)
    p.add_argument('--action10',type=Path,default=common.CANDIDATE)
    for name in ['candidate','collection-run','dataset-root','training-run']:
        p.add_argument('--'+name,type=Path)
    p.add_argument('--report',type=Path,default=HERE/'failure_analysis.html')
    p.add_argument('--self-test',action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    for name in ['candidate','collection_run','dataset_root','training_run']:
        if getattr(args,name) is None:
            p.error('--'+name.replace('_','-')+' is required')
    print(json.dumps(run(args),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
