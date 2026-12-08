#!/usr/bin/env python3
"""Validate all500 action50 evaluations; distinguish the parent250 and baseline500 comparisons."""
from __future__ import annotations
import argparse
from collections import Counter
import fcntl
import html
import json
from pathlib import Path
import statistics
import numpy as np
import analyze_strategy_replacement as previous
from analyze_strategy_replacement import read, sha, require, paired, encoded, immutable_bytes, stage_counts

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT/'lightwheel_rby1_transfer'
RUN=ROOT/'vla/runs/expanded1000_balanced150k_20261207'
PARENT=ROOT/'vla/runs/drawer_clearance_balanced_20261205'
BASELINE=ROOT/'vla/runs/eval_smolvla_t1_t10'
BASE_MODEL=ROOT/'vla/runs/smolvla_t1_t10/checkpoints/025000/pretrained_model'
TASKS=[f'T{i}' for i in range(1,11)]
SEEDS=list(range(100000,100050))
PARENT_SEEDS=SEEDS[:25]
MODEL_MANIFEST='expanded1000_manifest.json'


def training_contract(dataset,manifest,training,config,baseline,original):
    require(dataset['episodes']==1000 and dataset['retained_episodes']==500
        and dataset['additional_episodes']==500,'Wrong1000 demonstration composition')
    task_indices=dataset['task_episode_indices']
    require(set(task_indices)==set(TASKS) and all(len(task_indices[t])==100 for t in TASKS)
        and sorted(i for t in TASKS for i in task_indices[t])==list(range(1000)), 'Not exactly100 unique episodes per task')
    require(manifest['schema']=='expanded1000-checkpoint-v1' and manifest['training_mode']=='official'
        and manifest['completed_steps']==150000 and manifest['dataset_episodes']==1000
        and manifest['retained_episodes']==500 and manifest['additional_episodes']==500
        and manifest['dataset_frames']==dataset['frames'],'Wrong final150k checkpoint provenance')
    require(manifest['action_representation']=='absolute_joint_targets_v1','Not absolute joint targets')
    for key in ('type','n_obs_steps','input_features','output_features','chunk_size','n_action_steps','max_state_dim',
        'max_action_dim','normalization_mapping','freeze_vision_encoder','train_expert_only','train_state_proj',
        'use_amp','adapt_to_pi_aloha','use_delta_joint_actions_aloha','num_steps','resize_imgs_with_padding'):
        require(config[key]==baseline[key],f'Original inference architecture changed: {key}')
    require(config['chunk_size']==config['n_action_steps']==50 and config['output_features']['action']['shape']==[16],
        'Not original16D action50')
    require(training['steps']==150000 and training['batch_size']==16 and training['seed']==1000
        and training['save_freq']==5000,'Wrong final training budget')
    for key in ('num_workers','log_freq','eval_freq','optimizer','use_policy_training_preset','rename_map'):
        require(training[key]==original[key],f'Unexpected training setting: {key}')
    require(training['scheduler']==dict(original['scheduler'],num_decay_steps=150000)
        and training['scheduler']['num_warmup_steps']==1000,'Wrong150k learning-rate trajectory')
    audit=manifest['training_config_audit'];sample=manifest['sampler_state']
    require(audit['status']=='PASS' and audit['original_forward_loss_unchanged'] is True
        and audit['action_representation']=='absolute_joint_targets_v1' and audit['training_steps']==150000
        and audit['batch_size']==16 and audit['training_seed']==1000,'Training audit failed')
    require(sample['consumed_samples']==2400000 and manifest['resume_sampler_exact'] is True
        and sample['task_sample_counts']==[240000]*10,'Actual consumed stream is not150k task-balanced')


def checkpoint_identity(run,full_dataset=True):
    from prepare_expanded1000 import check_manifest,DATASET_REL,PUBLIC_SHA,BASE_REVISION
    from train_expanded1000 import verify_checkpoint
    run=Path(run).resolve();dataset=check_manifest(run,full=full_dataset)
    model=run/'train/checkpoints/150000/pretrained_model'
    manifest=verify_checkpoint(model,run,read(run/DATASET_REL/'meta/stats.json'),'official')
    training=read(model/'train_config.json');config=read(model/'config.json')
    training_contract(dataset,manifest,training,config,read(BASE_MODEL/'config.json'),read(BASE_MODEL/'train_config.json'))
    require(manifest['initial_policy_sha256']==PUBLIC_SHA and manifest['initial_policy_revision']==BASE_REVISION,
        'Initial public base differs')
    require(manifest['stats_sha256']==sha(run/DATASET_REL/'meta/stats.json'),'Statistics changed')
    require(manifest['training_config_sha256']==sha(model/'train_config.json')
        and manifest['config_sha256']==sha(model/'config.json'),'Model configuration changed')
    for marker in ('joint_delta_manifest.json','gt_pose_config.json','observer_config.json','observer.safetensors'):
        require(not(model/marker).exists(),f'Unexpected adapter: {marker}')
    status=read(run/'train/training_status.json')
    require(status['status']=='complete' and status['step']==status['steps']==150000
        and status['training_mode']=='official','Training incomplete')
    return dict(policy_path=str(model),model_sha256=manifest['model_sha256'],config_sha256=manifest['config_sha256'],
        training_config_sha256=manifest['training_config_sha256'],processor_sha256=manifest['processor_sha256'],
        stats_sha256=manifest['stats_sha256'],checkpoint_manifest_sha256=sha(model/MODEL_MANIFEST),
        dataset_manifest_sha256=sha(run/'dataset_manifest.json'),dataset_frames=dataset['frames'],dataset_episodes=1000,
        retained_episodes=500,additional_episodes=500,initial_policy_sha256=PUBLIC_SHA,completed_steps=150000,
        training_attempt=manifest['attempt'],resume_from_step=manifest['resume_from_step'],
        resume_sampler_exact=True,sampler_state=manifest['sampler_state'])


def outcomes(rows,task,seeds):
    require(len(rows)==len(seeds) and [r['seed'] for r in rows]==seeds
        and all(r['task']==task and type(r['success']) is bool for r in rows),'Wrong task/seed inventory or outcomes')
    return [r['success'] for r in rows]


def validate_metadata(metadata,checkpoint,task,horizon):
    expected=dict(task=task,seeds=SEEDS,horizon_steps=horizon,fps=15,chunk_size=50,n_action_steps=50)
    require(all(metadata.get(k)==v for k,v in expected.items()),'Evaluation must cover exact50 seeds/action50')
    for key in ('policy_path','model_sha256','config_sha256','processor_sha256','checkpoint_manifest_sha256'):
        require(metadata[key]==checkpoint[key],f'Evaluation checkpoint differs: {key}')
    sources=metadata['source_sha256'];required={'eval_smolvla_instrumented.py','sim_env.py','eval_diagnostics.py',
        'rby1_format.py','success_original.py','original_predicates.py'}
    require(required<={Path(p).name for p in sources},'Missing original environment/predicate source binding')
    for path,digest in sources.items():
        require(Path(path).is_absolute() and sha(path)==digest,f'Evaluation source changed: {path}')


def episode_check(path,row,horizon,predicate_sha):
    result=previous.episode_check(path,row,horizon)
    with np.load(path,allow_pickle=False) as data:
        trace=[json.loads(str(x)) for x in data['trace']]
        diagnostics=[json.loads(str(x)) for x in data['diagnostics']]
        terminal=json.loads(str(data['terminal_diagnostics']));metadata=json.loads(str(data['diagnostic_metadata']))
        require(metadata['task']==row['task'] and metadata['schema_version']==1
            and metadata['mapping']['predicate_sha256']==predicate_sha,'Original predicate identity differs')
        for frame in trace:
            require(all(key in frame for key in ('tcp_left','tcp_right','open_left','open_right')),'Missing observable trace')
            require(all(np.isfinite(np.asarray(v,dtype=float)).all() for v in frame.values()),'Nonfinite trace')
        for i,d in enumerate(diagnostics):
            require(d['schema_version']==1 and d['cached_predicate_matches_snapshot'] is True
                and d['capture_performs_refresh'] is False and d['capture_performs_success_update'] is False,
                'Diagnostic capture changed original predicate timing')
            require(type(d['raw_predicate']) is bool and type(d['success_original']) is bool
                and d['snapshot']['predicate']==d['raw_predicate']
                and d['snapshot']['success_original']==d['success_original'], 'Predicate/snapshot mismatch')
            require(d['success_original']==(row['success'] and i==len(diagnostics)-1),'Unexpected early success/latch')
        require(row['raw_predicate_true_frames']==sum(d['raw_predicate'] for d in diagnostics), 'Predicate count differs')
        require(terminal['task']==row['task'] and terminal['control_step']==row['steps']
            and terminal['success_original']==row['success'],'Terminal identity differs')
        if row['success']:require(terminal==diagnostics[-1],'Success terminal must be original latched diagnostic')
        else:require(terminal['cached_predicate_matches_snapshot'] is False,'Failure terminal refresh timing differs')
    return result


def validate_task(run,task,checkpoint=None,save=True):
    run=Path(run).resolve();require(task in TASKS,'Unknown task');checkpoint=checkpoint or checkpoint_identity(run)
    folder=run/'eval'/task;rows,summary,metadata=(read(folder/f) for f in ('episodes.json','summary.json','evaluation_manifest.json'))
    frozen=read(run/'immutable_manifest.json')
    require(metadata['source_sha256']==frozen['source_sha256'],'Evaluation sources differ from frozen experiment')
    horizon_path=PROJECT/'vla_lab/eval_horizons.json';horizon=int(read(horizon_path)[task])
    horizon_sha=frozen['source_sha256'].get(str(horizon_path),frozen['input_sha256'].get(str(horizon_path)))
    require(horizon_sha==sha(horizon_path),'Original horizons not pinned')
    validate_metadata(metadata,checkpoint,task,horizon);values=outcomes(rows,task,SEEDS)
    require(summary['episodes']==50 and summary['task']==task and summary['policy_path']==checkpoint['policy_path']
        and summary['horizon_steps']==horizon and summary['seeds']==[SEEDS[0],SEEDS[-1]],'Incomplete or wrong task summary')
    require(summary['chunk_size']==summary['n_action_steps']==50 and summary['diagnostic_schema']=='success-snapshot-v1'
        and summary['successes']==sum(values),'Wrong summary protocol or success count')
    require(all(r['chunk_size']==r['n_action_steps']==50 for r in rows),'Per-episode execution differs')
    require({p.name for p in folder.glob('episode_seed*.npz')}=={f'episode_seed{s}.npz' for s in SEEDS},'Extra or missing trajectories')
    predicate=PROJECT/'scripts/vendor/original_predicates.py'
    require(metadata['source_sha256'].get(str(predicate))==sha(predicate),'Original predicate not frozen')
    checks=[episode_check(folder/f"episode_seed{r['seed']}.npz",r,horizon,sha(predicate)) for r in rows]
    require(summary['inference_count']==sum(r['inference_count'] for r in rows),'Summary inference count differs')
    result=dict(status='PASS',task=task,episodes=50,successes=sum(values),checkpoint=checkpoint,
        summary_sha256=sha(folder/'summary.json'),episodes_sha256=sha(folder/'episodes.json'),
        evaluation_manifest_sha256=sha(folder/'evaluation_manifest.json'),episode_checks=checks)
    path=folder/'validation.json'
    if path.exists():require(read(path)==result,'Previously validated task changed')
    if save:immutable_bytes(path,encoded(result))
    return result


def task_statistics(rows_by_task,seeds):
    require(set(rows_by_task)==set(TASKS),'Missing or extra tasks')
    counts={t:sum(outcomes(rows_by_task[t],t,seeds)) for t in TASKS};rates=[counts[t]/len(seeds) for t in TASKS]
    return dict(episodes=len(TASKS)*len(seeds),successes=sum(counts.values()),success_rate=statistics.mean(rates),
        task_rate_mean_percent=100*statistics.mean(rates),task_rate_population_sd_pp=100*statistics.pstdev(rates),
        ddof=0,dispersion_scope='Between ten task rates; not repeated-training-seed SD or a confidence interval',
        episodes_per_task=len(seeds),seeds=seeds,task_successes=counts)


def reference_rows(run,frozen):
    def pin(path):
        require(frozen['input_sha256'].get(str(path))==sha(path),f'Reference input changed or not frozen: {path}')
    for path in (PARENT/'status.json',PARENT/'analysis/comparison.json',PARENT/'dataset_manifest.json'):pin(path)
    require(read(PARENT/'status.json')['status']=='complete','Parent incomplete')
    report=read(PARENT/'analysis/comparison.json')
    require(report['status']=='complete' and report['combined']['episodes']==250
        and report['combined']['candidate_successes']==213,'Wrong parent reference')
    receipts={r['task']:r for r in report['validation']};require(set(receipts)==set(TASKS),'Missing parent validation')
    old={};baseline={}
    for task in TASKS:
        folder=PARENT/'eval'/task;receipt=receipts[task]
        require(receipt['status']=='PASS' and receipt['episodes']==25,'Parent receipt incomplete')
        for filename,key in (('episodes.json','episodes_sha256'),('summary.json','summary_sha256'),('evaluation_manifest.json','evaluation_manifest_sha256')):
            path=folder/filename;pin(path);require(sha(path)==receipt[key],'Parent validated artifact changed')
        old[task]=read(folder/'episodes.json');outcomes(old[task],task,PARENT_SEEDS)
        require([x['seed'] for x in receipt['episode_checks']]==PARENT_SEEDS,'Parent trajectory inventory differs')
        for x in receipt['episode_checks']:
            path=folder/f"episode_seed{x['seed']}.npz";pin(path);require(sha(path)==x['artifact_sha256'],'Parent trajectory changed')
        parent_sources=read(folder/'evaluation_manifest.json')['source_sha256']
        for name in ('eval_smolvla_instrumented.py','sim_env.py','eval_diagnostics.py','rby1_format.py','success_original.py','original_predicates.py'):
            paths=[p for p in parent_sources if Path(p).name==name];require(len(paths)==1,'Missing parent environment source')
            require(frozen['source_sha256'].get(paths[0])==parent_sources[paths[0]],'Parent comparison environment differs')
        for path in (BASELINE/task/'episodes.json',BASELINE/task/'summary.json'):pin(path)
        baseline[task]=read(BASELINE/task/'episodes.json');outcomes(baseline[task],task,SEEDS)
        for seed in SEEDS:pin(BASELINE/task/f'episode_seed{seed}.npz')
        summaries=[read(p/'summary.json') for p in (folder,BASELINE/task,run/'eval'/task)]
        require(len({v['horizon_steps'] for v in summaries})==1,'Reference horizon differs')
        for summary,rows,count in ((summaries[0],old[task],25),(summaries[1],baseline[task],50)):
            require(summary['task']==task and summary['episodes']==count
                and summary['successes']==sum(r['success'] for r in rows),'Reference summary/outcomes differ')
    require(sum(sum(outcomes(old[t],t,PARENT_SEEDS)) for t in TASKS)==213,'Parent success total differs')
    require(sum(sum(outcomes(baseline[t],t,SEEDS)) for t in TASKS)==274,'Original baseline500 total differs')
    return old,baseline,dict(parent_run=str(PARENT),parent_comparison_sha256=sha(PARENT/'analysis/comparison.json'),
        parent_available_episodes=250,parent_scope='Only first25 seeds per task; no parent500 result is inferred',
        original_baseline_run=str(BASELINE),original_baseline_available_episodes=500)


def render(report):
    require(report['status']=='complete' and report['full_evaluation']['episodes']==500
        and report['parent_paired250']['episodes']==250 and report['baseline_paired500']['episodes']==500,
        'No final report from incomplete or mixed-denominator evaluation')
    full=report['full_evaluation'];parent=report['parent_paired250'];base=report['baseline_paired500'];rows=[]
    for task,value in report['tasks'].items():
        p=value['parent_paired25'];b=value['baseline_paired50'];f=value['full_evaluation']
        rows.append(f"<tr><td>{task}</td><td>{b['baseline_successes']}/50</td><td>{f['successes']}/50</td>"
            f"<td>{p['baseline_successes']}/25</td><td>{p['candidate_successes']}/25</td><td>{p['difference_pp']:+.1f}%p</td>"
            f"<td>{p['failure_to_success']} / {p['success_to_failure']}</td></tr>")
    failtables=[]
    for name,arms in report['failure_stages'].items():
        labels=list(arms);stages=sorted(set().union(*(set(v) for v in arms.values())))
        table=''.join('<tr><td>'+html.escape(s)+'</td>'+''.join(f'<td>{arms[a].get(s,0)}</td>' for a in labels)+'</tr>' for s in stages)
        failtables.append(f'<h3>{html.escape(name)}</h3><table><tr><th>진단 분류</th>'+''.join('<th>'+html.escape(a)+'</th>' for a in labels)+f'</tr>{table}</table>')
    return f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>1,000개 시연·150k 학습 평가</title>
<style>body{{max-width:1100px;margin:32px auto;padding:0 20px;font-family:system-ui;line-height:1.65}}table{{border-collapse:collapse;width:100%;margin:18px 0}}td,th{{border:1px solid #bbb;padding:8px;text-align:left}}th{{background:#eef3f6}}</style></head><body>
<h1>기존 500개 + 신규 500개 시연, 태스크 균등 150k 학습</h1><p>{html.escape(report['created_at'])}</p>
<p>태스크당 100개, 합계 1,000개 시연·{report['checkpoint']['dataset_frames']:,}프레임으로 공개 base에서 새로 학습했다.
150,000 업데이트, batch 16, 학습 seed 1000, warmup 1,000·cosine decay 150,000이다. 실제 소비 표본은 총 2,400,000개, 태스크당 240,000개다.
입력 RGB3·현재 상태16·언어와 50×16 절대 행동, 실행 길이50, 15Hz 및 원래 환경·성공 판정·horizon을 유지했다. GT·관측기·증분 행동을 추가하지 않았다.</p>
<h2>전체 500회 결과</h2><p><strong>{full['successes']}/500, {100*full['success_rate']:.1f}%.</strong>
T1–T10 각50회, seed 100000–100049다. 태스크율 평균 ± 태스크 간 모집단 SD(ddof=0)는 {full['task_rate_mean_percent']:.2f}% ± {full['task_rate_population_sd_pp']:.2f}%p다.
반복 학습 seed의 표준편차나 평균의 신뢰구간이 아니다.</p>
<h2>직전 100k와 비교 가능한 250쌍</h2><p>직전 모델은 각25회만 평가되어 앞25개 seed 100000–100024의 교집합만 비교한다.
직전 {parent['baseline_successes']}/250 → 신규 {parent['candidate_successes']}/250, {parent['difference_pp']:+.1f}%p.
실패→성공 {parent['failure_to_success']}쌍, 성공→실패 {parent['success_to_failure']}쌍, exact McNemar p={parent['mcnemar_exact_two_sided_p']:.6g}.
직전 모델의 뒤25개 성적이나 전체500회 성적을 추정하지 않았다.</p>
<h2>원래 Baseline의 전체 500쌍과 비교</h2><p>원래 Baseline {base['baseline_successes']}/500 → 신규 {base['candidate_successes']}/500,
{base['difference_pp']:+.1f}%p, 실패→성공 {base['failure_to_success']}쌍·성공→실패 {base['success_to_failure']}쌍,
exact p={base['mcnemar_exact_two_sided_p']:.6g}. 원래 데이터·추출 방식·학습 예산이 다른 역사적 기준이다.</p>
<table><tr><th>태스크</th><th>원래 Baseline</th><th>신규 전체</th><th>직전100k 앞25</th><th>신규 앞25</th><th>앞25 차이</th><th>앞25 개선/악화 쌍</th></tr>{''.join(rows)}</table>
<h2>같은 범위의 실패 분포</h2>{''.join(failtables)}<p>양쪽을 같은 사후 trace 분류기로 다시 집계했다. 공식 성공을 다시 정의하지 않는다.
T7/T9의 선행 서랍 실패가 그릇 파지 실패로 표시될 수 있어, 라벨만으로 실제 파지·관절 추종·충돌 원인을 확정하지 않는다.</p>
<h2>비교 한계</h2><ul>{''.join('<li>'+html.escape(x)+'</li>' for x in report['comparison_limits'])}</ul>
<p><a href="comparison.json">전체 수치·개별 실패·모델 및 데이터 검증 근거</a></p></body></html>'''


def analyze(run=RUN):
    from prepare_expanded1000 import cancelled,now
    run=Path(run).resolve();cancelled(run);checkpoint=checkpoint_identity(run)
    frozen=read(run/'immutable_manifest.json');protocol=read(run/'experiment_protocol.json')
    require(frozen['input_sha256'].get(str(run/'experiment_protocol.json'))==sha(run/'experiment_protocol.json'),'Protocol changed')
    require(protocol['training']['steps']==150000 and protocol['evaluation']['episodes_per_task']==50
        and protocol['evaluation']['n_action_steps']==50,'Wrong150k/50 evaluation protocol')
    validations=[validate_task(run,t,checkpoint,save=False) for t in TASKS]
    old,baseline,reference=reference_rows(run,frozen)
    current={t:read(run/'eval'/t/'episodes.json') for t in TASKS};first={t:current[t][:25] for t in TASKS}
    full=task_statistics(current,SEEDS);first_stats=task_statistics(first,PARENT_SEEDS);results={}
    counters={name:{arm:Counter() for arm in arms} for name,arms in {
        'parent_paired250':('parent100k_first25','expanded150k_first25'),
        'baseline_paired500':('original_baseline50','expanded150k50')}.items()}
    for task in TASKS:
        cancelled(run);b=outcomes(baseline[task],task,SEEDS);p=outcomes(old[task],task,PARENT_SEEDS);c=outcomes(current[task],task,SEEDS)
        entry=dict(full_evaluation=dict(episodes=50,successes=sum(c),success_rate=sum(c)/50),
            parent_paired25=paired(p,c[:25]),baseline_paired50=paired(b,c),failure_stages={},failure_details={})
        for arm,folder,rows in (('parent100k_first25',PARENT/'eval'/task,old[task]),
            ('original_baseline50',BASELINE/task,baseline[task]),('expanded150k50',run/'eval'/task,current[task])):
            counts,details,_=stage_counts(folder,rows);entry['failure_stages'][arm]=counts;entry['failure_details'][arm]=details
        subset=[d for d in entry['failure_details']['expanded150k50'] if d['seed'] in PARENT_SEEDS]
        entry['failure_details']['expanded150k_first25']=subset
        entry['failure_stages']['expanded150k_first25']=dict(Counter(x['stage'] for x in subset))
        for scope,arms in counters.items():
            for arm in arms:arms[arm].update(entry['failure_stages'][arm])
        results[task]=entry
    flatten=lambda table,seeds:[v for task in TASKS for v in outcomes(table[task],task,seeds)]
    parent_pair=paired(flatten(old,PARENT_SEEDS),flatten(first,PARENT_SEEDS))
    base_pair=paired(flatten(baseline,SEEDS),flatten(current,SEEDS))
    require(parent_pair['episodes']==250 and parent_pair['baseline_successes']==213
        and base_pair['episodes']==500 and base_pair['baseline_successes']==274,'Comparison denominators changed')
    existing=run/'analysis/comparison.json';created=read(existing)['created_at'] if existing.exists() else now()
    report=dict(schema='expanded1000-150k-comparison-v1',status='complete',created_at=created,experiment=run.name,
        full_evaluation=full,first25_evaluation=first_stats,combined=full,parent_paired250=parent_pair,
        baseline_paired500=base_pair,tasks=results,checkpoint=checkpoint,validation=validations,reference=reference,
        protocol=protocol,protocol_sha256=sha(run/'experiment_protocol.json'),
        failure_stages={scope:{arm:dict(c) for arm,c in arms.items()} for scope,arms in counters.items()},comparison_limits=[
            '직전500개/100k에서1000개/150k로 데이터 수와 업데이트 예산이 함께 바뀌었다. 정규화 통계와 LR 감소 기간도 달라 각 요인의 효과를 분리하지 못한다.',
            '직전100k 모델은 태스크당25회만 있으므로 주 비교는 교집합250쌍이다. 신규 전체500회 성공률과 직전250회 성공률의 차이를 짝 효과로 보고하지 않는다.',
            '원래 Baseline은500회가 있지만 시연·추출 방식·학습 예산도 다른 역사적 기준이다.',
            '단일 학습 seed와 layout당 한 rollout이다. 공개 평가 seed를 반복 진단에 사용해 독립 holdout 일반화나 학습 seed 분산을 검증하지 못한다.',
            '동일 layout에서도 물리·렌더링·정책 난수와 GPU 수치 연산의 완전 동일성은 보장하지 않는다.',
            '태스크율 표준편차는10개 태스크 간 모집단 SD(ddof=0)다. 반복 학습·평가의 SD나 신뢰구간이 아니다.',
            'exact McNemar는 두 고정 모델의 동일 layout 짝을 비교하며 태스크별 다중비교 보정은 없다. 실패 분류는 공식 성공 판정이나 물리 원인 판정을 대체하지 않는다.'])
    for value in validations:immutable_bytes(run/'eval'/value['task']/'validation.json',encoded(value))
    immutable_bytes(existing,encoded(report));immutable_bytes(run/'analysis/report.html',render(report).encode());return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,default=RUN);p.add_argument('--task',choices=TASKS)
    a=p.parse_args();run=a.run.resolve();require(run.is_dir(),'Run directory missing')
    from prepare_expanded1000 import cancelled
    cancelled(run)
    with (run/'analysis.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);result=validate_task(run,a.task) if a.task else analyze(run)
    print(json.dumps({k:result[k] for k in ('status','task','episodes','successes')} if a.task else result['full_evaluation'],ensure_ascii=False))

if __name__=='__main__':main()
