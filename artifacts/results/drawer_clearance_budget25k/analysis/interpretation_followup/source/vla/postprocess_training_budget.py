#!/usr/bin/env python3
"""Add evidence-separated interpretation after250 paired evaluations; preserve frozen reports."""
from __future__ import annotations
import argparse
from collections import Counter
import fcntl
import hashlib
import html
import json
import math
from pathlib import Path
import statistics
from analyze_strategy_replacement import encoded, immutable_bytes, paired, require, sha

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'vla/runs/drawer_clearance_budget25k_20261206'
REFERENCE=ROOT/'vla/runs/drawer_clearance_balanced_20261205'
TASKS=tuple(f'T{i}' for i in range(1,11))
SEEDS=list(range(100000,100025))


def read(path):return json.loads(Path(path).read_text())


def paired_cases(task,reference,current,failure_details):
    """Pair official outcomes, retaining existing diagnostic reasons without causal relabeling."""
    for rows in (reference,current):
        require(len(rows)==25 and [r['seed'] for r in rows]==SEEDS
            and all(r['task']==task and type(r['success']) is bool for r in rows),'Wrong task/paired seeds/outcomes')
    by_arm={}
    for arm,rows in (('reference100k',reference),('control25k',current)):
        details=failure_details[arm]
        require(len({r['seed'] for r in details})==len(details),'Duplicate failure detail')
        by_arm[arm]={r['seed']:r for r in details}
        require(set(by_arm[arm])=={r['seed'] for r in rows if not r['success']}
            and all(r['task']==task and isinstance(r['reason'],str) and isinstance(r['stage'],str) for r in details),
            'Failure detail does not cover exactly the failed episodes')
    counts=Counter();cases=[]
    for a,b in zip(reference,current):
        kind='both_success' if a['success'] and b['success'] else '100k_only_success' if a['success'] else '25k_only_success' if b['success'] else 'both_failure'
        counts[kind]+=1
        cases.append(dict(seed=a['seed'],outcome=kind,reference100k_success=a['success'],control25k_success=b['success'],
            reference100k_failure=by_arm['reference100k'].get(a['seed']),control25k_failure=by_arm['control25k'].get(a['seed'])))
    return dict(outcomes={k:counts[k] for k in ('both_success','100k_only_success','25k_only_success','both_failure')},
        paired=paired([r['success'] for r in reference],[r['success'] for r in current]),cases=cases)


def metric_rows(path,steps):
    rows=[json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    require([r['step'] for r in rows]==[1,*range(100,steps+1,100)],'Unexpected logged training steps')
    require(all(math.isfinite(r[k]) and r[k]>0 for r in rows for k in ('loss','learning_rate','gradient_norm')),'Invalid metric values')
    require(all(r['consumed_samples']==r['step']*16 for r in rows),'Training sample count differs')
    require(rows[-1]['task_sample_counts']==[steps*16//10]*10,'Final task counts differ')
    return rows


def validate_curves(summary,rows25,rows100):
    reference={r['step']:r for r in rows100}
    require(summary['same_first400000_sample_order'] is True,'Missing shared sample order evidence')
    require(all(r['actual_index_chain_sha256']==reference[r['step']]['actual_index_chain_sha256'] for r in rows25),
        'Actual consumed sample prefix differs')
    for label,rows,steps in (('25k',rows25,25000),('100k',rows100,100000)):
        s=summary[label];last=rows[-1]
        expected=dict(steps=steps,logged_points=len(rows),final_batch_loss=last['loss'],
            last10_logged_loss_mean=statistics.mean(r['loss'] for r in rows[-10:]),
            last10_logged_loss_median=statistics.median(r['loss'] for r in rows[-10:]),
            final_learning_rate=last['learning_rate'],elapsed_seconds_to_final_update=last['elapsed_seconds'])
        for key,value in expected.items():
            require(math.isclose(s[key],value,rel_tol=1e-12,abs_tol=1e-15),f'Training curve summary mismatch: {label}/{key}')
    for key in ('step','loss','learning_rate'):
        require(summary['100k_at_step25000'][key]==reference[25000][key],'Shared25k metric differs')
    return dict(update_counts={'25k':25000,'100k':100000},consumed_samples={'25k':400000,'100k':1600000},
        consumed_samples_per_task={'25k':40000,'100k':160000},sample_exposure_ratio=4.,
        learning_rate_at_step25000={'25k':rows25[-1]['learning_rate'],'100k':reference[25000]['learning_rate'],
            'ratio100k_to25k':reference[25000]['learning_rate']/rows25[-1]['learning_rate']},
        batch_loss_at_step25000={'25k':rows25[-1]['loss'],'100k':reference[25000]['loss']},
        last10_logged_batch_loss_mean={label:summary[label]['last10_logged_loss_mean'] for label in ('25k','100k')},
        loss_scope='One current minibatch loss recorded approximately every100 updates; not validation loss or full-update average')


def anchor_coverage(reference, expected400k, expected_final):
    """Count distinct training anchor indices; validate the regenerated actual sample chains."""
    import numpy as np
    from task_balanced_sampler import sampler_from_dataset
    from prepare_drawer_budget25k import DATASET_REL
    sampler=sampler_from_dataset(reference/DATASET_REL,total_samples=1600000,expected_frames=226547)
    indices=sampler.indices_at(0,1600000);chain='0'*64;prefix=None
    for i in range(0,len(indices),16):
        batch=indices[i:i+16].astype('<i8',copy=False);tasks=sampler.task_indices[batch].astype('<i8',copy=False)
        chain=hashlib.sha256(bytes.fromhex(chain)+batch.tobytes()+tasks.tobytes()).hexdigest()
        if i+16==400000:prefix=chain
    require(prefix==expected400k and chain==expected_final,'Anchor coverage stream differs from actual training')
    result={}
    for task in range(10):
        eligible=len(sampler.pools[task]);counts=[len(np.unique(ix[sampler.task_indices[ix]==task])) for ix in (indices[:400000],indices)]
        result[f'T{task+1}']=dict(eligible_frames=eligible,unique25k=counts[0],unique100k=counts[1],
            fraction25k=counts[0]/eligible,fraction100k=counts[1]/eligible)
    return dict(total_eligible_frames=226547,unique25k=len(np.unique(indices[:400000])),unique100k=len(np.unique(indices)),
        tasks=result,eligible_pool_sha256=sampler.pool_sha256,
        scope='Distinct sampled anchor frame indices; not unique future50 action labels or complete visual-state coverage')


def build(run):
    run=Path(run).resolve();sources={}
    def load(path):
        path=Path(path);value=read(path);sources[str(path)]=sha(path);return value
    def pin(path):sources[str(Path(path))]=sha(path)
    state=load(run/'status.json')
    require(state['status']=='complete','Wait for the original pipeline to complete all250 evaluations')
    require(load(run/'stages/analysis.json')['status']=='PASS','Original analysis has not passed')
    report=load(run/'analysis/comparison.json');reference=load(REFERENCE/'analysis/comparison.json')
    require(report['status']==reference['status']=='complete' and report['combined']['episodes']==reference['combined']['episodes']==250,
        'Both comparisons must cover250 episodes')
    require(load(REFERENCE/'status.json')['status']=='complete','Reference pipeline incomplete')
    require(report['reference']['comparison_sha256']==sha(REFERENCE/'analysis/comparison.json'),'Reference comparison receipt changed')
    base=run/'analysis/report.html';pin(base)
    dataset=load(run/'dataset_manifest.json');parent_dataset=load(REFERENCE/'dataset_manifest.json')
    require(dataset['same_content'] is True and dataset['reference_dataset_manifest_sha256']==sha(REFERENCE/'dataset_manifest.json')
        and dataset['episodes']==parent_dataset['episodes']==500 and dataset['frames']==parent_dataset['frames']==226547
        and dataset['files']==parent_dataset['files'] and dataset['provenance']==parent_dataset['provenance'], 'Identical dataset evidence differs')
    models={};configs={}
    for label,directory,steps,name in (
        ('25k',run/'train/checkpoints/025000/pretrained_model',25000,'drawer_budget25k_manifest.json'),
        ('100k',REFERENCE/'train/checkpoints/100000/pretrained_model',100000,'drawer_clearance_balanced_manifest.json')):
        models[label]=load(directory/name);configs[label]=load(directory/'train_config.json')
        m=models[label];require(m['training_mode']=='official' and m['completed_steps']==configs[label]['steps']==steps,'Training is incomplete')
        require(sha(directory/'train_config.json')==m['training_config_sha256'],'Training configuration changed')
        expected=report['checkpoint'] if label=='25k' else reference['checkpoint']
        require(sha(directory/name)==expected['checkpoint_manifest_sha256'] and m['model_sha256']==expected['model_sha256'],'Final model receipt differs')
        train_status=load((run if label=='25k' else REFERENCE)/'train/training_status.json')
        require(train_status['status']=='complete' and train_status['step']==train_status['steps']==steps,'Training completion status differs')
    require(models['25k']['initial_policy_sha256']==models['100k']['initial_policy_sha256']
        and models['25k']['stats_sha256']==models['100k']['stats_sha256']==dataset['statistics_sha256'], 'Initialization/statistics differ')
    for label,decay in (('25k',25000),('100k',100000)):
        cfg=configs[label]
        require(cfg['batch_size']==16 and cfg['seed']==1000 and cfg['scheduler']['num_decay_steps']==decay
            and cfg['scheduler']['num_warmup_steps']==1000 and cfg['policy']['chunk_size']==cfg['policy']['n_action_steps']==50,'Protocol differs')
    prefix=load(run/'sampling_prefix_check.json')
    require(prefix==models['25k']['sample_prefix_check'] and sha(run/'sampling_prefix_check.json')==models['25k']['sampling_prefix_check_sha256']
        and prefix['status']=='PASS' and prefix['compared_samples']==400000 and prefix['task_sample_counts']==[40000]*10,'Prefix receipt differs')
    curves_path=run/'analysis/training_curves/summary.json';curves=load(curves_path)
    rows={}
    for label,folder,steps in (('25k',run,25000),('100k',REFERENCE,100000)):
        path=folder/'train/metrics.jsonl';pin(path)
        require(curves['sources'][label]==dict(path=str(path),sha256=sha(path)),'Training curves source changed')
        rows[label]=metric_rows(path,steps)
        require(rows[label][-1]['actual_index_chain_sha256']==models[label]['sampler_state']['actual_index_chain_sha256'], 'Final metric/checkpoint sample chain differs')
    require(prefix['reference_metrics_sha256']==sha(REFERENCE/'train/metrics.jsonl')
        and prefix['first400k_chain_sha256']==prefix['reference_first400k_chain_sha256']==rows['25k'][-1]['actual_index_chain_sha256'], 'Actual prefix identity differs')
    training=validate_curves(curves,rows['25k'],rows['100k'])
    coverage=anchor_coverage(REFERENCE,rows['25k'][-1]['actual_index_chain_sha256'],rows['100k'][-1]['actual_index_chain_sha256'])
    pin(ROOT/'vla/task_balanced_sampler.py')
    graph=run/'analysis/training_curves/training_25k_vs_100k.png';require(graph.is_file() and graph.stat().st_size>0,'Training plot missing');pin(graph)
    task_results={};totals=Counter();stage_totals={a:Counter() for a in ('reference100k','control25k')}
    validation={r['task']:r for r in report['validation']};reference_validation={r['task']:r for r in reference['validation']}
    require(set(validation)==set(reference_validation)==set(report['tasks'])==set(TASKS),'Missing task validation')
    for task in TASKS:
        task_rows={}
        for arm,folder,receipts in (('control25k',run,validation),('reference100k',REFERENCE,reference_validation)):
            task_root=folder/'eval'/task;receipt=receipts[task]
            require(receipt['status']=='PASS' and receipt['episodes']==25,'Task validation incomplete')
            require(load(task_root/'validation.json')==receipt,'Saved validation differs from comparison')
            for filename,key in (('episodes.json','episodes_sha256'),('summary.json','summary_sha256'),('evaluation_manifest.json','evaluation_manifest_sha256')):
                value=load(task_root/filename);require(sha(task_root/filename)==receipt[key],'Validated task artifact changed')
                if filename=='episodes.json':task_rows[arm]=value
                if filename=='summary.json':
                    require(value['episodes']==25 and value['successes']==receipt['successes']
                        and value['chunk_size']==value['n_action_steps']==50,'Task summary differs')
            require([x['seed'] for x in receipt['episode_checks']]==SEEDS,'Validated trajectory inventory differs')
        entry=report['tasks'][task]
        result=paired_cases(task,task_rows['reference100k'],task_rows['control25k'],entry['failure_details'])
        require(result['paired']==entry['paired'],'Paired result differs from complete comparison')
        for arm in stage_totals:
            counts=Counter(r['stage'] for r in entry['failure_details'][arm]);require(dict(counts)==entry['failure_stages'][arm],'Failure classification count differs')
            stage_totals[arm].update(counts)
        result['failure_stages']=entry['failure_stages'];task_results[task]=result;totals.update(result['outcomes'])
    combined=paired([c['reference100k_success'] for t in TASKS for c in task_results[t]['cases']],
                    [c['control25k_success'] for t in TASKS for c in task_results[t]['cases']])
    require(combined==report['combined'] and sum(totals.values())==250,'Combined outcome mismatch')
    require({a:dict(c) for a,c in stage_totals.items()}==report['failure_stages'],'Aggregate failure distribution differs')
    for path in (Path(__file__).resolve(),run/'experiment_protocol.json'):pin(path)
    return dict(schema='training-budget-interpretation-v1',status='complete',created_at=report['created_at'],run=str(run),reference=str(REFERENCE),
        combined=combined,paired_outcomes=dict(totals),tasks=task_results,training=training,anchor_coverage=coverage,
        initial_policy_sha256=models['25k']['initial_policy_sha256'],statistics_sha256=models['25k']['stats_sha256'],
        sample_prefix_chain_sha256=prefix['first400k_chain_sha256'],failure_stages=report['failure_stages'],
        graph='training_curves/training_25k_vs_100k.png',base_report_sha256=sha(base),sources_sha256=sources,
        verification_scope='Revalidated immutable JSON receipts, paired outcomes and full training metrics; reused prior NPZ validation without rereading all trajectories',
        facts=[
            '500개 시연·226,547프레임·정규화 통계·초기 모델과 seed 1000·batch 16을 동일하게 고정했다.',
            '처음 400,000개 실제 소비 표본 순서는 같고, 100k는 총 1,600,000개 표본을 소비했다. 이는 재추출을 포함한 4배의 표본 노출이다. 고유 데이터가 4배 늘었거나 정확히 4 epoch를 학습했다는 뜻은 아니다.',
            '최종 태스크별 학습 표본 수는 25k 40,000개, 100k 160,000개다. 두 군 모두 태스크 균등 추출을 사용했다.',
            '학습 업데이트 수와 cosine decay 기간이 함께 다르며, warmup 1,000은 같다.',
            '손실은 약 100스텝마다 기록한 그 시점의 학습 minibatch 값이다. 마지막 10개 기록의 평균은 전체 update 평균·검증 손실·성공률이 아니다.'],
        hypotheses=[
            '동일한 데이터 분포에서 더 많은 표본을 반복 최적화한 결과, 관측에서 행동을 예측하는 정확도가 개선됐을 수 있다. 저장된 최종 결과만으로 정책 내부 표현이 어떻게 달라졌는지는 확인하지 못했다.',
            '100k 설정이 더 오래 높은 학습률을 유지한 점도 최적화 경로를 바꿨을 수 있다. 추가 업데이트와 학습률 궤적의 복합 효과와 일치하는 설명이며, 각 요인의 효과 크기는 분리되지 않는다.',
            '작은 행동 차이가 접촉·파지·운반에서 다음 관측을 바꾸고 누적되어 closed-loop 성공 차이로 확대될 수 있다. 실패 단계 통계는 차이가 나타나는 위치를 보여주지만, 관절 추종 오차나 특정 접촉 원인을 증명하지 않는다.'],
        limits=[
            '25k가 단순히 미수렴했다거나 100k가 일반적으로 최적이라고 확정할 수 없다. 같은 schedule의 25k/100k checkpoint 평가와 복수 학습 seed 비교가 없다.',
            '단일 학습 seed, 공개 layout당 한 rollout이며, 이 seed들은 반복 진단에 쓰였다. 독립 holdout에 대한 일반화 증거가 아니다.',
            'McNemar는 두 고정 모델의 동일 layout 짝 결과를 비교한다. 학습 seed 분산·물리/렌더링 비결정성·정책 잡음의 반복성을 평가하지 않으며 태스크별 다중비교 보정도 없다.',
            '미니배치 학습 손실은 실제 성공률의 대용 지표가 아니다. 각 최종 시점의 배치·잡음·모델도 달라 손실값만으로 성능 원인을 분해할 수 없다.',
            '기존 자동 분류는 T7/T9의 선행 서랍 실패를 그릇 파지 문제로 표현할 수 있다. grasp 라벨을 실제 물체 파지 실패의 확정 진단으로 해석하지 않는다.'],
        proposed_discriminators=[
            '같은 100k 학습률 schedule에서 25k와 100k checkpoint를 평가하면, schedule 형태를 고정한 추가 업데이트 효과를 더 직접 비교할 수 있다. 이번 실험에서는 중간 checkpoint를 보존하지 않아 이미 수행한 검증은 아니다.',
            '복수 학습 seed와 가설 도출에 쓰지 않은 새 layout을 사전에 정해 평가하면, 학습 분산과 새 상황에서의 재현성을 분리해볼 수 있다.'])


def render_section(report):
    require(report['status']=='complete' and report['combined']['episodes']==250,'No interpretation for partial evaluation')
    esc=html.escape;t=report['training'];lr=t['learning_rate_at_step25000'];loss=t['batch_loss_at_step25000'];c=report['combined']
    rows=[];details=[];coverage_rows=[]
    for task,entry in report['tasks'].items():
        x=entry['outcomes'];p=entry['paired']
        rows.append(f"<tr><td>{task}</td><td>{p['baseline_successes']}/25</td><td>{p['candidate_successes']}/25</td>"
            f"<td>{x['100k_only_success']}</td><td>{x['25k_only_success']}</td><td>{x['both_failure']}</td><td>{x['both_success']}</td></tr>")
        case_rows=[]
        for case in entry['cases']:
            if case['outcome']=='both_success':continue
            def reason(arm):
                value=case[arm+'_failure'];return '공식 성공' if value is None else esc(value['stage']+': '+value['reason'])
            label={'100k_only_success':'100k만 성공','25k_only_success':'25k만 성공','both_failure':'둘 다 실패'}[case['outcome']]
            case_rows.append(f"<tr><td>{case['seed']}</td><td>{label}</td><td>{reason('reference100k')}</td><td>{reason('control25k')}</td></tr>")
        details.append(f"<details><summary>{task}의 동일 seed별 상세 근거 ({len(case_rows)}쌍)</summary><p>원본 평가: <a href='../eval/{task}/episodes.json'>25k episode index</a>. 진단 문구는 검증된 comparison.json에서 재사용했다.</p><table><tr><th>seed</th><th>짝 결과</th><th>100k</th><th>25k</th></tr>{''.join(case_rows)}</table></details>")
        v=report['anchor_coverage']['tasks'][task]
        coverage_rows.append(f"<tr><td>{task}</td><td>{v['eligible_frames']:,}</td><td>{v['unique25k']:,} ({100*v['fraction25k']:.2f}%)</td><td>{v['unique100k']:,} ({100*v['fraction100k']:.2f}%)</td></tr>")
    stages=sorted(set(report['failure_stages']['reference100k'])|set(report['failure_stages']['control25k']))
    failure_rows=''.join(f"<tr><td>{esc(k)}</td><td>{report['failure_stages']['reference100k'].get(k,0)}</td><td>{report['failure_stages']['control25k'].get(k,0)}</td></tr>" for k in stages)
    ul=lambda key:'<ul>'+''.join('<li>'+esc(v)+'</li>' for v in report[key])+'</ul>'
    title='TEST FIXTURE — 실제 실험 결론 아님' if report.get('test_fixture') else '성능 차이 해석: 확인 사실·가설·한계'
    direction='100k가 더 많이 성공했다' if c['baseline_successes']>c['candidate_successes'] else '25k가 더 많이 성공했다' if c['baseline_successes']<c['candidate_successes'] else '성공 횟수가 같았다'
    coverage=report['anchor_coverage']
    return f'''<section id="training-budget-interpretation"><h1>{title}</h1>
<p><strong>동일 250쌍에서 100k {c['baseline_successes']}/250, 25k {c['candidate_successes']}/250로 {direction}.</strong> 관측된 차이를 추가 업데이트 하나만의 효과로 단정할 수 없다. 데이터와 표본 순서를 통제했지만 학습률 감소 기간도 함께 바뀌었다.</p>
<h2>확인된 사실</h2>{ul('facts')}
<table><tr><th>항목</th><th>25k</th><th>100k</th></tr><tr><td>총 업데이트</td><td>25,000</td><td>100,000</td></tr><tr><td>실제 학습 표본 노출</td><td>400,000</td><td>1,600,000</td></tr><tr><td>태스크별 표본</td><td>40,000</td><td>160,000</td></tr><tr><td>cosine decay / warmup</td><td>25,000 / 1,000</td><td>100,000 / 1,000</td></tr><tr><td>step 25,000 로그 LR</td><td>{lr['25k']:.8g}</td><td>{lr['100k']:.8g} ({lr['ratio100k_to25k']:.2f}배)</td></tr><tr><td>step 25,000 현재 배치 loss</td><td>{loss['25k']:.6f}</td><td>{loss['100k']:.6f}</td></tr><tr><td>각 최종 시점 마지막 10개 기록 loss 평균</td><td>{t['last10_logged_batch_loss_mean']['25k']:.6f}</td><td>{t['last10_logged_batch_loss_mean']['100k']:.6f}</td></tr></table>
<p>LR는 로그에 기록된 scheduler 값이며 두 군의 25k 지점이 같은 최적화 상태라는 뜻이 아니다. 100k의 25k 중간 모델은 평가하지 않았으므로 그 시점의 closed-loop 성공률은 알 수 없다.</p>
<figure><img src="{esc(report['graph'],quote=True)}" alt="25k와 100k의 학습 손실·학습률·기울기 기록" style="max-width:100%;height:auto"><figcaption>기존 학습 로그 그래프. 굵은 선은 최근 10개 기록의 이동평균이며 검증 곡선이 아니다. 공통 25k 구간과 각 최종 시점 비교를 구분한다.</figcaption></figure>
<h2>추가 학습에서 실제로 더 본 anchor</h2><p>실제 소비 순서의 SHA를 검증한 뒤 중복 anchor 인덱스를 제거하면, 서로 다른 anchor 수는 25k {coverage['unique25k']:,}개, 100k {coverage['unique100k']:,}개다. 이는 시연 안의 더 다양한 시점 관측을 학습에 사용했다는 근거다. 미래 50개 행동의 중복 감독이나 시각 상태의 완전한 커버리지를 뜻하지 않으며, 성능 차이의 단독 원인이라는 증거도 아니다.</p>
<table><tr><th>태스크</th><th>가능한 anchor</th><th>25k 고유 anchor</th><th>100k 고유 anchor</th></tr>{''.join(coverage_rows)}</table>
<h2>가능한 설명 — 확정 원인 아님</h2>{ul('hypotheses')}
<h2>태스크별 짝 결과</h2><table><tr><th>태스크</th><th>100k 성공</th><th>25k 성공</th><th>100k만 성공</th><th>25k만 성공</th><th>둘 다 실패</th><th>둘 다 성공</th></tr>{''.join(rows)}</table>
<h2>실패 분포와 개별 근거</h2><table><tr><th>기존 자동 분류</th><th>100k 실패</th><th>25k 실패</th></tr>{failure_rows}</table><p>분류는 결과 관측이다. grasp/transport/place 라벨을 원인의 확정 명칭으로 읽지 않는다. 특히 T4는 개방량뿐 아니라 되닫힘·성공 유지 시간·손의 철수 거리 조건도 있어서 place 라벨만으로 모두 개방 부족이라고 단정할 수 없다.</p>{''.join(details)}
<h2>이 자료만으로 확정할 수 없는 것</h2>{ul('limits')}<h2>원인 분리를 위한 후속 제안 — 실행하지 않음</h2>{ul('proposed_discriminators')}
<p><a href="report.html">보존된 원본 평가 보고서</a> · <a href="comparison.json">검증된 전체 비교</a> · <a href="interpretation.json">해석 근거·원본 SHA 목록</a> · <a href="training_curves/summary.json">학습 곡선 수치</a></p></section>'''


def publish(run,report):
    run=Path(run);base=run/'analysis/report.html';before=base.read_bytes()
    require(sha(base)==report['base_report_sha256'],'Original report changed')
    original=before.decode();end=original.lower().rfind('</body>');end=end if end>=0 else original.lower().rfind('</html>');require(end>=0,'Base HTML is incomplete')
    body=(original[:end]+render_section(report)+original[end:]).encode()
    for path,expected in report['sources_sha256'].items():require(sha(path)==expected,'Interpretation evidence changed during generation')
    output=dict(report,report_with_interpretation_sha256=hashlib.sha256(body).hexdigest())
    immutable_bytes(run/'analysis/interpretation.json',encoded(output))
    immutable_bytes(run/'analysis/report_with_interpretation.html',body)
    require(base.read_bytes()==before,'Original report was modified')
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,default=RUN);a=p.parse_args();run=a.run.resolve()
    require(run.is_dir(),'Run directory missing')
    with (run/'interpretation.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);report=publish(run,build(run))
    print(json.dumps(dict(status=report['status'],episodes=250,output=str(run/'analysis/report_with_interpretation.html'))))

if __name__=='__main__':main()
