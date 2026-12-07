#!/usr/bin/env python3
"""Compare completed identical-data25k budget control against100k; standalone reports only."""
from __future__ import annotations
import argparse
from collections import Counter
import fcntl
import html
from pathlib import Path
import analyze_strategy_replacement as previous
from analyze_strategy_replacement import read,sha,require,paired,stage_counts,encoded,immutable_bytes
from analyze_drawer_clearance_balanced import reference_ready
from prepare_drawer_budget25k import (ROOT,PROJECT,RUN,PARENT,REFERENCE100K,TASKS,DATASET_REL,MODEL_MANIFEST,
    PUBLIC_SHA,BASE_REVISION,check_manifest,cancelled,now)
BASE_MODEL=ROOT/'vla/runs/smolvla_t1_t10/checkpoints/025000/pretrained_model'
V3=ROOT/'vla/runs/grasp_strategy_replacement_v3_20261204'
SEEDS=list(range(100000,100025))

def checkpoint_identity(run, full_dataset=True):
    from train_drawer_budget25k import verify_checkpoint
    run=Path(run).resolve(); dataset=check_manifest(run,full=full_dataset)
    model=run/'train/checkpoints/025000/pretrained_model'
    manifest=verify_checkpoint(model,run,read(run/DATASET_REL/'meta/stats.json'),'official')
    require(manifest['completed_steps']==25000 and manifest['dataset_episodes']==500
        and manifest['dataset_frames']==dataset['frames'] and manifest['initial_policy_sha256']==PUBLIC_SHA
        and manifest['initial_policy_revision']==BASE_REVISION, 'Wrong final25k training provenance')
    require(manifest['stats_sha256']==sha(run/DATASET_REL/'meta/stats.json'),'Dataset statistics changed')
    status=read(run/'train/training_status.json')
    require(status['status']=='complete' and status['step']==status['steps']==25000
        and status['training_mode']=='official','Training is incomplete')
    config,baseline=read(model/'config.json'),read(BASE_MODEL/'config.json')
    for key in ('type','n_obs_steps','input_features','output_features','chunk_size','n_action_steps','max_state_dim',
        'max_action_dim','normalization_mapping','freeze_vision_encoder','train_expert_only','train_state_proj',
        'use_amp','adapt_to_pi_aloha','use_delta_joint_actions_aloha','num_steps','resize_imgs_with_padding'):
        require(config[key]==baseline[key],f'Baseline inference architecture changed: {key}')
    require(config['chunk_size']==config['n_action_steps']==50 and config['output_features']['action']['shape']==[16],
        'Not standard16D absolute action50')
    for marker in ('joint_delta_manifest.json','gt_pose_config.json','observer_config.json','observer.safetensors'):
        require(not(model/marker).exists(),f'Unexpected policy adapter: {marker}')
    training,original=read(model/'train_config.json'),read(BASE_MODEL/'train_config.json')
    require(training['steps']==25000 and training['batch_size']==16 and training['seed']==1000
        and training['save_freq']==5000,'Wrong final training configuration')
    for key in ('num_workers','log_freq','eval_freq','optimizer','use_policy_training_preset','rename_map'):
        require(training[key]==original[key],f'Unexpected training option: {key}')
    require(training['scheduler']==dict(original['scheduler'],num_decay_steps=25000), 'Wrong25k decay scheduler')
    audit=manifest['training_config_audit']; sample=manifest['sampler_state']
    require(audit['status']=='PASS' and audit['original_forward_loss_unchanged'] is True
        and audit['action_representation']=='absolute_joint_targets_v1'
        and audit['training_steps']==25000 and audit['batch_size']==16 and audit['training_seed']==1000,
        'Training configuration audit failed')
    require(sample['consumed_samples']==400000 and manifest['resume_sampler_exact'] is True,
        'Sampler cursor does not cover25k updates')
    # Each complete10-sample block uses every task once;400000 is divisible by10.
    counts=sample.get('task_sample_counts',sample.get('counts'))
    require(counts is not None and list(counts)==[40000]*10,'Actual consumed stream is not task balanced')
    prefix=manifest['sample_prefix_check'];prefix_path=run/'sampling_prefix_check.json'
    require(prefix==read(prefix_path) and sha(prefix_path)==manifest['sampling_prefix_check_sha256'], 'Sample prefix receipt changed')
    require(prefix['status']=='PASS' and prefix['reference_run']==str(REFERENCE100K) and prefix['reference_steps']==100000
        and prefix['compared_samples']==400000 and prefix['first400k_chain_sha256']==prefix['reference_first400k_chain_sha256']
        ==sample['actual_index_chain_sha256'] and prefix['task_sample_counts']==[40000]*10, 'Actual25k sampled prefix differs from100k')
    require(prefix['reference_metrics_sha256']==sha(REFERENCE100K/'train/metrics.jsonl'), '100k metrics changed')
    return dict(sample_prefix_check=prefix,policy_path=str(model),model_sha256=manifest['model_sha256'],config_sha256=manifest['config_sha256'],
        training_config_sha256=manifest['training_config_sha256'],processor_sha256=manifest['processor_sha256'],
        stats_sha256=manifest['stats_sha256'],checkpoint_manifest_sha256=sha(model/MODEL_MANIFEST),
        dataset_manifest_sha256=sha(run/'dataset_manifest.json'),dataset_frames=dataset['frames'],
        initial_policy_sha256=PUBLIC_SHA,completed_steps=25000,training_attempt=manifest['attempt'],
        resume_from_step=manifest['resume_from_step'],resume_sampler_exact=True,sampler_state=sample)



def validate_task(run,task,checkpoint=None,save=True):
    return previous.validate_task(run,task,checkpoint or checkpoint_identity(run),save=save)


def render(report):
    require(report['status']=='complete' and report['combined']['episodes']==250,'No report from incomplete evaluation')
    c=report['combined'];rows=[]
    for task,e in report['tasks'].items():
        p=e['paired'];v=e['v3_paired']
        rows.append(f"<tr><td>{task}</td><td>{p['baseline_successes']}/25</td><td>{p['candidate_successes']}/25</td>"
            f"<td>{p['difference_pp']:+.1f}%p</td><td>{p['failure_to_success']}/{p['success_to_failure']}</td>"
            f"<td>{p['mcnemar_exact_two_sided_p']:.5g}</td><td>{v['baseline_successes']}/25</td></tr>")
    failures=''.join(f"<tr><td>{html.escape(k)}</td><td>{report['failure_stages']['reference100k'].get(k,0)}</td>"
        f"<td>{report['failure_stages']['control25k'].get(k,0)}</td></tr>"
        for k in sorted(set().union(*[set(v) for v in report['failure_stages'].values()])))
    return f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>동일 데이터·태스크 균등25k 대조</title>
<style>body{{max-width:1100px;margin:36px auto;padding:0 20px;font-family:system-ui;line-height:1.65}}table{{border-collapse:collapse;width:100%;margin:18px 0}}td,th{{border:1px solid #ccc;padding:7px;text-align:left}}th{{background:#edf3f7}}</style>
<h1>동일 데이터·태스크 균등25k 학습 대조</h1><p>작성: {html.escape(report['created_at'])}</p>
<p>완료된100k 실험의 동일500시연·226,547프레임·정규화 통계·episode provenance를 모든 데이터 파일의 SHA와 hardlink로 확인했다.
추가 수집이나 정규화 재계산은 없었다. 공개 smolvla_base에서 새로 시작해25,000스텝을 학습했다.100k 모델에서 이어 학습하거나 중간checkpoint를 선택하지 않았다.</p>
<p>양군 모두 seed1000·batch16·태스크 균등 sampler·원본 forward/loss·optimizer·RGB3개/현재관절16D/언어 입력·절대관절 목표14개+그리퍼2개 출력·예측50/실행50을 유지했다.
25k군은 cosine decay25,000,100k군은 decay100,000이며 warmup1,000은 같다. 실제 처음400,000개 표본의 순서와 task가100k 실행의step25,000 기록과 같음을 chain SHA로 검증했다.25k 최종 각태스크40,000표본이다.</p>
<p><strong>100k {c['baseline_successes']}/250 →25k {c['candidate_successes']}/250,25k−100k {c['difference_pp']:+.1f}%p.</strong>
100k 실패→25k 성공{c['failure_to_success']}쌍,100k 성공→25k 실패{c['success_to_failure']}쌍; 양측 exact McNemar p={c['mcnemar_exact_two_sided_p']:.6g}.</p>
<p>T1~T10 각25회, 공개 layout seed100000~100024, 원래 horizon·success_original·fps15를 동일하게 적용했다. v3 열은 데이터와 표본추출 조건이 다른 역사적 참고다.</p>
<table><tr><th>태스크</th><th>100k</th><th>25k</th><th>25k−100k</th><th>개선/악화 쌍</th><th>exact p</th><th>v3 참고</th></tr>{''.join(rows)}</table>
<h2>실패 분포</h2><table><tr><th>동일 사후 진단 분류</th><th>100k</th><th>25k</th></tr>{failures}</table>
<p>기존 trace 분류를 그대로 재사용했다. T7/T9 복합 작업은 선행 서랍 실패가 그릇 파지 단계로 분류될 수 있어 표만으로 인과 순서를 확정하지 않는다.</p>
<h2>해석 한계</h2><ul>{''.join('<li>'+html.escape(x)+'</li>' for x in report['comparison_limits'])}</ul>
<p><a href="comparison.json">전체 결과·개별 실패 진단·검증 SHA</a></p></html>'''


def analyze(run=RUN):
    run=Path(run).resolve();cancelled(run)
    reference=reference_ready(REFERENCE100K);secondary=reference_ready(V3);checkpoint=checkpoint_identity(run)
    frozen=read(run/'immutable_manifest.json');protocol=read(run/'experiment_protocol.json')
    for path in (REFERENCE100K/'analysis/comparison.json',V3/'analysis/comparison.json',run/'experiment_protocol.json'):
        require(sha(path)==frozen['input_sha256'][str(path)],'Frozen comparison/protocol changed')
    require(protocol['training']['steps']==25000 and protocol['training']['seed']==1000 and protocol['training']['batch_size']==16
        and protocol['evaluation']['episodes_per_task']==25 and protocol['evaluation']['n_action_steps']==50,'Wrong25k protocol')
    results={};validations=[];before=[];after=[];v3_all=[]
    counters={k:Counter() for k in ('reference100k','control25k')}
    for task in TASKS:
        cancelled(run);validations.append(validate_task(run,task,checkpoint,save=False))
        old=read(REFERENCE100K/'eval'/task/'episodes.json');new=read(run/'eval'/task/'episodes.json');v3=read(V3/'eval'/task/'episodes.json')
        for rows in (old,new,v3):
            require([r['seed'] for r in rows]==SEEDS and all(r['task']==task and type(r['success']) is bool for r in rows),'Wrong paired seed outcomes')
        require(read(REFERENCE100K/'eval'/task/'summary.json')['horizon_steps']==read(run/'eval'/task/'summary.json')['horizon_steps']
            ==read(V3/'eval'/task/'summary.json')['horizon_steps'],'Comparison horizon differs')
        parent_sources=read(REFERENCE100K/'eval'/task/'evaluation_manifest.json')['source_sha256']
        for name in ('eval_smolvla_instrumented.py','sim_env.py','eval_diagnostics.py','rby1_format.py'):
            paths=[p for p in parent_sources if Path(p).name==name];require(len(paths)==1,'Missing reference evaluation source')
            require(frozen['source_sha256'][paths[0]]==parent_sources[paths[0]],'Evaluation source changed')
        b,c,v=([r['success'] for r in rows] for rows in (old,new,v3));before+=b;after+=c;v3_all+=v
        entry=dict(paired=paired(b,c),v3_paired=paired(v,c),failure_stages={},failure_details={})
        for arm,folder,rows in (('reference100k',REFERENCE100K/'eval'/task,old),('control25k',run/'eval'/task,new)):
            counts,details,artifacts=stage_counts(folder,rows)
            entry['failure_stages'][arm]=counts;entry['failure_details'][arm]=details;counters[arm].update(counts)
        results[task]=entry
    combined=paired(before,after)
    require(combined['episodes']==250 and combined['baseline_successes']==213 and sum(v3_all)==147,'Reference totals differ')
    existing=run/'analysis/comparison.json';created=read(existing)['created_at'] if existing.exists() else now()
    report=dict(schema='drawer-budget25k-paired-comparison-v1',status='complete',created_at=created,experiment=run.name,
        comparison_labels=dict(baseline='identical_data_task_balanced100k_decay100k',candidate='identical_data_task_balanced25k_decay25k'),
        combined=combined,tasks=results,checkpoint=checkpoint,validation=validations,protocol=protocol,
        protocol_sha256=sha(run/'experiment_protocol.json'),reference=reference,
        secondary_v3=dict(reference=secondary,paired=paired(v3_all,after),role='historical reference with different data and sampling'),
        failure_stages={k:dict(v) for k,v in counters.items()},comparison_limits=[
            '학습 스텝25k/100k와 cosine decay25k/100k가 함께 다르므로 업데이트 횟수와 학습률 궤적의 개별 효과를 분리할 수 없다.',
            '같은 데이터·초기 가중치·seed·처음400k 표본 순서를 고정했지만 서로 다른 학습률 때문에25k 지점의 두 모델은 같지 않다.100k 중간checkpoint 비교가 아니다.',
            '단일 학습 seed와 layout당 한 rollout이다. 반복 사용한 공개 seed는 가설 도출에 쓰인 진단 집합이며 독립 holdout이 아니다.',
            '같은 layout seed라도 렌더링·물리·정책 잡음 소비와 GPU 수치 결과의 완전한 재현을 보장하지 않는다.',
            'v3는 데이터·sampling도 다른 참고이며25k 조건만의 직접 대조군으로 해석하지 않는다.',
            '태스크별 p값은 탐색적이며 다중비교 보정하지 않았다. 실패 분류는 공식 성공 판정을 대체하지 않는다.'])
    for receipt in validations:immutable_bytes(run/'eval'/receipt['task']/'validation.json',encoded(receipt))
    immutable_bytes(existing,encoded(report));immutable_bytes(run/'analysis/report.html',render(report).encode());return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,default=RUN);p.add_argument('--task',choices=TASKS)
    a=p.parse_args();run=a.run.resolve();cancelled(run)
    with (run/'analysis.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);result=validate_task(run,a.task) if a.task else analyze(run)
    import json
    print(json.dumps({k:result[k] for k in ('status','task','episodes','successes')} if a.task else result['combined'],ensure_ascii=False))

if __name__=='__main__':main()
