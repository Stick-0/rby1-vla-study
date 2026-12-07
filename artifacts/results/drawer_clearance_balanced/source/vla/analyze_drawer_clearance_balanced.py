#!/usr/bin/env python3
"""Audit completed clearance/task-balanced100k experiment; write standalone reports only."""
from __future__ import annotations
import argparse
from collections import Counter
import fcntl
import html
from pathlib import Path
import analyze_strategy_replacement as previous
from analyze_strategy_replacement import (read, sha, require, paired, stage_counts, encoded, immutable_bytes)
from prepare_drawer_clearance_balanced import (ROOT, PROJECT, RUN, PARENT, TASKS, REPLACED, DATASET_REL,
    MODEL_MANIFEST, PUBLIC_SHA, BASE_REVISION, check_manifest, cancelled, now)

BASELINE = ROOT / 'vla/runs/eval_smolvla_t1_t10'
BASE_MODEL = ROOT / 'vla/runs/smolvla_t1_t10/checkpoints/025000/pretrained_model'
SEEDS = list(range(100000,100025))


def checkpoint_identity(run, full_dataset=True):
    from train_drawer_clearance_balanced import verify_checkpoint
    run=Path(run).resolve(); dataset=check_manifest(run,full=full_dataset)
    model=run/'train/checkpoints/100000/pretrained_model'
    manifest=verify_checkpoint(model,run,read(run/DATASET_REL/'meta/stats.json'),'official')
    require(manifest['completed_steps']==100000 and manifest['dataset_episodes']==500
        and manifest['dataset_frames']==dataset['frames'] and manifest['initial_policy_sha256']==PUBLIC_SHA
        and manifest['initial_policy_revision']==BASE_REVISION, 'Wrong final100k training provenance')
    require(manifest['stats_sha256']==sha(run/DATASET_REL/'meta/stats.json'),'Dataset statistics changed')
    status=read(run/'train/training_status.json')
    require(status['status']=='complete' and status['step']==status['steps']==100000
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
    require(training['steps']==100000 and training['batch_size']==16 and training['seed']==1000
        and training['save_freq']==5000,'Wrong final training configuration')
    for key in ('num_workers','log_freq','eval_freq','optimizer','use_policy_training_preset','rename_map'):
        require(training[key]==original[key],f'Unexpected training option: {key}')
    require(training['scheduler']==dict(original['scheduler'],num_decay_steps=100000), 'Wrong100k decay scheduler')
    audit=manifest['training_config_audit']; sample=manifest['sampler_state']
    require(audit['status']=='PASS' and audit['original_forward_loss_unchanged'] is True
        and audit['action_representation']=='absolute_joint_targets_v1'
        and audit['training_steps']==100000 and audit['batch_size']==16 and audit['training_seed']==1000,
        'Training configuration audit failed')
    require(sample['consumed_samples']==1600000 and manifest['resume_sampler_exact'] is True,
        'Sampler cursor does not cover100k updates')
    # Each complete10-sample block uses every task once;1600000 is divisible by10.
    counts=sample.get('task_sample_counts',sample.get('counts'))
    require(counts is not None and list(counts)==[160000]*10,'Actual consumed stream is not task balanced')
    return dict(policy_path=str(model),model_sha256=manifest['model_sha256'],config_sha256=manifest['config_sha256'],
        training_config_sha256=manifest['training_config_sha256'],processor_sha256=manifest['processor_sha256'],
        stats_sha256=manifest['stats_sha256'],checkpoint_manifest_sha256=sha(model/MODEL_MANIFEST),
        dataset_manifest_sha256=sha(run/'dataset_manifest.json'),dataset_frames=dataset['frames'],
        initial_policy_sha256=PUBLIC_SHA,completed_steps=100000,training_attempt=manifest['attempt'],
        resume_from_step=manifest['resume_from_step'],resume_sampler_exact=True,sampler_state=sample)


def validate_task(run,task,checkpoint=None,save=True):
    return previous.validate_task(run,task,checkpoint or checkpoint_identity(run),save=save)


def reference_ready(parent=PARENT):
    require(read(parent/'status.json')['status']=='complete','Previous v3 experiment is incomplete')
    report=read(parent/'analysis/comparison.json')
    require(report['status']=='complete' and report['combined']['episodes']==250
        and len(report['validation'])==10,'Previous v3 analysis is incomplete')
    for receipt in report['validation']:
        folder=parent/'eval'/receipt['task']
        require(receipt['status']=='PASS' and receipt['episodes']==25,'Invalid reference task receipt')
        for name,key in (('episodes.json','episodes_sha256'),('summary.json','summary_sha256'),
                         ('evaluation_manifest.json','evaluation_manifest_sha256')):
            require(sha(folder/name)==receipt[key],f'Previous v3 artifact changed: {folder/name}')
        for episode in receipt['episode_checks']:
            require(sha(folder/f"episode_seed{episode['seed']}.npz")==episode['artifact_sha256'], 'Reference trajectory changed')
    return dict(run=str(parent),comparison_sha256=sha(parent/'analysis/comparison.json'),
                dataset_manifest_sha256=sha(parent/'dataset_manifest.json'))


def collection_yield(run):
    from strategy_replacement_io import check_commit
    result={}
    for label,phase,target in (('pilot','preflight_oracles',3),('official','oracles',50)):
        result[label]={}; manifest_path=run/('preflight_collection_manifest.json' if label=='pilot' else 'collection_manifest.json')
        completed=read(manifest_path)
        require(completed['status']=='complete' and set(completed['tasks'])==REPLACED,'Missing completed T4/T7 collection')
        for task in sorted(REPLACED):
            manifest=completed['tasks'][task];entries={e['seed']:e for e in manifest['episodes']}
            require(len(entries)==manifest['saved']==manifest['target']==target,'Incomplete collection')
            counts=Counter(); rejected=Counter(); hashes={}; accepted=[]; seen=set()
            for path in sorted((run/phase/task).glob('episodes/seed*/attempt.json')):
                value=read(path);seed=value['seed'];require(seed not in seen and value['task']==task,'Duplicate/wrong attempt')
                require((9000<=seed<9015) if label=='pilot' else (0<=seed<150),'Wrong collection seed')
                seen.add(seed);hashes[str(path)]=sha(path);counts['attempts']+=1
                commit=path.parent/'commit.json'
                if commit.exists():
                    require(seed in entries and check_commit(commit)==entries[seed],'Collection commit changed')
                    report=value['strategy_report'];clearance=report['clearance']
                    require(value['success_original'] is True and report['passed'] is True and not value['self_contacts']
                        and clearance['passed'] is True and clearance['unexpected_contact_frames']==0,
                        'Accepted demonstration violates success/method/clearance gate')
                    counts['accepted']+=1;hashes[str(commit)]=sha(commit)
                    accepted.append(dict(seed=seed,parameters=report.get('parameters'),clearance=clearance))
                else:
                    require(seed not in entries,'Missing accepted commit')
                    counts['rejected']+=1;rejected[value.get('failure_stage') or value.get('status','unknown')]+=1
                    counts['self_contact_failed_attempts']+=bool(value.get('self_contacts'))
                    counts['original_success_failed_attempts']+=value.get('success_original') is not True
            require(counts['accepted']==target and set(entries)<=seen,'Missing accepted attempts')
            result[label][task]={**dict(counts),'rejected_stage_counts':dict(rejected),'accepted_method_evidence':accepted,
                'completed_collection_manifest_sha256':sha(manifest_path),'attempt_and_commit_sha256':hashes}
    return result


def render(report):
    require(report['status']=='complete' and report['combined']['episodes']==250,'No final report from partial evaluation')
    combined=report['combined'];rows=[]
    for task,e in report['tasks'].items():
        p=e['paired'];h=e['historical_baseline_paired']
        rows.append(f"<tr><td>{task}</td><td>{'신규50' if task in REPLACED else 'v3 유지50'}</td><td>{p['baseline_successes']}/25</td>"
            f"<td>{p['candidate_successes']}/25</td><td>{p['difference_pp']:+.1f}%p</td><td>{p['failure_to_success']}/{p['success_to_failure']}</td>"
            f"<td>{p['mcnemar_exact_two_sided_p']:.5g}</td><td>{h['baseline_successes']}/25</td></tr>")
    groups=''.join(f"<li>{html.escape(k)}: {v['baseline_successes']}/{v['episodes']} → {v['candidate_successes']}/{v['episodes']}, "
        f"{v['difference_pp']:+.1f}%p</li>" for k,v in report['groups'].items())
    yields=''.join(f"<tr><td>{phase}</td><td>{task}</td><td>{v['accepted']}/{v['attempts']}</td><td>{v.get('rejected',0)}</td></tr>"
        for phase,tasks in report['collection_yield'].items() for task,v in tasks.items())
    fails=''.join(f"<tr><td>{html.escape(stage)}</td><td>{report['failure_stages']['previous_v3'].get(stage,0)}</td>"
        f"<td>{report['failure_stages']['candidate'].get(stage,0)}</td></tr>" for stage in sorted(set().union(*[set(x) for x in report['failure_stages'].values()])))
    return f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>서랍 접촉 회피·태스크 균등100k 평가</title>
<style>body{{max-width:1100px;margin:36px auto;font-family:system-ui;line-height:1.65;padding:0 20px}}table{{border-collapse:collapse;width:100%;margin:18px 0}}th,td{{border:1px solid #ccc;padding:7px;text-align:left}}th{{background:#eef2f5}}</style>
<h1>서랍 접촉 회피 시연·태스크 균등100k 학습</h1><p>작성: {html.escape(report['created_at'])}</p>
<p>T4·T7만 새 시연 각50개로 교체하고 이전 v3의 나머지8태스크400개를 그대로 유지했다. 총500개, {report['checkpoint']['dataset_frames']:,}프레임이다.
공개 smolvla_base에서 새로100,000업데이트, 배치16, 학습 seed1000, cosine decay100,000/warmup1,000으로 학습했다.
각10표본 구간에10태스크가 한 번씩 나오고, 선택 태스크 안에서는 프레임을 균등 복원추출했다. 최종 실제표본은 태스크당160,000개다.</p>
<p>입력 RGB3개·현재 관절16D·언어와 출력 절대 팔 목표14개+그리퍼2개를 유지했다. 예측50/실행50, 원본 forward/loss·optimizer·시뮬레이터·horizon·success_original을 유지했다.
GT·관측기·증분 행동·추가 slew 제한은 없다. 새 데이터 전체의 정규화 통계를 사용했다.</p>
<p><strong>이전 v3 {combined['baseline_successes']}/250 → 이번 {combined['candidate_successes']}/250, {combined['difference_pp']:+.1f}%p.</strong>
실패→성공 {combined['failure_to_success']}쌍, 성공→실패 {combined['success_to_failure']}쌍; 양측 exact McNemar p={combined['mcnemar_exact_two_sided_p']:.6g}.</p>
<p>T1~T10 각25회, 같은 공개 layout seed100000~100024를 대응시켰다. 아래의 원래 기준 모델은 별도 역사적 참고이며 주 비교는 직전 v3 모델이다.</p>
<ul>{groups}</ul><table><thead><tr><th>태스크</th><th>시연</th><th>이전 v3</th><th>이번</th><th>차이</th><th>개선/악화 쌍</th><th>exact p</th><th>원래 기준 참고</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<h2>수집 검증</h2><p>원래 성공·손가락 삽입 방법·자기충돌 검사·새 clearance gate를 모두 통과한 시연만 채택했다.
허용된 손가락-손잡이 접촉은 구분하고, 계측 범위의 불필요 접촉 프레임은0이어야 한다. 자세·경로·접촉 범위는 JSON의 accepted_method_evidence에 기록했다.
이 조건은 계측 범위 바깥 모든 접촉이 없다는 증명이 아니다. 거절·중단 시도는 채택률 분모에 남긴다.</p>
<table><tr><th>단계</th><th>태스크</th><th>채택/시도</th><th>거절</th></tr>{yields}</table>
<h2>실패 분포</h2><table><tr><th>기존 진단 분류</th><th>이전 v3</th><th>이번</th></tr>{fails}</table>
<p>동일한 사후 trace 분류기를 사용했다. 복합 T7/T9는 선행 서랍 실패가 그릇 파지 실패처럼 분류될 수 있으므로 이 표만으로 인과 순서를 확정하지 않는다.
관절 추종 원인이나 실제 파지 여부를 단일 진단 라벨에서 단정하지 않는다.</p>
<h2>해석 한계</h2><ul>{''.join('<li>'+html.escape(x)+'</li>' for x in report['comparison_limits'])}</ul>
<p><a href="comparison.json">전체 수치·에피소드 진단·검증 SHA JSON</a></p></html>'''


def analyze(run=RUN):
    run=Path(run).resolve();cancelled(run);reference=reference_ready();checkpoint=checkpoint_identity(run)
    frozen=read(run/'immutable_manifest.json');protocol=read(run/'experiment_protocol.json')
    require(sha(PARENT/'analysis/comparison.json')==frozen['input_sha256'][str(PARENT/'analysis/comparison.json')], 'Frozen v3 reference changed')
    require(sha(run/'experiment_protocol.json')==frozen['input_sha256'][str(run/'experiment_protocol.json')],'Protocol changed')
    require(protocol['training']['steps']==100000 and protocol['evaluation']['episodes_per_task']==25
        and protocol['evaluation']['n_action_steps']==50,'Wrong experiment protocol')
    results={};validations=[];before=[];after=[];historic=[];groups={k:[[],[]] for k in ('replaced2','retained8')}
    counters={k:Counter() for k in ('previous_v3','candidate')};reference_artifacts={}
    for task in TASKS:
        cancelled(run);validations.append(validate_task(run,task,checkpoint,save=False))
        old=read(PARENT/'eval'/task/'episodes.json');new=read(run/'eval'/task/'episodes.json');historical=read(BASELINE/task/'episodes.json')[:25]
        for path in (BASELINE/task/'episodes.json',BASELINE/task/'summary.json'):
            require(sha(path)==frozen['input_sha256'][str(path)],'Historical reference changed')
        for rows in (old,new,historical):
            require([r['seed'] for r in rows]==SEEDS and all(r['task']==task and type(r['success']) is bool for r in rows),'Paired outcomes differ')
        require(read(PARENT/'eval'/task/'summary.json')['horizon_steps']==read(run/'eval'/task/'summary.json')['horizon_steps']
            ==read(BASELINE/task/'summary.json')['horizon_steps'],'Reference horizon differs')
        parent_sources=read(PARENT/'eval'/task/'evaluation_manifest.json')['source_sha256']
        for name in ('eval_smolvla_instrumented.py','sim_env.py','eval_diagnostics.py','rby1_format.py'):
            paths=[p for p in parent_sources if Path(p).name==name];require(len(paths)==1,'Missing reference evaluator source')
            require(frozen['source_sha256'][paths[0]]==parent_sources[paths[0]],'Evaluation environment changed')
        b,c,h=([r['success'] for r in rows] for rows in (old,new,historical))
        before+=b;after+=c;historic+=h;group='replaced2' if task in REPLACED else 'retained8'
        groups[group][0]+=b;groups[group][1]+=c
        entry=dict(paired=paired(b,c),historical_baseline_paired=paired(h,c),demonstration_group=group,failure_stages={},failure_details={})
        for arm,folder,rows in (('previous_v3',PARENT/'eval'/task,old),('candidate',run/'eval'/task,new)):
            counts,details,artifacts=stage_counts(folder,rows);entry['failure_stages'][arm]=counts;entry['failure_details'][arm]=details;counters[arm].update(counts)
            if arm=='previous_v3':reference_artifacts[task]=artifacts
        results[task]=entry
    combined=paired(before,after);require(combined['episodes']==250 and combined['baseline_successes']==147,'Previous v3 paired count differs')
    existing=run/'analysis/comparison.json';created=read(existing)['created_at'] if existing.exists() else now()
    report=dict(schema='drawer-clearance-balanced-paired-comparison-v1',status='complete',created_at=created,
        experiment=run.name,comparison_labels=dict(baseline='previous_strategy_v3_absolute_action50_25k',candidate='drawer_clearance_task_balanced_absolute_action50_100k'),
        combined=combined,groups={k:paired(*v) for k,v in groups.items()},tasks=results,checkpoint=checkpoint,validation=validations,
        protocol=protocol,protocol_sha256=sha(run/'experiment_protocol.json'),reference=reference,reference_artifacts=reference_artifacts,
        historical_baseline=dict(root=str(BASELINE),paired=paired(historic,after),role='secondary historical reference'),
        collection_yield=collection_yield(run),failure_stages={k:dict(v) for k,v in counters.items()},comparison_limits=[
            'T4/T7 시연 교체·태스크 균등 표본추출·100k 학습량의 세 요인이 동시에 바뀌었다. 개별 요인의 효과를 분리할 수 없다.',
            '단일 학습 seed와 seed당 한 rollout이다. 반복 사용한 공개 평가 seed는 가설 도출에 사용된 진단 집합이며 독립 holdout이 아니다.',
            '같은 layout seed라도 렌더링·물리·정책 잡음 소비가 완전히 동일하다는 보장은 없다.',
            '유지8태스크도 공유 모델과 재계산된 정규화·학습분포 변화의 영향을 받으므로 독립 대조군이 아니다.',
            '표본 cursor·optimizer·scheduler·RNG는 재개 시 보존하지만 GPU 부동소수점 결과의 비트 동일성을 주장하지 않는다.',
            '태스크별·그룹별 p값은 탐색적이며 다중비교 보정하지 않았다. 사후 실패 분류는 공식 성공 판정을 대체하지 않는다.'])
    for value in validations:immutable_bytes(run/'eval'/value['task']/'validation.json',encoded(value))
    immutable_bytes(existing,encoded(report));immutable_bytes(run/'analysis/report.html',render(report).encode())
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,default=RUN);p.add_argument('--task',choices=TASKS)
    a=p.parse_args();run=a.run.resolve();cancelled(run)
    with (run/'analysis.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=validate_task(run,a.task) if a.task else analyze(run)
    import json
    print(json.dumps({k:result[k] for k in ('status','task','episodes','successes')} if a.task else result['combined'],ensure_ascii=False))

if __name__=='__main__':main()
