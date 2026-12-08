#!/usr/bin/env python3
"""CPU-only synthetic trajectory/identity tests. No simulator or GPU imports."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import analyze_expanded1000 as a


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


def fixture(root):
    run=root/'run';project=root/'project';folder=run/'eval/T1';folder.mkdir(parents=True)
    source={}
    for name in ('eval_smolvla_instrumented.py','sim_env.py','eval_diagnostics.py','rby1_format.py','success_original.py','original_predicates.py'):
        p=project/('scripts/vendor' if name=='original_predicates.py' else 'scripts')/name
        p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# CPU TEST ONLY '+name);source[str(p)]=a.sha(p)
    horizon=project/'vla_lab/eval_horizons.json';write(horizon,{'T1':2})
    checkpoint=dict(policy_path=str(run/'train/checkpoints/150000/pretrained_model'),model_sha256='model',
        config_sha256='config',processor_sha256={'processor':'sha'},checkpoint_manifest_sha256='checkpoint')
    metadata=dict(checkpoint,task='T1',seeds=a.SEEDS,horizon_steps=2,fps=15,chunk_size=50,n_action_steps=50,source_sha256=source)
    write(folder/'evaluation_manifest.json',metadata)
    write(run/'immutable_manifest.json',dict(source_sha256=source,input_sha256={str(horizon):a.sha(horizon)}))
    diagnostic=[]
    for i in range(2):
        diagnostic.append(dict(schema_version=1,task='T1',control_step=i+1,phase='post_update_pre_action',
            cached_predicate_matches_snapshot=True,capture_performs_refresh=False,capture_performs_success_update=False,
            raw_predicate=False,success_original=False,snapshot=dict(predicate=False,success_original=False),capture_errors=[]))
    terminal=dict(diagnostic[-1],phase='post_action_refresh_only',cached_predicate_matches_snapshot=False)
    diagnostic_metadata=dict(task='T1',schema_version=1,capture_errors=[],mapping=dict(
        predicate_sha256=a.sha(project/'scripts/vendor/original_predicates.py')))
    trace=[dict(tcp_left=[0.,0.,0.],tcp_right=[0.,0.,0.],open_left=1.,open_right=1.)]*2
    values=dict(actions=np.zeros((2,16),dtype=np.float32),trace=np.array([json.dumps(t) for t in trace]),
        diagnostics=np.array([json.dumps(t) for t in diagnostic]),success=np.array(False),
        terminal_diagnostics=json.dumps(terminal),diagnostic_metadata=json.dumps(diagnostic_metadata),
        action_replan=np.array([True,False]),select_action_wall_ms=np.array([1.,.1]))
    rows=[]
    for seed in a.SEEDS:
        np.savez_compressed(folder/f'episode_seed{seed}.npz',**values)
        rows.append(dict(task='T1',seed=seed,success=False,steps=2,action_count=2,inference_count=1,
            raw_predicate_true_frames=0,chunk_size=50,n_action_steps=50))
    summary=dict(task='T1',episodes=50,successes=0,policy_path=checkpoint['policy_path'],horizon_steps=2,
        seeds=[100000,100049],chunk_size=50,n_action_steps=50,diagnostic_schema='success-snapshot-v1',inference_count=50)
    write(folder/'episodes.json',rows);write(folder/'summary.json',summary)
    return run,project,checkpoint,values,rows


class Tests(unittest.TestCase):
    def test_exact50_npz_and_idempotent_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            run,project,checkpoint,_,_=fixture(Path(tmp))
            with patch.object(a,'PROJECT',project):
                result=a.validate_task(run,'T1',checkpoint)
                self.assertEqual(result['episodes'],50);self.assertEqual(result['successes'],0)
                self.assertEqual(result,a.validate_task(run,'T1',checkpoint))

    def test_missing_episode_or_duplicate_seed_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            run,project,checkpoint,_,rows=fixture(Path(tmp))
            with patch.object(a,'PROJECT',project):
                write(run/'eval/T1/episodes.json',rows[:25])
                with self.assertRaises(ValueError):a.validate_task(run,'T1',checkpoint,False)
                rows[-1]['seed']=rows[0]['seed'];write(run/'eval/T1/episodes.json',rows)
                with self.assertRaises(ValueError):a.validate_task(run,'T1',checkpoint,False)

    def test_model_config_processor_or_protocol_binding_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            run,project,checkpoint,_,_=fixture(Path(tmp));path=run/'eval/T1/evaluation_manifest.json';value=a.read(path)
            with patch.object(a,'PROJECT',project):
                for key in ('model_sha256','config_sha256','processor_sha256','checkpoint_manifest_sha256','policy_path','n_action_steps','seeds'):
                    bad=deepcopy(value);bad[key]='corrupt';write(path,bad)
                    with self.subTest(key=key),self.assertRaises(ValueError):a.validate_task(run,'T1',checkpoint,False)
                write(path,value);summary=a.read(run/'eval/T1/summary.json');summary['successes']=1;write(run/'eval/T1/summary.json',summary)
                with self.assertRaises(ValueError):a.validate_task(run,'T1',checkpoint,False)

    def test_corrupt_replan_predicate_trace_and_extra_artifact_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            run,project,checkpoint,values,_=fixture(Path(tmp));path=run/'eval/T1/episode_seed100000.npz'
            with patch.object(a,'PROJECT',project):
                for key,value in [('action_replan',np.array([True,True])),('actions',np.full((2,16),np.nan)),
                    ('diagnostic_metadata',json.dumps(dict(task='T1',schema_version=1,capture_errors=[],mapping={'predicate_sha256':'wrong'})))]:
                    bad=dict(values);bad[key]=value;np.savez_compressed(path,**bad)
                    with self.subTest(key=key),self.assertRaises(ValueError):a.validate_task(run,'T1',checkpoint,False)
                bad=dict(values);d=json.loads(str(values['diagnostics'][0]));d['snapshot']['predicate']=True
                bad['diagnostics']=np.array([json.dumps(d),str(values['diagnostics'][1])]);np.savez_compressed(path,**bad)
                with self.assertRaises(ValueError):a.validate_task(run,'T1',checkpoint,False)
                np.savez_compressed(path,**values);np.savez_compressed(run/'eval/T1/episode_seed100050.npz',**values)
                with self.assertRaises(ValueError):a.validate_task(run,'T1',checkpoint,False)

    def test_statistics_population_sd_and_denominator(self):
        rows={t:[dict(task=t,seed=s,success=i<k*5) for i,s in enumerate(a.SEEDS)] for k,t in enumerate(a.TASKS,1)}
        value=a.task_statistics(rows,a.SEEDS);self.assertEqual(value['episodes'],500);self.assertEqual(value['successes'],275)
        self.assertEqual(value['ddof'],0);self.assertAlmostEqual(value['task_rate_population_sd_pp'],np.std(np.arange(10,101,10)))
        partial={t:r[:25] for t,r in rows.items()}
        with self.assertRaises(ValueError):a.task_statistics(partial,a.SEEDS)
        self.assertEqual(a.task_statistics(partial,a.PARENT_SEEDS)['episodes'],250)

    def test_training_contract_rejects_wrong_budget_data_or_sampler(self):
        baseline=a.read(a.BASE_MODEL/'config.json');original=a.read(a.BASE_MODEL/'train_config.json')
        training=deepcopy(original);training.update(steps=150000,save_freq=5000);training['scheduler']['num_decay_steps']=150000
        dataset=dict(episodes=1000,retained_episodes=500,additional_episodes=500,frames=10000,
            task_episode_indices={t:list(range(i*100,(i+1)*100)) for i,t in enumerate(a.TASKS)})
        manifest=dict(schema='expanded1000-checkpoint-v1',training_mode='official',completed_steps=150000,
            dataset_episodes=1000,retained_episodes=500,additional_episodes=500,dataset_frames=10000,
            action_representation='absolute_joint_targets_v1',resume_sampler_exact=True,
            training_config_audit=dict(status='PASS',original_forward_loss_unchanged=True,
                action_representation='absolute_joint_targets_v1',training_steps=150000,batch_size=16,training_seed=1000),
            sampler_state=dict(consumed_samples=2400000,task_sample_counts=[240000]*10))
        a.training_contract(dataset,manifest,training,baseline,baseline,original)
        for key,value in [('completed_steps',100000),('dataset_episodes',500),('schema','wrong'),
            ('sampler_state',dict(consumed_samples=2400000,task_sample_counts=[240001]*10))]:
            bad=deepcopy(manifest);bad[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):a.training_contract(dataset,bad,training,baseline,baseline,original)
        bad=deepcopy(dataset);bad['task_episode_indices']['T1'][0]=100
        with self.assertRaises(ValueError):a.training_contract(bad,manifest,training,baseline,baseline,original)

    def test_report_keeps_parent250_separate_from_new500(self):
        current={t:[dict(task=t,seed=s,success=True) for s in a.SEEDS] for t in a.TASKS}
        full=a.task_statistics(current,a.SEEDS);p=a.paired([False]*250,[True]*250);b=a.paired([False]*500,[True]*500)
        report=dict(status='complete',created_at='TEST FIXTURE',checkpoint=dict(dataset_frames=10000),full_evaluation=full,
            parent_paired250=p,baseline_paired500=b,tasks={t:dict(full_evaluation=dict(successes=50),
                parent_paired25=a.paired([False]*25,[True]*25),baseline_paired50=a.paired([False]*50,[True]*50)) for t in a.TASKS},
            failure_stages={'parent_paired250':{'parent':{'grasp':250},'new':{}},
                'baseline_paired500':{'baseline':{'grasp':500},'new':{}}},comparison_limits=['TEST FIXTURE ONLY'])
        text=a.render(report);self.assertIn('전체 500회',text);self.assertIn('비교 가능한 250쌍',text)
        for key in ('full_evaluation','parent_paired250','baseline_paired500'):
            bad=deepcopy(report);bad[key]['episodes']-=1
            with self.subTest(key=key),self.assertRaises(ValueError):a.render(bad)


if __name__=='__main__':unittest.main(verbosity=2)
