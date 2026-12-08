"""Small CPU-only tests for new composition, durable orchestration and report gates."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import prepare_drawer_clearance_balanced as data
import run_drawer_clearance_balanced_pipeline as pipeline
import analyze_drawer_clearance_balanced as analysis


def provenance():
    return [dict(episode_index=i,task=f'T{i//50+1}',frames=10,
        origin='drawer_clearance' if f'T{i//50+1}' in data.REPLACED else 'retained_strategy_v3') for i in range(500)]


class Contracts(unittest.TestCase):
    def test_layout_and_cursor(self):
        value=data.task_layout(provenance())
        self.assertEqual(value['task_frame_counts'],{t:500 for t in data.TASKS})
        self.assertEqual(value['task_frame_ranges']['T10'][-1],[4990,5000])
        self.assertEqual(value['task_index_to_task']['6'],'T7')

    def test_layout_rejects_bad_indices_and_task_counts(self):
        rows=provenance();rows[2]['episode_index']=3
        with self.assertRaises(ValueError):data.task_layout(rows)
        rows=provenance();rows[-1]['task']='T1'
        with self.assertRaises(ValueError):data.task_layout(rows)
        with self.assertRaises(ValueError):data.task_layout(provenance()[:-1])

    def test_clearance_requires_measured_zero_not_boolean(self):
        value=dict(passed=True,clearance=dict(passed=True,unexpected_contact_frames=0,allowed_hook_contact_frames=10))
        self.assertEqual(data.validate_clearance_report(value)['allowed_hook_contact_frames'],10)
        for mutation in ({},dict(passed=False,unexpected_contact_frames=0),dict(passed=True,unexpected_contact_frames=1),
                         dict(passed=True,unexpected_contact_frames=False)):
            with self.assertRaises(ValueError):data.validate_clearance_report(dict(passed=True,clearance=mutation))

    def test_exact400_retained_and100_new_sources(self):
        #206 compact sources:6 original50-episode datasets +100 v3 +100 new.
        from types import SimpleNamespace
        parent={'provenance':[]};prior={'tasks':{}};collection={'status':'complete','tasks':{}}
        lookup={};reports={}
        for n,task in enumerate(data.TASKS):
            prior['tasks'][task]={'episodes':[]}
            if task in data.REPLACED:collection['tasks'][task]={'episodes':[]}
            for j in range(50):
                root=Path('/tmp/old')/task/(str(j) if task in ('T3','T4','T7','T10') else 'all')
                commit=str(root/'commit.json') if task in ('T3','T4','T7','T10') else None
                raw=f'{task}-old-{j}'
                row=dict(episode_index=n*50+j,task=task,source_dataset=str(root),source_episode_index=0 if commit else j,
                    raw_episode_id=raw,seed=j,frames=10,commit_path=commit,commit_sha256='oldhash' if commit else None)
                parent['provenance'].append(row)
                if str(root) not in lookup:lookup[str(root)]={'root':root,'history':[],'episodes':SimpleNamespace(iloc=[])}
                lookup[str(root)]['history'].append(dict(raw_episode_id=raw,initial_layout=dict(seed=j)))
                lookup[str(root)]['episodes'].iloc.append(dict(length=10))
                prior['tasks'][task]['episodes'].append(dict(seed=j,raw_episode_id=raw,commit_path=commit,commit_sha256='oldhash',dataset_directory=str(root)))
                if task in data.REPLACED:
                    newroot=Path('/tmp/new')/task/str(j);newcommit=str(newroot/'commit.json')
                    entry=dict(seed=j,raw_episode_id=f'{task}-new-{j}',commit_path=newcommit,dataset_directory=str(newroot))
                    collection['tasks'][task]['episodes'].append(entry)
                    lookup[str(newroot)]={'root':newroot,'history':[dict(raw_episode_id=entry['raw_episode_id'],initial_layout=dict(seed=j))],
                        'episodes':SimpleNamespace(iloc=[dict(length=10)])}
                    reports[newcommit]=dict(strategy_report=dict(passed=True,clearance=dict(passed=True,unexpected_contact_frames=0)))
        def reader(path):
            if str(path) in reports:return reports[str(path)]
            if Path(path).parent==data.PARENT:return prior
            return collection
        with patch.object(data,'read',side_effect=reader),patch.object(data,'cancelled'), \
             patch.object(data,'verify_commit',side_effect=lambda e,t,r:copy.deepcopy(lookup[e['dataset_directory']])), \
             patch.object(data,'source_dataset',side_effect=lambda p,t,n:copy.deepcopy(lookup[p])):
            sources=data.select_sources(Path('/tmp/new-run'),parent)
            self.assertEqual(len(sources),206)
            self.assertEqual(sum(len(s['history']) for s in sources if s['origin']=='retained_strategy_v3'),400)
            self.assertEqual(sum(len(s['history']) for s in sources if s['origin']=='drawer_clearance'),100)
            self.assertEqual([s['root'] for s in sources if s['origin']=='drawer_clearance'],
                [Path('/tmp/new')/t/str(j) for t in ('T4','T7') for j in range(50)])
            collection['tasks']['T4']['episodes'][1]['seed']=0
            with self.assertRaises(ValueError):data.select_sources(Path('/tmp/new-run'),parent)

    def test_partial_task_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory);folder=run/'eval/T4';folder.mkdir(parents=True);(folder/'episodes.json').write_text('[1,2]')
            pipeline.quarantine_partial_evaluation(run,'T4')
            self.assertFalse(folder.exists());self.assertEqual((run/'eval_interrupted/T4-000/episodes.json').read_text(),'[1,2]')
            folder.mkdir();(folder/'summary.json').write_text('{}')
            pipeline.quarantine_partial_evaluation(run,'T4');self.assertTrue(folder.exists())

    def test_dataset_staging_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory);out=run/data.DATASET_REL;out.mkdir(parents=True);(out/'sentinel').write_text('retain')
            pipeline.quarantine_uncommitted_dataset(run)
            found=list((run/'dataset_interrupted').glob('*/sentinel'));self.assertEqual(len(found),1)
            self.assertEqual(found[0].read_text(),'retain')

    def test_process_retry_only(self):
        with patch.object(pipeline,'should_stop'),patch.object(pipeline,'disk_guard'),patch.object(pipeline,'status'),patch.object(pipeline.time,'sleep'):
            calls=[]
            def transient():
                calls.append(1)
                if len(calls)<3:raise pipeline.StageProcessError('exit')
                return 'ok'
            self.assertEqual(pipeline.retry(Path('/tmp'),'test',transient),'ok');self.assertEqual(len(calls),3)
            calls=[]
            def integrity():calls.append(1);raise ValueError('SHA mismatch')
            with self.assertRaises(ValueError):pipeline.retry(Path('/tmp'),'test',integrity)
            self.assertEqual(len(calls),1)

    def test_parent_completion_required(self):
        with patch.object(pipeline,'read',return_value=dict(status='failed')):
            self.assertFalse(pipeline.parent_ready(Path('/tmp'))[0])
        fake={'status.json':dict(status='complete',evaluation=dict(evaluated=250)),
              'comparison.json':dict(combined=dict(episodes=250)),'analysis.json':dict(status='PASS')}
        with patch.object(pipeline,'read',side_effect=lambda p:fake[p.name]):
            self.assertTrue(pipeline.parent_ready(Path('/tmp'))[0])

    def test_pairing_and_partial_report_rejected(self):
        value=analysis.paired([True,False,False],[False,True,True])
        self.assertEqual((value['failure_to_success'],value['success_to_failure']),(2,1))
        with self.assertRaises(ValueError):analysis.render(dict(status='running',combined=dict(episodes=249)))
        with self.assertRaises(ValueError):analysis.paired([True],[1])

    def test_final_checkpoint_requires100k_and_actual_balance(self):
        import train_drawer_clearance_balanced as trainer
        baseline=analysis.read(analysis.BASE_MODEL/'config.json')
        original=analysis.read(analysis.BASE_MODEL/'train_config.json')
        training=copy.deepcopy(original);training.update(steps=100000,save_freq=5000)
        training['scheduler']['num_decay_steps']=100000
        run=Path('/tmp/new-clearance-fixture');model=run/'train/checkpoints/100000/pretrained_model'
        manifest=dict(completed_steps=100000,dataset_episodes=500,dataset_frames=12345,
            initial_policy_sha256=data.PUBLIC_SHA,initial_policy_revision=data.BASE_REVISION,stats_sha256='sha',
            training_config_audit=dict(status='PASS',original_forward_loss_unchanged=True,action_representation='absolute_joint_targets_v1',
                training_steps=100000,batch_size=16,training_seed=1000),
            sampler_state=dict(consumed_samples=1600000,task_sample_counts=[160000]*10),resume_sampler_exact=True,
            model_sha256='model',config_sha256='cfg',training_config_sha256='train',processor_sha256={},attempt=0,resume_from_step=0)
        files={str(run/'train/training_status.json'):dict(status='complete',step=100000,steps=100000,training_mode='official'),
            str(model/'config.json'):baseline,str(analysis.BASE_MODEL/'config.json'):baseline,
            str(model/'train_config.json'):training,str(analysis.BASE_MODEL/'train_config.json'):original,
            str(run/data.DATASET_REL/'meta/stats.json'):{}}
        with patch.object(analysis,'check_manifest',return_value=dict(frames=12345)), \
             patch.object(trainer,'verify_checkpoint',return_value=manifest),patch.object(analysis,'sha',return_value='sha'), \
             patch.object(analysis,'read',side_effect=lambda p:files[str(p)]):
            self.assertEqual(analysis.checkpoint_identity(run)['completed_steps'],100000)
            manifest['completed_steps']=25000
            with self.assertRaises(ValueError):analysis.checkpoint_identity(run)
            manifest['completed_steps']=100000;manifest['sampler_state']['task_sample_counts'][0]-=1
            with self.assertRaises(ValueError):analysis.checkpoint_identity(run)

    def test_new_model_budget_and_metadata_name(self):
        self.assertEqual(data.MODEL_MANIFEST,'drawer_clearance_balanced_manifest.json')
        self.assertEqual(pipeline.ANALYZER.name,'analyze_drawer_clearance_balanced.py')
        self.assertEqual(pipeline.COLLECTOR.name,'collect_drawer_clearance.py')
        self.assertEqual(set(pipeline.REPLACED),{'T4','T7'})
        self.assertEqual(str(data.DATASET_REL),'datasets/merged/RBY1-T1-T10-DrawerClearanceBalanced')


if __name__=='__main__':unittest.main()
