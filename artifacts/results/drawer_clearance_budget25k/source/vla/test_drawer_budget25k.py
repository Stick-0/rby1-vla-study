"""CPU-only contracts for identical-data25k preparation and durable evaluation."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import prepare_drawer_budget25k as data
import run_drawer_budget25k_pipeline as pipeline
import analyze_drawer_budget25k as analysis


class Contracts(unittest.TestCase):
    def test_hardlink_all_bytes_no_rewrite(self):
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'source';target=Path(directory)/'new';source.mkdir()
            (source/'meta').mkdir();(source/'meta/stats.json').write_text('{"mean":[1,2,3]}\n')
            (source/'data.bin').write_bytes(b'frame-array')
            files={str(p.relative_to(source)):data.identity(p) for p in source.rglob('*') if p.is_file()}
            data.hardlink_tree(source,target,files)
            for rel,expected in files.items():
                self.assertEqual(data.identity(target/rel),expected)
                self.assertTrue(os.path.samestat((source/rel).stat(),(target/rel).stat()))
            self.assertEqual((target/'meta/stats.json').read_bytes(),b'{"mean":[1,2,3]}\n')

    def test_hardlink_rejects_changed_inventory_and_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'source';source.mkdir();(source/'a').write_bytes(b'old')
            files={'a':data.identity(source/'a')};(source/'a').write_bytes(b'new')
            with self.assertRaises(ValueError):data.hardlink_tree(source,Path(directory)/'new',files)
            with self.assertRaises(ValueError):data.hardlink_tree(source,Path(directory)/'other',{})

    def test_hardlink_rejects_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'source';source.mkdir();(source/'a').write_bytes(b'x');(source/'b').symlink_to(source/'a')
            files={p.name:data.identity(p) for p in source.iterdir()}
            with self.assertRaises(ValueError):data.hardlink_tree(source,Path(directory)/'new',files)

    def test_pipeline_has_no_collector(self):
        self.assertFalse(hasattr(pipeline,'COLLECTOR'));self.assertFalse(hasattr(pipeline,'collection_phase'))
        self.assertEqual(pipeline.PARENT,data.REFERENCE100K)
        self.assertEqual(data.MODEL_MANIFEST,'drawer_budget25k_manifest.json')
        self.assertEqual(pipeline.ANALYZER.name,'analyze_drawer_budget25k.py')
        self.assertEqual(analysis.SEEDS,list(range(100000,100025)))

    def test_partial_outputs_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory);partial=run/'eval/T7';partial.mkdir(parents=True);(partial/'episodes.json').write_text('[1]')
            pipeline.quarantine_partial_evaluation(run,'T7')
            self.assertEqual((run/'eval_interrupted/T7-000/episodes.json').read_text(),'[1]')
            stage=run/data.DATASET_REL;stage.mkdir(parents=True);(stage/'data').write_bytes(b'keep')
            pipeline.quarantine_uncommitted_dataset(run)
            self.assertEqual(len(list((run/'dataset_interrupted').glob('*/data'))),1)

    def test_only_process_failures_retry(self):
        with patch.object(pipeline,'should_stop'),patch.object(pipeline,'disk_guard'),patch.object(pipeline,'status'),patch.object(pipeline.time,'sleep'):
            attempts=[]
            def process():
                attempts.append(1)
                if len(attempts)<3:raise pipeline.StageProcessError('exit')
                return 'PASS'
            self.assertEqual(pipeline.retry(Path('/tmp'),'test',process),'PASS')
            def invalid():raise ValueError('changed SHA')
            with self.assertRaises(ValueError):pipeline.retry(Path('/tmp'),'test',invalid)

    def test_final_model_requires25k_and_exact_prefix(self):
        import train_drawer_budget25k as trainer
        baseline=analysis.read(analysis.BASE_MODEL/'config.json');original=analysis.read(analysis.BASE_MODEL/'train_config.json')
        training=deepcopy(original);training.update(steps=25000,save_freq=5000);training['scheduler']['num_decay_steps']=25000
        run=Path('/tmp/budget25k-fixture');model=run/'train/checkpoints/025000/pretrained_model'
        prefix=dict(status='PASS',reference_run=str(data.REFERENCE100K),reference_steps=100000,compared_samples=400000,
            first400k_chain_sha256='chain',reference_first400k_chain_sha256='chain',task_sample_counts=[40000]*10,reference_metrics_sha256='sha')
        manifest=dict(completed_steps=25000,dataset_episodes=500,dataset_frames=226547,
            initial_policy_sha256=data.PUBLIC_SHA,initial_policy_revision=data.BASE_REVISION,stats_sha256='sha',
            training_config_audit=dict(status='PASS',original_forward_loss_unchanged=True,action_representation='absolute_joint_targets_v1',
                training_steps=25000,batch_size=16,training_seed=1000),
            sampler_state=dict(consumed_samples=400000,task_sample_counts=[40000]*10,actual_index_chain_sha256='chain'),
            sample_prefix_check=prefix,sampling_prefix_check_sha256='sha',resume_sampler_exact=True,
            model_sha256='model',config_sha256='cfg',training_config_sha256='train',processor_sha256={},attempt=0,resume_from_step=0)
        files={str(run/'train/training_status.json'):dict(status='complete',step=25000,steps=25000,training_mode='official'),
            str(model/'config.json'):baseline,str(analysis.BASE_MODEL/'config.json'):baseline,
            str(model/'train_config.json'):training,str(analysis.BASE_MODEL/'train_config.json'):original,
            str(run/data.DATASET_REL/'meta/stats.json'):{},str(run/'sampling_prefix_check.json'):prefix}
        with patch.object(analysis,'check_manifest',return_value=dict(frames=226547)),patch.object(trainer,'verify_checkpoint',return_value=manifest), \
             patch.object(analysis,'sha',return_value='sha'),patch.object(analysis,'read',side_effect=lambda p:files[str(p)]):
            self.assertEqual(analysis.checkpoint_identity(run)['completed_steps'],25000)
            manifest['completed_steps']=100000
            with self.assertRaises(ValueError):analysis.checkpoint_identity(run)
            manifest['completed_steps']=25000;manifest['sampler_state']['actual_index_chain_sha256']='changed'
            with self.assertRaises(ValueError):analysis.checkpoint_identity(run)

    def test_incomplete_report_and_invalid_pairing_rejected(self):
        with self.assertRaises(ValueError):analysis.render(dict(status='running',combined=dict(episodes=249)))
        with self.assertRaises(ValueError):analysis.paired([True],[1])
        value=analysis.paired([True,False],[False,True]);self.assertEqual(value['mcnemar_exact_two_sided_p'],1.)


if __name__=='__main__':unittest.main()
