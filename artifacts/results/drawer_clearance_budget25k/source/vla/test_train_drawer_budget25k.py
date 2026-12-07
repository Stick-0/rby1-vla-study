"""CPU checks for the25k budget/schedule comparison; no real model is trained."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

import train_drawer_budget25k as trainer
from task_balanced_sampler import ConsumedSampleAudit, sampler_from_dataset


def config_fixture(*, resume=False, smoke=False):
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # Registers saved config type.
    from lerobot.configs.train import TrainPipelineConfig
    cfg = TrainPipelineConfig.from_pretrained(trainer.REFERENCE_MODEL, local_files_only=True)
    cfg.policy.device = 'cuda'  # Inspect requested config without initializing CUDA on CPU-only test hosts.
    cfg.policy.scheduler_decay_steps = 25000; cfg.scheduler.num_decay_steps = 25000
    cfg.dataset.root = str(trainer.RUN / trainer.DATASET_REL); cfg.dataset.repo_id = trainer.REPO_ID
    cfg.steps = 2 if smoke else 25000; cfg.save_freq = 2 if smoke else 5000
    cfg.output_dir = trainer.RUN / ('preflight_train' if smoke else 'train')
    cfg.resume = resume
    config_path = cfg.output_dir / 'checkpoints/005000/pretrained_model/train_config.json' if resume else None
    cfg.policy.pretrained_path = config_path.parent if resume else trainer.PUBLIC_BASE
    cfg.checkpoint_path = config_path.parent.parent if resume else None
    args = SimpleNamespace(run=trainer.RUN, output=cfg.output_dir, steps=cfg.steps, save_freq=cfg.save_freq,
                           resume=resume, config_path=config_path, smoke=smoke)
    return cfg, args


class Budget25kTests(unittest.TestCase):
    def test_complete_config_difference_whitelist(self):
        cfg,args=config_fixture()
        result=trainer.config_check(cfg,args)
        changed={r['path'] for r in result['full_config_comparison']['differences']}
        self.assertEqual(changed,{'steps','scheduler.num_decay_steps','policy.scheduler_decay_steps','dataset.root','output_dir'})
        self.assertEqual(result['training_steps'],25000)
        self.assertIn('not a fixed-schedule step-only effect',result['full_config_comparison']['interpretation'])

    def test_hidden_policy_optimizer_and_data_changes_rejected(self):
        cfg,args=config_fixture();base=cfg.to_dict()
        for path,value in [(('policy','attention_mode'),'other'),(('policy','optimizer_eps'),1e-4),
                           (('dataset','image_transforms','enable'),True),(('batch_size',),32),
                           (('policy','normalization_mapping','ACTION'),'MIN_MAX'),(('optimizer','weight_decay'),0.1),
                           (('save_checkpoint',),False),(('save_freq',),25000),(('scheduler','num_decay_steps'),100000)]:
            actual=deepcopy(base);node=actual
            for key in path[:-1]:node=node[key]
            node[path[-1]]=value
            with self.subTest(path=path),self.assertRaises(ValueError):trainer.compare_reference_config(actual,args)

    def test_factory_public6_to_dataset16_only(self):
        cfg,args=config_fixture();actual=cfg.to_dict()
        actual['policy']['output_features']['action']['shape']=[6]
        result=trainer.compare_reference_config(actual,args,allow_public_output=True)
        self.assertTrue(result['factory_action_feature_resolution_pending'])
        self.assertEqual(actual['policy']['output_features']['action']['shape'],[6])
        with self.assertRaises(ValueError):trainer.compare_reference_config(actual,args,allow_public_output=False)
        actual['policy']['output_features']['action']['shape']=[14]
        with self.assertRaises(ValueError):trainer.compare_reference_config(actual,args,allow_public_output=True)

    def test_resume_and_smoke_metadata_only_paths(self):
        for resume,smoke in [(True,False),(False,True)]:
            cfg,args=config_fixture(resume=resume,smoke=smoke)
            self.assertEqual(trainer.config_check(cfg,args)['status'],'PASS')
        cfg,args=config_fixture(resume=True)
        cfg.policy.pretrained_path=trainer.REFERENCE_MODEL
        with self.assertRaises(ValueError):trainer.config_check(cfg,args)

    def test_full400k_prefix_matches_actual100k_metrics_and_idempotence(self):
        with tempfile.TemporaryDirectory(prefix='drawer-budget25k-prefix-') as name:
            run=Path(name); reference=trainer.REFERENCE100K/trainer.DATASET_REL;dataset=run/trainer.DATASET_REL
            # Only temporary numeric tables are copied: source bytes and video
            # files stay untouched. /tmp may be on a different filesystem.
            for section in ('data','meta/episodes'):
                for source in sorted((reference/section).rglob('*.parquet')):
                    target=dataset/source.relative_to(reference);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
            manifest=trainer.read(trainer.REFERENCE100K/'dataset_manifest.json')
            trainer.write(run/'dataset_manifest.json',{'frames':manifest['frames'],'fixture_only':True})
            result=trainer.check_sample_prefix(run)
            self.assertEqual(result['compared_samples'],400000)
            self.assertEqual(result['task_sample_counts'],[40000]*10)
            self.assertEqual(result['current_prefix_sha256'],result['parent_prefix_sha256'])
            self.assertEqual(result['first400k_chain_sha256'],'e778abacd5781e528780cf3ff5cc73e688fbaf7ddecd5f466dadb4e6c765e362')
            self.assertIn(1,result['checked_reference_metric_steps']);self.assertIn(25000,result['checked_reference_metric_steps'])
            self.assertEqual(len(result['checked_reference_metric_steps']),251)
            before=(run/trainer.PREFIX_CHECK).read_bytes()
            self.assertEqual(trainer.check_sample_prefix(run),result)
            self.assertEqual((run/trainer.PREFIX_CHECK).read_bytes(),before)
            changed=deepcopy(result);changed['reference_first400k_chain_sha256']='0'*64
            trainer.write(run/trainer.PREFIX_CHECK,changed)
            with self.assertRaises(ValueError):trainer.check_sample_prefix(run)
        self.assertFalse(torch.cuda.is_initialized())

    def test_25k_resume_retains_reference_prefix_after_prefetch(self):
        root=trainer.REFERENCE100K/trainer.DATASET_REL
        sampler=sampler_from_dataset(root,total_samples=400000)
        audit=ConsumedSampleAudit(sampler)
        stream=iter(sampler)
        for _ in range(7):
            indices=np.asarray([next(stream) for _ in range(16)],dtype=np.int64)
            audit.validate_batch({'index':indices,'task_index':sampler.task_indices[indices]});audit.commit_batch()
        for _ in range(128):next(stream)  # Simulated producer-side worker prefetch.
        state=audit.state_dict()
        resumed=sampler_from_dataset(root,total_samples=400000,start_sample=112)
        restarted=ConsumedSampleAudit(resumed,state=state)
        reference=sampler_from_dataset(root,total_samples=1600000)
        self.assertTrue(np.array_equal(resumed.indices_at(112,160),reference.indices_at(112,160)))
        self.assertEqual(restarted.state_dict(),state)
        self.assertEqual(resumed.counts_at(400000).tolist(),[40000]*10)


if __name__=='__main__':unittest.main(verbosity=2)
