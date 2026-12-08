"""CPU regression checks for real DataLoader/Accelerate and sampler resumption."""
import copy
import itertools
import inspect
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import Dataset

from task_balanced_sampler import (ConsumedSampleAudit, TaskBalancedFrameSampler,
                                  torch_with_balanced_loader)


def fixture(total=1600, start=0, drop=0):
    lengths = np.arange(3, 13, dtype=np.int64)
    ends = lengths.cumsum(); starts = np.r_[0, ends[:-1]]
    tasks = np.repeat(np.arange(10), lengths)
    return TaskBalancedFrameSampler(tasks, starts, ends, total_samples=total,
                                    start_sample=start, drop_n_last_frames=drop)


class Rows(Dataset):
    def __init__(self, sampler): self.sampler = sampler
    def __len__(self): return len(self.sampler.task_indices)
    def __getitem__(self, index):
        return {'index': torch.tensor(index), 'task_index': torch.tensor(self.sampler.task_indices[index]),
                'action': torch.tensor([float(index)])}


def consume(sampler, state=None, stop_batches=None, workers=0, accelerate=False):
    rows = Rows(sampler); audit = ConsumedSampleAudit(sampler, state=state)
    proxy = torch_with_balanced_loader(torch, rows, sampler, num_workers=workers)
    before = torch.get_rng_state().clone()
    loader = proxy.utils.data.DataLoader(rows, batch_size=16, num_workers=workers, shuffle=True,
                                        sampler=None, pin_memory=False, drop_last=False,
                                        prefetch_factor=2 if workers else None)
    if accelerate:
        from accelerate import Accelerator
        loader = Accelerator(cpu=True).prepare(loader)
    seen = []
    for i, batch in enumerate(loader):
        audit.validate_batch(batch); audit.commit_batch()
        seen.extend(batch['index'].tolist())
        if stop_batches is not None and i+1 == stop_batches: break
    if not accelerate:
        assert torch.equal(before, torch.get_rng_state()), 'Loader consumed model global Torch RNG'
    return audit.state_dict(), seen


class BalancedSamplerTests(unittest.TestCase):
    def test_every_aligned_block_and_full_budget_exact(self):
        sampler=fixture(); indices=np.asarray(list(sampler)); tasks=sampler.task_indices[indices]
        self.assertTrue(np.all(np.sort(tasks.reshape(-1,10),axis=1)==np.arange(10)))
        self.assertEqual(np.bincount(tasks).tolist(),[160]*10)
        self.assertEqual(len(set(tuple(row) for row in tasks.reshape(-1,10))),160)

    def test_nonboundary_resume_identical(self):
        full=list(fixture())
        for cursor in (1,16,32,159,160,1600):
            self.assertEqual(list(fixture(start=cursor)),full[cursor:])

    def test_tail_exclusion_matches_episode_aware_range(self):
        s=fixture(drop=2)
        actual=set(itertools.chain.from_iterable(s.pools.values()))
        expected=set(); offset=0
        for length in range(3,13): expected.update(range(offset,offset+length-2));offset+=length
        self.assertEqual(actual,expected)
        with self.assertRaises(ValueError): fixture(drop=3)

    def test_uniform_frames_within_unequal_tasks(self):
        s=fixture(total=100_000); indices=np.asarray(list(s))
        for task,pool in s.pools.items():
            counts=np.array([(indices==i).sum() for i in pool]);expected=10_000/len(pool)
            self.assertLess(float(np.abs(counts-expected).max()),0.15*expected)

    def test_actual_dataloader_prefetch_resume(self):
        full, expected=consume(fixture(),workers=2)
        partial, first=consume(fixture(),stop_batches=7,workers=2)
        continued, tail=consume(fixture(start=112),state=partial,workers=2)
        self.assertEqual(first+tail,expected);self.assertEqual(continued,full)

    def test_accelerate_prepared_loader_preserves_stream(self):
        actual, indices=consume(fixture(total=160),accelerate=True)
        self.assertEqual(indices,list(fixture(total=160)))
        self.assertEqual(actual['task_sample_counts'],[16]*10)

    def test_audit_counts_commit_only_and_invalid_batch(self):
        s=fixture(total=32);a=ConsumedSampleAudit(s);indices=s.indices_at(0,16)
        batch={'index':indices,'task_index':s.task_indices[indices]}
        a.validate_batch(batch);self.assertEqual(a.consumed,0)
        with self.assertRaises(ValueError):a.state_dict()
        a.commit_batch();self.assertEqual(a.consumed,16)
        with self.assertRaises(ValueError):a.validate_batch(batch)
        bad=copy.deepcopy(a.state_dict());bad['task_sample_counts'][0]+=1
        with self.assertRaises(ValueError):ConsumedSampleAudit(fixture(total=32,start=16),state=bad)

    def test_pool_change_and_missing_state_reject(self):
        partial,_=consume(fixture(total=32),stop_batches=1)
        with self.assertRaises(ValueError):ConsumedSampleAudit(fixture(total=32,start=16,drop=1),state=partial)
        with self.assertRaises(ValueError):ConsumedSampleAudit(fixture(total=32,start=16))

    def test_torch_global_loader_not_patched(self):
        real=torch.utils.data.DataLoader;s=fixture();rows=Rows(s)
        proxy=torch_with_balanced_loader(torch,rows,s,num_workers=0)
        self.assertIs(torch.utils.data.DataLoader,real);self.assertIs(proxy.Tensor,torch.Tensor)
        with self.assertRaises(ValueError):proxy.utils.data.DataLoader(rows,batch_size=8,num_workers=0,drop_last=False)

    def test_actual_upstream_training_loop_uses_balanced_batches_cpu(self):
        """Run the original loop/update/Accelerate on a tiny CPU linear fixture."""
        from accelerate import Accelerator
        from lerobot.scripts import lerobot_train as upstream
        sampler=fixture(total=160);rows=Rows(sampler);audit=ConsumedSampleAudit(sampler)
        rows.meta=SimpleNamespace(stats={});rows.num_frames=len(rows);rows.num_episodes=10
        class ToyPolicy(torch.nn.Module):
            def __init__(self):
                super().__init__();self.weight=torch.nn.Parameter(torch.ones(1))
            def forward(self,batch):
                return (self.weight-batch['action']/100).square().mean(),{}
        policy=ToyPolicy()
        pcfg=SimpleNamespace(device='cpu',pretrained_path=None,type='toy',push_to_hub=False)
        cfg=SimpleNamespace(validate=lambda:None,to_dict=lambda:{'fixture':'CPU balanced loader wiring'},
            policy=pcfg,wandb=SimpleNamespace(enable=False),seed=1000,eval_freq=0,env=None,peft=None,
            rename_map={},use_rabc=False,resume=False,output_dir=Path('/tmp/unused-balanced-fixture'),
            batch_size=16,num_workers=0,dataset=SimpleNamespace(streaming=False),steps=10,log_freq=0,
            save_freq=10,save_checkpoint=False,optimizer=SimpleNamespace(grad_clip_norm=1.0))
        original_update=upstream.update_policy
        def update(*args,**kwargs):
            audit.validate_batch(args[2]); result=original_update(*args,**kwargs);audit.commit_batch();return result
        proxy=torch_with_balanced_loader(torch,rows,sampler,num_workers=0)
        with patch.multiple(upstream,torch=proxy,make_dataset=lambda cfg:rows,make_policy=lambda **kw:policy,
                make_pre_post_processors=lambda **kw:(lambda batch:batch,lambda batch:batch),
                make_optimizer_and_scheduler=lambda cfg,p:(torch.optim.Adam(p.parameters(),lr=.001),None),
                update_policy=update,init_logging=lambda **kw:None):
            inspect.unwrap(upstream.train)(cfg,accelerator=Accelerator(cpu=True,step_scheduler_with_optimizer=False))
        self.assertEqual(audit.counts.tolist(),[16]*10)
        self.assertEqual(audit.consumed,160)
        self.assertFalse(torch.equal(policy.weight.detach(),torch.ones(1)))
        self.assertFalse(torch.cuda.is_initialized())

    def test_real_config_allows_only_documented_changes(self):
        import train_drawer_clearance_balanced as trainer
        from lerobot.configs.train import TrainPipelineConfig
        cfg=TrainPipelineConfig.from_pretrained(trainer.BASELINE,local_files_only=True)
        cfg.policy.scheduler_decay_steps=100000;cfg.scheduler.num_decay_steps=100000
        cfg.dataset.root=str(trainer.RUN/trainer.DATASET_REL);cfg.dataset.repo_id=trainer.REPO_ID
        cfg.steps=100000;cfg.save_freq=5000;cfg.output_dir=trainer.RUN/'train'
        cfg.policy.pretrained_path=trainer.PUBLIC_BASE
        args=SimpleNamespace(run=trainer.RUN,output=cfg.output_dir,steps=100000,save_freq=5000,resume=False)
        self.assertEqual(trainer.config_check(cfg,args)['training_steps'],100000)
        cfg.policy.n_action_steps=15
        with self.assertRaises(ValueError):trainer.config_check(cfg,args)

    def retirement_fixture(self, base, removed=False):
        import train_drawer_clearance_balanced as t
        run=Path(base);output=run/'train';root=output/'checkpoints'
        old=root/'005000';new=root/'010000';(new/'pretrained_model').mkdir(parents=True)
        (new/'pretrained_model'/t.MODEL_MANIFEST).write_text('{}')
        if not removed:
            old.mkdir();(old/'partial_optimizer.bin').write_bytes(b'owned partial fixture')
        (root/'last').symlink_to(new.name)
        record={'path':str(old),'completed_steps':5000,'model_sha256':'a'*64,
            'checkpoint_manifest_sha256':'b'*64,'replacement':str(new),'status':'retiring',
            'replacement_model_sha256':'c'*64,'replacement_manifest_sha256':t.sha(new/'pretrained_model'/t.MODEL_MANIFEST)}
        t.write(output/'checkpoint_retention.json',{'retired':[],'pending':record})
        return t,run,output,old,new,record

    def test_pending_retirement_partial_and_already_removed(self):
        for removed in (False,True):
            with tempfile.TemporaryDirectory(prefix='balanced-retire-test-') as d:
                t,run,output,old,new,record=self.retirement_fixture(d,removed=removed)
                def checked(model,*args):
                    self.assertEqual(model,new/'pretrained_model')
                    return {'completed_steps':10000,'model_sha256':'c'*64}
                with patch.object(t,'verify_checkpoint',side_effect=checked) as verify:
                    self.assertTrue(t.recover_pending_retirement(output,run,{},'official'))
                    self.assertEqual(verify.call_count,1)
                    self.assertFalse(t.recover_pending_retirement(output,run,{},'official'))
                self.assertFalse(old.exists());self.assertTrue(new.is_dir())
                ledger=t.read(output/'checkpoint_retention.json')
                self.assertNotIn('pending',ledger);self.assertEqual(len(ledger['retired']),1)

    def test_pending_retirement_wrong_replacement_preserves_old(self):
        with tempfile.TemporaryDirectory(prefix='balanced-retire-test-') as d:
            t,run,output,old,new,record=self.retirement_fixture(d)
            with patch.object(t,'verify_checkpoint',return_value={'completed_steps':10000,'model_sha256':'d'*64}):
                with self.assertRaises(ValueError):t.recover_pending_retirement(output,run,{},'official')
            self.assertTrue((old/'partial_optimizer.bin').is_file())
            ledger=t.read(output/'checkpoint_retention.json');self.assertIn('pending',ledger)
            with patch.object(t,'verify_checkpoint',return_value={'completed_steps':10000,'model_sha256':'c'*64}):
                with self.assertRaises(ValueError):t.retire_older_checkpoints(output,new,run,{},'official')
            self.assertTrue((old/'partial_optimizer.bin').is_file())

    def test_pending_retirement_unowned_and_symlink_reject(self):
        with tempfile.TemporaryDirectory(prefix='balanced-retire-test-') as d:
            t,run,output,old,new,record=self.retirement_fixture(d)
            outside=run/'unrelated';outside.mkdir();(outside/'keep').write_text('keep')
            record['path']=str(outside)
            t.write(output/'checkpoint_retention.json',{'retired':[],'pending':record})
            with self.assertRaises(ValueError):t.recover_pending_retirement(output,run,{},'official')
            record['path']=str(output/'checkpoints'/'015000');record['completed_steps']=15000
            Path(record['path']).symlink_to(outside,target_is_directory=True)
            t.write(output/'checkpoint_retention.json',{'retired':[],'pending':record})
            with self.assertRaises(ValueError):t.recover_pending_retirement(output,run,{},'official')
            self.assertEqual((outside/'keep').read_text(),'keep')


if __name__=='__main__': unittest.main(verbosity=2)
