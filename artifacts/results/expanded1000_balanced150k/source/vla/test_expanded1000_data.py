"""CPU-only contracts for exact retained data, additional seeds and durable commits."""
from __future__ import annotations
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import expanded1000_io as io
import export_expanded1000 as exporter
import prepare_expanded1000 as data

SPEC = importlib.util.spec_from_file_location('expanded_collector', data.PROJECT/'vla_lab/scripts/collect_expanded1000.py')
collector = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(collector)


def provenance():
    parent=[]; rows=[]
    for ti, task in enumerate(data.TASKS):
        for i in range(50):
            old=dict(episode_index=len(parent),task=task,frames=2,origin='previous_verified_origin',
                source_dataset=f'/old/{task}/{i}',source_episode_index=0,raw_episode_id=f'old-{task}-{i}',
                seed=i,commit_path=None,commit_sha256=None)
            parent.append(old)
            rows.append(dict(old,episode_index=len(rows),origin='retained_latest500'))
        for i in range(50):
            rows.append(dict(episode_index=len(rows),task=task,frames=3,origin='additional_same_strategy',
                source_dataset=f'/new/{task}/{i}',source_episode_index=0,raw_episode_id=f'new-{task}-{i}',
                seed=100+i,commit_path=f'/commit/{task}/{i}',commit_sha256='newhash'))
    return parent, rows


def report(task):
    if task in io.ORIGINAL_TASKS:
        return dict(passed=True,task=task,strategy='original_oracle_unchanged',method_gate='not_applicable_original_oracle')
    if task in ('T3','T10'):
        return dict(passed=True,task=task,schema='side-grasp-strategy-v1',
            strategy={'T3':'horizontal_side_ketchup','T10':'oblique_side_cans'}[task],top_down_grasp_fallback=False)
    return dict(passed=True,clearance=dict(passed=True,unexpected_contact_frames=0))


def commit_fixture(root, task='T1', seed=100, pilot=False):
    base=Path(root)/('preflight_oracles' if pilot else 'oracles')/task/'episodes'/f'seed{seed:06d}'
    raw=base/'raw/episode-fixture'; dataset=base/'dataset'
    raw.mkdir(parents=True);(dataset/'meta').mkdir(parents=True)
    io.write(raw/'episode.json',dict(status='saved',success_original=True,episode_id=f'{task}-{seed}',
        task=task,is_smoke_test=False,frames=3))
    io.write(dataset/'meta/keyboard_episodes.json',[dict(raw_episode_id=f'{task}-{seed}',initial_layout=dict(seed=seed))])
    io.write(base/'attempt.json',dict(task=task,seed=seed,status='ready_to_export',final_raw_predicate=True,
        success_original=True,self_contacts={},strategy_report=report(task),raw_directory=str(raw)))
    io.write(base/'validation.json',dict(episodes=1,frames=3,numeric_arrays_exact_to_raw=True,
        all_video_frame_counts_match=True,max_raw_to_video_mse=1.))
    value=dict(status='PASS',task=task,seed=seed,frames=3,strategy_report=report(task),raw_directory=str(raw),
        dataset_directory=str(dataset),artifact_sha256=io.inventory(base),validation_sha256=io.sha(base/'validation.json'))
    io.write(base/'commit.json',value)
    return base/'commit.json'


class ExpandedDataTests(unittest.TestCase):
    def test_seed_policy_excludes_parent_pilots_and_evaluation(self):
        self.assertTrue(all(io.allowed_seed(s) for s in (100,149,399)))
        self.assertTrue(io.allowed_seed(9000,True));self.assertTrue(io.allowed_seed(9014,True))
        for s in (0,61,99,400,9000,9999,100000,True):self.assertFalse(io.allowed_seed(s))
        for s in (100,8999,9015):self.assertFalse(io.allowed_seed(s,True))
        self.assertFalse(set(io.OFFICIAL_SEEDS)&set(io.PILOT_SEEDS))

    def test_all_ten_strategies_and_bad_clearance(self):
        for task in io.TASKS:io.validate_strategy(task,report(task))
        for task in io.TASKS:
            bad=report(task);bad['passed']=False
            with self.assertRaises(ValueError):io.validate_strategy(task,bad)
        for value in (1,False,None):
            bad=report('T4');bad['clearance']['unexpected_contact_frames']=value
            with self.assertRaises(ValueError):io.validate_strategy('T4',bad)
        bad=report('T10');bad['top_down_grasp_fallback']=True
        with self.assertRaises(ValueError):io.validate_strategy('T10',bad)
        with self.assertRaises(ValueError):io.validate_strategy('T2',report('T3'))

    def test_original_adapter_delegates_same_actions_without_grasp_claim(self):
        action=object();command=object()
        class FakeOracle:
            def __init__(self,env):self.stage='approach';self.done=False;self.log=[];self.notes={};self.n=0
            def step(self):self.n+=1;return action
            def command_vector(self):return command
        adapter=collector.OriginalOracleAdapter(SimpleNamespace(task='T1'),FakeOracle)
        self.assertIs(adapter.step(),action);self.assertIs(adapter.command_vector(),command)
        self.assertEqual(adapter.n,1);self.assertEqual(adapter.metadata()['phase'],'approach')
        self.assertEqual(adapter.strategy_report()['method_gate'],'not_applicable_original_oracle')
        with self.assertRaises(ValueError):collector.OriginalOracleAdapter(SimpleNamespace(task='T3'),FakeOracle)

    def test_factory_all_tasks_uses_exact_latest_classes(self):
        side=object();drawer=object()
        with patch.dict('sys.modules',{
            'oracle_strategy_pickplace':SimpleNamespace(PickPlaceStrategyOracle=side),
            'oracle_strategy_drawer_clearance':SimpleNamespace(DrawerStrategyOracle=drawer)}):
            for task in io.TASKS:
                expected=collector.OriginalOracleAdapter if task in io.ORIGINAL_TASKS else side if task in ('T3','T10') else drawer
                self.assertIs(collector.make_factory(task),expected)
        with self.assertRaises(ValueError):collector.make_factory('T11')

    def test_real_parent_seeds_are_disjoint(self):
        collector.validate_parent_seeds()

    def test_layout_1000_and_task_contiguity(self):
        _,rows=provenance();layout=data.task_layout(rows)
        self.assertEqual(layout['task_frame_counts'],{t:250 for t in io.TASKS})
        self.assertEqual(layout['task_episode_indices']['T10'],list(range(900,1000)))
        self.assertEqual(layout['task_frame_ranges']['T10'][-1],[2497,2500])
        self.assertEqual(layout['task_index_to_task']['6'],'T7')
        rows[49],rows[100]=rows[100],rows[49]
        for i,r in enumerate(rows):r['episode_index']=i
        with self.assertRaises(ValueError):data.task_layout(rows)

    def test_exact_latest500_nested_provenance_and_mutation_reject(self):
        parent,rows=provenance();snapshot=copy.deepcopy(parent)
        data.validate_provenance(rows,parent,annotate=True);data.validate_provenance(rows,parent)
        self.assertEqual(parent,snapshot)
        self.assertEqual(rows[900]['parent_episode_index'],450)
        for key,value in [('seed',1),('raw_episode_id','wrong'),('source_dataset','/wrong'),('frames',9),('parent_provenance',{})]:
            bad=copy.deepcopy(rows);bad[0][key]=value
            with self.assertRaises(ValueError):data.validate_provenance(bad,parent)

    def test_additional_duplicate_or_pilot_seed_rejected(self):
        parent,rows=provenance();data.validate_provenance(rows,parent,annotate=True)
        for value in (0,9000,400):
            bad=copy.deepcopy(rows);bad[50]['seed']=value
            with self.assertRaises(ValueError):data.validate_provenance(bad,parent)
        bad=copy.deepcopy(rows);bad[51]['raw_episode_id']=bad[50]['raw_episode_id']
        with self.assertRaises(ValueError):data.validate_provenance(bad,parent)

    def test_all_tasks_commit_full_hash_and_task_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            for task in io.TASKS:
                path=commit_fixture(folder,task)
                entry=io.check_commit(path)
                self.assertEqual(entry['seed'],100)
                manifest=io.task_manifest(path.parent.parents[1],task,50)
                self.assertEqual(manifest['saved'],1);self.assertEqual(manifest['status'],'collecting')
            pilot=commit_fixture(folder,'T1',9000,True)
            self.assertEqual(io.task_manifest(pilot.parent.parents[1],'T1',1)['status'],'complete')
            with self.assertRaises(ValueError):io.task_manifest(pilot.parent.parents[1],'T1',50)
            with (path.parent/'attempt.json').open('a') as stream:stream.write(' ')
            with self.assertRaises(ValueError):io.check_commit(path)

    def test_commit_phase_or_metadata_seed_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path=commit_fixture(folder,'T2',9000)
            with self.assertRaises(ValueError):io.check_commit(path)
        with tempfile.TemporaryDirectory() as folder:
            path=commit_fixture(folder,'T2')
            value=io.read(path)
            history=Path(value['dataset_directory'])/'meta/keyboard_episodes.json'
            h=io.read(history);h[0]['initial_layout']['seed']=101;io.write(history,h)
            value['artifact_sha256']=io.inventory(path.parent);io.write(path,value)
            with self.assertRaises(ValueError):io.check_commit(path)

    def test_export_adapter_reuses_validator_and_restores_binding(self):
        with tempfile.TemporaryDirectory() as folder:
            path=commit_fixture(folder)
            original=exporter.original.check_commit
            def delegated(run,seed_directory):
                self.assertIs(exporter.original.check_commit,io.check_commit)
                return io.check_commit(path)
            with patch.object(exporter.original,'export_one',side_effect=delegated) as called:
                result=exporter.export_one(Path(folder),path.parent)
                self.assertEqual(result['seed'],100);called.assert_called_once()
            self.assertIs(exporter.original.check_commit,original)
            with patch.object(exporter.original,'export_one',side_effect=RuntimeError('interrupted')):
                with self.assertRaises(RuntimeError):exporter.export_one(Path(folder),path.parent)
            self.assertIs(exporter.original.check_commit,original)

    def test_retained_numeric_exact_and_changed_gripper_rejected(self):
        import numpy as np
        import pandas as pd
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);(base/'old/data').mkdir(parents=True);(base/'new/data').mkdir(parents=True)
            old=pd.DataFrame([dict(episode_index=0,frame_index=i,timestamp=i/15,task_index=0,
                **{'observation.state':np.arange(16,dtype=np.float32)+i,'action':np.arange(16,dtype=np.float32)+i}) for i in range(3)])
            new=old.copy(deep=True);new['episode_index']=1
            old.to_parquet(base/'old/data/part.parquet',index=False);new.to_parquet(base/'new/data/part.parquet',index=False)
            parent=dict(dataset_root=str(base/'old'),frames=3)
            rows=[dict(origin='retained_latest500',parent_episode_index=0,episode_index=1,frames=3)]
            self.assertEqual(data.verify_retained_numeric(base/'new',parent,rows),3)
            new.at[1,'action']=new.at[1,'action'].copy();new.at[1,'action'][15]=999.
            new.to_parquet(base/'new/data/part.parquet',index=False)
            with self.assertRaises(ValueError):data.verify_retained_numeric(base/'new',parent,rows)

    def test_select_sources_exact706_with_500retained_500additional(self):
        parentrows,_=provenance();parent=dict(provenance=parentrows)
        retained=[];collection=dict(status='complete',tasks={});entries={};sources={};reports={}
        for task in io.TASKS:
            if task in ('T3','T4','T7','T10'):
                retained.extend(dict(task=task,root=Path(f'/old/{task}/{j}'),history=[{}]) for j in range(50))
            else:retained.append(dict(task=task,root=Path(f'/old/{task}/all'),history=[{}]*50))
            collection['tasks'][task]=dict(episodes=[])
            for seed in range(100,150):
                path=f'/new-run/oracles/{task}/episodes/seed{seed:06d}/commit.json'
                entry=dict(seed=seed,raw_episode_id=f'{task}-{seed}',commit_path=path)
                collection['tasks'][task]['episodes'].append(entry);entries[path]=entry
                sources[path]=dict(task=task,root=Path(path).parent/'dataset',history=[{}])
                reports[path]=dict(strategy_report=report(task))
        def read(path):return reports[str(path)] if str(path) in reports else collection
        with patch.object(data,'read',side_effect=read),patch.object(data,'cancelled'), \
             patch.object(data.parent_data,'select_sources',side_effect=lambda _:copy.deepcopy(retained)), \
             patch.object(data,'check_commit',side_effect=lambda p:entries[p]), \
             patch.object(data,'verify_commit',side_effect=lambda e,t,r:copy.deepcopy(sources[e['commit_path']])):
            result=data.select_sources(Path('/new-run'),parent)
            self.assertEqual(len(result),706)
            self.assertEqual(sum(len(s['history']) for s in result if s['origin']=='retained_latest500'),500)
            self.assertEqual(sum(len(s['history']) for s in result if s['origin']=='additional_same_strategy'),500)
            self.assertEqual([s['task'] for s in result if s['origin']=='additional_same_strategy'],[t for t in io.TASKS for _ in range(50)])
            collection['tasks']['T1']['episodes'][0]['seed']=0
            with self.assertRaises(ValueError):data.select_sources(Path('/new-run'),parent)


if __name__=='__main__':unittest.main()
