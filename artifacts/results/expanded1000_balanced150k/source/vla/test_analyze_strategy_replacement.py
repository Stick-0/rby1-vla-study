#!/usr/bin/env python3
"""CPU fixtures: paired counts, trajectory/provenance rejection and durable HTML."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import analyze_strategy_replacement as a


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='strategy-analysis-')
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def save(self, path, value):
        a.atomic_bytes(path, a.encoded(value))

    def row_arrays(self, task='T1', seed=100000, success=False):
        n = 51 if success else 55
        trace = dict(tcp_left=[.2, 0, .85], tcp_right=[.2, .2, .85], open_left=1., open_right=1.)
        for name in ('bowl', 'plate', 'ketchup', 'basket', 'middle_bowl', 'back_bowl', 'alphabet_soup', 'tomato_sauce'):
            trace[name] = [.5, 0, .75]
        diagnostics = [dict(task=task, control_step=i+1, capture_errors=[], success_original=False,
                            phase='post_update_pre_action') for i in range(n+int(success))]
        terminal = dict(task=task, success_original=success, capture_errors=[],
                        phase='post_update_terminal_success' if success else 'post_action_refresh_only')
        if success: diagnostics[-1].update(terminal)
        arrays = dict(actions=np.zeros((n, 16), dtype=np.float32), success=success,
            trace=np.array([json.dumps(trace)]*n), landmarks=json.dumps(dict(handle=[.5, 0, .8], knob=[.5, 0, .8])),
            diagnostics=np.array([json.dumps(x) for x in diagnostics]), terminal_diagnostics=json.dumps(terminal),
            diagnostic_metadata=json.dumps(dict(capture_errors=[])), action_replan=np.arange(n)%50==0,
            select_action_wall_ms=np.ones(n))
        row = dict(task=task, seed=seed, success=success, steps=n+int(success), action_count=n,
                   inference_count=2, chunk_size=50, n_action_steps=50)
        return row, arrays

    def test_original_predicate_and_action50_checks(self):
        for success in (False, True):
            row, arrays = self.row_arrays(success=success)
            path=self.root/'episode.npz'; np.savez_compressed(path, **arrays)
            result=a.episode_check(path, row, 55)
            self.assertEqual(result['inference_count'], 2)
            self.assertEqual(result['actions'], 51 if success else 55)
        for key in ('actions','action_replan','diagnostics','terminal_diagnostics','select_action_wall_ms'):
            with self.subTest(key=key):
                row, arrays=self.row_arrays()
                if key=='actions': arrays[key][0, 0]=np.nan
                elif key=='action_replan': arrays[key][15]=True
                elif key=='diagnostics': arrays[key]=arrays[key][:-1]
                elif key=='terminal_diagnostics': arrays[key]=json.dumps(dict(success_original=True, phase='post_action_refresh_only'))
                else: arrays[key][0]=-1
                np.savez_compressed(path, **arrays)
                with self.assertRaises(ValueError): a.episode_check(path,row,55)

    def sources(self):
        result={}
        for name in ('eval_smolvla_instrumented.py','sim_env.py','eval_diagnostics.py','rby1_format.py'):
            path=self.root/'source'/name; path.parent.mkdir(exist_ok=True); path.write_text('fixture')
            result[str(path)] = a.sha(path)
        return result

    def metadata(self, source, checkpoint, task):
        return dict(task=task, seeds=a.SEEDS, horizon_steps=55, fps=15, chunk_size=50, n_action_steps=50,
                    source_sha256=source, **{key:checkpoint[key] for key in ('policy_path','model_sha256','config_sha256',
                       'processor_sha256','checkpoint_manifest_sha256')})

    def test_reject_wrong_checkpoint_protocol_and_changed_source(self):
        checkpoint=dict(policy_path='/fixture',model_sha256='model',config_sha256='config',
                        processor_sha256={'pre':'sha'},checkpoint_manifest_sha256='manifest')
        source=self.sources(); metadata=self.metadata(source,checkpoint,'T1')
        a.validate_metadata(metadata,checkpoint,'T1',55)
        for key,value in [('model_sha256','other'),('n_action_steps',15),('seeds',[0]),('fps',30)]:
            bad=deepcopy(metadata);bad[key]=value
            with self.assertRaises(ValueError):a.validate_metadata(bad,checkpoint,'T1',55)
        Path(next(iter(source))).write_text('changed')
        with self.assertRaisesRegex(ValueError,'source changed'):a.validate_metadata(metadata,checkpoint,'T1',55)

    def test_exact_pair_statistics(self):
        self.assertEqual(a.paired([False]*4,[True]*4)['mcnemar_exact_two_sided_p'],.125)
        result=a.paired([True,False,True,False],[False,True,True,False])
        self.assertEqual(result['failure_to_success'],1);self.assertEqual(result['success_to_failure'],1)
        self.assertEqual(result['mcnemar_exact_two_sided_p'],1.)
        self.assertEqual(a.paired([True],[True])['mcnemar_exact_two_sided_p'],1.)
        with self.assertRaises(ValueError):a.paired([True],[1])

    def yield_fixture(self):
        tasks={}
        for phase,target in (('pilot',3),('official',50)):
            tasks[phase]={}
            for task in a.TASKS:
                if task not in a.CHANGED:continue
                tasks[phase][task]=dict(attempts=target+2,accepted=target,acceptance_rate=target/(target+2),
                    method_failed_attempts=1,original_success_failed_attempts=2,self_contact_failed_attempts=0,
                    interrupted_attempts=1,rejected_stage_counts={'insert':1,'INTERRUPTED':1},method_failed_stage_counts={'insert':1},
                    drawer_parameters=dict(commanded_axis_degrees=8,maximum_measured_axis_degrees=10))
        return tasks

    def test_collection_yield_counts_rejected_and_interrupted_attempts(self):
        run=self.root/'collection';commits={}
        parameters=dict(inserted_finger='l1',other_finger='l2',gripper_command='open',insertion_path='vertical',
            nominal_axis_degrees=0.,commanded_axis_degrees=8.,maximum_measured_axis_degrees=10.,
            insertion_depth_m=.02,insertion_xy_tolerance_m=.003)
        for phase,target,start in (('preflight_oracles',3,9000),('oracles',50,0)):
            completed={}
            for task in a.TASKS:
                if task not in a.CHANGED:continue
                entries=[];folder=run/phase/task
                for seed in range(start,start+target+2):
                    directory=folder/'episodes'/f'seed{seed:06d}'
                    accepted=seed<start+target;interrupted=seed==start+target+1
                    value=dict(task=task,seed=seed,status='INTERRUPTED' if interrupted else 'ready_to_export' if accepted else 'FAILED',
                        success_original=accepted,self_contacts={},failure_stage=None if interrupted else 'insert')
                    if not interrupted:value['strategy_report']=dict(passed=accepted,parameters=parameters)
                    self.save(directory/'attempt.json',value)
                    if accepted:
                        entry=dict(seed=seed,fixture=True);entries.append(entry)
                        self.save(directory/'commit.json',{});commits[directory/'commit.json']=entry
                completed[task]=dict(status='complete',task=task,saved=target,target=target,episodes=entries)
                self.save(folder/'collection_manifest.json',completed[task])
            self.save(run/('preflight_collection_manifest.json' if phase=='preflight_oracles' else 'collection_manifest.json'),
                      dict(status='complete',tasks=completed))
        with patch('strategy_replacement_io.check_commit',side_effect=lambda path:commits[path]):
            result=a.collection_yield(run)
            for phase,target in (('pilot',3),('official',50)):
                for task,value in result[phase].items():
                    self.assertEqual((value['attempts'],value['accepted'],value['method_failed_attempts'],value['interrupted_attempts']),
                                     (target+2,target,1,1))
                    self.assertEqual(value['method_failed_stage_counts'],{'insert':1})
            path=run/'oracles/T3/episodes/seed000000/attempt.json';value=a.read(path);value['strategy_report']['passed']=False
            self.save(path,value)
            with self.assertRaisesRegex(ValueError,'Accepted attempt'):a.collection_yield(run)

    def publication(self):
        run,parent=self.root/'run',self.root/'parent'; target=self.root/'cumulative.html'
        target.write_text(f'<html><body><section id="{a.PARENT_SECTION_ID}">old</section></body></html>')
        self.save(parent/'analysis/comparison.json',dict(status='complete'))
        self.save(parent/'analysis/append_report_receipt.json',dict(status='APPENDED',target=str(target),
            comparison_sha256=a.sha(parent/'analysis/comparison.json'),after_sha256=a.sha(target)))
        report=dict(status='complete',created_at='fixture',combined=dict(episodes=250))
        section=f'<section id="{a.SECTION_ID}">result</section>'
        return run,report,section,parent,target

    def snapshot(self):
        return {str(p.relative_to(self.root)):(p.read_bytes(),p.stat().st_mtime_ns) for p in self.root.rglob('*') if p.is_file()}

    def test_html_transaction_recovers_and_is_idempotent(self):
        args=self.publication(); original=a.immutable_bytes
        def crash(path,value):
            if Path(path).name=='append_report_receipt.json':raise OSError('power loss')
            return original(path,value)
        with patch.object(a,'immutable_bytes',side_effect=crash):
            with self.assertRaises(OSError):a.publish_report(*args,append_html=True)
        after=args[-1].read_bytes();a.publish_report(*args,append_html=True)
        self.assertEqual(args[-1].read_bytes(),after)
        before=self.snapshot();a.publish_report(*args,append_html=True);self.assertEqual(before,self.snapshot())
        self.assertEqual(args[-1].read_text().count(f'id="{a.SECTION_ID}"'),1)
        args[-1].write_text('external edit')
        with self.assertRaises(ValueError):a.publish_report(*args,append_html=True)
        self.assertEqual(args[-1].read_text(),'external edit')

    def test_html_rejects_partial_or_wrong_parent_before_writes(self):
        args=list(self.publication());args[1]['combined']['episodes']=249
        before=self.snapshot()
        with self.assertRaises(ValueError):a.publish_report(*args,append_html=True)
        self.assertEqual(before,self.snapshot())
        args[1]['combined']['episodes']=250;args[-1].write_text('<body>changed</body>');before=self.snapshot()
        with self.assertRaises(ValueError):a.publish_report(*args,append_html=True)
        self.assertEqual(before,self.snapshot())

    def full_fixture(self):
        run,_,_,parent,target=self.publication()
        baseline=self.root/'baseline'; model=self.root/'model'; project=self.root/'project'
        model.mkdir();(model/'model.safetensors').write_bytes(b'fixture');self.save(model/'config.json',{})
        self.save(project/'vla_lab/eval_horizons.json',{task:55 for task in a.TASKS})
        self.save(run/'experiment_protocol.json',dict(training=dict(steps=25000),evaluation=dict(episodes_per_task=25)))
        self.save(parent/'status.json',dict(status='complete'))
        self.save(parent/'analysis/comparison.json',dict(status='complete',combined=dict(episodes=250),
            validation=[dict(status='PASS',task=task,episodes=25) for task in a.TASKS]))
        receipt=a.read(parent/'analysis/append_report_receipt.json');receipt['comparison_sha256']=a.sha(parent/'analysis/comparison.json')
        self.save(parent/'analysis/append_report_receipt.json',receipt)
        checkpoint=dict(policy_path=str(run/'train/checkpoints/025000/pretrained_model'),model_sha256='model',config_sha256='config',
            processor_sha256={'pre':'sha'},checkpoint_manifest_sha256='manifest',dataset_frames=200000,
            training_attempt=0,resume_from_step=0)
        source=self.sources();frozen={str(run/'experiment_protocol.json'):a.sha(run/'experiment_protocol.json')}
        for index,task in enumerate(a.TASKS):
            for candidate,folder in ((False,baseline/task),(True,run/'eval'/task)):
                folder.mkdir(parents=True,exist_ok=True);rows=[]
                for offset,seed in enumerate(a.SEEDS):
                    success=(offset%5<3) if candidate else index*25+offset<126
                    row,arrays=self.row_arrays(task,seed,success);rows.append(row)
                    path=folder/f'episode_seed{seed}.npz';np.savez_compressed(path,**arrays)
                    if not candidate:frozen[str(path)]=a.sha(path)
                summary=dict(task=task,episodes=25,successes=sum(r['success'] for r in rows),horizon_steps=55,
                    policy_path=checkpoint['policy_path'],chunk_size=50,n_action_steps=50,diagnostic_schema='success-snapshot-v1',
                    seeds=[100000,100024],inference_count=50)
                self.save(folder/'episodes.json',rows);self.save(folder/'summary.json',summary)
                if candidate:self.save(folder/'evaluation_manifest.json',self.metadata(source,checkpoint,task))
                else:
                    for name in ('episodes.json','summary.json'):frozen[str(folder/name)]=a.sha(folder/name)
        self.save(run/'immutable_manifest.json',dict(source_sha256=source,input_sha256=frozen))
        return run,parent,target,baseline,model,project,checkpoint

    def test_full250_report_groups_receipts_and_later_mutation(self):
        run,parent,target,baseline,model,project,checkpoint=self.full_fixture()
        with patch.object(a,'BASELINE',baseline),patch.object(a,'BASE_MODEL',model),patch.object(a,'PROJECT',project),\
             patch.object(a,'TARGET_HTML',target),patch.object(a,'checkpoint_identity',return_value=checkpoint),\
             patch.object(a,'collection_yield',return_value=self.yield_fixture()):
            original=a.immutable_bytes
            def interrupt_intent(path,value):
                original(path,value)
                if Path(path).name=='append_report_intent.json':raise OSError('crash immediately after durable intent')
            with patch.object(a,'immutable_bytes',side_effect=interrupt_intent):
                with self.assertRaises(OSError):a.analyze(run,parent=parent)
            created=a.read(run/'analysis/comparison.json')['created_at']
            report=a.analyze(run,parent=parent)
            self.assertEqual(report['created_at'],created)
            self.assertEqual(report['combined']['baseline_successes'],126)
            self.assertEqual(report['combined']['candidate_successes'],150)
            self.assertEqual(report['groups']['changed4']['episodes'],100)
            self.assertEqual(report['groups']['retained6']['episodes'],150)
            self.assertEqual(sum(x['baseline_successes'] for x in report['groups'].values()),126)
            snap=self.snapshot();self.assertEqual(a.analyze(run,parent=parent),report);self.assertEqual(snap,self.snapshot())
            path=run/'eval/T1/episode_seed100000.npz';row,arrays=self.row_arrays(success=True)
            arrays['actions'][0,0]=.1;np.savez_compressed(path,**arrays)
            before=target.read_bytes()
            with self.assertRaisesRegex(ValueError,'Previously validated'):a.analyze(run,parent=parent)
            self.assertEqual(before,target.read_bytes())

    def test_full250_missing_or_wrong_task_cannot_publish(self):
        run,parent,target,baseline,model,project,checkpoint=self.full_fixture()
        with patch.object(a,'BASELINE',baseline),patch.object(a,'BASE_MODEL',model),patch.object(a,'PROJECT',project),\
             patch.object(a,'TARGET_HTML',target),patch.object(a,'checkpoint_identity',return_value=checkpoint),\
             patch.object(a,'collection_yield',return_value=self.yield_fixture()):
            (run/'eval/T10/episode_seed100024.npz').unlink();before=target.read_bytes()
            with self.assertRaises(ValueError):a.analyze(run,parent=parent)
            self.assertEqual(before,target.read_bytes());self.assertFalse((run/'analysis/comparison.json').exists())


if __name__=='__main__':unittest.main()
