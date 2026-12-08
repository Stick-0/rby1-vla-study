"""CPU checks for the requested budget and durable stage boundaries."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_expanded1000_pipeline as pipeline


class PipelineContracts(unittest.TestCase):
    def protocol(self):
        return json.loads((pipeline.RUN / 'experiment_protocol.json').read_text())

    def test_requested_budget_rejects_stale100k_and25_eval(self):
        original=self.protocol()
        pipeline.validate_protocol(original)
        for section,key,value in [('training','steps',100000),
            ('training','cosine_decay_steps',100000),('training','total_consumed_samples',1600000),
            ('training','consumed_samples_per_task',160000),('evaluation','episodes_per_task',25),
            ('evaluation','n_action_steps',15),('dataset','total_episodes',500),
            ('dataset','retained_episodes',400),('dataset','pilots_excluded_from_training',False)]:
            altered=copy.deepcopy(original);altered[section][key]=value
            with self.subTest(section=section,key=key),self.assertRaises(ValueError):
                pipeline.validate_protocol(altered)

    def test_eval_manifest_binds_all50_seeds_and_final_model(self):
        model=dict(model_sha256='m',config_sha256='c',processor_sha256={'p':'h'})
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory);policy=run/'train/checkpoints/150000/pretrained_model'
            def reader(path):
                if path.name==pipeline.MODEL_MANIFEST:return model
                if path.name=='T1.json':return {'seeds':list(range(100000,100050))}
                if path.name=='eval_horizons.json':return {'T1':500}
                return json.loads(path.read_text())
            with patch.object(pipeline,'read',side_effect=reader),patch.object(pipeline,'sha',return_value='checkpoint'):
                pipeline.evaluation_manifest(run,'T1',policy,{'source_sha256':{'source':'sha'}})
                value=json.loads((run/'eval/T1/evaluation_manifest.json').read_text())
                self.assertEqual(value['seeds'],list(range(100000,100050)))
                self.assertEqual(value['n_action_steps'],50)
                self.assertEqual(value['policy_path'],str(policy))
                model['model_sha256']='changed'
                with self.assertRaises(ValueError):
                    pipeline.evaluation_manifest(run,'T1',policy,{'source_sha256':{'source':'sha'}})

    def test_collection_all10_and_separate_pilot_count(self):
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory);calls=[]
            def manifest(folder,task,target):
                calls.append((task,target));return {'status':'complete','episodes':[]}
            with patch.object(pipeline,'task_manifest',side_effect=manifest):
                pipeline.collection_phase(run,'preflight_oracles',{},[])
                pipeline.collection_phase(run,'oracles',{},[])
            self.assertEqual(calls,[(t,1) for t in pipeline.TASKS]+[(t,50) for t in pipeline.TASKS])
            self.assertEqual(len(json.loads((run/'collection_manifest.json').read_text())['tasks']),10)

    def test_partial_eval_preserved_and_complete_eval_not_moved(self):
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory);folder=run/'eval/T1';folder.mkdir(parents=True)
            (folder/'episodes.json').write_text('[1,2]')
            pipeline.quarantine_partial_evaluation(run,'T1')
            self.assertEqual((run/'eval_interrupted/T1-000/episodes.json').read_text(),'[1,2]')
            folder.mkdir();(folder/'summary.json').write_text('{}')
            pipeline.quarantine_partial_evaluation(run,'T1');self.assertTrue(folder.exists())

    def test_only_child_failure_retried_not_integrity_error(self):
        with patch.object(pipeline,'should_stop'),patch.object(pipeline,'disk_guard'),patch.object(pipeline,'status'),patch.object(pipeline.time,'sleep'):
            calls=[]
            def transient():
                calls.append(1)
                if len(calls)<3:raise pipeline.StageProcessError('process failed')
                return 'ok'
            self.assertEqual(pipeline.retry(Path('/tmp'),'test',transient),'ok')
            self.assertEqual(len(calls),3)
            with self.assertRaises(ValueError):
                pipeline.retry(Path('/tmp'),'test',lambda:(_ for _ in ()).throw(ValueError('source SHA changed')))


if __name__=='__main__':unittest.main()
