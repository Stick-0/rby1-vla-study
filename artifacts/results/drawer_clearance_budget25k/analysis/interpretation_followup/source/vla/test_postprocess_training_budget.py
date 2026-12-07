#!/usr/bin/env python3
"""Small CPU-only checks; the persistent preview is explicitly synthetic."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import postprocess_training_budget as target

PREVIEW=Path(tempfile.mkdtemp(prefix='training-budget-TEST-FIXTURE-'))


def toy_task(task):
    before=[dict(task=task,seed=seed,success=i<15) for i,seed in enumerate(target.SEEDS)]
    after=[dict(task=task,seed=seed,success=i<10 or i==20) for i,seed in enumerate(target.SEEDS)]
    failures={arm:[dict(task=task,seed=r['seed'],stage='grasp',reason='TEST FIXTURE: synthetic diagnostic <escaped>')
        for r in rows if not r['success']] for arm,rows in [('reference100k',before),('control25k',after)]}
    return before,after,failures


def toy_report(run):
    directory=run/'analysis';directory.mkdir(parents=True,exist_ok=True)
    base=directory/'report.html';base.write_text('<!doctype html><html><body><p>TEST FIXTURE BASE</p></body></html>')
    tasks={}
    for task in target.TASKS:
        tasks[task]=target.paired_cases(task,*toy_task(task))
        tasks[task]['failure_stages']={'reference100k':{'grasp':10},'control25k':{'grasp':14}}
    curves=target.read(target.RUN/'analysis/training_curves/summary.json')
    rows25=target.metric_rows(target.RUN/'train/metrics.jsonl',25000)
    rows100=target.metric_rows(target.REFERENCE/'train/metrics.jsonl',100000)
    training=target.validate_curves(curves,rows25,rows100)
    combined=target.paired([c['reference100k_success'] for t in tasks.values() for c in t['cases']],
                           [c['control25k_success'] for t in tasks.values() for c in t['cases']])
    return dict(status='complete',test_fixture=True,combined=combined,tasks=tasks,training=training,
        anchor_coverage=dict(unique25k=100,unique100k=200,tasks={t:dict(eligible_frames=25,unique25k=10,
            unique100k=20,fraction25k=.4,fraction100k=.8) for t in target.TASKS}),
        failure_stages={'reference100k':{'grasp':100},'control25k':{'grasp':140}},
        graph='training_curves/training_25k_vs_100k.png',base_report_sha256=target.sha(base),
        sources_sha256={str(base):target.sha(base)},facts=['TEST FIXTURE — 결과는 가상 값이다.'],
        hypotheses=['가설과 확인 사실을 구분한다.'],limits=['실제 평가 결론이 아니다.'],
        proposed_discriminators=['후속 실험은 실행하지 않는다.'])


class Checks(unittest.TestCase):
    def test_paired_exact_and_negative(self):
        before,after,failures=toy_task('T1');result=target.paired_cases('T1',before,after,failures)
        self.assertEqual(result['outcomes'],dict(both_success=10,**{'100k_only_success':5,'25k_only_success':1},both_failure=9))
        broken=copy.deepcopy(after);broken[-1]['seed']=broken[0]['seed']
        with self.assertRaises(Exception):target.paired_cases('T1',before,broken,failures)
        failures['control25k'].pop()
        with self.assertRaises(Exception):target.paired_cases('T1',before,after,failures)

    def test_incomplete_guard(self):
        with tempfile.TemporaryDirectory(prefix='training-budget-INCOMPLETE-') as d:
            p=Path(d);(p/'status.json').write_text('{"status":"running"}')
            with self.assertRaises(Exception):target.build(p)
            self.assertFalse((p/'analysis/interpretation.json').exists())

    def test_actual_training_curve_evidence(self):
        curves=target.read(target.RUN/'analysis/training_curves/summary.json')
        a=target.metric_rows(target.RUN/'train/metrics.jsonl',25000)
        b=target.metric_rows(target.REFERENCE/'train/metrics.jsonl',100000)
        evidence=target.validate_curves(curves,a,b)
        self.assertAlmostEqual(evidence['learning_rate_at_step25000']['ratio100k_to25k'],34.28858223313767)
        broken=copy.deepcopy(curves);broken['25k']['last10_logged_loss_mean']+=.01
        with self.assertRaises(Exception):target.validate_curves(broken,a,b)
        a[0]['actual_index_chain_sha256']='corrupt'
        with self.assertRaises(Exception):target.validate_curves(curves,a,b)

    def test_render_publish_idempotence_and_preservation(self):
        report=toy_report(PREVIEW);base=PREVIEW/'analysis/report.html';original=base.read_bytes()
        first=target.publish(PREVIEW,report)
        self.assertEqual(first,target.publish(PREVIEW,report));self.assertEqual(original,base.read_bytes())
        rendered=(PREVIEW/'analysis/report_with_interpretation.html').read_text()
        self.assertIn('TEST FIXTURE — 실제 실험 결론 아님',rendered)
        self.assertIn('src="training_curves/training_25k_vs_100k.png"',rendered)
        self.assertIn('&lt;escaped&gt;',rendered)
        self.assertLess(rendered.index('training-budget-interpretation'),rendered.index('</body>'))
        self.assertEqual(target.sha(PREVIEW/'analysis/report_with_interpretation.html'),first['report_with_interpretation_sha256'])
        partial=copy.deepcopy(report);partial['combined']['episodes']=249
        with self.assertRaises(Exception):target.render_section(partial)
        changed=copy.deepcopy(report);changed['facts']=['different']
        with self.assertRaises(Exception):target.publish(PREVIEW,changed)
        base.write_text('changed original evidence')
        with self.assertRaises(Exception):target.publish(PREVIEW,report)
        base.write_bytes(original)


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Checks)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    print(json.dumps(dict(status='PASS' if result.wasSuccessful() else 'FAIL',checks=result.testsRun,
        preview=str(PREVIEW/'analysis/report_with_interpretation.html'),scope='CPU-only; synthetic evaluation outcomes; real read-only training curves')))
    raise SystemExit(0 if result.wasSuccessful() else 1)
