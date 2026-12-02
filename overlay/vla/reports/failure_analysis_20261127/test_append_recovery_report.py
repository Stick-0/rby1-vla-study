"""Synthetic on-disk integration fixture; invoked by append_recovery_report --self-test."""
from argparse import Namespace
import json
from pathlib import Path
import tempfile

import numpy as np


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))


def fixture_evaluation(m,root,policy,count,action_steps,condition):
    run = {'checkpoint_step':25000,'resolved_policy':str(policy),'model_sha256':m.sha256(policy/'model.safetensors'),
           'episodes_per_task':count,'seed_start':100000,'seed_end':100000+count-1,
           'tasks':m.TASKS,'horizons':m.HORIZONS,'chunk_size':50,'n_action_steps':action_steps}
    write(root/'run.json',run)
    summaries = []
    trace_row = {k:[.5,0.,.8] for k in ['bowl','plate','ketchup','basket','middle_bowl','back_bowl','alphabet_soup','tomato_sauce','tcp_left','tcp_right']}
    trace_row.update(StorageFurniture136_Drawer001_joint=0.,StorageFurniture136_Drawer003_joint=0.,microjoint=0.,knob_center_joint=0.)
    for task in m.TASKS:
        episodes = []
        for i in range(count):
            # One gained seed and one lost seed per task; all other seeds unchanged.
            failed = i == (0 if condition in ('baseline','reference') else 1)
            steps = m.HORIZONS[task] if failed else 2
            actions = steps-int(not failed)
            ep = {'task':task,'seed':100000+i,'success':not failed,'steps':steps,'sim_seconds':steps/15,'wall_seconds':float(steps)/10,
                  'chunk_size':50,'n_action_steps':action_steps,'action_count':actions,
                  'inference_count':int(np.ceil(actions/action_steps)),'select_action_wall_seconds':actions*.001,
                  'diagnostic_capture_seconds':0.,'raw_predicate_true_frames':int(not failed)}
            episodes.append(ep)
            if i>=25:
                continue
            diagnostics = []
            for j in range(steps):
                true = not failed and j==steps-1
                diagnostics.append(json.dumps({'control_step':j+1,'phase':'post_update_terminal_success' if true else 'post_update_pre_action',
                                               'raw_predicate':true,'latch':{'_success_cache':[int(true)],'_success_count':52},'capture_errors':[]}))
            target = root/task/f'episode_seed{100000+i}.npz'
            target.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(target,actions=np.zeros((actions,16)),trace=np.array([json.dumps(trace_row)]*actions),
                                landmarks=json.dumps({'handle':[.5,0.,.8],'knob':[.5,0.,.8]}),success=not failed,
                                diagnostics=np.array(diagnostics),terminal_diagnostics=json.dumps({'phase':'post_action_refresh_only' if failed else 'post_update_terminal_success','cached_predicate_matches_snapshot':not failed}),
                                diagnostic_metadata=json.dumps({}),action_replan=np.arange(actions)%action_steps==0,
                                select_action_wall_ms=np.ones(actions))
        summary = {'task':task,'episodes':count,'seeds':[100000,100000+count-1],
                   'horizon_steps':m.HORIZONS[task],'policy_path':str(policy),'successes':sum(e['success'] for e in episodes),
                   'chunk_size':50,'n_action_steps':action_steps}
        write(root/task/'summary.json',summary)
        write(root/task/'episodes.json',episodes)
        summaries.append(summary)
    write(root/'results.json',{'tasks':summaries})


def fixture_collection(m,root,run):
    write(run/'run.json',{'training_layout_seeds':[1000,1049],'target_per_task':50,'noise_injection':False})
    for task in m.TASKS:
        rows = []
        for i in range(50):
            events = [{'event':'lift_failed','frame':5},{'event':'skill_attempt','frame':8,'attempt':2}] if i==0 else []
            folder = root/task/'oracle_raw'/f'episode-{i:03d}'
            row = {'task':task,'seed':1000+i,'saved':True,'frames':20,'raw':folder.name,'resets_within_episode':0,'self_contacts':{},'events':events}
            rows.append(row)
            write(folder/'episode.json',{'success':True,'success_original':True,'frames':20})
            write(folder/'recovery_summary.json',{'final_raw_predicate':True})
            (folder/'recovery_events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
        (root/task/'oracle_raw/oracle_attempts.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    merged = root/'merged/fixture'
    write(merged/'meta/info.json',{'total_episodes':500,'total_frames':10000,'fps':15,'total_tasks':10})
    return merged


def run_test(m):
    with tempfile.TemporaryDirectory(prefix='recovery-report-test-',dir='/tmp') as name:
        root = Path(name)
        policies = []
        for label in ['old','new']:
            policy = root/label/'checkpoints/025000/pretrained_model'
            write(policy/'config.json',{'chunk_size':50,'n_action_steps':50})
            (policy/'model.safetensors').write_bytes(label.encode())
            policies.append(policy)
        base,ref,new = [root/s for s in ['baseline','reference','candidate']]
        fixture_evaluation(m,base,policies[0],50,50,'baseline')
        fixture_evaluation(m,ref,policies[0],25,10,'reference')
        fixture_evaluation(m,new,policies[1],25,50,'candidate')
        collection,training = root/'collection-run',root/'training-run'
        dataset = root/'dataset'
        merged = fixture_collection(m,dataset,collection)
        write(training/'run.json',{'steps':25000,'dataset':str(merged),'dataset_episodes':500,'dataset_frames':10000,
                                  'batch_size':16,'seed':1000,'physical_output_directory':str(root/'new'),
                                  'log':str(training/'train.log'),'padding_mask_fix_applied':False})
        (training/'train.log').write_text('step:25K smpl:400K ep:1K epch:40.00 loss:0.007 grdn:0.1\n')
        report = root/'report.html'
        original = '<html><body><main>BASELINE ORIGINAL<!-- ACTION10_N25_START --><section id="action10-n25">EXISTING ACTION10</section><!-- ACTION10_N25_END -->\n<footer>Original footer</footer></main></body></html>'
        report.write_text(original)
        args = Namespace(baseline=base,action10=ref,candidate=new,collection_run=collection,dataset_root=dataset,training_run=training,report=report)
        result = m.run(args)
        first = report.read_text()
        data = m.read_json(root/(m.STEM+'.json'))
        assert result['overall']['gains']==result['overall']['losses']==10
        assert result['overall']['baseline_successes']==result['overall']['candidate_successes']==240
        assert data['collection']['recovered_episodes']==data['collection']['explicit_failure_episodes']==10
        assert data['training']['nominal_frame_sampling_epochs']==40
        assert m.strip_section(first)==original
        assert (root/'report.before_recovery_action50_n25.html').read_text()==original
        assert result['validation']['local_links_checked']==51
        fragment = (root/m.FRAGMENT).read_text()
        m.publish(report,fragment,data)
        assert report.read_text()==first, 'Identical fragment should publish idempotently'
        # A repeat run may update its timestamp, but must preserve all earlier sections.
        m.run(args)
        assert m.strip_section(report.read_text())==original
        before_invalid = report.read_bytes()
        manifest = m.read_json(new/'run.json')
        manifest['n_action_steps']=10
        write(new/'run.json',manifest)
        try:
            m.run(args)
        except ValueError as error:
            assert 'n_action_steps' in str(error)
        else:
            raise AssertionError('Wrong candidate execution length accepted')
        assert report.read_bytes()==before_invalid
        manifest['n_action_steps']=50
        write(new/'run.json',manifest)
        missing = new/'T10/episode_seed100024.npz'
        missing.unlink()
        try:
            m.run(args)
        except ValueError as error:
            assert 'NPZ' in str(error)
        else:
            raise AssertionError('Incomplete 249-episode candidate accepted')
        assert report.read_bytes()==before_invalid
        summary = m.read_json(dataset/'T1/oracle_raw/episode-000/recovery_summary.json')
        summary['final_raw_predicate']=False
        write(dataset/'T1/oracle_raw/episode-000/recovery_summary.json',summary)
        try:
            m.load_collection(dataset,collection)
        except ValueError as error:
            assert 'raw predicate' in str(error)
        else:
            raise AssertionError('Unsuccessful raw demonstration accepted')
        assert report.read_bytes()==before_invalid
    print(json.dumps({'self_test':'PASS','checks':['750 matched evaluation records on disk','500 raw journals/episode finals',
                      '50/50 and 50/10 action validation','paired gains/losses','recovery fractions and epochs',
                      '51 static local links','baseline and action10 preserved','backup','idempotent atomic publication',
                      'wrong config and incomplete candidate rejected without report mutation','false collection final rejected']},indent=2))
