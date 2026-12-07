#!/usr/bin/env python3
"""Compose 400 byte-identical v3 demonstrations + 100 new T4/T7 demonstrations.

Only this run's staging/manifest files are written. Retained episodes are chosen
from the completed v3 provenance, including its T3/T10 replacement demonstrations.
Videos are immutable hardlinks. No simulator, model or CUDA is initialized.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import fcntl
import os
from pathlib import Path
import shutil
import prepare_strategy_replacement as original
from prepare_strategy_replacement import (ROOT, PROJECT, BASELINE, PUBLIC_BASE, PUBLIC_SHA,
    BASE_REVISION, RENAME, read, write, sha, now, require, cancelled, configure_cache,
    source_dataset, verify_commit, assemble_view, identity, check_identity)

RUN = ROOT / 'vla/runs/drawer_clearance_balanced_20261205'
PARENT = ROOT / 'vla/runs/grasp_strategy_replacement_v3_20261204'
TASKS = tuple(f'T{i}' for i in range(1, 11))
REPLACED = frozenset(('T4', 'T7'))
DATASET_REL = 'datasets/merged/RBY1-T1-T10-DrawerClearanceBalanced'
REPO_ID = 'local/RBY1-T1-T10-DrawerClearanceBalanced'
MODEL_MANIFEST = 'drawer_clearance_balanced_manifest.json'
SCHEMA = 'drawer-clearance-balanced-dataset-v1'


def parent_manifest(*, full=True):
    """The completed v3 dataset, not the original baseline, defines retained data."""
    value = original.check_manifest(PARENT, full=full)
    require(read(PARENT / 'status.json')['status'] == 'complete', 'Retained v3 run is incomplete')
    require(read(PARENT / 'analysis/comparison.json')['status'] == 'complete', 'Retained v3 analysis incomplete')
    require(value['frames'] == 215641 and value['episodes'] == 500, 'Unexpected retained-parent dataset')
    require(len(value['provenance']) == 500, 'Missing v3 episode provenance')
    return value


def same_episode(source, index, expected):
    history = source['history'][index]
    require(history['raw_episode_id'] == expected['raw_episode_id']
            and history['initial_layout']['seed'] == expected['seed']
            and int(source['episodes'].iloc[index]['length']) == expected['frames'],
            'Retained episode differs from exact completed v3 provenance')


def validate_clearance_report(report):
    require(report.get('passed') is True, 'Drawer method did not pass')
    clearance=report.get('clearance',{})
    require(clearance.get('passed') is True and type(clearance.get('unexpected_contact_frames')) is int
            and clearance['unexpected_contact_frames']==0,
            'New drawer demonstration did not pass unnecessary-contact clearance gate')
    return clearance


def select_sources(run, parent=None):
    run = Path(run)
    parent = parent_manifest() if parent is None else parent
    collection = read(run / 'collection_manifest.json')
    require(collection['status'] == 'complete' and set(collection['tasks']) == REPLACED,
            'Need both T4/T7 new collections complete; no other task may be replaced')
    prior_collection = read(PARENT / 'collection_manifest.json')
    sources = []
    for task in TASKS:
        old_rows = sorted((r for r in parent['provenance'] if r['task'] == task), key=lambda r:r['episode_index'])
        require(len(old_rows) == 50, 'Prior dataset must contain50 episodes/task')
        if task in REPLACED:
            entries = collection['tasks'][task]['episodes']
            require(len(entries) == len({r['seed'] for r in entries}) == len({r['raw_episode_id'] for r in entries}) == 50,
                    'Need exactly50 distinct new successes per replacement task')
            require(all(0 <= r['seed'] < 150 for r in entries), 'New collection seed outside official training range')
            for entry in sorted(entries, key=lambda r:r['seed']):
                cancelled(run)
                source = verify_commit(entry, task, run)
                validate_clearance_report(read(entry['commit_path'])['strategy_report'])
                source['origin'] = 'drawer_clearance'
                sources.append(source)
        else:
            by_root = defaultdict(list)
            for row in old_rows: by_root[row['source_dataset']].append(row)
            for name, rows in by_root.items():
                if rows[0].get('commit_path'):
                    require(len(rows) == 1, 'Prior replacement source must be one episode')
                    entries = prior_collection['tasks'][task]['episodes']
                    selected = [r for r in entries if r['raw_episode_id'] == rows[0]['raw_episode_id']]
                    require(len(selected) == 1 and selected[0]['commit_path'] == rows[0]['commit_path']
                            and selected[0]['commit_sha256'] == rows[0]['commit_sha256'], 'Prior replacement commit changed')
                    source = verify_commit(selected[0], task, PARENT)
                else:
                    require(len(rows) == 50, 'Retained original source must contain all50 original episodes')
                    source = source_dataset(name, task, 50)
                require(source['root'].resolve() == Path(name).resolve(), 'Retained source path differs')
                for row in rows: same_episode(source, row['source_episode_index'], row)
                source['origin'] = 'retained_strategy_v3'
                sources.append(source)
    require(len(sources) == 206, 'Expected6 original datasets+100 retained T3/T10+100 new T4/T7 sources')
    return sources


def task_layout(provenance):
    counts = {t:0 for t in TASKS}; episodes = {t:[] for t in TASKS}; ranges = {t:[] for t in TASKS}
    cursor = 0
    require(len(provenance) == 500, 'Need500 provenance rows')
    for i, row in enumerate(provenance):
        require(row['episode_index'] == i and row['task'] in TASKS and row['frames'] > 0, 'Invalid episode ordering')
        t=row['task']; end=cursor+int(row['frames'])
        counts[t]+=row['frames']; episodes[t].append(i);ranges[t].append([cursor,end]);cursor=end
    require(all(len(episodes[t]) == 50 for t in TASKS), 'Not50 episodes/task')
    # assemble_view visits TASKS in this exact order and sets instruction indices accordingly.
    return dict(task_index_to_task={str(i):t for i,t in enumerate(TASKS)},task_frame_counts=counts,
                task_episode_indices=episodes,task_frame_ranges=ranges)


def check_manifest(run, *, full=True):
    run=Path(run).resolve(); value=read(run/'dataset_manifest.json'); dataset=run/DATASET_REL
    require(value['schema']==SCHEMA and value['status']=='PASS' and value['episodes']==500
            and value['retained_episodes']==400 and value['replacement_episodes']==100
            and set(value['replaced_tasks'])==REPLACED and value['action_representation']=='absolute_joint_targets_v1',
            'Wrong clearance dataset composition')
    require(Path(value['dataset_root'])==dataset and Path(value['retained_parent_run'])==PARENT,
            'Wrong composed dataset/retained parent')
    for path,key in ((run/'collection_manifest.json','collection_manifest_sha256'),
                     (run/'dataset_validation.json','validation_sha256'),
                     (PARENT/'dataset_manifest.json','retained_parent_manifest_sha256')):
        require(sha(path)==value[key],f'Dataset receipt changed: {path}')
    require({str(p.relative_to(dataset)) for p in dataset.rglob('*') if p.is_file()}==set(value['files']),
            'Composed file inventory changed')
    for relative,expected in value['files'].items():
        p=dataset/relative
        require(not p.is_symlink() and p.stat().st_size==expected['bytes'],'Composed dataset file changed')
        if full:check_identity(p,expected)
    if full:
        for name,expected in value['source_identity'].items():check_identity(name,expected)
    for link in value['links']:
        require(os.path.samestat(Path(link['source']).stat(),(dataset/link['destination']).stat()),'Retained video link changed')
    for name,expected in value['source_sha256'].items():require(sha(name)==expected,'Dataset implementation changed')
    layout=task_layout(value['provenance'])
    require(all(value[k]==v for k,v in layout.items()) and sum(value['task_frame_counts'].values())==value['frames'],
            'Task sampling layout differs')
    for row in value['provenance']:
        require(row['origin']==('drawer_clearance' if row['task'] in REPLACED else 'retained_strategy_v3'),
                'Wrong task source origin')
    return value


def prepare(run):
    run=Path(run).resolve();cancelled(run);configure_cache(run)
    if (run/'dataset_manifest.json').exists():return check_manifest(run)
    output=run/DATASET_REL;staging=output.with_name(output.name+'.building')
    require(not output.exists() and not staging.exists(),'Uncommitted dataset exists; pipeline preserves it before retry')
    require(shutil.disk_usage(run).free>=3*1024**3,'Less than3GiB before composition')
    parent=parent_manifest();sources=select_sources(run,parent)
    identities={str(p):identity(p) for s in sources for p in sorted(s['root'].rglob('*')) if p.is_file()}
    for s in sources:
        if s.get('commit_path'):
            path=Path(s['commit_path']);commit=read(path)
            for p in [path,path.parent/'validation.json',*[path.parent/rel for rel in commit['artifact_sha256']]]:
                identities[str(p)]=identity(p)
    result=assemble_view(sources,staging)
    require(result['episodes']==500 and result['tasks']==10,'Wrong assembled dataset')
    layout=task_layout(result['provenance'])
    for i,t in enumerate(TASKS):
        rows=[p for p in result['provenance'] if p['task']==t]
        require(all(p['origin']==('drawer_clearance' if t in REPLACED else 'retained_strategy_v3') for p in rows),'Wrong source mixture')
        if t not in REPLACED:
            expected=[p for p in parent['provenance'] if p['task']==t]
            keys=('task','source_dataset','source_episode_index','raw_episode_id','seed','frames','commit_path','commit_sha256')
            require([{k:r[k] for k in keys} for r in rows]==[{k:r[k] for k in keys} for r in expected],
                    'Retained400 episodes differ from completed v3')
    import pandas as pd
    actual=pd.read_parquet(staging/'data',columns=['episode_index','task_index'])
    for i,t in enumerate(TASKS):
        observed=actual.loc[actual.episode_index.isin(layout['task_episode_indices'][t]),'task_index']
        require(set(observed.tolist())=={i},'Actual task indices differ from sampler mapping')
    from verify_merged_oracles import verify
    validation=verify(staging,[s['root'] for s in sources])
    for name,expected in identities.items():check_identity(name,expected)
    cancelled(run);staging.rename(output)
    validation.update(root=str(output),retained_episodes=400,replacement_episodes=100,
        retained_parent_run=str(PARENT),retained_400_exact_provenance=True,
        video_storage='immutable hardlinks; zero re-encoding/copy',source_modified=False)
    write(run/'dataset_validation.json',validation)
    names=('prepare_drawer_clearance_balanced.py','prepare_strategy_replacement.py','train_drawer_clearance_balanced.py',
           'task_balanced_sampler.py','verify_merged_oracles.py')
    value=dict(schema=SCHEMA,status='PASS',created_at=now(),dataset_root=str(output),episodes=500,
        frames=result['frames'],tasks=10,fps=15,retained_episodes=400,replacement_episodes=100,
        replaced_tasks=sorted(REPLACED),retained_parent_run=str(PARENT),
        retained_parent_manifest_sha256=sha(PARENT/'dataset_manifest.json'),action_representation='absolute_joint_targets_v1',
        state_dim=16,action_dim=16,collection_manifest_sha256=sha(run/'collection_manifest.json'),
        validation_sha256=sha(run/'dataset_validation.json'),source_identity=identities,links=result['links'],
        provenance=result['provenance'],files={str(p.relative_to(output)):identity(p) for p in sorted(output.rglob('*')) if p.is_file()},
        source_sha256={str(ROOT/'vla'/n):sha(ROOT/'vla'/n) for n in names},
        stats_method='Unmodified LeRobot aggregate_stats over206 source datasets; task balancing affects sampling, not stats',
        source_modified=False,**layout)
    write(run/'dataset_manifest.json',value);return check_manifest(run)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,default=RUN);p.add_argument('--check',action='store_true')
    a=p.parse_args();run=a.run.resolve();require(run.is_dir(),'Run directory missing')
    with (run/'dataset_preparation.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=check_manifest(run) if a.check else prepare(run)
    import json
    print(json.dumps({k:result[k] for k in ('status','episodes','frames','retained_episodes','replacement_episodes','task_frame_counts')}))

if __name__=='__main__':main()
