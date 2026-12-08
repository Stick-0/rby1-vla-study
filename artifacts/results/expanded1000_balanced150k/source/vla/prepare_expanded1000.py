#!/usr/bin/env python3
"""Compose the exact latest500 demonstrations plus500 same-strategy successes.

Each task has its retained50 followed by additional50. Videos use immutable
hardlinks; only this run's view and receipts are written. No GPU is initialized.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import fcntl
import os
from pathlib import Path
import shutil
import prepare_drawer_clearance_balanced as parent_data
from expanded1000_io import allowed_seed, validate_strategy, check_commit
from prepare_strategy_replacement import (ROOT, PROJECT, BASELINE, PUBLIC_BASE, PUBLIC_SHA,
    BASE_REVISION, RENAME, read, write, sha, now, require, cancelled, configure_cache,
    source_dataset, verify_commit, assemble_view, identity, check_identity)

RUN = ROOT / 'vla/runs/expanded1000_balanced150k_20261207'
PARENT = ROOT / 'vla/runs/drawer_clearance_balanced_20261205'
TASKS = tuple(f'T{i}' for i in range(1, 11))
DATASET_REL = 'datasets/merged/RBY1-T1-T10-Expanded1000'
REPO_ID = 'local/RBY1-T1-T10-Expanded1000'
MODEL_MANIFEST = 'expanded1000_manifest.json'
SCHEMA = 'expanded1000-dataset-v1'


def parent_manifest(*, full=True):
    value = parent_data.check_manifest(PARENT, full=full)
    require(read(PARENT/'status.json')['status'] == 'complete', 'Latest500 parent is incomplete')
    require(read(PARENT/'analysis/comparison.json')['status'] == 'complete', 'Latest500 analysis incomplete')
    require(value['episodes'] == 500 and value['frames'] == 226547
            and len(value['provenance']) == 500, 'Unexpected latest500 parent')
    for task in TASKS:
        rows = [r for r in value['provenance'] if r['task'] == task]
        require(len(rows) == 50 and len({r['seed'] for r in rows}) == 50
                and all(type(r['seed']) is int and 0 <= r['seed'] < 100 for r in rows),
                'Parent seeds overlap additional/pilot seeds')
    return value


def select_sources(run, parent=None):
    run = Path(run)
    parent = parent_manifest() if parent is None else parent
    collection = read(run/'collection_manifest.json')
    require(collection['status'] == 'complete' and set(collection['tasks']) == set(TASKS),
            'Need all10 additional collections complete')
    # Reconstruct the already-verified current500 from its immutable source roots,
    # not the obsolete baseline500. This includes previous T3/T10 and latest T4/T7.
    retained = parent_data.select_sources(PARENT)
    sources = []
    for task in TASKS:
        old = [r for r in parent['provenance'] if r['task'] == task]
        old_sources = [s for s in retained if s['task'] == task]
        require(sum(len(s['history']) for s in old_sources) == 50, 'Missing latest50/task')
        for source in old_sources:
            source['origin'] = 'retained_latest500'
            sources.append(source)
        entries = collection['tasks'][task]['episodes']
        require(len(entries) == len({r['seed'] for r in entries})
                == len({r['raw_episode_id'] for r in entries}) == 50,
                'Need50 distinct additional successes/task')
        require(all(allowed_seed(r['seed']) for r in entries)
                and not ({r['seed'] for r in old} & {r['seed'] for r in entries}),
                'Additional seed reused or outside official range')
        for entry in sorted(entries, key=lambda r:r['seed']):
            cancelled(run)
            checked = check_commit(entry['commit_path'])
            require(checked == entry, 'Collection entry differs from complete commit')
            source = verify_commit(entry, task, run)
            validate_strategy(task, read(entry['commit_path'])['strategy_report'])
            source['origin'] = 'additional_same_strategy'
            sources.append(source)
    require(len(sources) == 706, 'Expected206 latest roots+500 additional one-episode roots')
    return sources


PROVENANCE_KEYS = ('task', 'source_dataset', 'source_episode_index', 'raw_episode_id',
                   'seed', 'frames', 'commit_path', 'commit_sha256')


def validate_provenance(provenance, parent_rows, *, annotate=False):
    require(len(parent_rows) == 500 and len(provenance) == 1000, 'Wrong provenance counts')
    require(len({r['raw_episode_id'] for r in provenance}) == 1000, 'Repeated raw episode')
    for task in TASKS:
        old = sorted((r for r in parent_rows if r['task'] == task), key=lambda r:r['episode_index'])
        rows = [r for r in provenance if r['task'] == task]
        require(len(old) == 50 and len(rows) == 100, 'Wrong per-task mixture')
        retained, additional = rows[:50], rows[50:]
        require(all(r['origin'] == 'retained_latest500' for r in retained)
                and all(r['origin'] == 'additional_same_strategy' for r in additional), 'Wrong source ordering')
        require([{k:r[k] for k in PROVENANCE_KEYS} for r in retained]
                == [{k:r[k] for k in PROVENANCE_KEYS} for r in old], 'Latest500 provenance changed')
        require(len({r['seed'] for r in rows}) == 100
                and all(allowed_seed(r['seed']) for r in additional), 'Repeated/non-training seed')
        for row, previous in zip(retained, old):
            if annotate:
                row['parent_episode_index'] = previous['episode_index']
                row['parent_provenance'] = dict(previous)
            else:
                require(row['parent_episode_index'] == previous['episode_index']
                        and row['parent_provenance'] == previous, 'Nested exact parent provenance changed')
    return True


def verify_retained_numeric(staging, parent, provenance):
    import numpy as np
    import pandas as pd
    columns = ['episode_index', 'frame_index', 'timestamp', 'task_index', 'observation.state', 'action']
    old = pd.read_parquet(Path(parent['dataset_root'])/'data', columns=columns)
    new = pd.read_parquet(Path(staging)/'data', columns=columns)
    checked = 0
    for row in provenance:
        if row['origin'] != 'retained_latest500': continue
        before = old.loc[old.episode_index == row['parent_episode_index']].reset_index(drop=True)
        after = new.loc[new.episode_index == row['episode_index']].reset_index(drop=True)
        require(len(before) == len(after) == row['frames'], 'Retained frame count differs')
        for key in columns[1:]:
            a = np.stack(before[key].to_numpy())
            b = np.stack(after[key].to_numpy())
            require(np.array_equal(a, b), f'Latest500 numeric bytes differ: {key}')
        checked += len(after)
    require(checked == parent['frames'], 'Not all latest500 frames were checked')
    return checked


def task_layout(provenance):
    counts = {t:0 for t in TASKS}; episodes = {t:[] for t in TASKS}; ranges = {t:[] for t in TASKS}
    cursor = 0
    require(len(provenance) == 1000, 'Need1000 provenance rows')
    for i, row in enumerate(provenance):
        require(row['episode_index'] == i and row['task'] in TASKS and row['frames'] > 0, 'Invalid episode ordering')
        t=row['task']; end=cursor+int(row['frames'])
        counts[t]+=row['frames']; episodes[t].append(i);ranges[t].append([cursor,end]);cursor=end
    require(all(len(episodes[t]) == 100 for t in TASKS), 'Not100 episodes/task')
    require([row['task'] for row in provenance] == [t for t in TASKS for _ in range(100)], 'Task order changed')
    # assemble_view visits TASKS in this exact order and sets instruction indices accordingly.
    return dict(task_index_to_task={str(i):t for i,t in enumerate(TASKS)},task_frame_counts=counts,
                task_episode_indices=episodes,task_frame_ranges=ranges)


def check_manifest(run, *, full=True):
    run=Path(run).resolve(); value=read(run/'dataset_manifest.json'); dataset=run/DATASET_REL
    require(value['schema']==SCHEMA and value['status']=='PASS' and value['episodes']==1000
            and value['retained_episodes']==500 and value['additional_episodes']==500
            and value['action_representation']=='absolute_joint_targets_v1',
            'Wrong expanded dataset composition')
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
    validate_provenance(value['provenance'], read(PARENT/'dataset_manifest.json')['provenance'])
    require(read(dataset/'meta/strategy_replacement_provenance.json') == value['provenance'],
            'Dataset provenance artifact differs')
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
    require(result['episodes']==1000 and result['tasks']==10,'Wrong assembled dataset')
    validate_provenance(result['provenance'], parent['provenance'], annotate=True)
    write(staging/'meta/strategy_replacement_provenance.json', result['provenance'])
    layout=task_layout(result['provenance'])
    retained_frames=verify_retained_numeric(staging,parent,result['provenance'])
    import pandas as pd
    actual=pd.read_parquet(staging/'data',columns=['episode_index','task_index'])
    for i,t in enumerate(TASKS):
        observed=actual.loc[actual.episode_index.isin(layout['task_episode_indices'][t]),'task_index']
        require(set(observed.tolist())=={i},'Actual task indices differ from sampler mapping')
    from verify_merged_oracles import verify
    validation=verify(staging,[s['root'] for s in sources])
    for name,expected in identities.items():check_identity(name,expected)
    cancelled(run);staging.rename(output)
    validation.update(root=str(output),retained_episodes=500,additional_episodes=500,
        retained_parent_run=str(PARENT),retained_500_exact_provenance=True,
        retained_500_numeric_exact_to_parent=True,retained_frames_checked=retained_frames,
        video_storage='immutable hardlinks; zero re-encoding/copy',source_modified=False)
    write(run/'dataset_validation.json',validation)
    names=('prepare_expanded1000.py','expanded1000_io.py','export_expanded1000.py',
           'prepare_drawer_clearance_balanced.py','prepare_strategy_replacement.py','train_expanded1000.py',
           'task_balanced_sampler.py','verify_merged_oracles.py')
    value=dict(schema=SCHEMA,status='PASS',created_at=now(),dataset_root=str(output),episodes=1000,
        frames=result['frames'],tasks=10,fps=15,retained_episodes=500,additional_episodes=500,
        retained_parent_run=str(PARENT),training_seed_start=100,training_seed_stop_exclusive=400,
        excluded_pilot_seed_range=[9000,9015],retained_500_exact_provenance=True,
        retained_parent_manifest_sha256=sha(PARENT/'dataset_manifest.json'),action_representation='absolute_joint_targets_v1',
        state_dim=16,action_dim=16,collection_manifest_sha256=sha(run/'collection_manifest.json'),
        validation_sha256=sha(run/'dataset_validation.json'),source_identity=identities,links=result['links'],
        provenance=result['provenance'],files={str(p.relative_to(output)):identity(p) for p in sorted(output.rglob('*')) if p.is_file()},
        source_sha256={str(ROOT/'vla'/n):sha(ROOT/'vla'/n) for n in names},
        stats_method='Unmodified LeRobot aggregate_stats over706 source datasets; task balancing affects sampling, not stats',
        source_modified=False,**layout)
    write(run/'dataset_manifest.json',value);return check_manifest(run)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,default=RUN);p.add_argument('--check',action='store_true')
    a=p.parse_args();run=a.run.resolve();require(run.is_dir(),'Run directory missing')
    with (run/'dataset_preparation.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=check_manifest(run) if a.check else prepare(run)
    import json
    print(json.dumps({k:result[k] for k in ('status','episodes','frames','retained_episodes','additional_episodes','task_frame_counts')}))

if __name__=='__main__':main()
