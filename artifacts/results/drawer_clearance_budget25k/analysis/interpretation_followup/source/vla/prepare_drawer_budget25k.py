#!/usr/bin/env python3
"""Reuse the completed100k dataset byte-for-byte via immutable hardlinks; no recollection."""
from __future__ import annotations
import argparse
from copy import deepcopy
import fcntl
import os
from pathlib import Path
import shutil
import prepare_drawer_clearance_balanced as parent_data
from prepare_drawer_clearance_balanced import (ROOT,PROJECT,BASELINE,PUBLIC_BASE,PUBLIC_SHA,BASE_REVISION,
    RENAME,read,write,sha,now,require,cancelled,configure_cache,identity,check_identity,DATASET_REL,REPO_ID,TASKS)

RUN=ROOT/'vla/runs/drawer_clearance_budget25k_20261206'
REFERENCE100K=ROOT/'vla/runs/drawer_clearance_balanced_20261205'
PARENT=REFERENCE100K
MODEL_MANIFEST='drawer_budget25k_manifest.json'
SCHEMA='drawer-budget25k-identical-dataset-v1'


def reference_manifest(full=True):
    require(read(REFERENCE100K/'status.json')['status']=='complete','Reference100k experiment incomplete')
    report=read(REFERENCE100K/'analysis/comparison.json')
    require(report['status']=='complete' and report['combined']['episodes']==250
        and report['combined']['candidate_successes']==213,'Reference100k evaluation differs')
    manifest=parent_data.check_manifest(REFERENCE100K,full=full)
    require(manifest['episodes']==500 and manifest['frames']==226547,'Wrong reference dataset')
    return manifest


def hardlink_tree(source,destination,files):
    source,destination=Path(source),Path(destination)
    require(source.is_dir() and not source.is_symlink() and not destination.exists(),'Unsafe source/staging root')
    actual={str(p.relative_to(source)) for p in source.rglob('*') if p.is_file()}
    require(actual==set(files),'Reference dataset inventory changed')
    destination.mkdir(parents=True)
    for relative,expected in files.items():
        relative_path=Path(relative)
        require(not relative_path.is_absolute() and '..' not in relative_path.parts,'Unsafe dataset relative path')
        original=source/relative_path;target=destination/relative_path
        require(not original.is_symlink(),'Linked reference source is not permitted')
        check_identity(original,expected);target.parent.mkdir(parents=True,exist_ok=True)
        require(original.stat().st_dev==target.parent.stat().st_dev,'Cross-filesystem hardlink refused; no silent copy')
        os.link(original,target)
        require(os.path.samestat(original.stat(),target.stat()),'Dataset hardlink mismatch')


def check_manifest(run,*,full=True):
    run=Path(run).resolve();value=read(run/'dataset_manifest.json');root=run/DATASET_REL
    require(value['schema']==SCHEMA and value['status']=='PASS' and value['episodes']==500 and value['frames']==226547
        and value['dataset_root']==str(root) and value['reference100k']==str(REFERENCE100K)
        and value['same_content'] is True and value['no_recollection'] is True,'Wrong identical-data control manifest')
    require(sha(REFERENCE100K/'dataset_manifest.json')==value['reference_dataset_manifest_sha256']
        ==sha(run/'reference_dataset_manifest.json'), 'Reference dataset manifest changed')
    parent=read(REFERENCE100K/'dataset_manifest.json')
    for key in ('files','provenance','episodes','frames','tasks','fps','retained_episodes','replacement_episodes','replaced_tasks',
                'task_index_to_task','task_frame_counts','task_episode_indices','task_frame_ranges','state_dim','action_dim','action_representation'):
        require(value[key]==parent[key],f'Dataset content/meaning differs from100k: {key}')
    require({str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}==set(value['files']),'Control dataset inventory differs')
    for relative,expected in value['files'].items():
        original=REFERENCE100K/DATASET_REL/relative;target=root/relative
        require(not target.is_symlink() and not original.is_symlink() and os.path.samestat(original.stat(),target.stat()),'Identical dataset hardlink changed')
        require(target.stat().st_size==expected['bytes'] and target.stat().st_mtime_ns==expected['mtime_ns'],'Linked dataset identity changed')
        if full:check_identity(target,expected)
    require(sha(root/'meta/stats.json')==value['statistics_sha256']==sha(REFERENCE100K/DATASET_REL/'meta/stats.json'),'Normalization statistics differ')
    require(sha(run/'dataset_validation.json')==value['validation_sha256'],'Control validation changed')
    for path,expected in value['source_sha256'].items():require(sha(path)==expected,'Control implementation changed')
    return value


def prepare(run):
    run=Path(run).resolve();cancelled(run);configure_cache(run)
    if (run/'dataset_manifest.json').exists():return check_manifest(run)
    root=run/DATASET_REL;staging=root.with_name(root.name+'.building')
    require(not root.exists() and not staging.exists(),'Preserve uncommitted staging before retry')
    require(shutil.disk_usage(run).free>=3*1024**3,'Less than3GiB before creating hardlink view')
    parent=reference_manifest();shutil.copy2(REFERENCE100K/'dataset_manifest.json',run/'reference_dataset_manifest.json')
    hardlink_tree(REFERENCE100K/DATASET_REL,staging,parent['files'])
    cancelled(run);staging.rename(root)
    validation=dict(status='PASS',schema='drawer-budget25k-data-validation-v1',episodes=500,frames=226547,
        reference100k=str(REFERENCE100K),reference_dataset_manifest_sha256=sha(REFERENCE100K/'dataset_manifest.json'),
        identical_file_count=len(parent['files']),all_dataset_files_hardlinked=True,all_file_content_sha256_equal=True,
        statistics_sha256=sha(root/'meta/stats.json'),provenance_equal=True,normalization_recomputed=False,
        new_demonstrations=0,source_modified=False)
    write(run/'dataset_validation.json',validation)
    value=deepcopy(parent)
    value.update(schema=SCHEMA,created_at=now(),dataset_root=str(root),reference100k=str(REFERENCE100K),
        reference_dataset_manifest_sha256=sha(REFERENCE100K/'dataset_manifest.json'),same_content=True,no_recollection=True,
        statistics_sha256=validation['statistics_sha256'],validation_sha256=sha(run/'dataset_validation.json'),
        source_sha256={str(ROOT/'vla'/name):sha(ROOT/'vla'/name) for name in (
            'prepare_drawer_budget25k.py','prepare_drawer_clearance_balanced.py','train_drawer_budget25k.py','task_balanced_sampler.py')},
        reuse_method='Every dataset file hardlinked from completed100k; no recollection, metadata rewrite, re-encoding or new statistics')
    write(run/'dataset_manifest.json',value);return check_manifest(run)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,default=RUN);p.add_argument('--check',action='store_true')
    a=p.parse_args();run=a.run.resolve();require(run.is_dir(),'Run directory missing')
    with (run/'dataset_preparation.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);value=check_manifest(run) if a.check else prepare(run)
    import json
    print(json.dumps({k:value[k] for k in ('status','episodes','frames','same_content','reference100k')}))

if __name__=='__main__':main()
