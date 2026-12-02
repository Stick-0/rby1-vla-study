#!/usr/bin/env python3
"""Validate interrupted GT evaluation and merge a completed remaining-seed segment.

Never launches simulation. Only episodes committed in episodes.json count as
completed. Existing completed archives are never replaced; interrupted orphan
archives are preserved in a backup before a validated segment is installed.
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from zoneinfo import ZoneInfo
import numpy as np
import analyze_gt_pose as analysis

SEEDS = analysis.SEEDS
TASKS = analysis.TASKS
HORIZONS = Path(__file__).resolve().parent.parent / 'lightwheel_rby1_transfer/vla_lab/eval_horizons.json'


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.resume.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _inspect(path, task, enabled, prefix):
    path = Path(path).expanduser().resolve()
    require(task in TASKS, 'Only T1/T3/T7 are supported')
    rows = read(path/'episodes.json') if (path/'episodes.json').is_file() else []
    seeds = [r['seed'] for r in rows]
    require(len(seeds) == len(set(seeds)) and all(s in SEEDS for s in seeds), 'Duplicate/unapproved seeds')
    if prefix:
        require(seeds == SEEDS[:len(seeds)], 'Committed partial seeds are not the official ordered prefix')
    else:
        require(seeds and seeds == SEEDS[SEEDS.index(seeds[0]):SEEDS.index(seeds[-1])+1], 'Segment seeds must be consecutive official seeds')
    horizon = int(read(HORIZONS)[task])
    metadata, hashes = None, {}
    for row in rows:
        seed = row['seed']; archive = path/f'episode_seed{seed}.npz'
        require(archive.is_file(), f'Missing committed archive {archive}')
        with np.load(archive, allow_pickle=False) as values:
            data = {key: values[key] for key in values.files}
        actions = np.asarray(data['actions']); n = len(actions)
        require(n > 0 and actions.shape == (n,16) and np.isfinite(actions).all(), 'Invalid committed actions')
        require(row['task'] == task and type(row['success']) is bool and bool(data['success']) == row['success'], 'Outcome identity mismatch')
        require(row['steps'] == n + int(row['success']) and 1 <= row['steps'] <= horizon
                and (row['success'] or row['steps'] == horizon), 'Incomplete episode/horizon mismatch')
        require(row['chunk_size'] == row['n_action_steps'] == 50 and row['action_count'] == n
                and row['gt_conditioning_enabled'] is enabled and row['gt_feature_count'] == n, 'Action/GT condition mismatch')
        checked = analysis.validate_gt_pose(data,n,enabled,task,seed)
        require(row['inference_count'] == int(checked['replan'].sum()) and len(data['trace']) == n, 'Incomplete inference/trace')
        diagnostics = [json.loads(str(x)) for x in data['diagnostics']]
        terminal = json.loads(str(data['terminal_diagnostics']))
        require(len(diagnostics) == row['steps'] and all(d['task'] == task and d['control_step'] == i+1
                and not d.get('capture_errors') for i,d in enumerate(diagnostics)), 'Incomplete diagnostics')
        require(not terminal.get('capture_errors') and terminal['success_original'] is row['success']
                and terminal['phase'] == ('post_update_terminal_success' if row['success'] else 'post_action_refresh_only'), 'Official terminal outcome differs')
        require(metadata is None or metadata == checked['metadata'], 'GT/model metadata changed between committed episodes')
        metadata = checked['metadata']; hashes[archive.name] = sha(archive)
    if (path/'episodes.json').is_file():
        hashes['episodes.json'] = sha(path/'episodes.json')
    orphans = sorted(p.name for p in path.glob('episode_seed*.npz') if p.name not in hashes)
    require(set(orphans) <= {f'episode_seed{s}.npz' for s in SEEDS if s not in seeds},
            'Unexpected archive outside the official remaining seed set')
    summary = read(path/'summary.json') if (path/'summary.json').is_file() else None
    if summary is not None:
        require(summary['task'] == task and summary['episodes'] == len(rows)
                and summary['successes'] == sum(r['success'] for r in rows)
                and summary['horizon_steps'] == horizon and summary['gt_metadata'] == metadata
                and summary['gt_conditioning_enabled'] is enabled, 'Summary/committed episodes mismatch')
    return {'status':'PASS','task':task,'task_dir':str(path),'completed_seeds':seeds,
            'remaining_seeds':[s for s in SEEDS if s not in seeds], 'orphan_npz':orphans,
            'completed_records':rows,'metadata':metadata,'artifact_sha256':hashes,'summary':summary}


def inspect_partial(task_dir, task, enabled=True):
    return _inspect(task_dir,task,enabled,True)


def recover_pending(task_dir, task, enabled=True):
    """Finish an already validated merge commit; call only on explicit resume.

    Returns NO_PENDING without writes if no journal exists, otherwise returns
    the completed PASS receipt. All archives and staged final metadata are
    checked before either current JSON file is replaced.
    """
    folder = Path(task_dir).expanduser().resolve()
    pending = folder/'resume_merge_pending.json'
    if not pending.is_file():
        return {'status':'NO_PENDING','task':task}
    journal = read(pending)
    require(journal.get('schema') == 'gt-pose-merge-commit-v1'
            and journal.get('task') == task and journal.get('enabled') is enabled
            and journal.get('task_dir') == str(folder), 'Pending merge identity differs')
    rows, summary = journal['records'], journal['summary']
    expected_names = {f'episode_seed{s}.npz' for s in SEEDS}
    require([row['seed'] for row in rows] == SEEDS
            and set(journal['archive_sha256']) == expected_names
            and {p.name for p in folder.glob('episode_seed*.npz')} == expected_names,
            'Pending merge does not contain exactly the official 25 episodes')
    for name, digest in journal['archive_sha256'].items():
        require((folder/name).is_file() and sha(folder/name) == digest,
                f'Pending merge archive missing or changed: {name}')
    for name, desired in [('episodes.json',rows),('summary.json',summary)]:
        current = folder/name
        previous = journal['previous_json_sha256'][name]
        if current.exists():
            require(sha(current) == previous or read(current) == desired,
                    f'Unexpected edit during interrupted merge: {name}')
        else:
            require(previous is None, f'Original metadata disappeared: {name}')
    with tempfile.TemporaryDirectory(prefix='gt-resume-recover-') as temporary:
        staging = Path(temporary)/task; staging.mkdir()
        for name in expected_names:
            (staging/name).symlink_to(folder/name)
        atomic_json(staging/'episodes.json',rows)
        atomic_json(staging/'summary.json',summary)
        classify,_ = analysis.classifier()
        analysis.load_task(staging.parent,task,enabled,classify)
    atomic_json(folder/'episodes.json',rows)
    atomic_json(folder/'summary.json',summary)
    inspect_partial(folder,task,enabled)
    receipt = {**journal['receipt'], 'status':'PASS',
               'summary_sha256':sha(folder/'summary.json'),
               'episodes_sha256':sha(folder/'episodes.json'),
               'commit_journal_sha256':sha(pending),
               'source_sha256':sha(__file__),
               'merged_at':datetime.now(ZoneInfo('Asia/Seoul')).isoformat()}
    atomic_json(folder/'resume_merge_receipt.json',receipt)
    # A second interruption before unlink is harmless: the same journal can be
    # replayed after verifying the already committed JSON and archive hashes.
    atomic_json(Path(receipt['backup_dir'])/'commit_journal.json',journal)
    pending.unlink()
    descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return receipt


def merge(partial_task_dir, segment_task_dir, task, enabled=True):
    partial, segment = Path(partial_task_dir).resolve(), Path(segment_task_dir).resolve()
    require(partial != segment, 'Partial and segment directories must differ')
    recover_pending(partial,task,enabled)
    before = inspect_partial(partial,task,enabled)
    added = _inspect(segment,task,enabled,False)
    require(added['summary'] is not None and not added['orphan_npz'], 'Segment must have a complete final summary and no orphan archives')
    require(before['metadata'] is None or before['metadata'] == added['metadata'], 'Segment model/input provenance differs from original episodes')
    if before['completed_seeds'] == SEEDS:
        count = len(added['completed_records'])
        require(before['completed_records'][-count:] == added['completed_records']
                and all(sha(partial/name) == digest for name,digest in added['artifact_sha256'].items() if name.endswith('.npz')), 'Completed task differs from segment; refusing replacement')
        return {'status':'ALREADY_MERGED','task':task,'completed_seeds':SEEDS}
    require(added['completed_seeds'] == before['remaining_seeds'], 'Segment must contain exactly all remaining official seeds')
    rows = before['completed_records'] + added['completed_records']
    require([r['seed'] for r in rows] == SEEDS, 'Merged seeds must equal the original 25')
    summary = dict(added['summary'])
    summary.update(episodes=25,successes=sum(r['success'] for r in rows),seeds=[SEEDS[0],SEEDS[-1]],
                   episodes_with_self_contact=sum(bool(r['self_contact_frames']) for r in rows),
                   wall_minutes=round(sum(r['wall_seconds'] for r in rows)/60,1),
                   wall_minutes_basis='sum of committed episode wall_seconds; reset/startup overhead excluded after resume')
    for key in ('inference_count','select_action_wall_seconds','gt_feature_count','gt_feature_wall_seconds','gt_conditioning_wall_seconds'):
        summary[key] = sum(r[key] for r in rows)
    video_sources = {}
    for folder in (partial,segment):
        for path in sorted(folder.glob(f'{task}_*_seed*.mp4')):
            require(path.name not in video_sources or sha(path) == sha(video_sources[path.name]), 'Conflicting completed video')
            video_sources.setdefault(path.name,path)
    summary['videos'] = {kind:next((name for name in video_sources if name.startswith(f'{task}_{kind}_')),None) for kind in ('success','failure')}
    summary['resume_merge'] = {'original_committed_seeds':before['completed_seeds'], 'segment_seeds':added['completed_seeds'],
                             'segment_dir':str(segment),'same_per_episode_reset_and_seed':True}
    # Validate the exact merged product with the unchanged strict analyzer before mutation.
    with tempfile.TemporaryDirectory(prefix='gt-resume-validate-') as temporary:
        staging=Path(temporary)/task; staging.mkdir()
        for seed in SEEDS:
            source=(partial if seed in before['completed_seeds'] else segment)/f'episode_seed{seed}.npz'
            (staging/source.name).symlink_to(source)
        atomic_json(staging/'episodes.json',rows); atomic_json(staging/'summary.json',summary)
        classify,_=analysis.classifier()
        analysis.load_task(staging.parent,task,enabled,classify)
    partial.mkdir(parents=True,exist_ok=True)
    identity=hashlib.sha256(json.dumps([before['artifact_sha256'],added['artifact_sha256']],sort_keys=True).encode()).hexdigest()[:16]
    backup=partial/'resume_backups'/identity; backup.mkdir(parents=True,exist_ok=True)
    for name in ('episodes.json','summary.json'):
        source=partial/name
        if source.exists():
            target=backup/name
            if target.exists():require(sha(target)==sha(source),'Prior resume backup differs')
            else:shutil.copy2(source,target)
    for name in before['orphan_npz']:
        source=partial/name;target=backup/name
        if target.exists():require(sha(source)==sha(target),'Orphan backup differs')
        else:shutil.copy2(source,target)
    for name,digest in before['artifact_sha256'].items():
        require(sha(partial/name)==digest,'Original committed data changed during merge')
    for seed in added['completed_seeds']:
        name=f'episode_seed{seed}.npz';target=partial/name
        temporary=partial/(name+'.resume.tmp');shutil.copy2(segment/name,temporary)
        require(sha(temporary)==added['artifact_sha256'][name],'Segment copy failed hash validation')
        with temporary.open('rb') as stream:
            os.fsync(stream.fileno())
        temporary.replace(target)
    for name,source in video_sources.items():
        if not (partial/name).exists():shutil.copy2(source,partial/name)
    # All original completed archives must remain byte-identical after installation.
    require(all(sha(partial/name)==digest for name,digest in before['artifact_sha256'].items() if name.endswith('.npz')), 'Original archive changed')
    original_hashes={k:v for k,v in before['artifact_sha256'].items() if k.endswith('.npz')}
    added_hashes={k:v for k,v in added['artifact_sha256'].items() if k.endswith('.npz')}
    journal={'schema':'gt-pose-merge-commit-v1','task':task,'enabled':enabled,'task_dir':str(partial),
             'records':rows,'summary':summary,'archive_sha256':{**original_hashes,**added_hashes},
             'previous_json_sha256':{name:sha(partial/name) if (partial/name).is_file() else None
                                     for name in ('episodes.json','summary.json')},
             'receipt':{'task':task,'completed_seeds':SEEDS,'backup_dir':str(backup),
                        'original_archive_sha256':original_hashes,'segment_artifact_sha256':added['artifact_sha256']}}
    # Durably record both intended JSON files before replacing either one.
    atomic_json(partial/'resume_merge_pending.json',journal)
    return recover_pending(partial,task,enabled)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inspect',type=Path)
    parser.add_argument('--recover',type=Path)
    parser.add_argument('--partial',type=Path)
    parser.add_argument('--segment',type=Path)
    parser.add_argument('--task',choices=TASKS,required=True)
    parser.add_argument('--control',action='store_true')
    args=parser.parse_args()
    if args.recover:
        result=recover_pending(args.recover,args.task,not args.control)
    elif args.inspect:
        result=inspect_partial(args.inspect,args.task,not args.control)
        result={k:v for k,v in result.items() if k not in ('completed_records','metadata','summary')}
    else:
        if not args.partial or not args.segment:parser.error('--partial and --segment are required')
        result=merge(args.partial,args.segment,args.task,not args.control)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
