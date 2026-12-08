#!/usr/bin/env python3
"""Archive completed expanded1000 evidence only; never train, evaluate, or use Git.

This publication tool writes only the three new, explicitly named archive roots.
All source files remain unchanged. Repeating it requires identical existing bytes.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import unquote, urlsplit

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'vla/runs/expanded1000_balanced150k_20261207'
REPO=ROOT/'rby1-vla-study'
NAME='expanded1000_balanced150k'
RESULT=Path('artifacts/results')/NAME
CONFIG=Path('artifacts/configs')/NAME
REPORT=Path('reports')/NAME
DATASET=Path('datasets/merged/RBY1-T1-T10-Expanded1000')
MODEL=Path('train/checkpoints/150000/pretrained_model')
TASKS=tuple(f'T{i}' for i in range(1,11))
MAX_FILE_BYTES=16*1024**2
MAX_ARCHIVE_BYTES=64*1024**2


def require(value,message):
    if not value:raise ValueError(message)


def read(path):return json.loads(Path(path).read_text())
def digest(value):return hashlib.sha256(value).hexdigest()
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def verify_completed(run):
    status=read(run/'status.json');comparison=read(run/'analysis/comparison.json')
    dataset=read(run/'dataset_manifest.json');train=read(run/'train/training_status.json')
    checkpoint=read(run/MODEL/'expanded1000_manifest.json')
    require(status['status']==status['stage']=='complete' and comparison['status']=='complete', 'Run/analysis incomplete')
    require(train['status']=='complete' and train['step']==train['steps']==150000, 'Training incomplete')
    require(dataset['status']=='PASS' and dataset['episodes']==1000
        and dataset['retained_episodes']==dataset['additional_episodes']==500, 'Wrong dataset composition')
    require(checkpoint['completed_steps']==150000 and checkpoint['dataset_episodes']==1000
        and checkpoint['dataset_frames']==dataset['frames'] and checkpoint['dataset_manifest_sha256']==sha(run/'dataset_manifest.json'), 'Checkpoint dataset mismatch')
    require(checkpoint['sampler_state']['consumed_samples']==2400000
        and checkpoint['sampler_state']['task_sample_counts']==[240000]*10, 'Training sample counts differ')
    require(comparison['checkpoint']['checkpoint_manifest_sha256']==sha(run/MODEL/'expanded1000_manifest.json')
        and comparison['checkpoint']['model_sha256']==checkpoint['model_sha256'], 'Analysis checkpoint mismatch')
    for name,key in [('config.json','config_sha256'),('train_config.json','training_config_sha256')]:
        require(sha(run/MODEL/name)==checkpoint[key],f'Checkpoint config changed:{name}')
    for name,expected in checkpoint['processor_sha256'].items():
        if name.endswith('.json'):require(sha(run/MODEL/name)==expected,f'Processor config changed:{name}')
    require(sha(run/DATASET/'meta/stats.json')==checkpoint['stats_sha256'],'Normalizer statistics changed')
    require(sha(run/'dataset_validation.json')==dataset['validation_sha256']
        and sha(run/'collection_manifest.json')==dataset['collection_manifest_sha256'],'Dataset receipts changed')
    validation=read(run/'dataset_validation.json')
    require(validation['status']=='PASS' and validation['episodes']==1000
        and validation['retained_500_numeric_exact_to_parent'] is True,'Dataset validation incomplete')
    metrics=[json.loads(line)for line in (run/'train/metrics.jsonl').read_text().splitlines()if line.strip()]
    require(metrics and metrics[-1]['step']==150000
        and all(a['step']<b['step']for a,b in zip(metrics,metrics[1:]))
        and all(math.isfinite(x['loss'])for x in metrics),'Invalid sparse training metrics')
    require(metrics[-1]['actual_index_chain_sha256']==checkpoint['sampler_state']['actual_index_chain_sha256'], 'Sample chain changed')
    collection=read(run/'collection_manifest.json');pilot=read(run/'preflight_collection_manifest.json')
    require(collection['status']==pilot['status']=='complete' and set(collection['tasks'])==set(pilot['tasks'])==set(TASKS),'Incomplete collection')
    for task in TASKS:
        entries=collection['tasks'][task]['episodes'];pilots=pilot['tasks'][task]['episodes']
        require(len(entries)==50 and len(pilots)==1 and all(100<=e['seed']<400 for e in entries)
            and all(9000<=e['seed']<9015 for e in pilots),'Wrong collection count/seed')
        for entry in entries+pilots:
            commit=Path(entry['commit_path']);require(commit.resolve().is_relative_to(run),'Foreign new collection receipt')
            require(sha(commit)==entry['commit_sha256'],'Collection commit changed')
            value=read(commit);require(value['status']=='PASS' and value['strategy_report']['passed'] is True,'Invalid new demonstration')
            require(sha(commit.parent/'validation.json')==value['validation_sha256'],'Original export validation changed')
    total=successes=0
    for task in TASKS:
        base=run/'eval'/task;episodes=read(base/'episodes.json');summary=read(base/'summary.json')
        validated=read(base/'validation.json');manifest=read(base/'evaluation_manifest.json')
        require(len(episodes)==summary['episodes']==validated['episodes']==50
            and [e['seed']for e in episodes]==list(range(100000,100050)),'Incomplete/duplicate evaluation seeds')
        require(all(e['task']==task and type(e['success'])is bool and e['chunk_size']==e['n_action_steps']==50 for e in episodes),'Wrong evaluation record')
        won=sum(e['success']for e in episodes)
        require(won==summary['successes']==validated['successes']==comparison['combined']['task_successes'][task], 'Task success count differs')
        require(validated['status']=='PASS' and manifest['model_sha256']==checkpoint['model_sha256']
            and manifest['checkpoint_manifest_sha256']==sha(run/MODEL/'expanded1000_manifest.json'),'Evaluation checkpoint mismatch')
        for name,key in [('summary.json','summary_sha256'),('episodes.json','episodes_sha256'),('evaluation_manifest.json','evaluation_manifest_sha256')]:
            require(sha(base/name)==validated[key],f'Evaluation receipt changed:{task}/{name}')
        total+=len(episodes);successes+=won
    require(total==500==comparison['combined']['episodes']==status['evaluation']['evaluated']
        and successes==comparison['combined']['successes']==status['evaluation']['successes'],'Final counts differ')
    stages=list((run/'stages').glob('*.json'))
    require(len(stages)==44 and all(read(p)['status']=='PASS'for p in stages),'Incomplete pipeline stages')
    return dict(status='PASS',source_run_status=status['status'],source_train_status=train['status'],
        source_comparison_status=comparison['status'],evaluation_tasks=10,evaluation_episodes=total,
        evaluation_successes=successes,dataset_episodes=1000,dataset_frames=dataset['frames'],training_steps=150000,
        pipeline_stages=len(stages),comparison_sha256=sha(run/'analysis/comparison.json'),
        checkpoint_model_sha256=checkpoint['model_sha256'],checkpoint_weights_copied=False,
        validation_scope='Archived receipts/counts/config/identity; excluded raw trajectories and model tensors are not re-evaluated.')


def make_plan(run):
    plan={}
    def add(source,destination,kind,**extra):
        source=Path(source);destination=Path(destination)
        require(source.is_file() and not source.is_symlink(),f'Missing/symlinked source:{source}')
        require(source.stat().st_size<=MAX_FILE_BYTES,f'Unexpected large file:{source}')
        require(destination.is_relative_to(RESULT)or destination.is_relative_to(CONFIG)or destination.is_relative_to(REPORT),'Destination outside owned archive')
        require('..'not in destination.parts and destination not in plan,'Repeated/unsafe destination')
        require(source.suffix in {'.json','.jsonl','.csv','.py','.sh','.html','.log'},f'Unapproved artifact type:{source}')
        raw=source.read_bytes();published=raw;rewrites=[]
        if kind=='public_report':
            old='href="comparison.json"';new=f'href="../../{RESULT.as_posix()}/analysis/comparison.json"'
            require(raw.decode().count(old)==1,'Unexpected standalone report links')
            published=raw.decode().replace(old,new).encode()
            rewrites=[dict(original='comparison.json',published=f'../../{RESULT.as_posix()}/analysis/comparison.json')]
        require(not re.search(rb'(?:ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|hf_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)',raw),f'Credential-like literal in publication source:{source}')
        source_hash=digest(raw);published_hash=digest(published)
        row=dict(source=str(source),published=destination.as_posix(),source_workspace_relative=str(source.relative_to(ROOT)),
            kind=kind,bytes=len(published),sha256=published_hash,source_sha256=source_hash,original_sha256=source_hash,
            published_sha256=published_hash,transformation='portable_html_links'if rewrites else'none',**extra)
        if rewrites:row['link_rewrites']=rewrites
        plan[destination]=(published,row)
    for name in ('status.json','experiment_protocol.json','immutable_manifest.json','dataset_manifest.json','dataset_validation.json',
        'collection_manifest.json','preflight_collection_manifest.json','cpu_checks.json','cpu_dataset_check.json',
        'parent_completion.json','launch_receipt.json','vram.csv'):
        add(run/name,RESULT/name,'resource_measurement'if name=='vram.csv'else'run_evidence')
    for p in sorted((run/'checks').iterdir()):
        if p.is_file()and p.suffix in ('.json','.log'):add(p,RESULT/p.relative_to(run),'validation_evidence')
    for p in sorted((run/'stages').glob('*.json')):add(p,RESULT/p.relative_to(run),'stage_receipt')
    for p in sorted((run/'train').glob('*.json')):add(p,RESULT/p.relative_to(run),'training_evidence')
    add(run/'train/metrics.jsonl',RESULT/'train/metrics.jsonl','training_metrics')
    for p in sorted((run/MODEL).glob('*.json')):
        add(p,RESULT/p.relative_to(run),'checkpoint_metadata')
        add(p,CONFIG/p.name,'config_reference')
    for name in ('info.json','stats.json','strategy_replacement_provenance.json'):
        add(run/DATASET/'meta'/name,RESULT/DATASET/'meta'/name,'dataset_metadata')
    for phase in ('oracles','preflight_oracles'):
        for task in TASKS:
            base=run/phase/task
            add(base/'collection_manifest.json',RESULT/phase/task/'collection_manifest.json','collection_manifest')
            for episode in sorted((base/'episodes').glob('seed*')):
                for name in ('attempt.json','commit.json','validation.json','export_verified.json','png_retention.json'):
                    if (episode/name).is_file():add(episode/name,RESULT/(episode/name).relative_to(run),'collection_receipt')
    for task in TASKS:
        for name in ('episodes.json','summary.json','evaluation_manifest.json','validation.json'):
            add(run/'eval'/task/name,RESULT/'eval'/task/name,'evaluation_evidence')
    for name in ('comparison.json','report.html'):
        add(run/'analysis'/name,RESULT/'analysis'/name,'analysis')
    add(run/'analysis/report.html',REPORT/'report.html','public_report')
    immutable=read(run/'immutable_manifest.json')
    for logical,expected in sorted(immutable['source_sha256'].items()):
        relative=Path(logical).relative_to(ROOT);source=run/'source'/relative
        require(sha(source)==expected,f'Frozen snapshot changed:{logical}')
        add(source,RESULT/'source'/relative,'frozen_source',logical_source=logical,expected_source_sha256=expected)
    add(Path(__file__).resolve(),RESULT/'publication/archive_expanded1000.py','publication_tool')
    require(sum(len(b)for b,_ in plan.values())<=MAX_ARCHIVE_BYTES,'Unexpected archive size')
    return plan


class Links(HTMLParser):
    def __init__(self):super().__init__();self.urls=[]
    def handle_starttag(self,tag,attrs):
        for key,value in attrs:
            if key in ('href','src')and value:self.urls.append(value)


def verify_links(plan,repo):
    links=[]
    for destination,(raw,_)in plan.items():
        if destination.suffix!='.html':continue
        parser=Links();parser.feed(raw.decode())
        for url in parser.urls:
            split=urlsplit(url)
            if split.scheme or not split.path:continue
            target=(repo/destination.parent/unquote(split.path)).resolve()
            require(target.is_relative_to(repo),'HTML link escapes public repository')
            relative=target.relative_to(repo)
            require(relative in plan or target.is_file(),f'Broken published HTML link:{destination} -> {url}')
            links.append(dict(page=destination.as_posix(),url=url,target=relative.as_posix()))
    return dict(status='PASS',links_checked=len(links),links=links)


def write_new(path,raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    require(not path.is_symlink(),f'Refuse symlink destination:{path}')
    if path.exists():
        require(path.is_file()and path.read_bytes()==raw,f'Existing archive differs:{path}')
        return
    with path.open('xb')as stream:stream.write(raw)


def archive(run,repo,dry_run=False):
    run=run.resolve();repo=repo.resolve()
    require(run==RUN and repo.is_dir(),'Only the completed named run may be archived')
    validation=verify_completed(run);plan=make_plan(run);links=verify_links(plan,repo)
    im=read(run/'immutable_manifest.json');validation['all_expected_frozen_sources_verified']=len(im['source_sha256'])
    for destination,(raw,_)in plan.items():
        target=repo/destination
        require(not target.is_symlink() and (not target.exists()or target.read_bytes()==raw),f'Existing archive differs:{target}')
    manifest_path=repo/RESULT/'archive_provenance.json'
    created=read(manifest_path)['created_at']if manifest_path.exists()else datetime.now(timezone.utc).isoformat()
    report_row=plan[REPORT/'report.html'][1]
    manifest=dict(schema='expanded1000-archive-v1',status='PASS',created_at=created,source_run=str(run),
        archive_root=RESULT.as_posix(),file_count=len(plan),copied_bytes=sum(len(b)for b,_ in plan.values()),
        verified_all_frozen_source_count=len(im['source_sha256']),selected_frozen_sources=sorted(im['source_sha256']),
        omitted_frozen_sources=[],validation=validation,html_link_validation=links,
        report=dict(path=(REPORT/'report.html').as_posix(),source=report_row['source'],
            source_sha256=report_row['source_sha256'],original_sha256=report_row['original_sha256'],
            published_sha256=report_row['published_sha256'],link_rewrites=report_row['link_rewrites']),
        largest_files=sorted([dict(path=str(p),bytes=len(b))for p,(b,_)in plan.items()],key=lambda x:-x['bytes'])[:10],
        excluded=['The entire training_state directory, including optimizer/scheduler/RNG/sampler state and JSON metadata. Sampler audit evidence remains in the pretrained_model manifest and training_status.',
            'All model and normalizer tensor weights; only inference configuration and audit manifests are included from pretrained_model.',
            'All training images, videos, parquet/arrow and raw rollout NPZ; per-frame strategy/diagnostic trace JSONL.',
            'Full simulator stdout, conda/Hugging Face caches, simulator/robot assets and unselected raw episode files.'],
        notes=['Original bytes are preserved except the standalone public HTML comparison link.',
            'All123 files in the immutable source map are included, including inherited historical dependencies.',
            'vram.csv is the original10-second nvidia-smi process-memory measurement; train metrics separately report PyTorch memory.',
            'The source snapshots, receipt identities and recorded results are verified; simulation is not rerun by this archiver.',
            'Archive provenance is generated and excluded from its own files list. No Git, global copied_files or files.sha256 operations.'],
        files=[row for _,row in sorted(plan.values(),key=lambda x:x[1]['published'])])
    encoded=(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    require(not manifest_path.exists()or manifest_path.read_bytes()==encoded,'Existing provenance differs')
    if not dry_run:
        for destination,(raw,_)in plan.items():write_new(repo/destination,raw)
        write_new(manifest_path,encoded)
        for destination,(raw,row)in plan.items():
            require(sha(repo/destination)==row['published_sha256'],'Published bytes mismatch')
            require(sha(row['source'])==row['source_sha256'],'Source changed during archival')
    return dict(status='DRY_RUN'if dry_run else'ARCHIVED',file_count=len(plan),copied_bytes=manifest['copied_bytes'],
        provenance_bytes=len(encoded),frozen_source_count=len(im['source_sha256']),validation=validation,
        report=manifest['report'],provenance=str(manifest_path),largest_files=manifest['largest_files'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,default=RUN)
    p.add_argument('--repo',type=Path,default=REPO);p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();print(json.dumps(archive(a.run,a.repo,a.dry_run),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
