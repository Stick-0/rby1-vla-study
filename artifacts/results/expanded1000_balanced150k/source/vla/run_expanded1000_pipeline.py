#!/usr/bin/env python3
"""Durable latest500 + additional500 -> task-balanced150k -> official500 evaluation."""
from __future__ import annotations
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from expanded1000_io import (ROOT, PROJECT,
    read, write, sha, now, require, cancelled, disk_guard, task_manifest)
from evaluate_joint_target_slew import process_identity, group_members, stop_child, gpu_sample

from prepare_expanded1000 import RUN, PARENT, TASKS, DATASET_REL, MODEL_MANIFEST
COLLECTOR = PROJECT / "vla_lab/scripts/collect_expanded1000.py"
EVALUATOR = PROJECT / "vla_lab/scripts/eval_smolvla_instrumented.py"
ANALYZER = ROOT / "vla/analyze_expanded1000.py"
_stop = False
_progress_cache = {}

def command(script, *args):
    return ["/bin/bash", "--noprofile", "--norc", "-c",
        'source "$1" >/dev/null && export PYTHONPATH="$2/vla_lab/scripts:$3/vla" '
        '&& export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false '
        '&& shift 3 && exec ./run_python.sh "$@"',
        "strategy-replacement", str(ROOT / "vla/activate.sh"), str(PROJECT), str(ROOT), str(script), *map(str,args)]

def should_stop(run):
    if _stop: raise KeyboardInterrupt("Paused at durable collection/checkpoint/task receipts; resume explicitly")
    cancelled(run)

def read_progress(path,default):
    """Monitoring tolerates the old evaluator's final non-atomic index write.

All completion/analysis gates still use strict reads and immutable validation.
"""
    try:
        value=read(path); _progress_cache[str(path)]=value; return value
    except (OSError,json.JSONDecodeError): return _progress_cache.get(str(path),default)

def progress(run):
    collections={}
    for phase in ("preflight_oracles","oracles"):
        collections[phase]={}
        for task in TASKS:
            path=run / phase / task / "collection_manifest.json"
            value=read_progress(path,{})
            attempts=list((run / phase / task / "episodes").glob("seed*/attempt.json"))
            collections[phase][task]=dict(saved=value.get("saved",0),target=1 if phase=="preflight_oracles" else 50,
                                          attempts=len(attempts))
    evaluation={}
    for task in TASKS:
        path=run / "eval" / task / "episodes.json"; rows=read_progress(path,[])
        evaluation[task]=dict(evaluated=len(rows),successes=sum(bool(r["success"]) for r in rows),target=50)
    path=run / "train/training_status.json"
    return dict(collection=collections,training=read_progress(path,dict(status="queued",completed_steps=0)),
                evaluation=dict(tasks=evaluation,evaluated=sum(r["evaluated"] for r in evaluation.values()),
                successes=sum(r["successes"] for r in evaluation.values()),target=500))

def status(run,state,stage,**fields):
    write(run / "status.json",dict(status=state,stage=stage,updated_at=now(),supervisor_pid=os.getpid(),
        supervisor_identity=process_identity(os.getpid()),parent_run=str(PARENT),**progress(run),**fields))

def parent_ready(parent=PARENT):
    value=read(parent / "status.json")
    if value["status"] != "complete": return False,value
    require(value["evaluation"]["evaluated"]==250,"Parent marked complete without250 evaluations")
    require(read(parent / "analysis/comparison.json")["combined"]["episodes"]==250,"Parent paired analysis incomplete")
    require(read(parent / "stages/analysis.json")["status"]=="PASS","Parent analysis incomplete")
    return True,value

def verify(manifest):
    for field in ("source_sha256","input_sha256"):
        for name,expected in manifest[field].items():
            require(sha(name)==expected,f"Frozen source/input changed: {name}")

def freeze(run):
    parent=read(PARENT / "immutable_manifest.json")
    sources={Path(name) for name in parent["source_sha256"]}
    sources.update((ROOT / "vla").glob("*expanded1000*.py"))
    sources.update((ROOT / "vla").glob("*expanded1000*.sh"))
    sources.update(ROOT / "vla" / n for n in ("task_balanced_sampler.py", "prepare_drawer_clearance_balanced.py",
        "prepare_strategy_replacement.py", "strategy_replacement_io.py", "export_strategy_episode.py"))
    sources.update((PROJECT / "vla_lab/scripts").glob("*expanded1000*.py"))
    sources.update(PROJECT / "scripts" / name for name in (
        "keyboard_recorder.py","export_keyboard_episode.py","validate_keyboard_dataset.py",
        "replay_success_original.py","export_dataset.py"))
    sources.update([EVALUATOR,PROJECT / "vla_lab/scripts/oracle.py",PROJECT / "vla_lab/scripts/fetch_assets.py",
                    ROOT / "vla/verify_merged_oracles.py"])
    sources.update((ROOT / "lerobot/src/lerobot/datasets").glob("*.py"))
    source_hashes={str(p):sha(p) for p in sorted(sources)}
    inputs=dict(parent["input_sha256"])
    # Physics/collider and appearance inputs live behind the project's ignored
    # asset symlink; pin their bytes without editing or copying that cache.
    for path in sorted((Path.home() / ".cache/lightwheel_sdk").rglob("*")):
        if path.is_file(): inputs[str(path)]=sha(path)
    from prepare_expanded1000 import BASELINE,PUBLIC_BASE
    for folder in (BASELINE,PUBLIC_BASE):
        for path in folder.iterdir():
            if path.is_file(): inputs[str(path)]=sha(path)
    # Bind the exact latest500 and both historical evaluation references.
    inputs[str(PARENT / "dataset_manifest.json")]=sha(PARENT / "dataset_manifest.json")
    inputs[str(PARENT / "analysis/comparison.json")]=sha(PARENT / "analysis/comparison.json")
    baseline_eval=ROOT / "vla/runs/eval_smolvla_t1_t10"
    inputs[str(PARENT / "status.json")]=sha(PARENT / "status.json")
    for reference, count in ((PARENT / "eval",25),(baseline_eval,50)):
        for task in TASKS:
            folder=reference / task
            paths=[folder / "episodes.json",folder / "summary.json"]
            if reference==PARENT / "eval": paths.append(folder / "evaluation_manifest.json")
            paths.extend(folder / f"episode_seed{seed}.npz" for seed in range(100000,100000+count))
            for path in paths: inputs[str(path)]=sha(path)
    for path in [run / "experiment_protocol.json",run / "cpu_checks.json"]:
        inputs[str(path)]=sha(path)
    for path in sorted(sources):
        target=run / "source" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(path,target)
    manifest=dict(created_at=now(),source_sha256=source_hashes,input_sha256=inputs)
    verify(manifest); write(run / "immutable_manifest.json",manifest)
    return manifest

class StageProcessError(RuntimeError):
    """Only a child process failure may be retried; integrity errors are fatal."""

def retry(run, stage, operation):
    for attempt in range(1,4):
        try: return operation()
        except StageProcessError:
            if attempt==3: raise
            should_stop(run); disk_guard(run,3.)
            status(run,"retrying",stage,retry_attempt=attempt+1)
            for _ in range(6): should_stop(run); time.sleep(5)

def run_stage(run,stage,argv,manifest,completed):
    should_stop(run); verify(manifest)
    logs=run / "logs"; logs.mkdir(exist_ok=True)
    path=logs / f"{stage}_attempt{len(list(logs.glob(stage+'_attempt*.log')))+1:02d}.log"
    child=None; known={}; started=time.monotonic(); peak=0
    try:
        with path.open("x") as log,(run / "vram.csv").open("a",newline="") as mem:
            writer=csv.writer(mem)
            if mem.tell()==0: writer.writerow(["time","stage","compute_memory_mib","processes"])
            child=subprocess.Popen(argv,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            identity=process_identity(child.pid)
            if identity: known[child.pid]=identity
            while True:
                should_stop(run); code=child.poll(); known.update(group_members(child.pid))
                memory,processes=gpu_sample(); peak=max(peak,memory)
                writer.writerow([now(),stage,memory,json.dumps(processes)]); mem.flush()
                require(memory<=16*1024,"GPU compute memory exceeds16GiB")
                disk_guard(run,3.)
                status(run,"running",stage,completed_stages=completed,current_log=str(path),
                    owned_processes=list(group_members(child.pid).values()),current_gpu_mib=memory,
                    stage_peak_gpu_mib=peak,stage_elapsed_seconds=round(time.monotonic()-started,1))
                if code is not None:
                    
                    if code != 0: raise StageProcessError(f"{stage} exited{code}; inspect {path}")
                    break
                time.sleep(10)
            child.wait(timeout=10)
        require(not group_members(child.pid),"Stage left processes behind")
        verify(manifest)
        write(run / "stages" / f"{stage}.json",dict(status="PASS",stage=stage,command=argv,
            log=str(path),log_sha256=sha(path),finished_at=now(),elapsed_seconds=time.monotonic()-started,peak_gpu_mib=peak))
    finally:
        if child is not None and (child.poll() is None or group_members(child.pid)): stop_child(child,known)

def collection_phase(run,phase,manifest,completed):
    pilot=phase=="preflight_oracles"; target=1 if pilot else 50
    tasks={}
    for task in TASKS:
        folder=run / phase / task
        folder.mkdir(parents=True,exist_ok=True)
        value=task_manifest(folder,task,target)
        stage=("pilot_" if pilot else "collect_")+task
        if value["status"]!="complete":
            args=["--run",run,"--task",task]+(["--pilot"] if pilot else [])
            retry(run,stage,lambda:run_stage(run,stage,command(COLLECTOR,*args),manifest,completed))
            value=task_manifest(folder,task,target)
        require(value["status"]=="complete",f"Method/collection gate incomplete: {task}")
        tasks[task]=value; completed.append(stage)
    target_path=run / ("preflight_collection_manifest.json" if pilot else "collection_manifest.json")
    if target_path.exists():
        old=read(target_path)
        require(old["status"]=="complete" and all(old["tasks"][t]["episodes"]==tasks[t]["episodes"] for t in TASKS),
                "Completed collection inventory changed")
    else: write(target_path,dict(status="complete",created_at=now(),pilot=pilot,tasks=tasks))

def evaluation_manifest(run,task,policy,immutable):
    model=read(policy / MODEL_MANIFEST)
    seeds=read(PROJECT / f"vla_lab/eval_seeds/{task}.json")["seeds"][:50]
    require(seeds==list(range(100000,100050)),"Official evaluation seeds changed")
    value=dict(task=task,seeds=seeds,horizon_steps=int(read(PROJECT / "vla_lab/eval_horizons.json")[task]),
        fps=15,chunk_size=50,n_action_steps=50,policy_path=str(policy),model_sha256=model["model_sha256"],
        config_sha256=model["config_sha256"],processor_sha256=model["processor_sha256"],
        checkpoint_manifest_sha256=sha(policy / MODEL_MANIFEST),
        source_sha256=immutable["source_sha256"])
    path=run / "eval" / task / "evaluation_manifest.json"
    if path.exists(): require(read(path)==value,"Evaluation launch provenance changed")
    else: write(path,value)

def quarantine_partial_evaluation(run,task):
    directory=run / "eval" / task
    if directory.exists() and not (directory / "summary.json").exists():
        archive=run / "eval_interrupted"; archive.mkdir(exist_ok=True)
        destination=archive / f"{task}-{len(list(archive.glob(task+'-*'))):03d}"
        directory.rename(destination)

def quarantine_uncommitted_dataset(run):
    if (run / "dataset_manifest.json").exists(): return
    from prepare_expanded1000 import DATASET_REL
    output=run / DATASET_REL
    for directory in (output,output.with_name(output.name+".building")):
        if directory.exists():
            require(not directory.is_symlink() and directory.resolve().is_relative_to(run),"Unexpected partial dataset path")
            archive=run / "dataset_interrupted";archive.mkdir(exist_ok=True)
            directory.rename(archive / f"{directory.name}-{len(list(archive.iterdir())):03d}")

def train(run,manifest,completed):
    from train_expanded1000 import verify_checkpoint, recover_pending_retirement
    from prepare_expanded1000 import DATASET_REL
    stats=read(run / DATASET_REL / "meta/stats.json")
    recover_pending_retirement(run / "train",run,stats,"official")
    policy=run / "train/checkpoints/150000/pretrained_model"
    if (policy / MODEL_MANIFEST).exists():
        final=verify_checkpoint(policy,run,stats,"official")
        require(final["completed_steps"]==150000,"Incomplete final model")
        path=run / "train/training_status.json"
        value=read(path) if path.exists() else {}
        if value.get("status")!="complete":
            value.update(status="complete",step=150000,steps=150000,completed_steps=150000,last_checkpoint=str(policy.parent),
                training_mode="official",recovered_from_final_checkpoint=True,updated_at=now())
            write(path,value)
        return policy
    output=run / "train"
    args=["--run",run,"--output",output,"--max-vram-gb",7.]
    if output.exists():
        checkpoints=[]
        for directory in sorted((output / "checkpoints").glob("[0-9]*")):
            require(directory.is_dir() and not directory.is_symlink() and directory.name.isdigit(),"Unexpected checkpoint path")
            if (directory / "pretrained_model/expanded1000_manifest.json").exists():
                receipt=verify_checkpoint(directory / "pretrained_model",run,stats,"official")
                checkpoints.append((receipt["completed_steps"],directory))
            else:
                archive=run / "interrupted_checkpoints"; archive.mkdir(exist_ok=True)
                directory.rename(archive / f"{directory.name}-{len(list(archive.iterdir())):03d}")
        if checkpoints:
            _,directory=max(checkpoints)
            args += ["--resume","--config-path",directory / "pretrained_model/train_config.json"]
        else:
            archive=run / "interrupted_training"; archive.mkdir(exist_ok=True)
            output.rename(archive / f"attempt-{len(list(archive.iterdir())):03d}")
    run_stage(run,"training",command(ROOT / "vla/train_expanded1000.py",*args),manifest,completed)
    final=verify_checkpoint(policy,run,stats,"official")
    require(final["completed_steps"]==150000 and read(output / "training_status.json")["status"]=="complete", "Training not complete")
    return policy

def validate_protocol(protocol):
    training=protocol["training"]; evaluation=protocol["evaluation"]; dataset=protocol["dataset"]
    require(training["steps"]==150000 and training["cosine_decay_steps"]==150000
            and training["batch_size"]==16 and training["seed"]==1000
            and training["total_consumed_samples"]==2400000
            and training["consumed_samples_per_task"]==240000,
            "Unexpected training budget or balanced sample counts")
    require(evaluation["episodes_per_task"]==50 and evaluation["total_episodes"]==500
            and evaluation["n_action_steps"]==50 and evaluation["chunk_size"]==50
            and evaluation["seeds"]==list(range(100000,100050)),"Unexpected evaluation conditions")
    require(dataset["episodes_per_task"]==100 and dataset["total_episodes"]==1000
            and dataset["retained_episodes"]==500 and dataset["additional_episodes"]==500
            and dataset["pilot_successes_per_task"]==1 and dataset["pilots_excluded_from_training"] is True,
            "Unexpected dataset composition")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run",type=Path,default=RUN)
    p.add_argument("--resume",action="store_true");p.add_argument("--prepare-only",action="store_true");a=p.parse_args();run=a.run.resolve()
    require(run.is_relative_to(ROOT / "vla/runs"),"Unexpected run root")
    run.mkdir(parents=True,exist_ok=True); locks=[]; queue=None; acquired=False; completed=[]
    try:
        queue=(run / "queue.lock").open("a+");fcntl.flock(queue,fcntl.LOCK_EX|fcntl.LOCK_NB);acquired=True
        should_stop(run)
        checks=read(run / "cpu_checks.json")
        require(checks["status"]=="PASS","CPU checks not complete")
        for name,expected in checks["source_sha256"].items():
            require(sha(name)==expected,f"Tested source changed: {name}")
        protocol=read(run / "experiment_protocol.json")
        validate_protocol(protocol)
        immutable=run / "immutable_manifest.json"
        if immutable.exists():
            require(a.resume,"Existing queue: inspect status and use --resume"); manifest=read(immutable);verify(manifest)
        else:
            require(not a.resume,"No queue exists to resume");manifest=freeze(run)
        if a.prepare_only:
            status(run,"prepared","prepared",completed_stages=[]);return
        while True:
            should_stop(run); ready,parent=parent_ready()
            if ready: break
            identity=parent.get("supervisor_identity")
            alive=bool(identity and process_identity(identity["pid"])==identity)
            status(run,"queued","waiting_for_completed_latest500",parent_status=parent["status"],parent_stage=parent.get("stage"),
                parent_evaluation=parent.get("evaluation"),parent_supervisor_alive=alive,
                dependency_needs_attention=not alive or parent["status"] in ("failed","publication_failed","interrupted"))
            time.sleep(15)
        dependency=run / "parent_completion.json"
        if dependency.exists():
            for name,expected in read(dependency)["sha256"].items(): require(sha(name)==expected,"Parent receipt changed")
        else:
            files=[PARENT / name for name in ("status.json","dataset_manifest.json","analysis/comparison.json")]
            write(dependency,dict(status="PASS",parent=str(PARENT),completed_at=now(),sha256={str(p):sha(p) for p in files}))
        completed.append("retained_latest500_verified")
        for name in (".smolvla_training.lock",".smolvla_evaluation.lock"):
            lock=(ROOT / "vla/runs" / name).open("a+");locks.append(lock)
            while True:
                should_stop(run)
                try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
                except BlockingIOError:
                    status(run,"queued","waiting_for_gpu_lock",completed_stages=completed);time.sleep(10)
        require(not gpu_sample()[1],"Another compute process is on GPU")
        disk_guard(run,8.);verify(manifest)
        collection_phase(run,"preflight_oracles",manifest,completed)
        collection_phase(run,"oracles",manifest,completed)
        quarantine_uncommitted_dataset(run)
        run_stage(run,"prepare_dataset",command(ROOT / "vla/prepare_expanded1000.py","--run",run),manifest,completed)
        completed.append("prepare_dataset")
        run_stage(run,"cpu_dataset_check",command(ROOT / "vla/train_expanded1000.py","--run",run,"--cpu-check"),manifest,completed)
        completed.append("cpu_dataset_check")
        policy=retry(run,"training",lambda:train(run,manifest,completed));completed.append("training")
        for task in TASKS:
            should_stop(run);directory=run / "eval" / task
            if not (directory / "summary.json").exists():
                def evaluate():
                    # A process can exit after writing final artifacts; audit them instead of overwriting.
                    if (directory / "summary.json").exists(): return
                    quarantine_partial_evaluation(run,task)
                    evaluation_manifest(run,task,policy,manifest)
                    run_stage(run,f"eval_{task}",command(EVALUATOR,"--policy-path",policy,"--task",task,
                        "--output",run / "eval","--episodes",50,"--n-action-steps",50),manifest,completed)
                retry(run,f"eval_{task}",evaluate)
            evaluation_manifest(run,task,policy,manifest)
            run_stage(run,f"validate_{task}",command(ANALYZER,"--run",run,"--task",task),manifest,completed)
            completed.append(f"eval_{task}")
        run_stage(run,"analysis",command(ANALYZER,"--run",run),manifest,completed);completed.append("analysis")
        require(read(run / "analysis/comparison.json")["status"]=="complete","Analysis incomplete")
        status(run,"complete","complete",completed_stages=completed,finished_at=now(),
               report=str(run / "analysis/report.html"))
    except BaseException as exc:
        if acquired: status(run,"interrupted" if isinstance(exc,KeyboardInterrupt) else "failed","stopped",
                            error=repr(exc),completed_stages=completed)
        raise
    finally:
        for lock in reversed(locks): lock.close()
        if queue: queue.close()

def interrupted(_signum,_frame):
    global _stop
    _stop=True

if __name__=="__main__":
    signal.signal(signal.SIGINT,interrupted);signal.signal(signal.SIGTERM,interrupted);main()
