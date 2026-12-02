#!/usr/bin/env python3
"""Convert the validated25+25 mix, train a fresh policy, then evaluate held-out seeds.

This run is independent of the cancelled natural-retry experiment. Completed
stages require validated receipts; partial outputs are preserved for diagnosis.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from zoneinfo import ZoneInfo

VLA = Path(__file__).resolve().parent
ROOT = VLA.parent
PROJECT = ROOT / "lightwheel_rby1_transfer"
PYTHON = Path("/home/jm/miniforge3/envs/lerobot-vla/bin/python")
RUN = VLA / "runs/failure_recovery_pipeline_20261129"
COLLECTION = VLA / "runs/failure_recovery_20261128"
SUPPLEMENT = COLLECTION / "t7_supplement_20261129"
COLLECTION_REPORT = SUPPLEMENT / "final_collection_validation.json"
DATASET = VLA / "datasets/vla_lab_failure_recovery_20261128"
MERGED = DATASET / "merged/RBY1-T1-T10-FailureRecovery"
POSTPROCESS = VLA / "runs/postprocess_failure_recovery_20261129"
TRAINING = VLA / "runs/train_smolvla_failure_recovery_20261129"
MODEL = VLA / "runs/smolvla_failure_recovery_t1_t10_20261129"
EVAL = VLA / "runs/eval_smolvla_failure_recovery_action50_n25_20261129"
TASKS = [f"T{i}" for i in range(1, 11)]
OLD_NAMES = {"recovery_pipeline_20261127", "recovery_oracle_20261127", "vla_lab_recovery_20261127"}


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def require(value, message):
    if not value:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cancellation(paths):
    for path in paths:
        path = Path(path).resolve()
        require(not OLD_NAMES.intersection(path.parts), f"Cancelled experiment path forbidden: {path}")
        for parent in (path, *path.parents):
            for name in ("CANCELLED_BY_USER", "CANCEL_PIPELINE", "CANCEL_COLLECTION"):
                if (parent / name).exists():
                    return parent / name
    return None


def commands():
    py = str(PYTHON)
    return {
        "postprocess": [py, str(VLA / "postprocess_failure_recovery.py"), "--run-dir", str(POSTPROCESS),
                        "--dataset-root", str(DATASET), "--collection-run", str(COLLECTION)],
        "train": [py, str(VLA / "train_failure_recovery_policy.py"), "--run-dir", str(TRAINING),
                  "--dataset", str(MERGED), "--output", str(MODEL), "--postprocess-run", str(POSTPROCESS),
                  "--cancel-file", str(RUN / "CANCEL_PIPELINE")],
        "evaluate": [py, str(VLA / "evaluate_failure_recovery_policy.py"), "--run-dir", str(EVAL),
                     "--policy", str(MODEL / "checkpoints/last/pretrained_model"),
                     "--seed-start", "200000", "--episodes", "25", "--n-action-steps", "50",
                     "--collection-validation", str(COLLECTION_REPORT),
                     "--training-validation", str(TRAINING / "validation.json"), "--min-free-gib", "2"],
    }


def verify_collection_report(report):
    require(report.get("status") == "PASS" and report.get("episodes") == 500
            and report.get("tasks") == TASKS and len(report.get("results", [])) == 10,
            "All500 collection strict validation required")
    for task, result in zip(TASKS, report["results"]):
        require(result.get("task") == task and result.get("status") == "PASS"
                and result.get("origins") == {"baseline": 25, "induced_recovery": 25}
                and len(result.get("episodes", [])) == 50, f"Invalid25+25 source validation: {task}")


def collection_receipt():
    report = read(COLLECTION_REPORT)
    status = read(SUPPLEMENT / "supervisor_status.json")
    verify_collection_report(report)
    require(Path(report["dataset_root"]).resolve() == DATASET, "Unexpected collection dataset")
    require(status.get("status") == "complete" and status.get("validated_episodes") == 500
            and status.get("validation_sha256") == sha(COLLECTION_REPORT), "Collection completion SHA mismatch")
    return {str(p): sha(p) for p in (COLLECTION_REPORT, SUPPLEMENT / "supervisor_status.json",
                                    COLLECTION / "catalog.json", COLLECTION / "baseline_selection.json")}


def source_hashes():
    import train_failure_recovery_policy as train
    import evaluate_failure_recovery_policy as evaluate
    import postprocess_failure_recovery as postprocess
    paths = {Path(p) for p in train.sources()} | set(evaluate.source_paths()) | {Path(p) for p in postprocess.sources()}
    paths |= {Path(__file__), VLA / "postprocess_failure_recovery.py", VLA / "train_failure_recovery_policy.py",
              VLA / "evaluate_failure_recovery_policy.py", VLA / "postprocess_oracles.py",
              VLA / "verify_merged_oracles.py", VLA / "check_failure_recovery_mix.py",
              VLA / "failure_recovery_io.py", VLA / "prepare_failure_recovery_mix.py"}
    paths |= {PROJECT / p for p in ("export_dataset.sh", "scripts/export_dataset.py",
              "vla_lab/scripts/merge_datasets.py", "vla_lab/scripts/summarize_dataset.py")}
    return {str(p): sha(p) for p in sorted(paths)}


def validate_stage(name):
    directory = {"postprocess": POSTPROCESS, "train": TRAINING, "evaluate": EVAL}[name]
    state = read(directory / "status.json")
    require(state.get("status") == "complete", f"{name}: stage not complete")
    report_path = directory / ("merged_validation.json" if name == "postprocess" else "validation.json")
    report = read(report_path)
    require(report.get("status") == "PASS", f"{name}: validation not PASS")
    if name == "postprocess":
        import train_failure_recovery_policy as train
        info = train.validate_dataset(argparse.Namespace(dataset=MERGED, postprocess_run=POSTPROCESS))
        require(info["total_episodes"] == 500 and info["total_tasks"] == 10, "Merged500/10 required")
    elif name == "train":
        require(report.get("step") == 25000 and report.get("normalization_matches_dataset") is True,
                "Training step/normalization validation missing")
        last = MODEL / "checkpoints/last/pretrained_model"
        require(last.resolve() == MODEL / "checkpoints/025000/pretrained_model"
                and sha(last / "model.safetensors") == report.get("model_sha256"), "Final model receipt differs")
    else:
        require(report.get("episodes") == 250 and report.get("n_action_steps") == 50
                and report.get("chunk_size") == 50 and report.get("checkpoint_step") == 25000
                and report.get("seeds") == list(range(200000, 200025))
                and report.get("heldout_seed_disjoint") is True, "Need250 held-out episodes with action50")
        require(report.get("model_sha256") == read(TRAINING / "validation.json").get("model_sha256"),
                "Evaluation model differs from verified final training checkpoint")
        results = read(EVAL / "results.json")
        require({r["task"] for r in results["tasks"]} == set(TASKS)
                and len(results["tasks"]) == 10 and all(r["episodes"] == 25 for r in results["tasks"]),
                "Need exactly25 evaluated episodes for each task")
        require(sha(EVAL / "results.json") == report.get("results_sha256"), "Evaluation results SHA differs")
    return {"status": "PASS", "report": str(report_path), "report_sha256": sha(report_path)}


class Pipeline:
    def __init__(self):
        self.child = None
        self.child_identity = None
        self.spawning = False
        self.deferred_signal = None
        self.state = {"status": "starting", "pid": os.getpid(), "started_at": now(), "steps": {},
                      "dataset_root": str(DATASET), "merged_output": str(MERGED),
                      "model_output": str(MODEL), "training_run": str(TRAINING), "evaluation_run": str(EVAL),
                      "scope": "conversion_merge_training_evaluation", "target_training_steps": 25000,
                      "evaluation": {"episodes_per_task": 25, "action_steps": 50, "seed_range": [200000, 200024]}}

    def save(self):
        self.state["updated_at"] = now()
        write(RUN / "status.json", self.state)

    def guard(self, check_sources=False):
        marker = cancellation([RUN, DATASET, POSTPROCESS, TRAINING, MODEL, EVAL])
        require(marker is None, f"Cancellation marker: {marker}")
        for p, digest in self.manifest["collection_receipts"].items():
            require(sha(p) == digest, f"Collection receipt changed: {p}")
        if check_sources:
            require(source_hashes() == self.manifest["source_sha256"], "Frozen pipeline source changed")

    def initialize(self, resume):
        manifest_path = RUN / "run.json"
        receipts = collection_receipt()
        if manifest_path.exists():
            require(resume, "Existing pipeline requires explicit --resume")
            self.manifest = read(manifest_path)
            require(self.manifest["commands"] == commands() and self.manifest["collection_receipts"] == receipts,
                    "Pipeline commands or source collection changed")
            old = read(RUN / "status.json")
            shutil.copy2(RUN / "status.json", RUN / f"status_before_resume_{time.time_ns()}.json")
            self.state["previous_status"] = old.get("status")
            self.state["resumed_at"] = now()
        else:
            require(not (RUN / "status.json").exists(), "Unrecognized pipeline state")
            self.manifest = {"created_at": now(), "commands": commands(), "source_sha256": source_hashes(),
                             "collection_receipts": receipts, "source_episodes": 500,
                             "mix": {"baseline_per_task": 25, "recovery_per_task": 25},
                             "training": {"base_policy": "lerobot/smolvla_base", "steps": 25000,
                                          "batch_size": 16, "seed": 1000, "chunk_size": 50, "n_action_steps": 50},
                             "evaluation": {"seed_range": [200000, 200024], "episodes_per_task": 25,
                                            "historical_comparison": "unpaired; old evaluation logs informed curriculum"}}
            for name in self.manifest["source_sha256"]:
                p = Path(name)
                if p.suffix in {".py", ".sh", ".json"}:
                    dest = RUN / "source" / p.relative_to(ROOT)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, dest)
            write(manifest_path, self.manifest)
        self.guard(True)
        self.save()

    def step(self, name, command):
        import collect_failure_recovery_sequence as identity_tools
        self.guard(True)
        require(shutil.disk_usage(VLA).free >= (30 if name != "evaluate" else 2) * 1024**3,
                f"Insufficient disk before {name}")
        directory = {"postprocess": POSTPROCESS, "train": TRAINING, "evaluate": EVAL}[name]
        if (directory / "status.json").exists() and read(directory / "status.json").get("status") == "complete":
            self.state["steps"][name] = {"status": "verified_previous_completion", **validate_stage(name)}
            self.save()
            return
        record = {"status": "running", "started_at": now(), "command": command, "log": str(RUN / f"{name}.log")}
        self.state.update(status="running", current_step=name, stage_progress={})
        self.state["steps"][name] = record
        self.save()
        with Path(record["log"]).open("ab", buffering=0) as log:
            # Defer the parent's handler without passing a blocked signal mask
            # into the stage process: its own cleanup handler must remain usable.
            self.spawning = True
            try:
                self.child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                              stderr=subprocess.STDOUT, start_new_session=True,
                                              env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1",
                                                       HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
                self.child_identity = identity_tools.process_identity(self.child.pid)
                record["process_identity"] = self.child_identity
                self.save()
            finally:
                self.spawning = False
            if self.deferred_signal is not None:
                raise KeyboardInterrupt(f"deferred signal{self.deferred_signal}")
            next_source_check = 0
            while self.child.poll() is None:
                check_sources = time.monotonic() >= next_source_check
                self.guard(check_sources)
                if check_sources:
                    next_source_check = time.monotonic() + 60
                status_path = directory / "status.json"
                if status_path.exists():
                    progress = read(status_path)
                    self.state["stage_progress"] = {k: progress[k] for k in (
                        "status", "phase", "current_task", "current_step", "last_completed_logged_step",
                        "target_steps", "evaluated", "successes", "updated_at", "error") if k in progress}
                    if isinstance(progress.get("tasks"), dict):
                        self.state["stage_progress"]["tasks"] = {
                            task: {k: value[k] for k in ("status", "episodes", "frames", "evaluated", "successes") if k in value}
                            for task, value in progress["tasks"].items()}
                self.save()
                time.sleep(5)
            code = self.child.returncode
            self.child = None
            self.child_identity = None
        record.update(exit_code=code, finished_at=now(), status="complete" if code == 0 else "failed")
        self.save()
        require(code == 0, f"{name} exited{code}; see {record['log']}")
        self.guard(True)
        record["validation"] = validate_stage(name)
        self.save()

    def execute(self, resume=False):
        self.initialize(resume)
        for name, command in commands().items():
            self.step(name, command)
        self.guard(True)
        self.state.update(status="complete", current_step=None, finished_at=now(),
                          results=str(EVAL / "results.json"), validation=str(EVAL / "validation.json"))
        self.save()

    def abort(self, exc):
        if self.child is not None and self.child.poll() is None:
            import collect_failure_recovery_sequence as identity_tools
            require(identity_tools.process_identity(self.child.pid) == self.child_identity,
                    "Refuse cleanup after child identity changed")
            os.kill(self.child.pid, signal.SIGTERM)
            try:
                self.child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                require(identity_tools.process_identity(self.child.pid) == self.child_identity
                        and self.child_identity["pgrp"] == self.child.pid, "Refuse unowned cleanup")
                os.killpg(self.child.pid, signal.SIGKILL)
                self.child.wait(timeout=10)
        self.state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                          error=repr(exc), stopped_at=now())
        self.save()


def self_test():
    good = {"status": "PASS", "episodes": 500, "tasks": TASKS,
            "results": [{"task": t, "status": "PASS", "origins": {"baseline": 25, "induced_recovery": 25},
                         "episodes": [{}] * 50} for t in TASKS]}
    verify_collection_report(good)
    for bad in ({**good, "episodes": 496}, {**good, "status": "FAIL"}, {**good, "results": good["results"][:-1]}):
        try:
            verify_collection_report(bad)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Invalid collection admitted")
    with tempfile.TemporaryDirectory(prefix="failure-pipeline-") as temporary:
        parent = Path(temporary)
        (parent / "CANCEL_PIPELINE").write_text("test")
        assert cancellation([parent / "child"]) == parent / "CANCEL_PIPELINE"
    assert "200000" in commands()["evaluate"] and "50" in commands()["evaluate"]
    assert str(DATASET) in commands()["postprocess"] and str(MERGED) in commands()["train"]
    print("PASS: requires500 balanced successes, rejects incomplete/failed sources, ancestor cancellation, fresh evaluation seeds, new dataset paths; no GPU")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.plan:
        print(json.dumps({"commands": commands(), "collection_receipts": collection_receipt(),
                          "free_disk_gib": shutil.disk_usage(VLA).free / 1024**3,
                          "source_sha256": source_hashes(), "started": False}, ensure_ascii=False, indent=2))
        return
    require(cancellation([RUN, DATASET, POSTPROCESS, TRAINING, MODEL, EVAL]) is None, "Cancelled pipeline")
    RUN.mkdir(parents=True, exist_ok=True)
    with (VLA / "runs/.failure_recovery_downstream.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pipeline = Pipeline()
        def stop(signum, _frame):
            if pipeline.spawning:
                pipeline.deferred_signal = signum
                return
            raise KeyboardInterrupt(f"signal{signum}")
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        try:
            pipeline.execute(args.resume)
        except BaseException as exc:
            pipeline.abort(exc)
            raise


if __name__ == "__main__":
    main()
