#!/usr/bin/env python3
"""Durably chain recovery collection, verified data, training, evaluation, and HTML analysis."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from train_recovery_policy import now, read, write, sha, require, sources as training_sources
from train_recovery_policy import validate_dataset
from evaluate_recovery_policy import source_paths as evaluation_sources
from postprocess_recovery_oracles import dry_plan

VLA = Path(__file__).resolve().parent
ROOT = VLA.parent
PYTHON = Path("/home/jm/miniforge3/envs/lerobot-vla/bin/python")
RUN = VLA / "runs/recovery_pipeline_20261127"
COLLECTION = VLA / "runs/recovery_oracle_20261127"
DATASET = VLA / "datasets/vla_lab_recovery_20261127"
MERGED = DATASET / "merged/RBY1-T1-T10-Recovery"
POSTPROCESS = VLA / "runs/postprocess_recovery_20261127"
TRAINING = VLA / "runs/train_smolvla_recovery_20261127"
MODEL = VLA / "runs/smolvla_recovery_t1_t10_20261127"
EVAL = VLA / "runs/eval_smolvla_recovery_action50_n25_20261127"
REPORT_DIR = VLA / "reports/failure_analysis_20261127"
REPORT = REPORT_DIR / "failure_analysis.html"
BASELINE = VLA / "runs/eval_smolvla_t1_t10"
ACTION10 = VLA / "runs/eval_smolvla_action10_n25_20261127"


def commands():
    py = str(PYTHON)
    return {
        "postprocess": [py, str(VLA / "postprocess_recovery_oracles.py"), "--run-dir", str(POSTPROCESS),
                        "--collection-run", str(COLLECTION), "--dataset-root", str(DATASET)],
        "train": [py, str(VLA / "train_recovery_policy.py"), "--run-dir", str(TRAINING),
                  "--dataset", str(MERGED), "--output", str(MODEL), "--postprocess-run", str(POSTPROCESS)],
        "evaluate": [py, str(VLA / "evaluate_recovery_policy.py"), "--run-dir", str(EVAL),
                     "--policy", str(MODEL / "checkpoints/last/pretrained_model"),
                     "--baseline", str(BASELINE), "--episodes", "25", "--n-action-steps", "50"],
        "append_analysis": [py, str(REPORT_DIR / "append_recovery_report.py"),
                            "--baseline", str(BASELINE), "--action10", str(ACTION10), "--candidate", str(EVAL),
                            "--collection-run", str(COLLECTION), "--dataset-root", str(DATASET),
                            "--training-run", str(TRAINING), "--report", str(REPORT)],
        "validate_html": [py, str(REPORT_DIR / "validate_report.py")],
    }


def source_hashes():
    paths = {Path(path) for path in training_sources()} | set(evaluation_sources())
    paths |= {VLA / name for name in (
        "run_recovery_pipeline.py", "train_recovery_policy.py", "postprocess_recovery_oracles.py",
        "postprocess_oracles.py", "verify_merged_oracles.py", "collect_recovery_oracles.py", "collect_remaining_oracles.py")}
    paths |= {REPORT_DIR / name for name in (
        "append_recovery_report.py", "append_action10_report.py", "analyze.py", "analyze_pickplace.py",
        "analyze_articulated.py", "validate_report.py", "build_report.py")}
    project = ROOT / "lightwheel_rby1_transfer"
    paths |= {project / name for name in (
        "export_dataset.sh", "scripts/export_dataset.py", "vla_lab/scripts/merge_datasets.py",
        "vla_lab/scripts/summarize_dataset.py")}
    return {str(path.relative_to(ROOT)): sha(path) for path in sorted(paths)}


def postprocess_verified():
    args = argparse.Namespace(dataset=MERGED, postprocess_run=POSTPROCESS)
    info = validate_dataset(args)
    require(read(POSTPROCESS / "raw_validation.json")["status"] == "PASS", "Raw validation missing")
    return {"episodes": info["total_episodes"], "frames": info["total_frames"], "merged": str(MERGED)}


class Pipeline:
    def __init__(self, run):
        self.run = run
        self.child = None
        self.state = {"status": "starting", "pid": os.getpid(), "started_at": now(),
                      "collection_run": str(COLLECTION), "dataset_root": str(DATASET), "merged_output": str(MERGED),
                      "training_run": str(TRAINING), "model_output": str(MODEL), "evaluation_run": str(EVAL),
                      "html_report": str(REPORT), "steps": {}}

    def save(self):
        self.state["updated_at"] = now()
        write(self.run / "status.json", self.state)

    def unchanged(self):
        require(source_hashes() == self.manifest["source_sha256"],
                "A frozen pipeline/environment/training source changed; inspect before continuing")

    def initialize(self):
        manifest = self.run / "run.json"
        if manifest.exists():
            self.manifest = read(manifest)
            require(self.manifest["commands"] == commands(), "Saved pipeline command plan differs")
            self.unchanged()
            previous = self.run / "status.json"
            if previous.exists():
                shutil.copy2(previous, self.run / f"status_before_resume_{time.time_ns()}.json")
                self.state["previous_status"] = read(previous)["status"]
                self.state["resumed_at"] = now()
        else:
            self.manifest = {"created_at": now(), "commands": commands(), "source_sha256": source_hashes(),
                             "training": {"fresh_base_policy": "lerobot/smolvla_base", "steps": 25000,
                                          "batch_size": 16, "seed": 1000, "dataset_episodes": 500,
                                          "baseline_settings_held_fixed": True, "padding_mask_bug_unchanged": True},
                             "evaluation": {"tasks": [f"T{i}" for i in range(1, 11)], "episodes_per_task": 25,
                                            "chunk_size": 50, "n_action_steps": 50, "seeds": [100000, 100024]},
                             "report": str(REPORT), "comparison_baseline": str(BASELINE), "action10_reference": str(ACTION10)}
            for relative in self.manifest["source_sha256"]:
                if Path(relative).suffix in {".py", ".sh", ".json"}:
                    destination = self.run / "source" / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(ROOT / relative, destination)
            write(manifest, self.manifest)
        self.save()

    def wait_collection(self):
        self.state.update(status="waiting_for_collection", current_step="collection")
        while True:
            state = read(COLLECTION / "status.json")
            self.state["status"] = "waiting_for_collection"
            self.state.pop("collection_attention", None)
            self.state["collection_progress"] = {
                "status": state["status"], "current_task": state.get("current_task"),
                "saved": sum(t.get("saved", 0) for t in state["tasks"].values()), "target": 500,
                "saved_per_task": {t: v.get("saved", 0) for t, v in state["tasks"].items()},
                "updated_at": state["updated_at"]}
            self.save()
            if state["status"] == "complete":
                require(dry_plan(COLLECTION, DATASET)["ready"], "Collection incomplete despite complete status")
                return
            if state["status"] in {"failed", "needs_diagnosis"}:
                self.state.update(status="waiting_for_collection_diagnosis",
                                  collection_attention=state.get("error", "Collection needs inspection; completed data preserved"))
                self.save()
                time.sleep(15)
                continue
            try:
                os.kill(int(state["pid"]), 0)
            except ProcessLookupError:
                if read(COLLECTION / "status.json")["status"] == "complete":
                    continue
                self.state.update(status="waiting_for_collection_diagnosis",
                                  collection_attention="Collection process stopped before completion; no downstream stage started")
                self.save()
                time.sleep(15)
                continue
            time.sleep(15)

    def step(self, name, command):
        self.unchanged()
        require(shutil.disk_usage(VLA).free >= (30 if name == "train" else 10) * 1024**3,
                f"Insufficient free disk before {name}")
        step = {"status": "running", "started_at": now(), "command": command,
                "log": str(self.run / f"{name}.log")}
        self.state.update(status=name, current_step=name)
        self.state["steps"][name] = step
        self.save()
        print(f"{now()} START {name}", flush=True)
        with Path(step["log"]).open("ab", buffering=0) as log:
            self.child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                          stderr=subprocess.STDOUT, start_new_session=True,
                                          env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1",
                                                   HF_HUB_OFFLINE="1"))
            step["pid"] = self.child.pid
            while self.child.poll() is None:
                status_root = {"postprocess": POSTPROCESS, "train": TRAINING, "evaluate": EVAL}.get(name)
                if status_root and (status_root / "status.json").exists():
                    status = read(status_root / "status.json")
                    self.state["stage_progress"] = {key: status[key] for key in (
                        "status", "current_task", "current_step", "last_completed_logged_step", "updated_at") if key in status}
                self.save()
                time.sleep(10)
            code = self.child.returncode
            self.child = None
        step.update(status="complete" if code == 0 else "failed", exit_code=code, finished_at=now())
        (self.run / f"{name}.exit_code").write_text(f"{code}\n")
        self.save()
        require(code == 0, f"{name} exited {code}; see {step['log']}")
        print(f"{now()} COMPLETE {name}", flush=True)

    def execute(self):
        self.initialize()
        self.wait_collection()
        plan = commands()
        if (POSTPROCESS / "status.json").exists() and read(POSTPROCESS / "status.json")["status"] == "complete":
            self.state["steps"]["postprocess"] = {"status": "verified_previous_completion", **postprocess_verified()}
        else:
            self.step("postprocess", plan["postprocess"])
        self.state["data_validation"] = postprocess_verified()
        self.step("train", plan["train"])
        require(read(TRAINING / "status.json")["status"] == "complete" and
                read(TRAINING / "validation.json")["status"] == "PASS", "Training validation incomplete")
        self.step("evaluate", plan["evaluate"])
        require(read(EVAL / "status.json")["status"] == "complete" and
                read(EVAL / "validation.json")["status"] == "PASS", "Evaluation validation incomplete")
        self.step("append_analysis", plan["append_analysis"])
        require('id="recovery-action50-n25"' in REPORT.read_text(), "Recovery analysis section missing")
        self.step("validate_html", plan["validate_html"])
        require(read(REPORT_DIR / "report_validation.json")["status"] == "PASS", "HTML rendering check failed")
        self.unchanged()
        self.state.update(status="complete", current_step=None, finished_at=now(),
                          results=str(EVAL / "results.json"), analysis=str(REPORT_DIR / "comparison_recovery_action50_n25.json"))
        self.save()
        print(f"{now()} COMPLETE collection → data → training → evaluation → HTML", flush=True)

    def abort(self, exc):
        if self.child is not None and self.child.poll() is None:
            os.killpg(self.child.pid, signal.SIGTERM)
            try:
                # Stage runners get 30s to stop their own GPU subprocesses.
                self.child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(self.child.pid, signal.SIGKILL)
                self.child.wait()
        self.state.update(status="failed", error=repr(exc), finished_at=now())
        self.save()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=RUN)
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    if args.plan:
        print(json.dumps({"commands": commands(), "collection": dry_plan(COLLECTION, DATASET),
                          "pipeline_started": False}, ensure_ascii=False, indent=2))
        return
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (VLA / "runs/.recovery_pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pipeline = Pipeline(run)
        def stop(signum, _frame):
            raise KeyboardInterrupt(f"signal {signum}")
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        try:
            pipeline.execute()
        except BaseException as exc:
            pipeline.abort(exc)
            raise


if __name__ == "__main__":
    main()
