#!/usr/bin/env python3
"""Fresh baseline-equivalent training on the validated 25+25 failure/recovery mix."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

VLA = Path(__file__).resolve().parent
PROJECT = VLA.parent / "lightwheel_rby1_transfer"
BASELINE = VLA / "runs/smolvla_t1_t10/checkpoints/025000/pretrained_model"
DATASET = VLA / "datasets/vla_lab_failure_recovery_20261128/merged/RBY1-T1-T10-FailureRecovery"
OUTPUT = VLA / "runs/smolvla_failure_recovery_t1_t10_20261129"
RUN = VLA / "runs/train_smolvla_failure_recovery_20261129"
POSTPROCESS = VLA / "runs/postprocess_failure_recovery_20261129"
REPO_ID = "local/RBY1-T1-T10-FailureRecovery"
CANCEL_MARKERS = ("CANCELLED_BY_USER", "CANCEL_TRAINING", "CANCEL_PIPELINE")


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sources():
    paths = [Path(__file__).resolve(), PROJECT / "vla_lab/train_smolvla.sh", PROJECT / "vla_lab/scripts/train_smolvla.py",
             PROJECT / "vla_lab/scripts/vram_monitor.py", PROJECT / "run_python.sh", VLA / "activate.sh"]
    root = VLA.parent / "lerobot/src/lerobot"
    paths += sorted((root / "policies/smolvla").glob("*.py"))
    paths += [root / p for p in ("scripts/lerobot_train.py", "datasets/lerobot_dataset.py",
                                "datasets/factory.py", "policies/factory.py", "configs/train.py")]
    paths += [BASELINE / name for name in ("train_config.json", "policy_preprocessor.json", "policy_postprocessor.json")]
    return {str(path): sha(path) for path in paths}


def training_arguments(dataset, output):
    return [f"--dataset.repo_id={REPO_ID}", f"--output_dir={output}",
            "--policy.chunk_size=50", "--policy.n_action_steps=50"]


def command(args):
    return ["/bin/bash", "--noprofile", "--norc", "-c",
            'source "$1" && export VLA_DATASET_ROOT="$2" && shift 2 && exec "$RBY1_PYTHON" '
            'vla_lab/scripts/vram_monitor.py --out "$1" -- ./vla_lab/train_smolvla.sh "${@:2}"',
            "failure-recovery-train", str(VLA / "activate.sh"), str(args.dataset), str(args.run_dir / "vram.csv"),
            *training_arguments(args.dataset, args.output)]


def canonical_config(config):
    config = json.loads(json.dumps(config))
    config.pop("output_dir", None)
    config["dataset"].pop("root", None)
    config["dataset"].pop("repo_id", None)
    return config


def compare_config(config, dataset, output):
    baseline = read(BASELINE / "train_config.json")
    require(Path(config["dataset"]["root"]).resolve() == dataset, "Training dataset path differs")
    require(config["dataset"]["repo_id"] == REPO_ID, "Training dataset repo id differs")
    require(Path(config["output_dir"]).resolve() == output, "Training output path differs")
    expected, actual = canonical_config(baseline), canonical_config(config)
    differences = {key: {"baseline": expected.get(key), "candidate": actual.get(key)}
                   for key in set(expected) | set(actual) if expected.get(key) != actual.get(key)}
    require(not differences, f"Unexpected training configuration changes: {differences}")
    return {"status": "PASS", "allowed_changes": ["dataset.root", "dataset.repo_id", "output_dir"],
            "all_other_training_configuration_equal": True, "base_policy": config["policy"]["pretrained_path"],
            "chunk_size": config["policy"]["chunk_size"], "n_action_steps": config["policy"]["n_action_steps"]}


def inspect_config(argv):
    """CPU-only parser check using the course wrapper's actual argument vector."""
    from lerobot.configs import parser
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # register choice

    @parser.wrap()
    def inspect(cfg: TrainPipelineConfig):
        cfg.validate()
        print(json.dumps(cfg.to_dict()))

    sys.argv = [sys.argv[0], *argv]
    inspect()


def config_check(args):
    # The wrapper ends in run_python.sh. Substitute only that executable in a temporary
    # copy so the shell expands its original arguments, without entering CUDA/training.
    wrapper = (PROJECT / "vla_lab/train_smolvla.sh").read_text()
    old = 'exec "$RBY_PROJECT_DIR/run_python.sh" "$RBY_PROJECT_DIR/vla_lab/scripts/train_smolvla.py" --max-vram-gb 7.0 -- '
    require(old in wrapper, "Course training wrapper changed; inspect configuration capture")
    import tempfile
    with tempfile.TemporaryDirectory(prefix="failure-recovery-train-config-") as temp:
        capture = Path(temp) / "capture.sh"
        # Keep project discovery correct even though this copy lives in /tmp.
        wrapper = wrapper.replace('RBY_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"',
                                  f'RBY_PROJECT_DIR="{PROJECT}"')
        wrapper = wrapper.replace(old, f'exec "$RBY_PROJECT_DIR/run_python.sh" "{Path(__file__).resolve()}" --inspect-config ')
        capture.write_text(wrapper)
        cmd = ["/bin/bash", "--noprofile", "--norc", "-c",
               'source "$1" && export VLA_DATASET_ROOT="$2" && shift 2 && exec /bin/bash "$@"',
               "capture-config", str(VLA / "activate.sh"), str(args.dataset), str(capture),
               *training_arguments(args.dataset, args.output)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        require(result.returncode == 0, f"Configuration parser failed: {result.stderr[-6000:]}\n{result.stdout[-3000:]}")
        lines = [line for line in result.stdout.splitlines() if line.startswith('{"dataset":')]
        require(len(lines) == 1, f"Could not read parsed training configuration: {result.stdout[-3000:]}")
        cfg = json.loads(lines[0])
        # make_policy replaces the base action feature dimension (6) with dataset's 16.
        # The policy input metadata stays as in the baseline; actual states use the dataset.
        cfg["policy"]["output_features"] = read(BASELINE / "train_config.json")["policy"]["output_features"]
        return compare_config(cfg, args.dataset, args.output)


def validate_dataset(args):
    report = read(args.postprocess_run / "merged_validation.json")
    state = read(args.postprocess_run / "status.json")
    info = read(args.dataset / "meta/info.json")
    require(state["status"] == "complete" and report["status"] == "PASS", "Postprocessing not validated complete")
    require(Path(state["merged_output"]).resolve() == args.dataset, "Postprocess merged path mismatch")
    require(Path(report["root"]).resolve() == args.dataset, "Validation report dataset path mismatch")
    raw = read(args.postprocess_run / "raw_validation.json")
    require(raw["status"] == "PASS" and raw["episodes"] == 500 and raw["baseline"] == raw["recovery"] == 250,
            "Need exactly 250 baseline and 250 induced-recovery episodes")
    require(set(raw["tasks"]) == {f"T{i}" for i in range(1, 11)} and
            all(t["episodes"] == 50 and t["baseline"] == t["recovery"] == 25 for t in raw["tasks"].values()),
            "Each task must contain exactly 25 baseline and 25 induced-recovery episodes")
    require(report["baseline"] == report["recovery"] == 250, "Merged validation mixture differs")
    require(report["raw_validation_sha256"] == sha(args.postprocess_run / "raw_validation.json"),
            "Merged report is not linked to the current raw validation")
    receipt = raw["source_final_validation"]
    require(sha(Path(receipt["path"])) == receipt["sha256"], "Final raw collection receipt changed")
    final_raw = read(Path(receipt["path"]))
    require(final_raw["status"] == "PASS" and final_raw["baseline_per_task"] == 25 and
            final_raw["expected_recovery_per_task"] == 25 and final_raw["episodes"] == 500 and
            final_raw["frames"] == raw["frames"], "Final collection receipt is not validated 25+25")
    require({item["task"] for item in final_raw["results"]} == set(raw["tasks"]) and
            len(final_raw["results"]) == 10 and
            all(item["status"] == "PASS" and item["origins"] == {"induced_recovery": 25, "baseline": 25}
                for item in final_raw["results"]), "Final collection receipt lacks all ten balanced tasks")
    require(info["total_episodes"] == report["episodes"] == 500 and info["total_tasks"] == report["tasks"] == 10,
            "Need all 500 episodes and 10 tasks before training")
    require(info["total_frames"] == report["frames"] == raw["frames"] and info["fps"] == 15,
            "Dataset frame/fps mismatch")
    require(info["features"]["action"]["shape"] == info["features"]["observation.state"]["shape"] == [16],
            "Expected 16D actions and states")
    return info


def dataset_identity(args, *, full_hash):
    """Check every merged artifact against the immutable postprocessing manifest."""
    manifest_path = args.postprocess_run / "output_manifest.json"
    manifest = read(manifest_path)
    require(Path(manifest["dataset_root"]).resolve() == args.dataset, "Dataset manifest root differs")
    expected = manifest["files"]
    require(expected and "meta/info.json" in expected and "meta/stats.json" in expected and
            "meta/failure_recovery_provenance.json" in expected, "Dataset provenance/statistics not frozen")
    actual = {}
    for path in sorted(args.dataset.rglob("*")):
        if path.is_file():
            require(not path.is_symlink(), f"Dataset artifact is a symlink: {path}")
            relative = path.relative_to(args.dataset).as_posix()
            info = path.stat()
            actual[relative] = {"size": info.st_size, "mtime_ns": info.st_mtime_ns}
            if full_hash:
                require(relative in expected and sha(path) == expected[relative],
                        f"Dataset artifact differs from postprocessing manifest: {relative}")
    require(set(actual) == set(expected), "Dataset artifact inventory changed")
    require(sum(item["size"] for item in actual.values()) == manifest["total_bytes"], "Dataset byte size changed")
    return {"manifest_path": str(manifest_path), "manifest_sha256": sha(manifest_path),
            "files": actual, "full_hash_verified": full_hash}


def check_cancelled(args):
    roots = [args.run_dir, args.output, args.postprocess_run, args.dataset]
    candidates = set(getattr(args, "cancel_file", []))
    for root in roots:
        for parent in (root, *root.parents):
            candidates.update(parent / marker for marker in CANCEL_MARKERS)
    found = sorted(str(path) for path in candidates if path.exists())
    require(not found, f"Training cancelled by marker: {found}")


def process_identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] == "Z":
            return None
        return {"pid": pid, "pgrp": int(fields[2]), "session": int(fields[3]), "start_ticks": int(fields[19])}
    except (FileNotFoundError, ProcessLookupError):
        return None


def group_members(group):
    result = {}
    for path in Path("/proc").iterdir():
        if path.name.isdigit():
            item = process_identity(int(path.name))
            if item and item["pgrp"] == group and item["session"] == group:
                result[item["pid"]] = item
    return result


def stop_owned_group(child, known):
    """Never signal an unrelated/reused PID; include monitor's trainer/workers."""
    if child is None:
        return
    current = group_members(child.pid)
    owned = any(current.get(pid) == identity for pid, identity in known.items())
    if not current:
        child.wait(timeout=10)
        return
    require(owned, f"Cannot prove ownership of training process group {child.pid}")
    known.update(current)
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        child.wait(timeout=10)
        return
    deadline = time.monotonic() + 30
    while group_members(child.pid) and time.monotonic() < deadline:
        child.poll()
        time.sleep(.2)
    current = group_members(child.pid)
    if current:
        require(any(current.get(pid) == identity for pid, identity in known.items()), "Training group identity changed")
        os.killpg(child.pid, signal.SIGKILL)
    child.wait(timeout=10)


def verify_training(args, manifest):
    check_cancelled(args)
    require(sources() == manifest["source_sha256"], "Training source changed during run")
    require(sha(args.dataset / "meta/info.json") == manifest["dataset_info_sha256"], "Dataset metadata changed during training")
    require(dataset_identity(args, full_hash=True) == manifest["dataset_identity"], "Dataset changed during training")
    require({str(path): sha(path) for path in map(Path, manifest["postprocess_receipts"])} ==
            manifest["postprocess_receipts"], "Postprocessing validation receipts changed during training")
    require("End of training" in (args.run_dir / "train.log").read_text(errors="replace"), "Missing training completion")
    last = args.output / "checkpoints/last"
    require(last.resolve() == args.output / "checkpoints/025000", "Last checkpoint is not 025000")
    require(read(last / "training_state/training_step.json")["step"] == 25000, "Incorrect final training step")
    for step in range(5000, 25001, 5000):
        checkpoint = args.output / "checkpoints" / f"{step:06d}"
        for name in ("pretrained_model/model.safetensors", "pretrained_model/config.json",
                     "pretrained_model/train_config.json", "training_state/optimizer_state.safetensors"):
            require((checkpoint / name).stat().st_size > 0, f"Missing/empty checkpoint file: {checkpoint / name}")
    cfg_check = compare_config(read(last / "pretrained_model/train_config.json"), args.dataset, args.output)
    import numpy as np
    from safetensors.numpy import load_file
    dataset_stats = read(args.dataset / "meta/stats.json")
    for processor in ("policy_preprocessor.json", "policy_postprocessor.json"):
        path = last / "pretrained_model" / processor
        config = read(path)
        require(config == read(BASELINE / processor), f"Processor configuration differs from baseline: {processor}")
        for step in config["steps"]:
            if step.get("state_file"):
                state_file = path.parent / step["state_file"]
                require(state_file.stat().st_size > 0, "Missing normalization processor state")
                stats = load_file(state_file)
                for key in ("observation.state", "action"):
                    for stat in ("mean", "std"):
                        tensor = stats[f"{key}.{stat}"]
                        require(tensor.shape == (16,) and np.isfinite(tensor).all() and
                                np.allclose(tensor, dataset_stats[key][stat], rtol=1e-6, atol=1e-7),
                                f"Processor normalization differs from new dataset: {key}.{stat}")
    losses = [float(m.group(1)) for m in re.finditer(r"\bloss:(\S+)", (args.run_dir / "train.log").read_text())]
    require(losses and all(math.isfinite(x) for x in losses), "Missing or nonfinite loss metrics")
    rows = list(csv.DictReader((args.run_dir / "vram.csv").open()))
    require(rows, "Missing VRAM samples")
    peak = max(int(row["total_mib"]) for row in rows)
    require(0 < peak <= 16 * 1024, f"GPU budget exceeded or no GPU recorded: {peak} MiB")
    reserved = re.findall(r"PEAK torch reserved ([0-9.]+) GB", (args.run_dir / "train.log").read_text())
    require(reserved and float(reserved[-1]) <= 7.01, "Missing or excessive PyTorch peak memory for 7 GiB cap")
    return {"status": "PASS", "step": 25000, "checkpoint": str(last.resolve()),
            "policy_path": str((last / "pretrained_model").resolve()), "dataset_root": str(args.dataset),
            "dataset_manifest": {"path": manifest["dataset_identity"]["manifest_path"],
                                 "sha256": manifest["dataset_identity"]["manifest_sha256"]},
            "data_split": {"baseline": 250, "recovery": 250, "episodes": 500, "tasks": 10},
            "model_sha256": sha(last / "pretrained_model/model.safetensors"), "final_logged_loss": losses[-1],
            "peak_total_mib": peak, "peak_torch_reserved_gib": float(reserved[-1]),
            "configuration": cfg_check, "source_unchanged": True, "dataset_all_artifact_hashes_verified": True,
            "dataset_info_sha256": sha(args.dataset / "meta/info.json"), "normalization_matches_dataset": True,
            "effective_epochs": 25000 * 16 / manifest["dataset_frames"]}


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--inspect-config":
        return inspect_config(sys.argv[2:])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=RUN)
    p.add_argument("--dataset", type=Path, default=DATASET)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--postprocess-run", type=Path, default=POSTPROCESS)
    p.add_argument("--cancel-file", type=Path, action="append", default=[])
    p.add_argument("--plan", action="store_true")
    p.add_argument("--check-config", action="store_true")
    args = p.parse_args()
    for name in ("run_dir", "dataset", "output", "postprocess_run"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.cancel_file = [path.expanduser().resolve() for path in args.cancel_file]
    if args.plan or args.check_config:
        result = {"command": command(args), "dataset_exists": (args.dataset / "meta/info.json").exists(),
                  "fresh_base_policy": "lerobot/smolvla_base", "steps": 25000, "chunk_size": 50,
                  "n_action_steps": 50, "training_started": False, "source_sha256": sources()}
        if args.check_config:
            result["configuration_check"] = config_check(args)
        print(json.dumps(result, indent=2))
        return
    check_cancelled(args)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (VLA / "runs/.smolvla_training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = validate_dataset(args)
        if args.output.exists():
            require((args.run_dir / "status.json").exists() and read(args.run_dir / "status.json")["status"] == "complete",
                    f"Partial/existing output preserved; inspect before resume: {args.output}")
            validation = verify_training(args, read(args.run_dir / "run.json"))
            write(args.run_dir / "validation.json", validation)
            return
        require(shutil.disk_usage(VLA).free >= 30 * 1024 ** 3, "Need 30 GiB free before training")
        cfg_check = config_check(args)
        identity = dataset_identity(args, full_hash=True)
        receipts = {str(args.postprocess_run / name): sha(args.postprocess_run / name)
                    for name in ("status.json", "raw_validation.json", "merged_validation.json", "output_manifest.json")}
        manifest = {"created_at": now(), "dataset": str(args.dataset), "dataset_episodes": 500,
                    "dataset_frames": info["total_frames"], "base_policy": "lerobot/smolvla_base",
                    "steps": 25000, "batch_size": 16, "seed": 1000, "save_freq": 5000,
                    "scheduler_decay_steps": 25000, "pytorch_memory_cap_gib": 7.0,
                    "chunk_size": 50, "n_action_steps": 50, "physical_output_directory": str(args.output),
                    "output_directory": str(args.output), "log": str(args.run_dir / "train.log"),
                    "source_sha256": sources(), "configuration_preflight": cfg_check,
                    "comparison": "Fresh base-policy training; baseline settings held fixed; 250 baseline + 250 expert corrective episodes",
                    "data_split": {"baseline": 250, "recovery": 250, "per_task": {"baseline": 25, "recovery": 25}},
                    "dataset_identity": identity, "postprocess_receipts": receipts,
                    "padding_mask_behavior": "Unchanged from baseline; actions_id_pad/action_is_pad mismatch not fixed",
                    "padding_mask_fix_applied": False,
                    "command": command(args), "dataset_info_sha256": sha(args.dataset / "meta/info.json")}
        write(args.run_dir / "run.json", manifest)
        state = {"status": "starting", "pid": os.getpid(), "started_at": now(), "target_steps": 25000,
                 "dataset": str(args.dataset), "output_directory": str(args.output), "last_completed_logged_step": 0}
        def save():
            state["updated_at"] = now()
            write(args.run_dir / "status.json", state)
        child = None
        known = {}
        spawning = False
        pending_signal = None
        def stop(signum, _frame):
            nonlocal pending_signal
            if spawning:
                pending_signal = signum
                return
            raise KeyboardInterrupt(f"signal {signum}")
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        save()
        try:
            with (args.run_dir / "train.log").open("wb", buffering=0) as log:
                check_cancelled(args)
                # Deferring termination until Popen and its identity are recorded prevents an orphan GPU trainer.
                spawning = True
                try:
                    child = subprocess.Popen(command(args), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                             start_new_session=True, cwd=VLA.parent,
                                             env=dict(os.environ, PYTHONUNBUFFERED="1"))
                    known.update(group_members(child.pid))
                    require(known, "Cannot identify newly launched training process group")
                    state.update(status="running", monitor_pid=child.pid, owned_processes=list(known.values()))
                    save()
                finally:
                    spawning = False
                if pending_signal is not None:
                    raise KeyboardInterrupt(f"signal {pending_signal} during child startup")
                while child.poll() is None:
                    known.update(group_members(child.pid))
                    check_cancelled(args)
                    require(sources() == manifest["source_sha256"], "Training source changed during run")
                    current_identity = dataset_identity(args, full_hash=False)
                    current_identity["full_hash_verified"] = True
                    require(current_identity == identity, "Dataset artifact stat/manifest changed during training")
                    require(shutil.disk_usage(VLA).free >= 8 * 1024 ** 3, "Need 8 GiB free while training")
                    content = (args.run_dir / "train.log").read_text(errors="replace")
                    metrics = [line for line in content.splitlines() if re.search(r"\bstep:\S+.*\bloss:", line)]
                    if metrics:
                        losses = [float(re.search(r"\bloss:(\S+)", line).group(1)) for line in metrics]
                        require(all(math.isfinite(loss) for loss in losses), "Non-finite training loss")
                        state.update(last_completed_logged_step=len(metrics) * 100, last_loss=losses[-1], last_metric_line=metrics[-1])
                    state["checkpoints"] = sorted(p.name for p in (args.output / "checkpoints").glob("[0-9]*") if p.is_dir())
                    state["owned_processes"] = list(known.values())
                    save()
                    time.sleep(10)
                code = child.returncode
                # A failed VRAM monitor must not leave its training descendants alive.
                stop_owned_group(child, known)
                child = None
            (args.run_dir / "exit_code").write_text(f"{code}\n")
            require(code == 0, f"Training exited {code}; see {args.run_dir / 'train.log'}")
            validation = verify_training(args, manifest)
            write(args.run_dir / "validation.json", validation)
            state.update(status="complete", finished_at=now(), last_completed_logged_step=25000,
                         validation=str(args.run_dir / "validation.json"), last_checkpoint=validation["checkpoint"])
            save()
        except BaseException as exc:
            cleanup_error = None
            try:
                stop_owned_group(child, known)
            except BaseException as cleanup_exc:
                cleanup_error = repr(cleanup_exc)
            state.update(status="cancelled" if isinstance(exc, KeyboardInterrupt) or "cancelled by marker" in str(exc)
                         else "failed", error=repr(exc), cleanup_error=cleanup_error, finished_at=now())
            save()
            raise


if __name__ == "__main__":
    main()
