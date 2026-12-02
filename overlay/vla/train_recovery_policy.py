#!/usr/bin/env python3
"""Fresh baseline-equivalent training on the validated recovery dataset."""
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
DATASET = VLA / "datasets/vla_lab_recovery_20261127/merged/RBY1-T1-T10-Recovery"
OUTPUT = VLA / "runs/smolvla_recovery_t1_t10_20261127"
RUN = VLA / "runs/train_smolvla_recovery_20261127"
POSTPROCESS = VLA / "runs/postprocess_recovery_20261127"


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
    paths = [PROJECT / "vla_lab/train_smolvla.sh", PROJECT / "vla_lab/scripts/train_smolvla.py",
             PROJECT / "vla_lab/scripts/vram_monitor.py", PROJECT / "run_python.sh", VLA / "activate.sh"]
    root = VLA.parent / "lerobot/src/lerobot"
    paths += sorted((root / "policies/smolvla").glob("*.py"))
    paths += [root / p for p in ("scripts/lerobot_train.py", "datasets/lerobot_dataset.py",
                                "datasets/factory.py", "policies/factory.py", "configs/train.py")]
    return {str(path): sha(path) for path in paths}


def training_arguments(dataset, output):
    return [f"--dataset.repo_id=local/RBY1-T1-T10-Recovery", f"--output_dir={output}",
            "--policy.chunk_size=50", "--policy.n_action_steps=50"]


def command(args):
    return ["/bin/bash", "--noprofile", "--norc", "-c",
            'source "$1" && export VLA_DATASET_ROOT="$2" && shift 2 && exec "$RBY1_PYTHON" '
            'vla_lab/scripts/vram_monitor.py --out "$1" -- ./vla_lab/train_smolvla.sh "${@:2}"',
            "recovery-train", str(VLA / "activate.sh"), str(args.dataset), str(args.run_dir / "vram.csv"),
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
    require(config["dataset"]["repo_id"] == "local/RBY1-T1-T10-Recovery", "Training dataset repo id differs")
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
    with tempfile.TemporaryDirectory(prefix="recovery-train-config-") as temp:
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
    require(state.get("incomplete_archives_excluded") is True and state.get("baseline_preserved") is True,
            "Need recovery-specific validation with incomplete archives excluded")
    raw = read(args.postprocess_run / "raw_validation.json")
    require(raw["status"] == "PASS" and raw["episodes"] == 500 and raw["seeds_per_task"] == [1000, 1049],
            "Recovery raw validation/seed range missing")
    require(set(raw["tasks"]) == {f"T{i}" for i in range(1, 11)} and
            all(t["episodes"] == 50 for t in raw["tasks"].values()), "Recovery tasks are not balanced 50 each")
    require(info["total_episodes"] == report["episodes"] == 500 and info["total_tasks"] == report["tasks"] == 10,
            "Need all 500 episodes and 10 tasks before training")
    require(info["total_frames"] == report["frames"] and info["fps"] == 15, "Dataset frame/fps mismatch")
    require(info["features"]["action"]["shape"] == info["features"]["observation.state"]["shape"] == [16],
            "Expected 16D actions and states")
    return info


def verify_training(args, manifest):
    require(sources() == manifest["source_sha256"], "Training source changed during run")
    require(sha(args.dataset / "meta/info.json") == manifest["dataset_info_sha256"], "Dataset metadata changed during training")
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
    return {"status": "PASS", "step": 25000, "checkpoint": str(last.resolve()),
            "model_sha256": sha(last / "pretrained_model/model.safetensors"), "final_logged_loss": losses[-1],
            "peak_total_mib": peak, "configuration": cfg_check, "source_unchanged": True,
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
    p.add_argument("--plan", action="store_true")
    p.add_argument("--check-config", action="store_true")
    args = p.parse_args()
    for name in ("run_dir", "dataset", "output", "postprocess_run"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.plan or args.check_config:
        result = {"command": command(args), "dataset_exists": (args.dataset / "meta/info.json").exists(),
                  "fresh_base_policy": "lerobot/smolvla_base", "steps": 25000, "chunk_size": 50,
                  "n_action_steps": 50, "training_started": False, "source_sha256": sources()}
        if args.check_config:
            result["configuration_check"] = config_check(args)
        print(json.dumps(result, indent=2))
        return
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
        manifest = {"created_at": now(), "dataset": str(args.dataset), "dataset_episodes": 500,
                    "dataset_frames": info["total_frames"], "base_policy": "lerobot/smolvla_base",
                    "steps": 25000, "batch_size": 16, "seed": 1000, "save_freq": 5000,
                    "scheduler_decay_steps": 25000, "pytorch_memory_cap_gib": 7.0,
                    "chunk_size": 50, "n_action_steps": 50, "physical_output_directory": str(args.output),
                    "output_directory": str(args.output), "log": str(args.run_dir / "train.log"),
                    "source_sha256": sources(), "configuration_preflight": cfg_check,
                    "comparison": "Fresh base-policy training; baseline settings held fixed; recovery-only 500 episodes",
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
        def stop(signum, _frame):
            raise KeyboardInterrupt(f"signal {signum}")
        signal.signal(signal.SIGTERM, stop)
        save()
        try:
            with (args.run_dir / "train.log").open("wb", buffering=0) as log:
                child = subprocess.Popen(command(args), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True, cwd=VLA.parent, env=dict(os.environ, PYTHONUNBUFFERED="1"))
                state.update(status="running", monitor_pid=child.pid)
                while child.poll() is None:
                    content = (args.run_dir / "train.log").read_text(errors="replace")
                    metrics = [line for line in content.splitlines() if re.search(r"\bstep:\S+.*\bloss:", line)]
                    if metrics:
                        losses = [float(re.search(r"\bloss:(\S+)", line).group(1)) for line in metrics]
                        require(all(math.isfinite(loss) for loss in losses), "Non-finite training loss")
                        state.update(last_completed_logged_step=len(metrics) * 100, last_loss=losses[-1], last_metric_line=metrics[-1])
                    state["checkpoints"] = sorted(p.name for p in (args.output / "checkpoints").glob("[0-9]*") if p.is_dir())
                    save()
                    time.sleep(10)
                code = child.returncode
                child = None
            (args.run_dir / "exit_code").write_text(f"{code}\n")
            require(code == 0, f"Training exited {code}; see {args.run_dir / 'train.log'}")
            validation = verify_training(args, manifest)
            write(args.run_dir / "validation.json", validation)
            state.update(status="complete", finished_at=now(), last_completed_logged_step=25000,
                         validation=str(args.run_dir / "validation.json"), last_checkpoint=validation["checkpoint"])
            save()
        except BaseException as exc:
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            state.update(status="failed", error=repr(exc), finished_at=now())
            save()
            raise


if __name__ == "__main__":
    main()
