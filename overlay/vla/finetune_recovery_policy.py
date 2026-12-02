#!/usr/bin/env python3
"""Fine-tune the original 25k policy on selected recovery suffixes only.

Planning and CPU checks never construct a policy or enter the training loop.
Training requires --train and preserves the original checkpoint processors.
The existing trainer and original artifacts are never edited.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

VLA = Path(__file__).resolve().parent
BASELINE = VLA / "runs/smolvla_t1_t10/checkpoints/025000/pretrained_model"
RUN = VLA / "runs/finetune_recovery_only_20261130"
OUTPUT = VLA / "runs/smolvla_recovery_only_finetune_20261130"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def timestamp():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def canonical(value):
    return json.loads(json.dumps(value))


def training_arguments(selection, output, device="cuda"):
    baseline = read(BASELINE / "train_config.json")
    return [f"--policy.path={BASELINE}", f"--policy.device={device}",
            "--policy.push_to_hub=false", "--policy.chunk_size=50", "--policy.n_action_steps=50",
            "--policy.optimizer_lr=0.00001", "--policy.scheduler_warmup_steps=200",
            "--policy.scheduler_decay_steps=5000", "--policy.scheduler_decay_lr=0.000001",
            f"--dataset.repo_id={selection['dataset']['repo_id']}",
            f"--dataset.root={selection['dataset']['root']}",
            "--dataset.episodes=" + json.dumps(selection["episode_indices"]),
            "--rename_map=" + json.dumps(baseline["rename_map"]),
            f"--output_dir={output}", "--batch_size=16", "--steps=5000", "--save_freq=1000",
            "--log_freq=100", "--num_workers=4", "--seed=1000", "--wandb.enable=false",
            "--eval_freq=0", "--resume=false"]


def parse_training_config(argv):
    from lerobot.configs import parser
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # noqa: F401

    @parser.wrap()
    def inspect(cfg: TrainPipelineConfig):
        cfg.validate()
        return cfg

    previous = sys.argv
    try:
        sys.argv = [str(Path(__file__).resolve()), *argv]
        return inspect()
    finally:
        sys.argv = previous


def assert_training_config(config, selection, output, device=None):
    """Accept a parsed config or saved train_config dictionary; fail closed."""
    cfg = config.to_dict() if hasattr(config, "to_dict") else config
    require(cfg["resume"] is False, "Fine-tuning must start a new optimizer, not resume")
    require(cfg["steps"] == 5000 and cfg["save_freq"] == 1000, "Unexpected additional step/checkpoint count")
    require(cfg["batch_size"] == 16 and cfg["seed"] == 1000 and cfg["num_workers"] == 4,
            "Unexpected training batch/seed/workers")
    require(cfg["eval_freq"] == 0 and not cfg["wandb"]["enable"], "Unexpected evaluation or remote logging")
    require(Path(cfg["output_dir"]).resolve() == Path(output).resolve(), "Wrong output directory")
    require(Path(cfg["dataset"]["root"]).resolve() == Path(selection["dataset"]["root"]).resolve(),
            "Wrong dataset root")
    require(cfg["dataset"]["repo_id"] == selection["dataset"]["repo_id"] and
            cfg["dataset"]["episodes"] == selection["episode_indices"], "Wrong recovery episode selection")
    policy = cfg["policy"]
    require(Path(policy["pretrained_path"]).resolve() == BASELINE.resolve(), "Must initialize from original 25k model")
    require(policy["chunk_size"] == policy["n_action_steps"] == 50, "Action chunk must remain 50")
    if device is not None:
        require(policy["device"] == device, "Wrong training device")
    require(cfg["optimizer"]["type"] == "adamw" and cfg["optimizer"]["lr"] == 1e-5,
            "Expected fresh AdamW with learning rate 1e-5")
    require(cfg["scheduler"] == {"type": "cosine_decay_with_warmup", "num_warmup_steps": 200,
            "num_decay_steps": 5000, "peak_lr": 1e-5, "decay_lr": 1e-6}, "Unexpected learning rate schedule")
    original = read(BASELINE / "train_config.json")
    permitted = {"device", "pretrained_path", "optimizer_lr", "scheduler_warmup_steps",
                 "scheduler_decay_steps", "scheduler_decay_lr"}
    require({k: v for k, v in policy.items() if k not in permitted} ==
            {k: v for k, v in original["policy"].items() if k not in permitted},
            "Policy architecture or frozen-parameter settings differ from original")
    require(cfg["rename_map"] == original["rename_map"], "Camera rename mapping changed")
    return {"status": "PASS", "steps": 5000, "base_step": 25000,
            "selected_episodes": 250, "fresh_optimizer": True,
            "learning_rate": 1e-5, "warmup_steps": 200, "decay_lr": 1e-6,
            "chunk_size": 50, "n_action_steps": 50}


def verify_processors(preprocessor, postprocessor, baseline=BASELINE):
    """Verify every processor configuration and saved tensor, allowing device placement."""
    import torch
    from safetensors.torch import load_file
    counts = {}
    for label, pipeline in [("policy_preprocessor", preprocessor), ("policy_postprocessor", postprocessor)]:
        expected = read(Path(baseline) / f"{label}.json")
        require(len(pipeline.steps) == len(expected["steps"]), f"{label}: processor count changed")
        count = 0
        for index, (step, entry) in enumerate(zip(pipeline.steps, expected["steps"])):
            actual_config = canonical(step.get_config())
            expected_config = canonical(entry["config"])
            if entry["registry_name"] == "device_processor":
                actual_config.pop("device", None)
                expected_config.pop("device", None)
            require(actual_config == expected_config, f"{label} step {index}: configuration changed")
            actual = step.state_dict()
            expected_state = load_file(str(Path(baseline) / entry["state_file"])) if entry.get("state_file") else {}
            require(set(actual) == set(expected_state), f"{label} step {index}: state keys changed")
            for name, tensor in expected_state.items():
                require(torch.equal(actual[name].detach().cpu(), tensor), f"{label}: normalization changed: {name}")
                count += 1
        counts[label] = count
    return {"status": "PASS", "normalization_matches_original_checkpoint": True, "tensor_counts": counts}


def verify_checkpoint_processors(checkpoint, baseline=BASELINE):
    """CPU-only direct check for root supervisor final validation; no tokenizer/model load."""
    import torch
    from safetensors.torch import load_file
    for label in ("policy_preprocessor", "policy_postprocessor"):
        actual = read(Path(checkpoint) / f"{label}.json")
        expected = read(Path(baseline) / f"{label}.json")
        require(actual == expected, f"Saved {label} config differs from original")
        for step in expected["steps"]:
            if not step.get("state_file"):
                continue
            name = step["state_file"]
            left, right = load_file(str(Path(checkpoint) / name)), load_file(str(Path(baseline) / name))
            require(set(left) == set(right) and all(torch.equal(left[k], right[k]) for k in right),
                    f"Saved {label} statistics differ from original")
    return {"status": "PASS", "normalization_matches_original_checkpoint": True}


def preserved_processors(factory, policy_cfg, pretrained_path=None, **kwargs):
    require(Path(pretrained_path).resolve() == BASELINE.resolve(), "Unexpected processor source")
    # The stock trainer deliberately supplies new dataset statistics. Ignore those
    # overrides here: the pretrained policy's coordinate system must stay fixed.
    pre, post = factory(policy_cfg=policy_cfg, pretrained_path=str(BASELINE),
                        preprocessor_overrides={"device_processor": {"device": policy_cfg.device}})
    verify_processors(pre, post)
    return pre, post


def verify_policy_weights(policy, baseline=BASELINE):
    import torch
    from safetensors import safe_open
    actual = policy.state_dict()
    with safe_open(str(Path(baseline) / "model.safetensors"), framework="pt", device="cpu") as expected:
        keys = set(expected.keys())
        require(keys <= set(actual), "Original model tensors missing from loaded policy")
        for key in sorted(keys):
            value = actual[key].detach().cpu()
            require(torch.equal(value, expected.get_tensor(key)), f"Pretrained tensor differs before training: {key}")
        # safetensors omits shared aliases; every additional key must share storage
        # with a tensor that was checked, never an uninitialized extra parameter.
        pointers = {(actual[k].untyped_storage().data_ptr(), actual[k].storage_offset(), tuple(actual[k].shape)) for k in keys}
        for key in set(actual) - keys:
            value = actual[key]
            require((value.untyped_storage().data_ptr(), value.storage_offset(), tuple(value.shape)) in pointers,
                    f"Unexpected unmatched policy tensor: {key}")
    return {"status": "PASS", "pretrained_weights_match_original": True, "checked_tensors": len(keys),
            "model_sha256": sha(Path(baseline) / "model.safetensors")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-json", type=Path, default=RUN / "selection.json")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--receipt", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--cpu-check", action="store_true")
    mode.add_argument("--train", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.path.insert(0, str(VLA))
    from prepare_recovery_finetune import verify_selection
    selection_check = verify_selection(args.selection_json, full_hash=True)
    selection = read(args.selection_json)
    require(len(selection["episode_indices"]) == len(set(selection["episode_indices"])) == 250,
            "Exactly 250 unique recovery episodes are required")
    require(Path(selection["baseline"]["policy_path"]).resolve() == BASELINE.resolve(), "Selection baseline differs")
    device = "cuda" if args.train else "cpu"
    argv = training_arguments(selection, args.output.resolve(), device)
    cfg = parse_training_config(argv)
    config_check = assert_training_config(cfg, selection, args.output, device)
    from lerobot.policies.factory import make_pre_post_processors
    pre, post = preserved_processors(make_pre_post_processors, cfg.policy, BASELINE,
                                    dataset_stats={"deliberately_ignored": True},
                                    preprocessor_overrides={"normalizer_processor": {"stats": {"wrong": 123}}},
                                    postprocessor_overrides={"unnormalizer_processor": {"stats": {"wrong": 123}}})
    processor_check = verify_processors(pre, post)
    del pre, post
    report = {"status": "PASS", "checked_at": timestamp(), "mode": "train" if args.train else "CPU_CHECK",
              "selection_json": str(args.selection_json.resolve()), "selection_sha256": sha(args.selection_json),
              "selection_check": selection_check, "baseline_policy": str(BASELINE), "configuration": cfg.to_dict(),
              "configuration_check": config_check, "processor_check": processor_check,
              "training_arguments": training_arguments(selection, args.output.resolve()), "vram_cap_gib": 7.0,
              "policy_weight_check": "Performed on all model tensors before the first optimizer step during --train"}
    if args.receipt:
        write(args.receipt, report)
    if not args.train:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    args.run_dir.mkdir(parents=True, exist_ok=True)
    write(args.run_dir / "training_entrypoint.json", report)
    import torch
    require(torch.cuda.is_available(), "CUDA is required for the authorized training run")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 7.0 * 1024**3 / total), 0)
    print("VRAM cap: 7.0 GiB; original policy weights and normalizers; recovery-only dataset", flush=True)
    from lerobot.scripts import lerobot_train as trainer
    original_factory = trainer.make_pre_post_processors
    original_policy = trainer.make_policy
    original_dataset = trainer.make_dataset
    original_optimizer = trainer.make_optimizer_and_scheduler

    def make_processors(**kwargs):
        processors = preserved_processors(original_factory, **kwargs)
        write(args.run_dir / "loaded_processor_validation.json", verify_processors(*processors))
        return processors

    def make_policy(**kwargs):
        require(Path(kwargs["cfg"].pretrained_path).resolve() == BASELINE.resolve(), "Policy source changed")
        policy = original_policy(**kwargs)
        write(args.run_dir / "loaded_weight_validation.json", verify_policy_weights(policy))
        return policy

    def make_dataset(config):
        assert_training_config(config, selection, args.output, "cuda")
        dataset = original_dataset(config)
        require(list(dataset.episodes) == selection["episode_indices"], "Loaded episode indices differ")
        require(dataset.num_episodes == 250 and dataset.num_frames == selection["selected_frames"],
                "Loaded recovery episode/frame count differs")
        write(args.run_dir / "loaded_dataset_validation.json", {"status": "PASS", "episodes": dataset.num_episodes,
              "frames": dataset.num_frames, "episode_indices": list(dataset.episodes)})
        return dataset

    def make_optimizer(config, policy):
        optimizer, scheduler = original_optimizer(config, policy)
        require(not optimizer.state and config.resume is False, "Optimizer was not newly initialized")
        write(args.run_dir / "optimizer_validation.json", {"status": "PASS", "fresh_optimizer": True,
              "optimizer": config.to_dict()["optimizer"], "scheduler": config.to_dict()["scheduler"]})
        return optimizer, scheduler

    trainer.make_pre_post_processors = make_processors
    trainer.make_policy = make_policy
    trainer.make_dataset = make_dataset
    trainer.make_optimizer_and_scheduler = make_optimizer
    # cfg is passed directly; keep argv so the trainer's second validation uses
    # the exact same pretrained path and policy overrides as the checked config.
    sys.argv = ["lerobot-train", *argv]
    try:
        trainer.train(cfg)
        print("FINETUNE_TRAINER_RETURNED_SUCCESSFULLY", flush=True)
    finally:
        print(f"PEAK torch reserved {torch.cuda.max_memory_reserved() / 1024**3:.2f} GiB, "
              f"allocated {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
