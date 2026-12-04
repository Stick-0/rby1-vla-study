#!/usr/bin/env python3
"""Train the original SmolVLA entry point using a read-only joint-delta dataset view.

Only dataset construction, processor verification, progress/cancellation and
checkpoint receipts are wrapped. The upstream policy forward/loss, optimizer,
scheduler and accelerator update stay unchanged. GPU execution requires explicit
invocation of this script; --cpu-check never builds a policy or initializes CUDA.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import time

from joint_delta_data import (ROOT, RUN, DATASET, PUBLIC_BASE, PUBLIC_SHA, BASELINE_CONFIG, MANIFEST_NAME,
                             STATS_NAME, RENAME, require, read, sha, write_json, validate_manifest,
                             configure_cache, cancelled, JointDeltaDataset, verify_processors,
                             verify_saved_processors)


def now(): return datetime.now().astimezone().isoformat()


def cpu_processors(stats):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.factory import make_pre_post_processors
    config = PreTrainedConfig.from_pretrained(PUBLIC_BASE, local_files_only=True)
    config.device = "cpu"
    config.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(16,))}
    pre, post = make_pre_post_processors(config, pretrained_path=str(PUBLIC_BASE),
        preprocessor_overrides={"device_processor": {"device": "cpu"},
            "rename_observations_processor": {"rename_map": RENAME},
            "normalizer_processor": {"stats": stats, "features": {**config.input_features, **config.output_features},
                                     "norm_map": config.normalization_mapping}},
        postprocessor_overrides={"unnormalizer_processor": {"stats": stats, "features": config.output_features,
                                                           "norm_map": config.normalization_mapping}})
    return config, pre, post


def cpu_check(run):
    import torch
    from torch.utils.data import DataLoader, Subset
    from joint_delta import delta_to_absolute
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.factory import make_dataset, resolve_delta_timestamps
    manifest, stats = validate_manifest(run)
    config, _, _ = cpu_processors(stats)  # Register policy config before decoding.
    factory_config = TrainPipelineConfig.from_pretrained(BASELINE_CONFIG.parent, local_files_only=True)
    factory_config.policy = config
    factory_config.dataset.root = str(DATASET)
    base = make_dataset(factory_config)
    timestamps = resolve_delta_timestamps(config, base.meta)
    require(timestamps["observation.state"] == [0.] and len(timestamps["action"]) == 50,
            "CPU check must exercise the real factory's current-observation time axis")
    dataset = JointDeltaDataset(base, stats)
    lengths = manifest["normalization_audit"]["episode_lengths"]
    indices = [0, lengths[0]-1, sum(lengths[:50]), sum(lengths[:301])-1]
    raw = next(iter(DataLoader(Subset(dataset, indices), batch_size=4, num_workers=0)))
    config, pre, post = cpu_processors(dataset.meta.stats)
    check = verify_processors(pre, post, stats)
    processed = pre(raw)
    require(tuple(processed["observation.state"].shape) == (4,1,16) and tuple(processed["action"].shape) == (4,50,16), "Processed dimensions changed")
    for name in base.meta.camera_keys:
        # The video decoder squeezes a single queried image, unlike state.
        require(timestamps[name] == [0.] and raw[name].ndim == 4 and tuple(raw[name].shape[:2]) == (4,3),
                "Unexpected factory RGB dimensions")
        for statistic in ("mean", "std"):
            require(torch.equal(torch.as_tensor(dataset.meta.stats[name][statistic]),
                                torch.as_tensor(base.meta.stats[name][statistic])), "Factory camera metadata changed")
    require("action_is_pad" in processed and "actions_id_pad" not in processed, "Original padding contract was changed")
    recovered_delta = post(processed["action"])
    reconstructed = delta_to_absolute(recovered_delta, raw["observation.state"][:, -1, :])
    original_items = [base[index] for index in indices]
    original_actions = torch.stack([item["action"] for item in original_items])
    for name in ["observation.state", *base.meta.camera_keys]:
        require(torch.equal(raw[name], torch.stack([item[name] for item in original_items])),
                f"Delta wrapper changed original observation: {name}")
    require(torch.allclose(reconstructed, original_actions, atol=2e-6, rtol=0), "Delta-normalizer-anchor roundtrip failed")
    require(torch.equal(raw["action"][:,:,14:], original_actions[:,:,14:]), "Absolute grippers changed")
    require(int(raw["action_is_pad"][1].sum()) == 49 and int(raw["action_is_pad"][3].sum()) == 49, "Episode-end clamp not exercised")
    with tempfile.TemporaryDirectory(prefix="joint-delta-processors-", dir=run) as temporary:
        folder = Path(temporary); pre.save_pretrained(folder); post.save_pretrained(folder)
        verify_saved_processors(folder, stats)
    report = {"status": "PASS", "checked_indices": indices, "dataset_episodes": 500, "dataset_frames": 188315,
              "dataset_construction": "original lerobot.datasets.factory.make_dataset",
              "delta_timestamps": timestamps,
              "raw_state_shape": list(raw["observation.state"].shape), "action_shape": [4,50,16],
              "camera_shapes": {name: list(raw[name].shape) for name in base.meta.camera_keys},
              "factory_camera_statistics_preserved": True, "episode_end_padding_checked": True,
              "absolute_action_roundtrip_max_error": float((reconstructed-original_actions).abs().max()),
              "processor_check": check, "source_dataset_written": False, "cuda_initialized": torch.cuda.is_initialized()}
    require(not report["cuda_initialized"], "CPU check unexpectedly initialized CUDA")
    write_json(run/"cpu_data_check.json", report)
    return report


def validate_training_config(cfg, args):
    original = read(BASELINE_CONFIG); actual = cfg.to_dict()
    for name in ("batch_size", "num_workers", "seed", "log_freq", "use_policy_training_preset", "rename_map", "optimizer", "scheduler"):
        require(actual[name] == original[name], f"Original training condition differs: {name}")
    require(cfg.steps == args.steps and cfg.save_freq == args.save_freq, "Training budget differs")
    require(Path(cfg.output_dir).resolve() == args.output, "Unexpected output directory")
    require(Path(cfg.dataset.root).resolve() == DATASET and cfg.dataset.episodes is None
            and cfg.dataset.repo_id == original["dataset"]["repo_id"], "Must train all original500 episodes")
    for name in ("image_transforms", "use_imagenet_stats", "video_backend", "streaming"):
        require(actual["dataset"][name] == original["dataset"][name], f"Dataset setting differs: {name}")
    for name in ("n_obs_steps", "chunk_size", "n_action_steps", "max_state_dim", "max_action_dim", "normalization_mapping",
                 "freeze_vision_encoder", "train_expert_only", "train_state_proj", "use_amp", "adapt_to_pi_aloha",
                 "use_delta_joint_actions_aloha", "num_steps", "resize_imgs_with_padding"):
        require(actual["policy"][name] == original["policy"][name], f"Base policy setting differs: {name}")
    require(cfg.env is None and not cfg.wandb.enable and not cfg.policy.push_to_hub and cfg.peft is None
            and not cfg.use_rabc and cfg.policy.device == "cuda", "Unexpected training/evaluation mode")
    require(cfg.resume == args.resume, "Resume setting differs")
    if not args.resume: require(Path(cfg.policy.pretrained_path).resolve() == PUBLIC_BASE, "Not the public base")
    return {"status": "PASS", "baseline_train_config_sha256": sha(BASELINE_CONFIG),
            "steps": cfg.steps, "save_freq": cfg.save_freq,
            "source_config": str(BASELINE_CONFIG), "differences": ["initial public base path pinned locally",
            "output path", "chunk-relative arm targets and action mean/std", "smoke budget only" if args.smoke else "none: original25k budget"],
            "loss": "unchanged upstream SmolVLA.forward"}


def validate_resume(args, manifest):
    require(args.config_path is not None, "--resume requires --config-path to pretrained_model/train_config.json")
    config_path = args.config_path.resolve(strict=True); model = config_path.parent
    args.config_path = config_path
    require(config_path.name == "train_config.json" and model.parent.parent.parent.resolve() == args.output,
            "Resume checkpoint must belong to this output")
    saved = read(model/MANIFEST_NAME)
    require(saved["preparation_manifest_sha256"] == sha(args.run/MANIFEST_NAME)
            and saved["training_mode"] == ("smoke" if args.smoke else "official"), "Resume representation/mode differs")
    require(saved["completed_steps"] < args.steps, "Checkpoint is already at final step")
    require(saved["initial_policy_sha256"] == PUBLIC_SHA and saved["stats_sha256"] == manifest["stats_sha256"], "Resume normalization/init mismatch")
    for name, expected in saved["processor_sha256"].items(): require(sha(model/name) == expected, "Resume processor changed")
    require(sha(model/"model.safetensors") == saved["model_sha256"] and sha(config_path) == saved["training_config_sha256"], "Resume checkpoint changed")
    for name, expected in saved["training_state_sha256"].items():
        require(sha(model.parent/"training_state"/name) == expected, f"Resume optimizer/RNG/scheduler state changed: {name}")
    return saved["completed_steps"]


def train(args):
    import torch
    from lerobot.scripts import lerobot_train as upstream
    manifest, stats = validate_manifest(args.run)
    initial_step = validate_resume(args, manifest) if args.resume else 0
    require(args.resume or not args.output.exists(), "Refuse to overwrite an existing training output")
    require(torch.cuda.is_available(), "CUDA is unavailable")
    torch.cuda.set_per_process_memory_fraction(min(1., args.max_vram_gb*1024**3/torch.cuda.get_device_properties(0).total_memory))
    originals = {name: getattr(upstream, name) for name in ("make_dataset", "make_pre_post_processors", "update_policy", "save_checkpoint")}
    started = time.monotonic(); progress = {"step": initial_step, "last_checkpoint": None}
    attempt = len(list(args.output.glob("attempt_*.json"))) if args.output.exists() else 0
    audit = {}

    def make_dataset(cfg):
        cancelled(args.run)
        audit.update(validate_training_config(cfg, args))
        base = originals["make_dataset"](cfg)
        require(len(base) == base.num_frames == 188315 and base.num_episodes == 500, "Wrong training dataset size")
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output/"training_config_audit.json", audit)
        write_json(args.output/f"attempt_{attempt:04d}.json", {"started_at": now(), "resume": args.resume,
                   "resume_from_step": initial_step, "source_manifest_sha256": sha(args.run/MANIFEST_NAME),
                   "resume_note": "Upstream restores optimizer/scheduler/RNG. DataLoader sampler cursor is not saved; resume is not bit-exact continuation."})
        return JointDeltaDataset(base, stats)

    def processors(*positional, **kwargs):
        pre, post = originals["make_pre_post_processors"](*positional, **kwargs)
        verify_processors(pre, post, stats)
        return pre, post

    def status(state, **extra):
        write_json(args.output/"training_status.json", {"status": state, "step": progress["step"],
            "steps": args.steps, "attempt": attempt, "updated_at": now(), "last_checkpoint": progress["last_checkpoint"],
            "training_mode": "smoke" if args.smoke else "official", **extra})

    def update(*positional, **kwargs):
        cancelled(args.run)
        metrics, details = originals["update_policy"](*positional, **kwargs)
        progress["step"] = metrics.steps+1
        require(math.isfinite(metrics.loss.val) and math.isfinite(metrics.grad_norm.val), "Nonfinite training update")
        if progress["step"] == initial_step+1 or progress["step"] % 100 == 0 or progress["step"] == args.steps:
            record = {"step": progress["step"], "attempt": attempt, "resume_from_step": initial_step,
                      "loss": metrics.loss.val, "gradient_norm": metrics.grad_norm.val, "learning_rate": metrics.lr.val,
                      "elapsed_seconds": time.monotonic()-started}
            with (args.output/"metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False)+"\n"); stream.flush()
            status("training", **record)
        cancelled(args.run)
        return metrics, details

    def save(*positional, **kwargs):
        require(not positional, "Unexpected positional upstream checkpoint call")
        directory = Path(kwargs["checkpoint_dir"])
        require(not directory.exists(), "Existing partial checkpoint must be inspected before retry")
        cancelled(args.run)
        originals["save_checkpoint"](**kwargs)
        model = directory/"pretrained_model"
        processor_sha = verify_saved_processors(model, stats)
        shutil.copyfile(args.run/STATS_NAME, model/STATS_NAME)
        completed = kwargs["step"]
        snapshot = {**manifest, "preparation_manifest_sha256": sha(args.run/MANIFEST_NAME),
                    "completed_steps": completed, "training_mode": "smoke" if args.smoke else "official",
                    "model_sha256": sha(model/"model.safetensors"), "processor_sha256": processor_sha,
                    "config_sha256": sha(model/"config.json"),
                    "training_config_sha256": sha(model/"train_config.json"),
                    "training_state_sha256": {p.name: sha(p) for p in sorted((directory/"training_state").iterdir()) if p.is_file()},
                    "training_config_audit": audit, "resume_sampler_exact": False,
                    "saved_at": now(), "resume_from_step": initial_step, "attempt": attempt}
        (model/"REQUIRES_JOINT_DELTA_EVALUATOR").write_text("Use checkpoint joint_delta_manifest.json and chunk-start anchor reconstruction.\n")
        write_json(model/MANIFEST_NAME, snapshot)  # Last: absent manifest means checkpoint is incomplete.
        progress["last_checkpoint"] = str(directory)
        status("training", checkpoint_completed_steps=completed)

    upstream.make_dataset = make_dataset; upstream.make_pre_post_processors = processors
    upstream.update_policy = update; upstream.save_checkpoint = save
    if args.resume:
        argv = ["lerobot-train", "--resume=true", f"--config_path={args.config_path}"]
    else:
        argv = ["lerobot-train", f"--policy.path={PUBLIC_BASE}", "--policy.device=cuda", "--policy.push_to_hub=false",
                "--policy.scheduler_decay_steps=25000", "--dataset.repo_id=local/RBY1-T1-T10-Oracle",
                f"--dataset.root={DATASET}", "--rename_map="+json.dumps(RENAME), "--batch_size=16",
                f"--steps={args.steps}", f"--save_freq={args.save_freq}", "--log_freq=100", "--num_workers=4",
                "--seed=1000", "--wandb.enable=false", f"--output_dir={args.output}"]
    old_argv = sys.argv; sys.argv = argv
    old_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    def interrupted(signum, frame): raise KeyboardInterrupt(f"Training interrupted by signal {signum}")
    for sig in old_handlers: signal.signal(sig, interrupted)
    try:
        upstream.main()
        require(progress["step"] == args.steps and progress["last_checkpoint"] is not None, "Final checkpoint was not completed")
        status("complete", finished_at=now(), elapsed_seconds=time.monotonic()-started,
               max_torch_reserved_gib=torch.cuda.max_memory_reserved()/1024**3)
    except BaseException as error:
        if args.output.exists(): status("interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=repr(error))
        raise
    finally:
        for name, original in originals.items(): setattr(upstream, name, original)
        for sig, handler in old_handlers.items(): signal.signal(sig, handler)
        sys.argv = old_argv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN); parser.add_argument("--output", type=Path)
    parser.add_argument("--cpu-check", action="store_true"); parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", type=int, default=25000); parser.add_argument("--save-freq", type=int, default=5000)
    parser.add_argument("--max-vram-gb", type=float, default=14.)
    parser.add_argument("--resume", action="store_true"); parser.add_argument("--config-path", type=Path)
    args = parser.parse_args(); args.run = args.run.expanduser().resolve()
    args.output = (args.output or args.run/"train").expanduser().resolve()
    require(args.output.is_relative_to(args.run) and args.output != args.run, "Output must be a child of this run")
    require(0 < args.max_vram_gb <= 16, "Invalid GPU memory cap")
    require((args.smoke and 1 <= args.steps <= 10 and 1 <= args.save_freq <= args.steps and args.output.name.startswith("preflight"))
            or (not args.smoke and args.steps == 25000 and args.save_freq == 5000), "Only original25k or explicit short preflight budgets are allowed")
    configure_cache(args.run); cancelled(args.run)
    if args.cpu_check:
        print(json.dumps(cpu_check(args.run), ensure_ascii=False)); return
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run/"joint_delta_training.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)


if __name__ == "__main__": main()
