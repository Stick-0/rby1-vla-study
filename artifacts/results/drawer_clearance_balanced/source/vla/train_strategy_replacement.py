#!/usr/bin/env python3
"""Baseline-equivalent absolute-action training on the four-task replacement view.

Original LeRobot forward/loss, dataset, optimizer, scheduler and action50 remain
unchanged. New checkpoint writes are verified before retiring this run's older
completed checkpoints. The latest weights/optimizer/RNG checkpoint is retained.
"""
from __future__ import annotations
import argparse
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

from prepare_strategy_replacement import (ROOT, RUN, BASELINE, PUBLIC_BASE, PUBLIC_SHA, BASE_REVISION,
    DATASET_REL, REPO_ID, MODEL_MANIFEST, RENAME, read, write, require, sha, now,
    cancelled, configure_cache, check_manifest)


def processor_checks(pre, post, stats):
    import torch
    for pipeline, kind in ((pre, "NormalizerProcessorStep"), (post, "UnnormalizerProcessorStep")):
        selected = [step for step in pipeline.steps if type(step).__name__ == kind]
        require(len(selected) == 1, "Missing standard normalizer")
        for key in (("observation.state", "action") if kind == "NormalizerProcessorStep" else ("action",)):
            for statistic in ("mean", "std"):
                actual = selected[0]._tensor_stats[key][statistic].detach().cpu()
                require(torch.equal(actual, torch.tensor(stats[key][statistic], dtype=torch.float32)), "Normalizer statistics mismatch")


def saved_processors(model, stats):
    import torch
    from safetensors.torch import load_file
    hashes = {}
    for stem, registry in (("policy_preprocessor", "normalizer_processor"), ("policy_postprocessor", "unnormalizer_processor")):
        config = model / f"{stem}.json"; hashes[config.name] = sha(config)
        steps = read(config)["steps"]
        normalizers = [s for s in steps if s["registry_name"] == registry]
        require(len(normalizers) == 1 and normalizers[0]["config"]["norm_map"]["ACTION"] == "MEAN_STD", "Wrong saved normalization")
        for step in steps:
            if step.get("state_file"):
                require(Path(step["state_file"]).name == step["state_file"], "Unsafe processor state path")
                hashes[step["state_file"]] = sha(model / step["state_file"])
        tensors = load_file(str(model / normalizers[0]["state_file"]), device="cpu")
        for key in (("observation.state", "action") if stem == "policy_preprocessor" else ("action",)):
            for statistic in ("mean", "std"):
                require(torch.equal(tensors[f"{key}.{statistic}"], torch.tensor(stats[key][statistic], dtype=torch.float32)), "Saved normalization differs")
    return hashes


def cpu_check(run):
    import torch
    from torch.utils.data import DataLoader, Subset
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.configs.types import PolicyFeature, FeatureType
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.datasets.factory import make_dataset
    manifest = check_manifest(run); dataset_root = run / DATASET_REL
    config = PreTrainedConfig.from_pretrained(PUBLIC_BASE, local_files_only=True); config.device = "cpu"
    config.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(16,))}
    train_config = TrainPipelineConfig.from_pretrained(BASELINE, local_files_only=True)
    train_config.policy = config; train_config.dataset.root = str(dataset_root); train_config.dataset.repo_id = REPO_ID
    dataset = make_dataset(train_config)
    # Sample each task boundary and all replacement sources through the real factory.
    selected = []
    offset = 0
    for row in manifest["provenance"]:
        if row["episode_index"] % 50 in (0, 49): selected.append(offset if row["episode_index"] % 50 == 0 else offset + row["frames"] - 1)
        offset += row["frames"]
    pre, post = make_pre_post_processors(config, pretrained_path=str(PUBLIC_BASE),
        preprocessor_overrides={"device_processor": {"device": "cpu"}, "rename_observations_processor": {"rename_map": RENAME},
            "normalizer_processor": {"stats": dataset.meta.stats, "features": {**config.input_features, **config.output_features}, "norm_map": config.normalization_mapping}},
        postprocessor_overrides={"unnormalizer_processor": {"stats": dataset.meta.stats, "features": config.output_features, "norm_map": config.normalization_mapping}})
    stats = read(dataset_root / "meta/stats.json"); processor_checks(pre, post, stats)
    maximum = 0.
    for raw in DataLoader(Subset(dataset, selected), batch_size=2, num_workers=0):
        original_action = raw["action"].clone(); original_state = raw["observation.state"].clone()
        processed = pre(raw); restored = post(processed["action"])
        require(tuple(processed["observation.state"].shape[1:]) == (1, 16)
                and tuple(processed["action"].shape[1:]) == (50, 16), "Actual factory input dimensions differ")
        require("action_is_pad" in processed and "actions_id_pad" not in processed, "Original loss/padding contract altered")
        require(torch.allclose(restored, original_action, atol=2e-6, rtol=0), "Absolute action processor roundtrip differs")
        require(torch.equal(raw["observation.state"], original_state) and torch.equal(raw["action"], original_action), "Raw observations/actions mutated")
        maximum = max(maximum, float((restored - original_action).abs().max()))
    with tempfile.TemporaryDirectory(prefix="strategy-processors-", dir=run) as name:
        pre.save_pretrained(name); post.save_pretrained(name); saved_processors(Path(name), stats)
    require(not torch.cuda.is_initialized(), "CPU test initialized CUDA")
    receipt = dict(status="PASS", frames=manifest["frames"], episodes=500, original_episodes=300, replacement_episodes=200,
                   factory="unmodified make_dataset", checked_indices=selected, normalized_action_roundtrip_max_error=maximum,
                   action_representation="absolute_joint_targets_v1", cuda_initialized=False)
    write(run / "cpu_dataset_check.json", receipt); return receipt


def config_check(cfg, args):
    baseline = read(BASELINE / "train_config.json"); actual = cfg.to_dict()
    for name in ("batch_size", "num_workers", "seed", "log_freq", "eval_freq", "use_policy_training_preset", "rename_map", "optimizer", "scheduler"):
        require(actual[name] == baseline[name], f"Baseline condition changed: {name}")
    for name in ("image_transforms", "use_imagenet_stats", "video_backend", "streaming", "episodes"):
        require(actual["dataset"][name] == baseline["dataset"][name], f"Dataset option changed: {name}")
    for name in ("n_obs_steps", "chunk_size", "n_action_steps", "max_state_dim", "max_action_dim", "normalization_mapping",
                 "freeze_vision_encoder", "train_expert_only", "train_state_proj", "use_amp", "adapt_to_pi_aloha",
                 "use_delta_joint_actions_aloha", "num_steps", "resize_imgs_with_padding"):
        require(actual["policy"][name] == baseline["policy"][name], f"Policy option changed: {name}")
    require(Path(cfg.dataset.root).resolve() == args.run / DATASET_REL and cfg.dataset.repo_id == REPO_ID
            and Path(cfg.output_dir).resolve() == args.output and cfg.steps == args.steps and cfg.save_freq == args.save_freq,
            "Training paths/budget mismatch")
    require(cfg.env is None and not cfg.wandb.enable and not cfg.policy.push_to_hub and cfg.peft is None
            and not cfg.use_rabc and cfg.policy.device == "cuda" and cfg.resume == args.resume, "Unexpected training mode")
    if not args.resume: require(Path(cfg.policy.pretrained_path).resolve() == PUBLIC_BASE, "Must initialize from public base")
    return dict(status="PASS", baseline_train_config_sha256=sha(BASELINE / "train_config.json"),
                changes=["replace four task demonstrations", "new dataset normalization", "output paths", "keep latest checkpoint only"],
                action_representation="absolute_joint_targets_v1", original_forward_loss_unchanged=True,
                chunk_size=50, n_action_steps=50, training_steps=args.steps, training_seed=1000, batch_size=16)


def verify_checkpoint(model, run, stats, mode):
    manifest = read(model / MODEL_MANIFEST)
    require(manifest["run_root"] == str(run) and manifest["training_mode"] == mode
            and manifest["dataset_manifest_sha256"] == sha(run / "dataset_manifest.json")
            and manifest["initial_policy_sha256"] == PUBLIC_SHA
            and manifest["action_representation"] == "absolute_joint_targets_v1", "Wrong checkpoint ownership/definition")
    for name, field in (("model.safetensors", "model_sha256"), ("config.json", "config_sha256"), ("train_config.json", "training_config_sha256")):
        require(sha(model / name) == manifest[field], f"Checkpoint changed: {name}")
    require(saved_processors(model, stats) == manifest["processor_sha256"], "Checkpoint processors changed")
    for name, expected in manifest["training_state_sha256"].items():
        require(sha(model.parent / "training_state" / name) == expected, "Checkpoint optimizer/RNG changed")
    return manifest


def retire_older_checkpoints(output, latest, run, stats, mode):
    """Only retire previously verified checkpoints owned by this new output."""
    require(latest.parent.resolve() == (output / "checkpoints").resolve() and not latest.is_symlink(), "Unsafe latest checkpoint")
    newest = verify_checkpoint(latest / "pretrained_model", run, stats, mode)
    require((output / "checkpoints/last").resolve() == latest.resolve(), "Last checkpoint pointer not durable")
    ledger_path = output / "checkpoint_retention.json"
    ledger = read(ledger_path) if ledger_path.exists() else {"policy": "retain latest complete checkpoint only", "retired": []}
    for old in sorted((output / "checkpoints").iterdir()):
        if old == latest or old.name == "last": continue
        require(old.is_dir() and not old.is_symlink() and old.name.isdigit(), "Unrecognized checkpoint preserved for inspection")
        previous = verify_checkpoint(old / "pretrained_model", run, stats, mode)
        require(previous["completed_steps"] < newest["completed_steps"], "Do not retire a newer checkpoint")
        cancelled(run)
        record = dict(path=str(old), completed_steps=previous["completed_steps"], model_sha256=previous["model_sha256"],
                      checkpoint_manifest_sha256=sha(old / "pretrained_model" / MODEL_MANIFEST), replacement=str(latest), status="retiring")
        ledger["pending"] = record; write(ledger_path, ledger)
        shutil.rmtree(old)
        record["status"] = "retired"; ledger["retired"].append(record); ledger.pop("pending", None); write(ledger_path, ledger)


def train(args):
    import torch
    from lerobot.scripts import lerobot_train as upstream
    dataset_manifest = check_manifest(args.run); stats = read(args.run / DATASET_REL / "meta/stats.json")
    require(sha(PUBLIC_BASE / "model.safetensors") == PUBLIC_SHA, "Pinned public model changed")
    mode = "smoke" if args.smoke else "official"; initial_step = 0
    if args.resume:
        require(args.config_path is not None, "Resume requires --config-path")
        args.config_path = args.config_path.resolve(strict=True); model = args.config_path.parent
        require(args.config_path.name == "train_config.json" and model.parent.parent.parent.resolve() == args.output,
                "Resume checkpoint belongs to another output")
        checkpoint = verify_checkpoint(model, args.run, stats, mode); initial_step = checkpoint["completed_steps"]
        require(initial_step < args.steps, "Resume checkpoint already reached final step")
    else: require(not args.output.exists(), "Output exists; explicit checkpoint resume required")
    require(torch.cuda.is_available(), "CUDA unavailable")
    torch.cuda.set_per_process_memory_fraction(min(1., args.max_vram_gb * 1024**3 / torch.cuda.get_device_properties(0).total_memory))
    names = ("make_dataset", "make_pre_post_processors", "update_policy", "save_checkpoint", "update_last_checkpoint")
    originals = {name: getattr(upstream, name) for name in names}
    progress = {"step": initial_step, "last_checkpoint": None}; started = time.monotonic(); audit = {}
    attempt = len(list(args.output.glob("attempt_*.json"))) if args.output.exists() else 0

    def status(state, **extra):
        write(args.output / "training_status.json", dict(status=state, **progress, steps=args.steps, attempt=attempt,
            training_mode=mode, updated_at=now(), **extra))

    def dataset(cfg):
        cancelled(args.run); audit.update(config_check(cfg, args))
        result = originals["make_dataset"](cfg)
        require(len(result) == result.num_frames == dataset_manifest["frames"] and result.num_episodes == 500, "Wrong training dataset")
        args.output.mkdir(parents=True, exist_ok=True)
        write(args.output / "training_config_audit.json", audit)
        write(args.output / f"attempt_{attempt:04d}.json", dict(started_at=now(), resume=args.resume, resume_from_step=initial_step,
            dataset_manifest_sha256=sha(args.run / "dataset_manifest.json"), resume_sampler_exact=False,
            resume_note="Upstream restores optimizer/scheduler/RNG; DataLoader sampler cursor is not saved."))
        return result

    def processors(*positional, **kwargs):
        pre, post = originals["make_pre_post_processors"](*positional, **kwargs)
        processor_checks(pre, post, stats); return pre, post

    def update(*positional, **kwargs):
        cancelled(args.run); metrics, details = originals["update_policy"](*positional, **kwargs)
        progress["step"] = metrics.steps + 1
        require(math.isfinite(metrics.loss.val) and math.isfinite(metrics.grad_norm.val), "Nonfinite optimization update")
        if progress["step"] == initial_step + 1 or progress["step"] % 100 == 0 or progress["step"] == args.steps:
            row = dict(step=progress["step"], loss=metrics.loss.val, gradient_norm=metrics.grad_norm.val,
                       learning_rate=metrics.lr.val, elapsed_seconds=time.monotonic() - started, attempt=attempt)
            with (args.output / "metrics.jsonl").open("a") as stream: stream.write(json.dumps(row, allow_nan=False) + "\n"); stream.flush()
            status("training", loss=row["loss"], elapsed_seconds=row["elapsed_seconds"])
        cancelled(args.run); return metrics, details

    def save(*positional, **kwargs):
        require(not positional, "Unexpected upstream checkpoint call")
        directory = Path(kwargs["checkpoint_dir"])
        require(not directory.exists(), "Partial checkpoint exists; preserve for inspection")
        require(shutil.disk_usage(args.run).free >= 2 * 1024**3, "Less than2GiB before checkpoint replacement")
        cancelled(args.run); originals["save_checkpoint"](**kwargs)
        model = directory / "pretrained_model"
        manifest = dict(schema="strategy-replacement-checkpoint-v1", run_root=str(args.run), training_mode=mode,
            completed_steps=kwargs["step"], dataset_manifest_sha256=sha(args.run / "dataset_manifest.json"),
            dataset_root=str(args.run / DATASET_REL), dataset_episodes=500, dataset_frames=dataset_manifest["frames"],
            original_episodes=300, replacement_episodes=200, action_representation="absolute_joint_targets_v1",
            initial_policy=str(PUBLIC_BASE), initial_policy_revision=BASE_REVISION, initial_policy_sha256=PUBLIC_SHA,
            model_sha256=sha(model / "model.safetensors"), config_sha256=sha(model / "config.json"),
            training_config_sha256=sha(model / "train_config.json"), processor_sha256=saved_processors(model, stats),
            stats_sha256=sha(args.run / DATASET_REL / "meta/stats.json"), training_config_audit=audit,
            training_state_sha256={p.name: sha(p) for p in (directory / "training_state").iterdir() if p.is_file()},
            checkpoint_retention="latest complete only; earlier new-run checkpoints retired after replacement validates",
            resume_from_step=initial_step, resume_sampler_exact=False, attempt=attempt, saved_at=now())
        write(model / MODEL_MANIFEST, manifest)
        verify_checkpoint(model, args.run, stats, mode)
        progress["last_checkpoint"] = str(directory); status("training")

    def last(directory):
        result = originals["update_last_checkpoint"](directory)
        retire_older_checkpoints(args.output, Path(directory), args.run, stats, mode); return result

    for name, function in (("make_dataset", dataset), ("make_pre_post_processors", processors), ("update_policy", update),
                           ("save_checkpoint", save), ("update_last_checkpoint", last)):
        setattr(upstream, name, function)
    argv = (["lerobot-train", "--resume=true", f"--config_path={args.config_path}"] if args.resume else
            ["lerobot-train", f"--policy.path={PUBLIC_BASE}", "--policy.device=cuda", "--policy.push_to_hub=false",
             "--policy.scheduler_decay_steps=25000", f"--dataset.repo_id={REPO_ID}", f"--dataset.root={args.run / DATASET_REL}",
             "--rename_map=" + json.dumps(RENAME), "--batch_size=16", f"--steps={args.steps}", f"--save_freq={args.save_freq}",
             "--log_freq=100", "--num_workers=4", "--seed=1000", "--wandb.enable=false", f"--output_dir={args.output}"])
    old_argv = sys.argv; sys.argv = argv
    old_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    def interrupted(signum, _frame): raise KeyboardInterrupt(f"signal {signum}")
    for sig in old_handlers: signal.signal(sig, interrupted)
    try:
        upstream.main()
        require(progress["step"] == args.steps and progress["last_checkpoint"] is not None, "Final checkpoint missing")
        status("complete", finished_at=now(), elapsed_seconds=time.monotonic() - started,
               max_torch_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3)
    except BaseException as error:
        if args.output.exists(): status("interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=repr(error))
        raise
    finally:
        for name, function in originals.items(): setattr(upstream, name, function)
        for sig, handler in old_handlers.items(): signal.signal(sig, handler)
        sys.argv = old_argv


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--output", type=Path); parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--smoke", action="store_true"); parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--save-freq", type=int, default=5000); parser.add_argument("--max-vram-gb", type=float, default=7.)
    parser.add_argument("--resume", action="store_true"); parser.add_argument("--config-path", type=Path)
    args = parser.parse_args(); args.run = args.run.expanduser().resolve(); args.output = (args.output or args.run / "train").expanduser().resolve()
    require(args.output.is_relative_to(args.run) and args.output != args.run, "Output must belong to this experiment")
    require(0 < args.max_vram_gb <= 16, "GPU cap must be <=16GiB")
    require((args.smoke and 1 <= args.steps <= 10 and 1 <= args.save_freq <= args.steps and args.output.name.startswith("preflight"))
            or (not args.smoke and args.steps == 25000 and args.save_freq == 5000), "Unexpected training budget")
    configure_cache(args.run); cancelled(args.run)
    if args.cpu_check: print(json.dumps(cpu_check(args.run), ensure_ascii=False)); return
    with (args.run / "strategy_training.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); train(args)


if __name__ == "__main__": main()
