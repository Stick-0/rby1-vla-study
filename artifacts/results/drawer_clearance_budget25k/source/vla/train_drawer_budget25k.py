#!/usr/bin/env python3
"""Default-25k budget/schedule comparison on the identical clearance dataset.

Original forward/loss/model/optimizer and action50 remain unchanged. A deterministic
frame sampler assigns each task one sample per shuffled block of ten. The 25k
budget uses default 25k cosine decay and the original 1000 warmup. Only this run's latest
verified checkpoint is retained. Resume restores exact consumed sample order;
GPU floating-point bitwise identity is not asserted.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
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

from prepare_drawer_budget25k import (ROOT, RUN, REFERENCE100K, BASELINE, PUBLIC_BASE, PUBLIC_SHA, BASE_REVISION,
    DATASET_REL, REPO_ID, MODEL_MANIFEST, RENAME, read, write, require, sha, now,
    cancelled, configure_cache, check_manifest)
from task_balanced_sampler import (ConsumedSampleAudit, sampler_from_dataset,
                                  torch_with_balanced_loader)

SAMPLER_STATE = "task_balanced_sampler_state.json"
PREFIX_CHECK = "sampling_prefix_check.json"
REFERENCE_MODEL = REFERENCE100K / "train/checkpoints/100000/pretrained_model"
REFERENCE_MODEL_MANIFEST = "drawer_clearance_balanced_manifest.json"


def config_differences(actual, reference, prefix=""):
    """Return every changed leaf; lists are treated as complete config values."""
    if isinstance(actual, dict) and isinstance(reference, dict):
        result = []
        for key in sorted(set(actual) | set(reference)):
            path = f"{prefix}.{key}" if prefix else key
            if key not in actual or key not in reference:
                result.append(dict(path=path, actual=actual.get(key, "<MISSING>"), reference=reference.get(key, "<MISSING>")))
            else:
                result.extend(config_differences(actual[key], reference[key], path))
        return result
    return [] if actual == reference else [dict(path=prefix, actual=actual, reference=reference)]


def compare_reference_config(actual, args, *, allow_public_output=False):
    """Reject every unlisted difference from the completed100k configuration."""
    reference = read(REFERENCE_MODEL / "train_config.json")
    reference_manifest = read(REFERENCE_MODEL / REFERENCE_MODEL_MANIFEST)
    require(sha(REFERENCE_MODEL / "train_config.json") == reference_manifest["training_config_sha256"]
            and reference_manifest["completed_steps"] == reference["steps"] == 100000,
            "Reference100k configuration identity changed")
    actual = deepcopy(actual)
    declared = actual["policy"]["output_features"]
    expected_features = {"action": {"type": "ACTION", "shape": [16]}}
    public_features = {"action": {"type": "ACTION", "shape": [6]}}
    factory_pending = allow_public_output and not args.resume and declared == public_features
    require(declared == expected_features or factory_pending, "Unexpected policy action feature dimensions")
    # Both experiments begin with public SmolVLA's6D feature declaration. The
    # unmodified factory resolves it from the16D dataset before model creation.
    actual["policy"]["output_features"] = expected_features
    allowed_values = {
        "steps": args.steps,
        "policy.scheduler_decay_steps": 25000,
        "scheduler.num_decay_steps": 25000,
        "output_dir": str(args.output),
        "dataset.root": str(args.run / DATASET_REL),
        "dataset.repo_id": REPO_ID,
        "resume": bool(args.resume),
        "checkpoint_path": str(args.config_path.parent.parent) if args.resume else None,
        "policy.pretrained_path": str(args.config_path.parent) if args.resume else str(PUBLIC_BASE),
        "save_freq": args.save_freq,
    }
    differences = config_differences(actual, reference)
    for row in differences:
        require(row["path"] in allowed_values and row["actual"] == allowed_values[row["path"]],
                f"Unapproved difference from100k: {row['path']}")
    require(actual["policy"]["scheduler_warmup_steps"] == actual["scheduler"]["num_warmup_steps"] == 1000,
            "Warmup changed")
    require(actual["steps"] == args.steps and actual["scheduler"]["num_decay_steps"] == 25000
            and actual["policy"]["scheduler_decay_steps"] == 25000, "Budget/schedule not default25k")
    require(args.save_freq == (5000 if not getattr(args, "smoke", False) else args.save_freq), "Official save frequency changed")
    return dict(status="PASS", reference_train_config_sha256=sha(REFERENCE_MODEL / "train_config.json"),
                reference_run=str(REFERENCE100K), differences=differences,
                whitelist=sorted(allowed_values), factory_action_feature_resolution_pending=factory_pending,
                interpretation="25000/default25k decay versus100000/100k decay; not a fixed-schedule step-only effect")


def check_sample_prefix(run):
    """Compare all400k samples and every recorded100k prefix chain on CPU."""
    import numpy as np
    run = Path(run).resolve()
    manifest = read(run / "dataset_manifest.json")
    parent = read(REFERENCE100K / "dataset_manifest.json")
    current = sampler_from_dataset(run / DATASET_REL, total_samples=400000, expected_frames=manifest["frames"])
    reference = sampler_from_dataset(REFERENCE100K / DATASET_REL, total_samples=1600000, expected_frames=parent["frames"])
    require(current.pool_sha256 == reference.pool_sha256, "25k frame pools differ from100k")
    current_indices = current.indices_at(0, 400000)
    reference_indices = reference.indices_at(0, 400000)
    require(np.array_equal(current_indices, reference_indices)
            and np.array_equal(current.task_indices, reference.task_indices), "25k sampled prefix differs from100k")
    metadata = read(REFERENCE_MODEL / REFERENCE_MODEL_MANIFEST)
    require(reference.manifest() == metadata["sampler_state"]["sampler"], "Reference sampler definition differs from completed100k")
    records = {}
    for line in (REFERENCE100K / "train/metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        if 0 < row["step"] <= 25000:
            if row["step"] in records:
                require(row["actual_index_chain_sha256"] == records[row["step"]]["actual_index_chain_sha256"],
                        "Reference repeated step has inconsistent sampler chain")
            records[row["step"]] = row
    require(1 in records and 25000 in records, "Reference actual first/final prefix audit missing")
    chain = "0" * 64; counts = np.zeros(10, dtype=np.int64); checked = []
    for first in range(0, 400000, 16):
        indices = current_indices[first:first + 16].astype("<i8", copy=False)
        tasks = current.task_indices[indices].astype("<i8", copy=False)
        counts += np.bincount(tasks, minlength=10)
        chain = hashlib.sha256(bytes.fromhex(chain) + indices.tobytes() + tasks.tobytes()).hexdigest()
        step = (first + 16) // 16
        if step in records:
            row = records[step]
            require(row["consumed_samples"] == first + 16 and row["task_sample_counts"] == counts.tolist()
                    and row["actual_index_chain_sha256"] == chain, f"Reference actual sampler chain differs atstep{step}")
            checked.append(step)
    require(counts.tolist() == [40000] * 10, "25k prefix is not exactly task-balanced")
    receipt = dict(status="PASS", reference_run=str(REFERENCE100K), reference_steps=100000,
        compared_samples=400000, eligible_pool_sha256=current.pool_sha256,
        first400k_chain_sha256=chain, reference_first400k_chain_sha256=records[25000]["actual_index_chain_sha256"],
        current_prefix_sha256=hashlib.sha256(current_indices.astype("<i8", copy=False).tobytes()).hexdigest(),
        parent_prefix_sha256=hashlib.sha256(reference_indices.astype("<i8", copy=False).tobytes()).hexdigest(),
        checked_reference_metric_steps=checked, task_sample_counts=counts.tolist(),
        reference_metrics_sha256=sha(REFERENCE100K / "train/metrics.jsonl"),
        reference_model_manifest_sha256=sha(REFERENCE_MODEL / REFERENCE_MODEL_MANIFEST),
        reference_dataset_manifest_sha256=sha(REFERENCE100K / "dataset_manifest.json"),
        candidate_dataset_manifest_sha256=sha(run / "dataset_manifest.json"),
        sampler_source_sha256=sha(ROOT / "vla/task_balanced_sampler.py"))
    path = run / PREFIX_CHECK
    if path.exists(): require(read(path) == receipt, "Stored sample prefix evidence changed")
    else: write(path, receipt)
    return receipt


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
    sampler = sampler_from_dataset(dataset_root, total_samples=160, expected_frames=manifest["frames"],
                                   drop_n_last_frames=int(getattr(config, "drop_n_last_frames", 0)))
    sample_audit = ConsumedSampleAudit(sampler)
    proxy = torch_with_balanced_loader(torch, dataset, sampler, num_workers=0)
    sample_loader = proxy.utils.data.DataLoader(dataset, batch_size=16, num_workers=0, shuffle=True,
                                                sampler=None, pin_memory=False, drop_last=False, prefetch_factor=None)
    for raw in sample_loader:
        processed = pre(raw)
        sample_audit.validate_batch(processed)
        require(torch.equal(raw["index"], processed["index"]) and torch.equal(raw["task_index"], processed["task_index"]),
                "Preprocessing changed sampling audit IDs")
        sample_audit.commit_batch()
    require(sample_audit.counts.tolist() == [16] * 10, "Actual data/processor batches not task-balanced")
    with tempfile.TemporaryDirectory(prefix="strategy-processors-", dir=run) as name:
        pre.save_pretrained(name); post.save_pretrained(name); saved_processors(Path(name), stats)
    require(not torch.cuda.is_initialized(), "CPU test initialized CUDA")
    prefix = check_sample_prefix(run)
    receipt = dict(status="PASS", sample_prefix_check=prefix, frames=manifest["frames"], episodes=500, retained_episodes=400, replacement_episodes=100,
                   factory="unmodified make_dataset", checked_indices=selected, normalized_action_roundtrip_max_error=maximum,
                   balanced_loader_processed_actual_frames=160, sampler_state=sample_audit.state_dict(),
                   action_representation="absolute_joint_targets_v1", cuda_initialized=False)
    write(run / "cpu_dataset_check.json", receipt); return receipt


def config_check(cfg, args):
    baseline = read(BASELINE / "train_config.json"); actual = cfg.to_dict()
    for name in ("batch_size", "num_workers", "seed", "log_freq", "eval_freq", "use_policy_training_preset", "rename_map", "optimizer"):
        require(actual[name] == baseline[name], f"Baseline condition changed: {name}")
    expected_scheduler = dict(baseline["scheduler"], num_decay_steps=25000)
    require(actual["scheduler"] == expected_scheduler and actual["policy"]["scheduler_decay_steps"] == 25000
            and actual["policy"]["scheduler_warmup_steps"] == 1000, "Unexpected default-25k scheduler")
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
    full_audit = compare_reference_config(actual, args, allow_public_output=True)
    return dict(status="PASS", full_config_comparison=full_audit, baseline_train_config_sha256=sha(BASELINE / "train_config.json"),
                changes=["same complete500 clearance demonstrations and normalization as100k",
                         "25000 updates and default25000 cosine decay; warmup1000 unchanged",
                         "same balanced stream first400000 samples", "output paths", "keep latest checkpoint only"],
                action_representation="absolute_joint_targets_v1", original_forward_loss_unchanged=True,
                chunk_size=50, n_action_steps=50, training_steps=args.steps, training_seed=1000, batch_size=16)


def verify_checkpoint(model, run, stats, mode):
    model, run = Path(model).resolve(), Path(run).resolve()
    manifest = read(model / MODEL_MANIFEST)
    require(manifest["schema"] == "drawer-budget25k-checkpoint-v1"
            and manifest["run_root"] == str(run) and manifest["training_mode"] == mode
            and manifest["dataset_manifest_sha256"] == sha(run / "dataset_manifest.json")
            and manifest["initial_policy_sha256"] == PUBLIC_SHA
            and manifest["action_representation"] == "absolute_joint_targets_v1", "Wrong checkpoint ownership/definition")
    for name, field in (("model.safetensors", "model_sha256"), ("config.json", "config_sha256"), ("train_config.json", "training_config_sha256")):
        require(sha(model / name) == manifest[field], f"Checkpoint changed: {name}")
    require(saved_processors(model, stats) == manifest["processor_sha256"], "Checkpoint processors changed")
    require(SAMPLER_STATE in manifest["training_state_sha256"], "Sampler state omitted from checkpoint hashes")
    require(manifest["stats_sha256"] == sha(run / DATASET_REL / "meta/stats.json"), "Checkpoint statistics source changed")
    for name, expected in manifest["training_state_sha256"].items():
        require(sha(model.parent / "training_state" / name) == expected, "Checkpoint optimizer/RNG changed")
    sampler_state = read(model.parent / "training_state" / SAMPLER_STATE)
    require(sampler_state["consumed_samples"] == manifest["completed_steps"] * 16
            and sampler_state == manifest["sampler_state"], "Sampler checkpoint state mismatch")
    require(manifest["retained_episodes"] == 400 and manifest["replacement_episodes"] == 100
            and manifest["resume_sampler_exact"] is True, "Wrong balanced experiment definition")
    sampled = sampler_from_dataset(run / DATASET_REL, start_sample=manifest["completed_steps"] * 16,
        total_samples=sampler_state["sampler"]["total_samples"], expected_frames=manifest["dataset_frames"],
        drop_n_last_frames=sampler_state["sampler"]["drop_n_last_frames"])
    ConsumedSampleAudit(sampled, state=sampler_state)
    require(sampled.total_samples == (400000 if mode == "official" else read(model / "train_config.json")["steps"] * 16),
            "Checkpoint sample budget differs from experiment")
    prefix = read(run / PREFIX_CHECK)
    require(manifest["sampling_prefix_check_sha256"] == sha(run / PREFIX_CHECK)
            and manifest["sample_prefix_check"] == prefix and prefix["status"] == "PASS", "Checkpoint prefix evidence changed")
    require(prefix["reference_metrics_sha256"] == sha(REFERENCE100K / "train/metrics.jsonl"), "Reference sampling log changed")
    if mode == "official" and manifest["completed_steps"] == 25000:
        require(sampler_state["actual_index_chain_sha256"] == prefix["reference_first400k_chain_sha256"]
                and sampler_state["task_sample_counts"] == [40000] * 10, "Final sample stream differs from100k prefix")
    return manifest


def recover_pending_retirement(output, run, stats, mode):
    """Finish only a recorded, already-authorized retirement after interruption.

    A partially removed old checkpoint cannot validate again. Its deletion was
    authorized before the durable pending record; the complete replacement must
    still validate and match the model/manifest hashes pinned by that record.
    """
    output, run = Path(output), Path(run)
    require(output.resolve().is_relative_to(run.resolve()) and output.resolve() != run.resolve()
            and not output.is_symlink(), "Retirement output must belong to this run")
    ledger_path = output / "checkpoint_retention.json"
    if not ledger_path.exists(): return False
    ledger = read(ledger_path); record = ledger.get("pending")
    if record is None: return False
    require(record.get("status") == "retiring", "Unknown pending retirement state")
    root = output / "checkpoints"
    require(root.is_dir() and not root.is_symlink(), "Unsafe checkpoint directory")
    old, replacement = Path(record["path"]), Path(record["replacement"])
    for path in (old, replacement):
        require(path.is_absolute() and path.parent.resolve() == root.resolve() and path.name.isdigit()
                and not path.is_symlink(), "Pending retirement leaves owned checkpoint directory")
    require(old != replacement and int(old.name) == record["completed_steps"], "Wrong retired checkpoint step")
    require(replacement.is_dir() and (root / "last").resolve() == replacement.resolve(), "Replacement is not the current complete last checkpoint")
    newest = verify_checkpoint(replacement / "pretrained_model", run.resolve(), stats, mode)
    require(newest["completed_steps"] > record["completed_steps"]
            and newest["model_sha256"] == record["replacement_model_sha256"]
            and sha(replacement / "pretrained_model" / MODEL_MANIFEST) == record["replacement_manifest_sha256"],
            "Pending retirement replacement changed")
    cancelled(run)
    if old.exists():
        require(old.is_dir(), "Pending retirement target is not a directory")
        shutil.rmtree(old)
    finished = dict(record, status="retired", recovery_completed_at=now())
    require(not any(row.get("path") == str(old) for row in ledger.get("retired", [])), "Retirement already recorded inconsistently")
    ledger.setdefault("retired", []).append(finished); ledger.pop("pending")
    write(ledger_path, ledger)
    return True


def retire_older_checkpoints(output, latest, run, stats, mode):
    """Only retire previously verified checkpoints owned by this new output."""
    require(latest.parent.resolve() == (output / "checkpoints").resolve() and not latest.is_symlink(), "Unsafe latest checkpoint")
    newest = verify_checkpoint(latest / "pretrained_model", run, stats, mode)
    require((output / "checkpoints/last").resolve() == latest.resolve(), "Last checkpoint pointer not durable")
    ledger_path = output / "checkpoint_retention.json"
    ledger = read(ledger_path) if ledger_path.exists() else {"policy": "retain latest complete checkpoint only", "retired": []}
    require("pending" not in ledger, "Recover pending retirement before starting another")
    for old in sorted((output / "checkpoints").iterdir()):
        if old == latest or old.name == "last": continue
        require(old.is_dir() and not old.is_symlink() and old.name.isdigit(), "Unrecognized checkpoint preserved for inspection")
        previous = verify_checkpoint(old / "pretrained_model", run, stats, mode)
        require(previous["completed_steps"] < newest["completed_steps"], "Do not retire a newer checkpoint")
        cancelled(run)
        record = dict(path=str(old), completed_steps=previous["completed_steps"], model_sha256=previous["model_sha256"],
                      checkpoint_manifest_sha256=sha(old / "pretrained_model" / MODEL_MANIFEST), replacement=str(latest), status="retiring",
                      replacement_model_sha256=newest["model_sha256"],
                      replacement_manifest_sha256=sha(latest / "pretrained_model" / MODEL_MANIFEST))
        ledger["pending"] = record; write(ledger_path, ledger)
        shutil.rmtree(old)
        record["status"] = "retired"; ledger["retired"].append(record); ledger.pop("pending", None); write(ledger_path, ledger)


def train(args):
    import torch
    from lerobot.scripts import lerobot_train as upstream
    dataset_manifest = check_manifest(args.run); stats = read(args.run / DATASET_REL / "meta/stats.json")
    require(sha(PUBLIC_BASE / "model.safetensors") == PUBLIC_SHA, "Pinned public model changed")
    prefix = check_sample_prefix(args.run)
    mode = "smoke" if args.smoke else "official"; initial_step = 0
    if args.resume: recover_pending_retirement(args.output, args.run, stats, mode)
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
    sampling = {}; original_torch = upstream.torch
    resume_sampler_state = read(args.config_path.parent.parent / "training_state" / SAMPLER_STATE) if args.resume else None
    attempt = len(list(args.output.glob("attempt_*.json"))) if args.output.exists() else 0

    def status(state, **extra):
        write(args.output / "training_status.json", dict(status=state, **progress, steps=args.steps, attempt=attempt,
            training_mode=mode, updated_at=now(),
            task_sampling=(sampling["audit"].state_dict() if sampling.get("audit") is not None
                           and sampling["audit"].pending is None else None), **extra))

    def dataset(cfg):
        cancelled(args.run); audit.update(config_check(cfg, args))
        result = originals["make_dataset"](cfg)
        require(len(result) == result.num_frames == dataset_manifest["frames"] and result.num_episodes == 500, "Wrong training dataset")
        require(not cfg.dataset.image_transforms.enable and not cfg.dataset.streaming and result.episodes is None,
                "Balanced resume only supports the full deterministic offline view")
        sampler = sampler_from_dataset(args.run / DATASET_REL, seed=cfg.seed, start_sample=initial_step * cfg.batch_size,
            total_samples=args.steps * cfg.batch_size, expected_frames=dataset_manifest["frames"],
            drop_n_last_frames=int(getattr(cfg.policy, "drop_n_last_frames", 0)))
        sampling["cfg"] = cfg
        sampling["sampler"] = sampler
        sampling["audit"] = ConsumedSampleAudit(sampler, batch_size=cfg.batch_size, state=resume_sampler_state)
        audit["sampler"] = sampler.manifest()
        require({str(i): f"T{i+1}" for i in range(10)} == dataset_manifest["task_index_to_task"], "Unexpected task ID mapping")
        upstream.torch = torch_with_balanced_loader(original_torch, result, sampler, cfg.batch_size, cfg.num_workers)
        args.output.mkdir(parents=True, exist_ok=True)
        write(args.output / "training_config_audit.json", audit)
        write(args.output / f"attempt_{attempt:04d}.json", dict(started_at=now(), resume=args.resume, resume_from_step=initial_step,
            dataset_manifest_sha256=sha(args.run / "dataset_manifest.json"), resume_sampler_exact=True,
            resume_note="Original optimizer/scheduler/RNG restore plus consumed sample cursor; stateless blocks ignore worker prefetch. GPU bitwise equivalence not promised."))
        return result

    def processors(*positional, **kwargs):
        pre, post = originals["make_pre_post_processors"](*positional, **kwargs)
        processor_checks(pre, post, stats)
        audit["full_config_comparison"] = compare_reference_config(sampling["cfg"].to_dict(), args, allow_public_output=False)
        write(args.output / "training_config_audit.json", audit)
        return pre, post

    def update(*positional, **kwargs):
        cancelled(args.run)
        accelerator = kwargs.get("accelerator")
        require(accelerator is not None and accelerator.num_processes == 1, "Balanced sampler requires one training process")
        batch = positional[2] if len(positional) >= 3 else kwargs["batch"]
        sampling["audit"].validate_batch(batch)
        metrics, details = originals["update_policy"](*positional, **kwargs)
        sampling["audit"].commit_batch()
        progress["step"] = metrics.steps + 1
        require(sampling["audit"].consumed == progress["step"] * 16, "Update/sample cursor mismatch")
        require(math.isfinite(metrics.loss.val) and math.isfinite(metrics.grad_norm.val), "Nonfinite optimization update")
        if progress["step"] == initial_step + 1 or progress["step"] % 100 == 0 or progress["step"] == args.steps:
            row = dict(step=progress["step"], loss=metrics.loss.val, gradient_norm=metrics.grad_norm.val,
                       learning_rate=metrics.lr.val, elapsed_seconds=time.monotonic() - started, attempt=attempt,
                       task_sample_counts=sampling["audit"].counts.tolist(), consumed_samples=sampling["audit"].consumed,
                       actual_index_chain_sha256=sampling["audit"].chain)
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
        sample_state = sampling["audit"].state_dict()
        require(sample_state["consumed_samples"] == kwargs["step"] * 16, "Saving unaligned sample cursor")
        write(directory / "training_state" / SAMPLER_STATE, sample_state)
        manifest = dict(schema="drawer-budget25k-checkpoint-v1", run_root=str(args.run), training_mode=mode,
            completed_steps=kwargs["step"], dataset_manifest_sha256=sha(args.run / "dataset_manifest.json"),
            dataset_root=str(args.run / DATASET_REL), dataset_episodes=500, dataset_frames=dataset_manifest["frames"],
            retained_episodes=400, replacement_episodes=100, action_representation="absolute_joint_targets_v1",
            initial_policy=str(PUBLIC_BASE), initial_policy_revision=BASE_REVISION, initial_policy_sha256=PUBLIC_SHA,
            model_sha256=sha(model / "model.safetensors"), config_sha256=sha(model / "config.json"),
            training_config_sha256=sha(model / "train_config.json"), processor_sha256=saved_processors(model, stats),
            stats_sha256=sha(args.run / DATASET_REL / "meta/stats.json"), training_config_audit=audit,
            sample_prefix_check=prefix, sampling_prefix_check_sha256=sha(args.run / PREFIX_CHECK),
            training_state_sha256={p.name: sha(p) for p in (directory / "training_state").iterdir() if p.is_file()},
            checkpoint_retention="latest complete only; earlier new-run checkpoints retired after replacement validates",
            resume_from_step=initial_step, resume_sampler_exact=True, sampler_state=sample_state, attempt=attempt, saved_at=now())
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
        if not args.smoke:
            require(sampling["audit"].counts.tolist() == [40000] * 10, "Final actual task counts are not exactly balanced")
            require(sampling["audit"].chain == prefix["reference_first400k_chain_sha256"], "Actual25k samples differ from100k prefix")
        status("complete", finished_at=now(), elapsed_seconds=time.monotonic() - started,
               max_torch_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3)
    except BaseException as error:
        if args.output.exists(): status("interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=repr(error))
        raise
    finally:
        for name, function in originals.items(): setattr(upstream, name, function)
        upstream.torch = original_torch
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
    with (args.run / "drawer_budget25k_training.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); train(args)


if __name__ == "__main__": main()
