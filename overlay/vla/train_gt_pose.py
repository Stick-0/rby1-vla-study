#!/usr/bin/env python3
"""Matched privileged-pose experiment, with original action loss and action50."""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
from zoneinfo import ZoneInfo

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
from torch.utils.data import DataLoader

from gt_pose_data import (BASELINE, RUN, ORIGINAL_SHA, GTPoseDataset, read_json,
                          write_json, sha, split_episodes, unpack_batch,
                          validate_source_manifest, worker_init)
from gt_pose_features import FEATURE_NAMES, FEATURE_SCHEMA_SHA256
from gt_pose_policy import GTPoseConfig, GTPosePolicy


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def cancelled(root):
    for parent in (root, *root.parents):
        for name in ("CANCELLED_BY_USER", "CANCEL_PIPELINE", "CANCEL_TRAINING"):
            if (parent / name).exists():
                raise RuntimeError(f"Cancelled: {parent / name}")


def seed_all(seed=1000):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def processors(device):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    config = PreTrainedConfig.from_pretrained(BASELINE)
    config.device = device
    pre, post = make_pre_post_processors(policy_cfg=config, pretrained_path=str(BASELINE),
                        preprocessor_overrides={"device_processor": {"device": device}})
    return config, pre, post


def pose_config(gate):
    return GTPoseConfig(feature_names=FEATURE_NAMES, feature_schema_sha256=FEATURE_SCHEMA_SHA256,
                        conditioning_gate=gate)


def loader(dataset, *, batch=16, shuffle=False, workers=4):
    generator = torch.Generator().manual_seed(1000)
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle, num_workers=workers,
                      pin_memory=True, worker_init_fn=worker_init, generator=generator,
                      persistent_workers=workers > 0, drop_last=shuffle)


def batches(data_loader):
    while True:
        yield from data_loader


def copy_processors(destination):
    for name in ("policy_preprocessor", "policy_postprocessor"):
        config = read_json(BASELINE / f"{name}.json")
        names = [f"{name}.json"] + [entry["state_file"] for entry in config["steps"] if entry.get("state_file")]
        for relative in names:
            shutil.copy2(BASELINE / relative, destination / relative)
            assert sha(destination / relative) == sha(BASELINE / relative)


def cpu_check(args):
    _, pre, _ = processors("cpu")
    checked = []
    for episode in (0, 50, 100, 300):
        ds = GTPoseDataset(args.sidecar, [episode])
        raw = next(iter(loader(ds, batch=2, workers=0)))
        ordinary, inputs = unpack_batch(pre(raw))
        assert ordinary["observation.state"].shape == (2, 16)
        assert ordinary["action"].shape == (2, 50, 16)
        assert inputs["gt_features"].shape == (2, 21)
        assert torch.equal(inputs["gt_frame_index"], inputs["observation_frame_index"])
        assert torch.equal(inputs["gt_episode_index"], inputs["observation_episode_index"])
        assert not any(key.startswith("observation.gt_") for key in ordinary)
        assert "action_is_pad" in ordinary and "actions_id_pad" not in ordinary
        assert torch.equal(inputs["gt_features"].cpu(), torch.tensor(ds.features[raw["index"].numpy()]))
        checked.append({"episode": episode, "gt_supported": bool(inputs["gt_features"][0, -1])})
    report = {"status": "PASS", "source": "actual original dataset and saved baseline processors",
              "checks": checked, "state_shape": [2, 16], "action_shape": [2, 50, 16],
              "gt_shape": [2, 21], "gt_not_joint_normalized": True, "identity_preserved": True,
              "base_loss_protocol": "Unmodified course SmolVLA, including existing padding behavior"}
    write_json(args.run / "cpu_data_check.json", report)
    print(json.dumps(report), flush=True)


def train_arm(args):
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from finetune_recovery_policy import verify_policy_weights
    arm = args.mode
    destination = args.run / arm
    final = destination / "pretrained_model"
    assert not destination.exists(), "Refuse to overwrite any partial/completed training arm"
    destination.mkdir(parents=True)
    cfg, pre, _ = processors("cuda")
    seed_all()
    base = SmolVLAPolicy.from_pretrained(BASELINE, config=cfg, strict=True, local_files_only=True)
    write_json(destination / "initial_weight_check.json", verify_policy_weights(base))
    policy = GTPosePolicy(base, pose_config(int(arm == "candidate"))).cuda()
    projection = policy.conditioning_projection
    assert not projection.weight.detach().count_nonzero() and not projection.bias.detach().count_nonzero()
    initial_hash = hashlib.sha256()
    for name, value in projection.state_dict().items():
        initial_hash.update(name.encode()); initial_hash.update(value.detach().cpu().numpy().tobytes())
    train, held_out = split_episodes()
    dataset = GTPoseDataset(args.sidecar, train)
    data_loader = loader(dataset, batch=16, shuffle=True, workers=args.workers)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in base.parameters() if p.requires_grad], "lr": 1e-5, "initial_lr": 1e-5},
        {"params": projection.parameters(), "lr": 1e-4, "initial_lr": 1e-4}],
        betas=(.9, .95), eps=1e-8, weight_decay=1e-10)
    seed_all()
    stream = batches(data_loader)
    sample_hash, random_hash = hashlib.sha256(), hashlib.sha256()
    started = time.monotonic()
    manifest = {"initial_policy_sha256": ORIGINAL_SHA,
                "dataset_manifest_sha256": sha(args.run / "dataset_manifest.json"),
                "training_steps": args.steps, "training_seed": 1000, "batch_size": 16,
                "learning_rate": {"policy": 1e-5, "gt_projection": 1e-4, "warmup_steps": 200, "end_ratio": .1},
                "checkpoint_selection": "last fixed additional step only",
                "projection_initial_sha256": initial_hash.hexdigest(),
                "gt_feature_schema_sha256": FEATURE_SCHEMA_SHA256,
                "gt_feature_names": FEATURE_NAMES,
                "gt_sidecar_sha256": sha(args.sidecar),
                "gt_manifest_sha256": sha(args.run / "gt_pose_data_manifest.json"),
                "gt_feature_source": "Original training success_state.jsonl, same pre-action frame; whitelisted current physical poses only",
                "train_episode_indices": train, "validation_episode_indices": held_out,
                "split_note": "450/50 episode split for extra updates; original25k model previously saw all500 demonstrations",
                "conditioning_enabled": arm == "candidate", "conditioning_gate": int(arm == "candidate"),
                "unsupported_tasks": "Zero features and exactly zero conditioning context for T2,T4,T5,T6,T8,T9,T10",
                "privileged_input_diagnostic": True, "auxiliary_loss": False,
                "chunk_size": 50, "n_action_steps": 50, "frame_rate": 15,
                "base_loss_protocol": "Course SmolVLA unchanged (including padding behavior)",
                "started_at": now()}
    write_json(destination / "training_manifest.json", manifest)
    with (destination / "metrics.jsonl").open("x") as log:
        for step in range(1, args.steps + 1):
            cancelled(args.run)
            raw = next(stream)
            sample_hash.update(raw["index"].cpu().numpy().astype("int64").tobytes())
            ordinary, inputs = unpack_batch(pre(raw))
            policy.train()
            noise = base.model.sample_noise((len(ordinary["action"]), 50, 32), torch.device("cuda"))
            sampled_time = base.model.sample_time(len(ordinary["action"]), torch.device("cuda"))
            if step <= 20:
                random_hash.update(noise.cpu().numpy().tobytes()); random_hash.update(sampled_time.cpu().numpy().tobytes())
            ratio = step / 200 if step < 200 else .1 + .9 * .5 * (1 + math.cos(math.pi * (step - 200) / max(args.steps - 200, 1)))
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] * ratio
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = policy(ordinary, **inputs, noise=noise, time=sampled_time)
            assert torch.isfinite(loss), "Nonfinite training loss"
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.)
            assert torch.isfinite(grad), "Nonfinite gradient"
            optimizer.step()
            if step == 1 or step % 25 == 0 or step == args.steps:
                record = {key: value for key, value in metrics.items() if isinstance(value, (int, float, list))}
                record.update(step=step, elapsed_seconds=time.monotonic() - started, gradient_norm=float(grad),
                              policy_lr=optimizer.param_groups[0]["lr"], projection_lr=optimizer.param_groups[1]["lr"])
                log.write(json.dumps(record, allow_nan=False) + "\n"); log.flush()
                write_json(destination / "status.json", {"status": "training", **record})
                print(json.dumps(record), flush=True)
    if arm == "control":
        assert not projection.weight.detach().count_nonzero() and not projection.bias.detach().count_nonzero()
    else:
        assert projection.weight.detach().norm() > 0, "GT branch failed to learn"
    checkpoint = policy.save_pretrained(final)
    copy_processors(final)
    manifest.update(finished_at=now(), elapsed_seconds=time.monotonic() - started,
                    sample_order_sha256=sample_hash.hexdigest(), first_20_noise_time_sha256=random_hash.hexdigest(),
                    max_torch_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
                    source_sha256={name: sha(Path(__file__).parent / name) for name in
                                   ("gt_pose_policy.py", "gt_pose_features.py", "gt_pose_data.py", "train_gt_pose.py")},
                    processor_sha256={path.name: sha(path) for path in final.glob("policy_*")})
    write_json(final / "training_manifest.json", manifest)
    write_json(destination / "training_manifest.json", manifest)
    write_json(destination / "status.json", {"status": "complete", "steps": args.steps,
               "checkpoint": str(final), "model_sha256": checkpoint["base_model_sha256"],
               "gt_pose_sha256": checkpoint["gt_pose_model_sha256"], "finished_at": now()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["cpu-check", "control", "candidate"], required=True)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--sidecar", type=Path, default=RUN / "gt_pose.npz")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    assert args.steps >= 1
    cancelled(args.run)
    validate_source_manifest(args.run / "dataset_manifest.json")
    if args.mode == "cpu-check":
        cpu_check(args)
        return
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(14 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    train_arm(args)


if __name__ == "__main__":
    main()
