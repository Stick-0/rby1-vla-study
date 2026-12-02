#!/usr/bin/env python3
"""Matched observer-conditioning pilot. Original files are never overwritten."""
from __future__ import annotations
import argparse
from dataclasses import asdict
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
import torch.nn.functional as F
from torch.utils.data import DataLoader
from safetensors.torch import load_file, save_file

from state_observer_data import (BASELINE, DATASET, RUN, ORIGINAL_SHA, HistoryDataset,
                                 read_json, write_json, sha, split_episodes, unpack_batch,
                                 validate_source_manifest, worker_init)
from state_observer_policy import ObserverConfig, StateObserverPolicy, TemporalStateObserver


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


def observer_config(labels, gate):
    arrays = np.load(labels, allow_pickle=False)
    import pyarrow.parquet as pq
    table = pq.read_table(DATASET / "data/chunk-000/file-000.parquet", columns=["episode_index"])
    train_mask = np.isin(np.asarray(table["episode_index"]), split_episodes()[0])
    targets, valid = arrays["targets"][train_mask], arrays["valid"][train_mask]
    positive = (targets * valid).sum(axis=0)
    negative = ((1 - targets) * valid).sum(axis=0)
    assert (positive > 50).all() and (negative > 50).all(), "Need both observed classes in training"
    return ObserverConfig(target_names=arrays["target_names"].tolist(), conditioning_gate=gate,
                          positive_weights=np.clip(negative / positive, .5, 5).tolist(), aux_loss_weight=.1)


def loader(dataset, *, batch=16, shuffle=False, workers=4):
    generator = torch.Generator().manual_seed(1000)
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle, num_workers=workers,
                      pin_memory=True, worker_init_fn=worker_init, generator=generator,
                      persistent_workers=workers > 0, drop_last=shuffle)


def batches(data_loader):
    while True:
        yield from data_loader


def materialize_auxiliary(data_loader, preprocessor):
    """Decode sparse labeled examples once; keep exact float32 thumbnails in RAM."""
    cached = {}
    for raw in data_loader:
        _, inputs = unpack_batch(preprocessor(raw))
        for key, tensor in inputs.items():
            cached.setdefault(key, []).append(tensor.detach().cpu())
    return {key: torch.cat(values) for key, values in cached.items()}


def cached_batches(pool, batch=32):
    for start in range(0, len(pool["aux_targets"]), batch):
        yield {key: tensor[start:start + batch] for key, tensor in pool.items()}


def predict_metrics(observer, data_loader, preprocessor, *, max_batches=None, prepared=False):
    observer.eval()
    probabilities, labels, masks, q_only_probabilities = [], [], [], []
    with torch.no_grad():
        for number, raw in enumerate(data_loader):
            if prepared:
                inputs = {key: tensor.to(next(observer.parameters()).device) for key, tensor in raw.items()}
            else:
                processed = preprocessor(raw)
                _, inputs = unpack_batch(processed)
            output = observer(inputs["history_images"], inputs["history_states"], inputs["history_valid"])
            # This is an ablation of the trained observer, not a separately fitted q-only baseline.
            q_only = observer(torch.zeros_like(inputs["history_images"]), inputs["history_states"], inputs["history_valid"])
            probabilities.append(output["probabilities"].cpu().numpy())
            q_only_probabilities.append(q_only["probabilities"].cpu().numpy())
            labels.append(inputs["aux_targets"].cpu().numpy())
            masks.append(inputs["aux_valid"].cpu().numpy())
            if max_batches is not None and number + 1 >= max_batches:
                break
    p, q, y, m = map(np.concatenate, (probabilities, q_only_probabilities, labels, masks))
    result = []
    for index, name in enumerate(observer.config.target_names):
        use = m[:, index].astype(bool)
        scores, target = p[use, index], y[use, index]
        pred = scores >= .5
        positive, negative = target == 1, target == 0
        assert positive.any() and negative.any(), f"Held-out {name} is missing one class"
        tp, fp, fn = int((pred & positive).sum()), int((pred & negative).sum()), int((~pred & positive).sum())
        recall = tp / positive.sum()
        specificity = (~pred & negative).sum() / negative.sum()
        result.append({"target": name, "count": int(use.sum()), "positive": int(positive.sum()),
                       "negative": int(negative.sum()), "accuracy": float((pred == target).mean()),
                       "recall": float(recall), "specificity": float(specificity),
                       "balanced_accuracy": float((recall + specificity) / 2),
                       "f1": 2 * tp / max(2 * tp + fp + fn, 1),
                       "brier": float(np.mean((scores - target) ** 2)),
                       "zero_rgb_accuracy": float(((q[use, index] >= .5) == target).mean()),
                       "zero_rgb_probability_change": float(np.mean(np.abs(q[use, index] - scores)))})
    return {"targets": result, "macro_f1": float(np.mean([item["f1"] for item in result])),
            "macro_balanced_accuracy": float(np.mean([item["balanced_accuracy"] for item in result])),
            "note": "Whole held-out training-scene episodes; sparse RGB annotations only. Original base previously saw their action demonstrations. Zero-RGB is an input ablation, not proof of visual grounding or a trained joint-only baseline."}


def copy_processors(destination):
    for name in ("policy_preprocessor", "policy_postprocessor"):
        config = read_json(BASELINE / f"{name}.json")
        names = [f"{name}.json"] + [entry["state_file"] for entry in config["steps"] if entry.get("state_file")]
        for relative in names:
            shutil.copy2(BASELINE / relative, destination / relative)
            assert sha(destination / relative) == sha(BASELINE / relative)


def cpu_check(args):
    cfg, pre, _ = processors("cpu")
    ds = HistoryDataset(args.labels, [0], labelled_only=True)
    ordinary, inputs = unpack_batch(pre(next(iter(loader(ds, batch=2, workers=0)))))
    model = TemporalStateObserver(observer_config(args.labels, 1)).eval()
    with torch.no_grad():
        result = model(inputs["history_images"], inputs["history_states"], inputs["history_valid"])
    assert ordinary["observation.state"].shape == (2, 16)
    assert result["probabilities"].shape == inputs["aux_targets"].shape
    assert ordinary["action"].shape == (2, 50, 16)
    assert "action_is_pad" in ordinary and "actions_id_pad" not in ordinary
    report = {"status": "PASS", "source": "real original demonstration + actual saved baseline processors",
              "state": list(ordinary["observation.state"].shape),
              "history": list(inputs["history_images"].shape),
              "target_names": ds.target_names, "labels_not_in_main_batch": True,
              "base_loss_protocol": "Unmodified course implementation including existing padding behavior; same in both arms"}
    write_json(args.run / "cpu_data_check.json", report)
    print(json.dumps(report))


def warmup(args):
    destination = args.run / "observer_warmup"
    assert not (destination / "observer.safetensors").exists(), "Warmup already completed"
    destination.mkdir(parents=True, exist_ok=True)
    _, pre, _ = processors("cuda")
    cfg = observer_config(args.labels, 0)
    seed_all()
    observer = TemporalStateObserver(cfg).cuda()
    train, held_out = split_episodes()
    data = HistoryDataset(args.labels, train, labelled_only=True)
    validation = HistoryDataset(args.labels, held_out, frame_stride=5, labelled_only=True)
    train_loader = loader(data, batch=32, workers=args.workers)
    validation_loader = loader(validation, batch=32, workers=args.workers)
    optimizer = torch.optim.AdamW(observer.parameters(), lr=1e-3, weight_decay=1e-4)
    write_json(destination / "status.json", {"status": "caching_sparse_observations", "training_frames": len(data),
                                           "validation_frames": len(validation), "updated_at": now()})
    train_pool = materialize_auxiliary(train_loader, pre)
    validation_pool = materialize_auxiliary(validation_loader, pre)
    del train_loader, validation_loader
    initial = predict_metrics(observer, cached_batches(validation_pool), pre, prepared=True)
    write_json(destination / "before.json", initial)
    sampler = torch.Generator().manual_seed(1000)
    started = time.monotonic()
    with (destination / "metrics.jsonl").open("w") as log:
        for step in range(1, args.warmup_steps + 1):
            cancelled(args.run)
            observer.train()
            indices = torch.randint(len(train_pool["aux_targets"]), (32,), generator=sampler)
            inputs = {key: tensor[indices].cuda() for key, tensor in train_pool.items()}
            output = observer(inputs["history_images"], inputs["history_states"], inputs["history_valid"])
            valid = inputs["aux_valid"]
            losses = F.binary_cross_entropy_with_logits(output["logits"], inputs["aux_targets"], reduction="none",
                                                        pos_weight=observer.positive_weights)
            loss = (losses * valid).sum() / valid.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(observer.parameters(), 1.0)
            optimizer.step()
            if step == 1 or step % 25 == 0 or step == args.warmup_steps:
                record = {"step": step, "loss": float(loss.detach()), "elapsed_seconds": time.monotonic() - started}
                log.write(json.dumps(record) + "\n"); log.flush()
                write_json(destination / "status.json", {"status": "training", **record})
                print(json.dumps(record), flush=True)
    after = predict_metrics(observer, cached_batches(validation_pool), pre, prepared=True)
    # Reject total collapse before spending time on policy training and simulation.
    accepted = all(t["recall"] >= .5 and t["specificity"] >= .5 for t in after["targets"]) and after["macro_balanced_accuracy"] >= .7
    after.update(status="PASS" if accepted else "INSUFFICIENT_OBSERVER_LEARNING",
                 warmup_steps=args.warmup_steps, batch_size=32, learning_rate=.001,
                 elapsed_seconds=time.monotonic() - started, config=asdict(cfg))
    write_json(destination / "validation.json", after)
    save_file({key: tensor.detach().cpu().contiguous() for key, tensor in observer.state_dict().items()},
              str(destination / "observer.safetensors"))
    write_json(destination / "observer_config.json", asdict(cfg))
    write_json(destination / "status.json", {"status": "complete" if accepted else "validation_failed", **after})
    assert accepted, "Observer did not learn both classes on held-out episodes; do not run policy comparison yet"


def train_arm(args):
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from finetune_recovery_policy import verify_policy_weights
    arm = args.mode
    destination = args.run / arm
    destination.mkdir(parents=True, exist_ok=True)
    final = destination / "pretrained_model"
    assert not final.exists(), "Refuse to overwrite trained policy"
    warm = args.run / "observer_warmup"
    assert read_json(warm / "validation.json")["status"] == "PASS"
    cfg, pre, _ = processors("cuda")
    seed_all()
    base = SmolVLAPolicy.from_pretrained(BASELINE, config=cfg, strict=True, local_files_only=True)
    write_json(destination / "initial_weight_check.json", verify_policy_weights(base))
    observer_cfg = ObserverConfig(**read_json(warm / "observer_config.json"))
    observer_cfg.conditioning_gate = int(arm == "candidate")
    policy = StateObserverPolicy(base, observer_cfg).cuda()
    policy.observer.load_state_dict(load_file(str(warm / "observer.safetensors")), strict=True)
    assert not policy.observer.condition_projection.weight.detach().count_nonzero()
    assert not policy.observer.condition_projection.bias.detach().count_nonzero()
    train, held_out = split_episodes()
    dataset = HistoryDataset(args.labels, train)
    data_loader = loader(dataset, batch=16, shuffle=True, workers=args.workers)
    validation = HistoryDataset(args.labels, held_out, frame_stride=5, labelled_only=True)
    validation_loader = loader(validation, batch=32, workers=args.workers)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in base.parameters() if p.requires_grad], "lr": 1e-5, "initial_lr": 1e-5},
        {"params": policy.observer.parameters(), "lr": 1e-4, "initial_lr": 1e-4}],
        betas=(.9, .95), eps=1e-8, weight_decay=1e-10)
    seed_all()  # Match policy noise/time streams after constructor and loader initialization.
    stream = batches(data_loader)
    sample_hash = hashlib.sha256()
    random_hash = hashlib.sha256()
    started = time.monotonic()
    manifest = {"initial_policy_sha256": ORIGINAL_SHA,
                "dataset_manifest_sha256": sha(args.run / "dataset_manifest.json"),
                "training_steps": args.steps, "training_seed": 1000, "batch_size": 16,
                "learning_rate": {"policy": 1e-5, "observer": 1e-4, "warmup_steps": 200, "end_ratio": .1},
                "checkpoint_selection": "last fixed additional step only",
                "observer_warmup_steps": args.warmup_steps,
                "observer_initial_sha256": sha(warm / "observer.safetensors"),
                "aux_label_sha256": sha(args.labels),
                "train_episode_indices": train, "aux_validation_episode_indices": held_out,
                "conditioning_enabled": bool(observer_cfg.conditioning_gate),
                "conditioning_gate": observer_cfg.conditioning_gate,
                "chunk_size": 50, "n_action_steps": 50, "frame_rate": 15,
                "base_loss_protocol": "Course SmolVLA unchanged (including padding behavior)",
                "aux_loss_weight": observer_cfg.aux_loss_weight,
                "label_scope": "Sparse human/assistant RGB annotations on T1,T3,T7 training scenes only; all other auxiliary labels unknown. No evaluation videos or simulator state used for labels.",
                "started_at": now()}
    write_json(destination / "training_manifest.json", manifest)
    with (destination / "metrics.jsonl").open("w") as log:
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
                              policy_lr=optimizer.param_groups[0]["lr"], observer_lr=optimizer.param_groups[1]["lr"])
                log.write(json.dumps(record, allow_nan=False) + "\n"); log.flush()
                write_json(destination / "status.json", {"status": "training", **record})
                print(json.dumps(record), flush=True)
    observer_check = predict_metrics(policy.observer, validation_loader, pre)
    write_json(destination / "observer_validation.json", observer_check)
    checkpoint = policy.save_pretrained(final)
    copy_processors(final)
    manifest.update(finished_at=now(), elapsed_seconds=time.monotonic() - started,
                    sample_order_sha256=sample_hash.hexdigest(), first_20_noise_time_sha256=random_hash.hexdigest(),
                    max_torch_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
                    source_sha256={name: sha(Path(__file__).parent / name) for name in
                                   ("state_observer_policy.py", "state_observer_data.py", "train_state_observer.py")},
                    processor_sha256={path.name: sha(path) for path in final.glob("policy_*")})
    write_json(final / "training_manifest.json", manifest)
    write_json(destination / "training_manifest.json", manifest)
    write_json(destination / "status.json", {"status": "complete", "steps": args.steps,
               "checkpoint": str(final), "model_sha256": checkpoint["base_model_sha256"],
               "observer_sha256": checkpoint["observer_model_sha256"], "finished_at": now()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["cpu-check", "warmup", "control", "candidate"], required=True)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--labels", type=Path, default=RUN / "labels.npz")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    assert args.steps >= 1 and args.warmup_steps >= 1
    cancelled(args.run)
    if args.mode == "cpu-check":
        cpu_check(args)
        return
    validate_source_manifest(args.run / "dataset_manifest.json")
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(14 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    if args.mode == "warmup":
        warmup(args)
    else:
        train_arm(args)


if __name__ == "__main__":
    main()
