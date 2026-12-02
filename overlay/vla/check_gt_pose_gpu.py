#!/usr/bin/env python3
"""Real-model GT forward/backward and strict loader check, no optimizer updates."""
import gc
import tempfile
from pathlib import Path
import torch
from train_gt_pose import processors, pose_config, seed_all, loader, copy_processors
from gt_pose_data import RUN, BASELINE, ORIGINAL_SHA, GTPoseDataset, unpack_batch, sha, write_json
from gt_pose_features import FEATURE_SCHEMA_SHA256
from gt_pose_policy import GTPosePolicy, load_gt_pose_policy
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from finetune_recovery_policy import verify_policy_weights


def main():
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(14 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    seed_all()
    cfg, pre, _ = processors("cuda")
    dataset = GTPoseDataset(RUN / "gt_pose.npz", [0])
    ordinary, inputs = unpack_batch(pre(next(iter(loader(dataset, batch=2, workers=0)))))
    base = SmolVLAPolicy.from_pretrained(BASELINE, config=cfg, strict=True, local_files_only=True)
    weight_check = verify_policy_weights(base)
    policy = GTPosePolicy(base, pose_config(1)).cuda().eval()
    noise = base.model.sample_noise((2, 50, 32), torch.device("cuda"))
    sample_time = torch.tensor([.3, .6], device="cuda")
    with torch.no_grad():
        expected, _ = base.forward(ordinary, noise=noise, time=sample_time)
        actual, _ = policy(ordinary, **inputs, noise=noise, time=sample_time)
    assert abs(float(expected) - float(actual)) <= 1e-7, "Zero GT initialization changed base action loss"
    policy.train()
    loss, _ = policy(ordinary, **inputs, noise=noise, time=sample_time)
    loss.backward()
    projection_grad = float(policy.conditioning_projection.weight.grad.norm())
    assert projection_grad > 0, "GT projection has no action-loss gradient"
    policy.zero_grad(set_to_none=True)
    policy.eval()
    # A nonzero projection verifies roundtrip preserves the new branch.
    with torch.no_grad():
        policy.conditioning_projection.weight.fill_(.001)
        expected_state, _ = policy._condition(ordinary, **inputs)
        expected_state = expected_state["observation.state"].cpu()
    with tempfile.TemporaryDirectory(prefix="gt-gpu-roundtrip-", dir=RUN) as temporary:
        folder = Path(temporary)
        policy.save_pretrained(folder)
        copy_processors(folder)
        del policy, base
        gc.collect(); torch.cuda.empty_cache()
        loaded, _ = load_gt_pose_policy(folder, device="cuda", expected_schema_sha256=FEATURE_SCHEMA_SHA256)
        with torch.no_grad():
            actual_state, _ = loaded._condition(ordinary, **inputs)
            action = loaded.select_action(ordinary, **inputs, noise=noise)
        assert torch.equal(actual_state["observation.state"].cpu(), expected_state)
        assert action.shape == (2, 16) and torch.isfinite(action).all()
    assert sha(BASELINE / "model.safetensors") == ORIGINAL_SHA
    write_json(RUN / "gpu_preflight.json", {"status": "PASS", "optimizer_updates": 0,
               "base_weight_check": weight_check, "initial_action_loss_equal": True,
               "real_condition_projection_gradient_norm": projection_grad,
               "strict_roundtrip_equal": True, "select_action_shape": list(action.shape),
               "torch_peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3})
    print("REAL_MODEL_GT_GPU_PREFLIGHT_PASS", flush=True)


if __name__ == "__main__":
    main()
