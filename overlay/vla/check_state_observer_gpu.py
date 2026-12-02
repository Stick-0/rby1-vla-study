#!/usr/bin/env python3
"""Real-model smoke check, without optimizer updates or simulator execution."""
import gc
import tempfile
from pathlib import Path
import torch
from train_state_observer import processors, observer_config, seed_all, loader, copy_processors
from state_observer_data import RUN, BASELINE, ORIGINAL_SHA, HistoryDataset, unpack_batch, sha, write_json
from state_observer_policy import StateObserverPolicy, load_observer_policy
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from finetune_recovery_policy import verify_policy_weights

torch.set_num_threads(4)
assert torch.cuda.is_available()
torch.cuda.set_per_process_memory_fraction(14 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
seed_all()
cfg, pre, _ = processors("cuda")
dataset = HistoryDataset(RUN / "labels.npz", [0], labelled_only=True)
ordinary, inputs = unpack_batch(pre(next(iter(loader(dataset, batch=2, workers=0)))))
base = SmolVLAPolicy.from_pretrained(BASELINE, config=cfg, strict=True, local_files_only=True)
weight_check = verify_policy_weights(base)
policy = StateObserverPolicy(base, observer_config(RUN / "labels.npz", 1)).cuda().eval()
noise = base.model.sample_noise((2, 50, 32), torch.device("cuda"))
sample_time = torch.tensor([.3, .6], device="cuda")
with torch.no_grad():
    expected, _ = base.forward(ordinary, noise=noise, time=sample_time)
    _, actual = policy(ordinary, **inputs, noise=noise, time=sample_time)
assert abs(float(expected) - actual["loss_action"]) <= 1e-7, "Initial wrapped policy changed original action loss"
policy.train()
loss, metrics = policy(ordinary, **inputs, noise=noise, time=sample_time)
loss.backward()
assert policy.observer.condition_projection.weight.grad is not None
assert policy.observer.condition_projection.weight.grad.abs().sum() > 0
assert policy.observer.auxiliary_head.weight.grad.abs().sum() > 0
projection_grad = float(policy.observer.condition_projection.weight.grad.norm())
policy.zero_grad(set_to_none=True)
policy.eval()
with torch.no_grad():
    expected_observer = policy.observer(inputs["history_images"], inputs["history_states"], inputs["history_valid"])["probabilities"].cpu()
with tempfile.TemporaryDirectory(prefix="observer-gpu-roundtrip-", dir=RUN) as temporary:
    folder = Path(temporary)
    manifest = policy.save_pretrained(folder)
    copy_processors(folder)
    del policy, base
    gc.collect(); torch.cuda.empty_cache()
    loaded, _ = load_observer_policy(folder, device="cuda")
    with torch.no_grad():
        actual_observer = loaded.observer(inputs["history_images"], inputs["history_states"], inputs["history_valid"])["probabilities"].cpu()
        action = loaded.select_action(ordinary, **{key: value for key, value in inputs.items()
                                                  if key not in ("aux_targets", "aux_valid")}, noise=noise)
    assert torch.equal(actual_observer, expected_observer)
    assert action.shape == (2, 16) and torch.isfinite(action).all()
assert sha(BASELINE / "model.safetensors") == ORIGINAL_SHA
write_json(RUN / "gpu_preflight.json", {"status": "PASS", "optimizer_updates": 0,
           "base_weight_check": weight_check, "initial_action_loss_equal": True,
           "real_condition_projection_gradient_norm": projection_grad,
           "strict_roundtrip_equal": True, "select_action_shape": list(action.shape),
           "torch_peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
           "aux_valid_count": metrics["aux_valid_count"]})
print("REAL_MODEL_GPU_PREFLIGHT_PASS", flush=True)
