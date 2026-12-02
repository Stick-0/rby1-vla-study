"""Strict normalization checks, allowing unused singleton metadata to round-trip."""
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file


def compare_statistics(original, current, features):
    if original.keys() != current.keys():
        raise RuntimeError("Normalization statistic keys changed")
    scalar_metadata = []
    for key, expected in original.items():
        actual = current[key]
        if expected.dtype != actual.dtype:
            raise RuntimeError(f"Normalization dtype changed: {key}")
        if expected.shape == actual.shape and np.array_equal(expected, actual):
            continue
        feature, statistic = key.rsplit(".", 1)
        # LeRobot's from_tensor_to_numpy converts numel()==1 tensors to Python
        # scalars. A later device move reconstructs shape () rather than (1,).
        # Counts and unconfigured metadata do not enter the normalization formula.
        unused = statistic == "count" or feature not in features
        singleton_shape = {expected.shape, actual.shape} == {(), (1,)}
        if unused and singleton_shape and np.array_equal(expected.reshape(-1), actual.reshape(-1)):
            scalar_metadata.append(key)
        else:
            raise RuntimeError(f"Normalization value or operational shape changed: {key}")
    return {"tensor_count": len(original), "exact_shape_and_value_matches": len(original) - len(scalar_metadata),
            "unused_scalar_shape_changes": scalar_metadata, "all_values_and_dtypes_exact": True}


def verify_checkpoint_processors(checkpoint, baseline):
    checkpoint, baseline = Path(checkpoint), Path(baseline)
    results = {}
    for label in ("policy_preprocessor", "policy_postprocessor"):
        expected = json.loads((baseline / f"{label}.json").read_text())
        actual = json.loads((checkpoint / f"{label}.json").read_text())
        if expected != actual:
            raise RuntimeError(f"Processor configuration changed: {label}")
        results[label] = []
        for step in expected["steps"]:
            if step.get("state_file"):
                name = step["state_file"]
                results[label].append(compare_statistics(load_file(baseline / name), load_file(checkpoint / name),
                                                        step["config"].get("features", {})))
    return {"status": "PASS", "normalization_matches_original_checkpoint": True,
            "comparison": "Exact dtype and numeric equality; only unused scalar metadata permits () versus (1,)",
            "processors": results}


def self_test():
    x = np.array([188315], dtype=np.float32)
    compare_statistics({"action.count": x}, {"action.count": x.reshape(())}, {"action": {}})
    compare_statistics({"timestamp.mean": x}, {"timestamp.mean": x.reshape(())}, {"action": {}})
    for old, new, features in (
        ({"action.mean": x}, {"action.mean": x.reshape(())}, {"action": {}}),
        ({"action.count": x}, {"action.count": (x + 1).reshape(())}, {"action": {}}),
        ({"action.count": x}, {"action.count": x.astype(np.float64)}, {"action": {}}),
        ({"timestamp.mean": np.ones((1, 2))}, {"timestamp.mean": np.ones((2,))}, {}),
        ({"action.mean": x}, {}, {"action": {}}),
    ):
        try:
            compare_statistics(old, new, features)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Changed operational statistic was admitted")
    return {"status": "PASS", "checks": 7,
            "coverage": "Unused singleton round-trip accepted; used shape, value, dtype, vector shape and key changes rejected"}
