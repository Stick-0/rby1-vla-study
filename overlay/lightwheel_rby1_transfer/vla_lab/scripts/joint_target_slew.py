"""Pure NumPy arm-target slew limit and checks; no simulator or policy imports."""
import argparse
import json
import math

import numpy as np


def step_limit(speed, fps):
    speed, fps = float(speed), float(fps)
    if not math.isfinite(speed) or not math.isfinite(fps) or speed <= 0 or fps <= 0:
        raise ValueError("Joint target speed and control FPS must be finite and positive")
    return speed / fps


def arm_vector(values, label):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (14,) or not np.isfinite(values).all():
        raise ValueError(f"{label} must contain 14 finite arm targets")
    return values


def checked_limits(limits):
    limits = np.asarray(limits, dtype=np.float64)
    if limits.shape != (14, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] > limits[:, 1]):
        raise ValueError("Arm joint limits must be finite ordered pairs with shape (14, 2)")
    return limits


def check_previous_target(previous, limits):
    previous, limits = arm_vector(previous, "Previous applied target"), checked_limits(limits)
    # A limit-external initial target would make the hardware-limit projection
    # incompatible with the slew bound. Refuse rather than silently changing reset.
    if np.any(previous < limits[:, 0]) or np.any(previous > limits[:, 1]):
        raise ValueError("Previous applied arm target is outside joint limits")
    return previous


def limit_arm_target(raw_arm, previous_arm_targets, speed=0.8, fps=15):
    """Limit each joint relative to its previous applied TARGET, never measured q."""
    raw = arm_vector(raw_arm, "Raw arm target")
    previous = arm_vector(previous_arm_targets, "Previous applied target")
    limit = step_limit(speed, fps)
    return np.clip(raw, previous - limit, previous + limit)


def validate_applied_target(raw_arm, previous_arm_targets, limited_arm, applied_arm, limits, speed=0.8, fps=15):
    """Validate the final targets after the unchanged simulator finger_step clips limits."""
    raw = arm_vector(raw_arm, "Raw arm target")
    limits = checked_limits(limits)
    previous = check_previous_target(previous_arm_targets, limits)
    limited, applied = arm_vector(limited_arm, "Slew-limited target"), arm_vector(applied_arm, "Applied target")
    expected_limited = limit_arm_target(raw, previous, speed, fps)
    expected_applied = np.clip(expected_limited, limits[:, 0], limits[:, 1])
    if not np.array_equal(limited, expected_limited) or not np.array_equal(applied, expected_applied):
        raise ValueError("Applied arm targets differ from slew limit followed by simulator joint limits")
    delta, raw_delta = applied - previous, raw - previous
    limit = step_limit(speed, fps)
    if np.max(np.abs(delta)) > limit + 1e-12:
        raise ValueError("Applied arm-target step exceeds the joint target speed limit")
    return {"raw_delta_max_rad": float(np.max(np.abs(raw_delta))),
            "applied_delta_max_rad": float(np.max(np.abs(delta))),
            "raw_to_applied_max_rad": float(np.max(np.abs(raw - applied))),
            "slew_limited_joint_count": int(np.count_nonzero(raw != limited)),
            "joint_limit_clipped_joint_count": int(np.count_nonzero(limited != applied)),
            "step_limit_rad": limit, "cap_verified": True}


def self_test():
    checks = []
    previous = np.linspace(-0.6, 0.6, 14)
    bounds = np.tile([-2.0, 2.0], (14, 1))
    limit = step_limit(0.8, 15)
    raw = previous + np.tile([1.0, -1.0], 7)
    applied = limit_arm_target(raw, previous)
    assert np.allclose(applied - previous, np.tile([limit, -limit], 7), rtol=0, atol=1e-15)
    checks.append("positive_and_negative_cap_for_all_14_joints")
    near = previous + np.linspace(-limit / 2, limit / 2, 14)
    assert np.array_equal(limit_arm_target(near, previous), near)
    checks.append("below_cap_targets_are_exactly_unchanged")
    assert np.array_equal(limit_arm_target(previous, previous), previous)
    checks.append("stationary_targets_are_exactly_unchanged")
    # Measured q can lag arbitrarily: changing q cannot affect this target-only API.
    measured_q = previous - 1.5
    assert not np.allclose(applied, limit_arm_target(raw, measured_q))
    assert np.array_equal(limit_arm_target(raw, previous), applied)
    checks.append("reference_is_previous_applied_target_not_measured_q")
    validate_applied_target(raw, previous, applied, applied, bounds)
    checks.append("actual_applied_target_validated")
    edge_previous, edge_raw = np.full(14, 1.99), np.full(14, 8.0)
    limited = limit_arm_target(edge_raw, edge_previous)
    final = np.clip(limited, bounds[:, 0], bounds[:, 1])
    diagnostic = validate_applied_target(edge_raw, edge_previous, limited, final, bounds)
    assert diagnostic["joint_limit_clipped_joint_count"] == 14 and diagnostic["cap_verified"]
    checks.append("simulator_joint_limit_projection_preserves_cap")
    target = previous.copy()
    for _ in range(25):
        last = target.copy()
        target = limit_arm_target(raw, last)
        validate_applied_target(raw, last, target, target, bounds)
    assert np.array_equal(target, raw)
    checks.append("repeated_steps_converge_without_overshoot")
    original, previous_copy = raw.copy(), previous.copy()
    limit_arm_target(raw, previous)
    assert np.array_equal(raw, original) and np.array_equal(previous, previous_copy)
    checks.append("inputs_never_mutated")
    failures = [
        ("reject_zero_speed", lambda: limit_arm_target(raw, previous, 0)),
        ("reject_nonfinite_speed", lambda: limit_arm_target(raw, previous, float("nan"))),
        ("reject_zero_fps", lambda: limit_arm_target(raw, previous, fps=0)),
        ("reject_nonfinite_action", lambda: limit_arm_target(np.full(14, np.nan), previous)),
        ("reject_wrong_arm_dimension", lambda: limit_arm_target(raw[:13], previous)),
        ("reject_limit_external_reset", lambda: check_previous_target(np.full(14, 3.0), bounds)),
        ("reject_wrong_actual_application", lambda: validate_applied_target(raw, previous, applied, applied + 0.1, bounds)),
    ]
    for label, operation in failures:
        try:
            operation()
        except ValueError:
            checks.append(label)
        else:
            raise AssertionError(f"Invalid input was accepted: {label}")
    return {"status": "PASS", "checks": checks, "check_count": len(checks),
            "joint_target_speed_rad_s": 0.8, "control_fps": 15, "step_limit_rad": limit,
            "simulator_started": False, "gpu_used": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(self_test(), indent=2))
