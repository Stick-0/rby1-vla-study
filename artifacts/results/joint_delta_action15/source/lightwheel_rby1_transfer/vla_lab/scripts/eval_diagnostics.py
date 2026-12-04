"""Copy cached success-evaluator inputs without advancing evaluation state.

Call ``capture_success`` immediately after the evaluator's existing update and
before its existing success break. It never refreshes physics, updates the
success latch, evaluates predicates, calls the policy, or draws random values.
``capture_success_metadata`` records static geometry once per task, allowing
predicate components to be reconstructed offline from the cached snapshots.

For a final physics-state observation after the last failed action, the caller
may perform one ``success.refresh()`` and then use phase
``post_action_refresh_only``. The helper explicitly marks the old predicate and
latch as stale with respect to that refreshed state. This is diagnostic data,
not an additional evaluation tick or an opportunity to change success labels.
"""

from collections.abc import Mapping
import math
from types import SimpleNamespace


SCHEMA_VERSION = 1
POST_ACTION_PHASE = "post_action_refresh_only"


def _plain(value, path, errors):
    """Detached JSON-compatible copy; no rounding of stored numeric precision."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            errors.append({"field": path, "error": "non-finite numeric value"})
            return None
        return value
    if isinstance(value, Mapping):
        return {str(k): _plain(v, f"{path}.{k}", errors) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v, f"{path}[{i}]", errors) for i, v in enumerate(value)]
    if isinstance(value, SimpleNamespace):
        return _plain(vars(value), path, errors)
    # NumPy scalars/arrays and PyTorch tensors expose tolist(). Success caches
    # are CPU tensors; detach ensures no autograd relationship is retained.
    if hasattr(value, "tolist"):
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        return _plain(value.tolist(), path, errors)
    errors.append({"field": path, "error": f"unsupported type: {type(value).__name__}"})
    return None


def _capture(reader, path, errors):
    try:
        return _plain(reader(), path, errors)
    except Exception as exc:
        errors.append({"field": path, "error": f"{type(exc).__name__}: {exc}"})
        return None


def capture_success(success, control_step, phase):
    """Return a JSON-serializable copy of already-cached predicate inputs.

    Recommended phases are ``post_update_pre_action``,
    ``post_update_terminal_success``, and ``post_action_refresh_only``. The
    caller owns phase accuracy. Unknown phase strings are preserved and their
    predicate/state alignment is reported as unknown.

    ``capture_errors`` must be checked by the caller. Errors in diagnostics are
    returned as data so they cannot silently change the policy rollout. Raw
    predicate/label/latch fields always describe the most recent existing
    update, even for a post-action refresh-only snapshot.
    """
    errors = []
    known_aligned = phase in ("post_update_pre_action", "post_update_terminal_success")
    result = {
        "schema_version": SCHEMA_VERSION,
        "task": getattr(success, "task_id", None),
        "control_step": int(control_step),
        "phase": str(phase),
        "coordinate_frame": "world",
        "quaternion_order": "wxyz",
        "cached_predicate_matches_snapshot": False if phase == POST_ACTION_PHASE else (True if known_aligned else None),
        "capture_performs_refresh": False,
        "capture_performs_success_update": False,
        "snapshot": _capture(success.snapshot, "snapshot", errors),
        "latch": {},
        "capture_errors": errors,
    }
    for key in ("raw_predicate", "success_original", "ever_success"):
        result[key] = _capture(lambda key=key: getattr(success, key), key, errors)
    for key in ("_success_flag", "_success_cache", "_success_count", "_start_success_check_count"):
        result["latch"][key] = _capture(
            lambda key=key: getattr(success.context, key), f"latch.{key}", errors
        )
    result["latch"]["episode_length_buf"] = _capture(
        lambda: success.env.episode_length_buf, "latch.episode_length_buf", errors
    )
    if phase == POST_ACTION_PHASE:
        result["stale_predicate_note"] = (
            "Snapshot follows a refresh only after the last action; raw_predicate, "
            "success_original, ever_success, snapshot.predicate and latch still "
            "refer to the preceding pre-action update. No new success tick ran."
        )
    return result


def capture_success_metadata(success):
    """Copy static geometry, names and predicate provenance for offline use.

    No body getters or geometry methods are invoked. This evaluator's layout
    randomization moves object poses, which are captured in each snapshot; its
    fixture interior regions and local object dimensions remain fixed.
    """
    errors = []
    result = {
        "schema_version": SCHEMA_VERSION,
        "task": getattr(success, "task_id", None),
        "coordinate_frame": "world",
        "quaternion_order": "wxyz",
        "numeric_precision": "cached evaluator tensors, no diagnostic rounding",
        "mapping": _capture(lambda: success.mapping, "mapping", errors),
        "scene_env_origins": _capture(lambda: success.scene.env_origins, "scene_env_origins", errors),
        "geometry": {},
        "context_bindings": {},
        "capture_errors": errors,
    }
    geometry = getattr(success, "geometry", {})
    for name, geom in geometry.items():
        values = vars(geom)
        result["geometry"][name] = {
            key: _capture(lambda key=key: values[key], f"geometry.{name}.{key}", errors)
            for key in (
                "name", "half", "size", "center", "horizontal_radius", "region_path",
                "regions", "joint_order", "door_joint_names", "pos", "scale", "root_rotation",
            )
            if key in values
        }
    context = getattr(success, "context", SimpleNamespace())
    for key in (
        "top_joint_name", "top_drawer_joint_name", "bottom_drawer_joint_name",
        "bowl_target", "plate", "basket", "akita_black_bowl",
        "akita_black_bowl_middle", "akita_black_bowl_back", "alphabet_soup",
        "tomato_sauce", "drawer", "microwave", "stove", "ketchup",
    ):
        if not hasattr(context, key):
            continue
        value = getattr(context, key)
        # Fixture bindings must reference geometry names, not live articulations.
        value = value if isinstance(value, str) else getattr(value, "name", None)
        result["context_bindings"][key] = _plain(value, f"context_bindings.{key}", errors)
    return result
