"""Measured, early failure prefixes for a NEW recovery curriculum (CPU only).

The stored actions are absolute joint/gripper commands, not expert labels. Replay
actions [0:N] on a fresh training layout; evaluate the resulting live observations
with evaluate_case. Only a passed gate permits oracle handoff. Source eval seeds
are provenance, NEVER training reset seeds. Source trajectories do not establish
that replay will fail safely on a new layout. The collector must additionally
enforce no resets/teleports, no self contact, and original task success after
recovery; the entire induction prefix is audit-only, excluded from BC targets.

trace[N] is the state after N actions (eval trace is pre-action). The catalog
never requests the unobserved state after the source's last action.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

BASE = Path(__file__).resolve().parent
DEFAULT_ROOTS = ((BASE / "runs/eval_smolvla_t1_t10", 50),
                 (BASE / "runs/eval_smolvla_action10_n25_20261127", 10))
TASKS = {
    "T1": ("plate", ("bowl",), .065),
    "T2": ("plate", ("bowl",), .08),
    "T3": ("basket", ("ketchup",), .10),
    "T8": ("back_bowl", ("middle_bowl",), .14),
    "T10": ("basket", ("alphabet_soup", "tomato_sauce"), .10),
}
KINDS = ("missed_grasp", "lost_grasp", "misplaced")


def _runs(mask: np.ndarray, length: int) -> np.ndarray:
    """End indices of complete true runs, never satisfied by a single frame."""
    if len(mask) < length:
        return np.empty(0, dtype=int)
    return np.flatnonzero(np.convolve(mask.astype(int), np.ones(length, dtype=int),
                                     mode="valid") == length) + length - 1


def _gate(task: str, kind: str) -> dict[str, Any]:
    radius = TASKS[task][2]
    return {
        "kind": kind, "stable_frames": 3, "approach_m": .11,
        "closed_opening_max": .50, "closed_frames": 3,
        "tcp_rise_min_m": .06, "miss_lift_max_m": .03,
        "lift_before_loss_min_m": .045, "drop_from_peak_min_m": .035,
        "current_lift_max_m": .025, "separation_min_m": .13,
        "goal_radius_m": radius,
        "misplaced_goal_outer_m": max(.18, 1.7 * radius),
        "released_opening_min": .65,
        "misplaced_settle_frames": 6, "misplaced_settle_range_max_m": .012,
        "object_height_min_m": .70, "object_xy_shift_max_m": .35,
        "goal_motion_max_m": .06,
        "max_frames_after_closure": 300,
        "original_success_must_be_false": True,
        "note": "Diagnostic failure proxy; never a substitute for original task success. Bounds are explicit engineering gates applied to measured source traces, not inferred causal parameters.",
    }


def evaluate_case(case: dict[str, Any], trace: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply the SAME state-history gate to source and new-layout live traces.

    Uses eval trace keys (tcp_left/right, open_left/right, object/goal positions).
    If supplied, success_original/raw_predicate and self_contact booleans are
    honored. Their absence is reported, not interpreted as evidence of safety.
    The collector MUST check the actual original success predicate separately.
    """
    out: dict[str, Any] = {"passed": False, "metrics": {}, "reasons": []}
    if len(trace) < 7:
        out["reasons"] = ["insufficient_history"]
        return out
    g = case.get("gate") or _gate(case["task"], case["kind"])
    obj, goal, side, kind = case["object"], case["goal_object"], case["side"], case["kind"]
    try:
        p = np.asarray([r[obj] for r in trace], dtype=float)
        q = np.asarray([r[goal] for r in trace], dtype=float)
        tcp = np.asarray([r["tcp_" + side] for r in trace], dtype=float)
        opened = np.asarray([r["open_" + side] for r in trace], dtype=float)
        if p.shape != (len(trace), 3) or q.shape != p.shape or tcp.shape != p.shape:
            raise ValueError("position shape")
        if not all(np.isfinite(a).all() for a in (p, q, tcp, opened)):
            raise ValueError("nonfinite trace")
    except (KeyError, ValueError, TypeError) as exc:
        out["reasons"] = ["invalid_trace:" + str(exc)]
        return out
    dist = np.linalg.norm(tcp - p, axis=1)
    goal_xy = np.linalg.norm(p[:, :2] - q[:, :2], axis=1)
    lift = p[:, 2] - p[0, 2]
    peak = np.maximum.accumulate(lift)
    shift = np.linalg.norm(p[:, :2] - p[0, :2], axis=1)
    goal_motion = np.linalg.norm(q - q[0], axis=1)
    near = np.flatnonzero(dist <= g["approach_m"])
    m = out["metrics"]
    m.update({"frame": len(trace) - 1, "prefix_seconds": (len(trace) - 1) / 15,
              "max_lift_m": float(peak[-1]), "current_lift_m": float(lift[-1]),
              "drop_from_peak_m": float(peak[-1] - lift[-1]),
              "current_object_xy_shift_m": float(shift[-1]),
              "max_object_xy_shift_m": float(shift.max()),
              "current_goal_xy_m": float(goal_xy[-1]),
              "min_goal_xy_m": float(goal_xy.min()),
              "current_tcp_object_m": float(dist[-1]),
              "min_tcp_object_m": float(dist.min()),
              "goal_motion_m": float(goal_motion.max()),
              "current_object_z_m": float(p[-1, 2]),
              "current_gripper_opening": float(opened[-1]),
              "source_raw_predicate_available": "raw_predicate" in trace[-1],
              "source_original_success_available": "success_original" in trace[-1]})
    if not len(near):
        out["reasons"].append("no_observed_approach")
        return out
    approach = int(near[0])
    closed = _runs(opened[approach:] <= g["closed_opening_max"], g["closed_frames"])
    m["approach_frame"] = approach
    if not len(closed):
        out["reasons"].append("no_observed_sustained_closure_after_approach")
        return out
    closure = int(approach + closed[0])
    m["closure_verified_frame"] = closure
    rise = np.zeros(len(trace), dtype=float)
    rise[closure:] = tcp[closure:, 2] - np.minimum.accumulate(tcp[closure:, 2])
    m["tcp_rise_after_closure_m"] = float(rise[-1])
    if len(trace) - 1 - closure > g["max_frames_after_closure"]:
        out["reasons"].append("event_too_late_after_closure")
    if closure >= len(trace) - g["stable_frames"]:
        out["reasons"].append("not_enough_post_closure_history")
    # Guard all earlier prefix positions as well: a returned object does not erase a fall.
    if np.min(p[:, 2]) < g["object_height_min_m"]:
        out["reasons"].append("object_below_recovery_height")
    if shift.max() > g["object_xy_shift_max_m"]:
        out["reasons"].append("object_displacement_exceeds_bound")
    if goal_motion.max() > g["goal_motion_max_m"]:
        out["reasons"].append("receptacle_displaced")
    if goal_xy[0] <= g["goal_radius_m"]:
        out["reasons"].append("object_initially_at_goal_proxy")
    if any(bool(r.get("success_original", False)) for r in trace):
        out["reasons"].append("task_already_succeeded")
    if bool(trace[-1].get("raw_predicate", False)):
        out["reasons"].append("current_original_raw_predicate_true")
    if any(bool(r.get("self_contact", False)) for r in trace):
        out["reasons"].append("self_contact_observed")
    recent = slice(-g["stable_frames"], None)
    separated = dist >= g["separation_min_m"]
    if kind == "missed_grasp":
        condition = ((peak < g["miss_lift_max_m"]) &
                     (rise >= g["tcp_rise_min_m"]) & separated &
                     (goal_xy > 1.25 * g["goal_radius_m"]))
    elif kind in ("lost_grasp", "misplaced"):
        peak_frame = int(np.argmax(lift))
        m["peak_lift_frame"] = peak_frame
        if closure >= peak_frame:
            out["reasons"].append("lift_precedes_verified_grasp_closure")
        condition = ((peak >= g["lift_before_loss_min_m"]) &
                     (peak - lift >= g["drop_from_peak_min_m"]) &
                     (lift <= g["current_lift_max_m"]) & separated)
        if kind == "lost_grasp":
            # Loss well outside the destination; avoid mistaking normal lowering for failure.
            condition &= goal_xy > g["misplaced_goal_outer_m"]
        else:
            tail = p[-g["misplaced_settle_frames"]:]
            settle_range = float(np.linalg.norm(tail - tail[0], axis=1).max())
            m["misplaced_settle_range_m"] = settle_range
            if settle_range > g["misplaced_settle_range_max_m"]:
                out["reasons"].append("misplaced_object_still_moving")
            condition &= ((goal_xy > g["goal_radius_m"]) &
                          (goal_xy <= g["misplaced_goal_outer_m"]) &
                          (opened >= g["released_opening_min"]))
    else:
        out["reasons"].append("unknown_kind")
        return out
    if not bool(np.all(condition[recent])):
        out["reasons"].append("failure_state_not_sustained")
    out["passed"] = not out["reasons"]
    return out


def _diagnostic_rows(z: Any, tr: list[dict[str, Any]]) -> None:
    if "diagnostics" not in z.files:
        return
    # Read only aligned pre-action records. Terminal refresh does not rerun the predicate.
    diagnostics = [json.loads(str(x)) for x in z["diagnostics"]]
    aligned = [d for d in diagnostics if d.get("phase") == "post_update_pre_action"]
    if len(aligned) != len(tr):
        raise ValueError("diagnostics/trace alignment mismatch")
    for i, (d, row) in enumerate(zip(aligned, tr)):
        if int(d["control_step"]) != i + 1 or d.get("capture_errors"):
            raise ValueError("diagnostic frame mismatch or capture error")
        row["raw_predicate"] = bool(d["raw_predicate"])
        row["success_original"] = bool(d["success_original"])


def build_cases(roots: tuple = DEFAULT_ROOTS, max_per_task: int = 8) -> list[dict[str, Any]]:
    """Return diverse validated actual-failure sources, with no simulator imports."""
    candidates = []
    for root_arg, action_steps in roots:
        root = Path(root_arg).expanduser().resolve()
        for task, (goal, objects, radius) in TASKS.items():
            episodes = json.loads((root / task / "episodes.json").read_text())
            for ep in episodes:
                if ep["success"] or ep.get("self_contact_frames"):
                    continue
                path = root / task / f"episode_seed{ep['seed']}.npz"
                with np.load(path, allow_pickle=False) as z:
                    if bool(z["success"].item()):
                        raise ValueError(f"failure metadata disagrees with NPZ: {path}")
                    actions = z["actions"]
                    tr = [json.loads(str(x)) for x in z["trace"]]
                    if actions.shape != (len(tr), 16) or not np.isfinite(actions).all():
                        raise ValueError(f"invalid action/trace shapes: {path}")
                    if int(ep.get("n_action_steps", action_steps)) != action_steps:
                        raise ValueError(f"source action interval mismatch: {path}")
                    _diagnostic_rows(z, tr)
                for obj in objects:
                    side = "right" if obj == "tomato_sauce" else "left"
                    # T10's second object legitimately begins later; still cut immediately
                    # at its own failure, never near the 1296-frame terminal timeout.
                    max_prefix = min(len(tr) - 1, 600 if task == "T10" else 300)
                    for kind in KINDS:
                        case = {"task": task, "object": obj, "side": side,
                                "goal_object": goal, "kind": kind,
                                "module": "build_failure_catalog_pickplace", "gate": _gate(task, kind)}
                        for n in range(7, max_prefix + 1):
                            result = evaluate_case(case, tr[:n + 1])
                            if not result["passed"]:
                                continue
                            # No episode-source commands become BC action targets.
                            cmd_closed = actions[:n, 15 if side == "left" else 14] <= .5
                            if not np.any(cmd_closed):
                                continue
                            case.update({
                                "id": f"{task}_a{action_steps}_seed{ep['seed']}_{obj}_{kind}_f{n}",
                                "source_path": str(path), "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                "source_seed": int(ep["seed"]), "source_n_action_steps": action_steps,
                                "source_failed": True, "source_self_contact_frames": ep.get("self_contact_frames", {}),
                                "prefix_frames": n, "prefix_action_indices": [0, n - 1],
                                "gate_trace_index": n, "source_total_actions": len(actions),
                                "source_metrics": result["metrics"], "source_gate_verified": True,
                                "source_closed_command_frames": int(cmd_closed.sum()),
                                "training_role": "audit_only_failure_prefix",
                                "live_gate_required": True,
                                "recovery_handoff": "Freeze scene; reobserve current objects; run task oracle corrective suffix. Preserve already completed independent objects (especially T10).",
                            })
                            candidates.append(case)
                            break
    selected = []
    for task in TASKS:
        pool = [c for c in candidates if c["task"] == task]
        chosen: list[dict] = []
        # First cover object x failure kind, preferring full diagnostics, then
        # diversify action intervals and source seeds without duplicating sources.
        groups = sorted({(c["object"], c["kind"]) for c in pool})
        for obj, kind in groups:
            group = [c for c in pool if (c["object"], c["kind"]) == (obj, kind)]
            group.sort(key=lambda c: (not c["source_metrics"]["source_raw_predicate_available"], c["prefix_frames"], c["source_seed"]))
            chosen.append(group[0])
        for interval in (50, 10):
            for c in sorted(pool, key=lambda c: (c["prefix_frames"], c["source_seed"], c["object"])):
                if len(chosen) >= max_per_task:
                    break
                if c["source_n_action_steps"] != interval:
                    continue
                if any(x["source_path"] == c["source_path"] for x in chosen):
                    continue
                chosen.append(c)
        if len(chosen) < 2:
            raise ValueError(f"fewer than two validated failure sources for {task}")
        selected.extend(chosen[:max_per_task])
    return selected


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--max-per-task", type=int, default=8)
    args = p.parse_args()
    if args.max_per_task < 2:
        p.error("--max-per-task must be at least 2")
    cases = build_cases(max_per_task=args.max_per_task)
    doc = {"schema_version": 1, "cases": cases,
           "counts": dict(Counter(c["task"] for c in cases)),
           "index_semantics": "Replay actions[0:prefix_frames]; gate on live trace[0:prefix_frames+1]. Source trace[N] is post N actions / pre action N.",
           "training_seeds": "Allocate fresh training seeds; never use source eval seeds or reset to their layouts.",
           "bc_export": "Only verified corrective oracle suffix; induction actions and failed/normal ungated attempts remain audit-only.",
           "limitation": "This curriculum is informed by previous evaluation logs. Those eval seeds are a development comparison, not a pristine untouched holdout; use fresh evaluation seeds for an independent check."}
    data = json.dumps(doc, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(data)
        print(json.dumps({"output": str(args.output), "counts": doc["counts"]}))
    else:
        print(data, end="")


if __name__ == "__main__":
    main()
