#!/usr/bin/env python3
"""Read-only CPU preflight for baseline + induced corrective raw demonstrations.

Never exports, trains, changes source files, or starts a simulator. A PASS is an
admission check on recorded evidence, not a fresh physical success measurement.
Use --tasks T1 --expected-recovery 1 for a pilot; use the defaults for all 500.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime
import fcntl
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import types

import numpy as np

BASE = Path(__file__).resolve().parent
PROJECT = BASE.parent / "lightwheel_rby1_transfer"
sys.path[:0] = [str(PROJECT / "scripts"), str(PROJECT / "vla_lab/scripts")]
import failure_recovery_io as io
import prepare_failure_recovery_mix as baseline
import rby1_format as R

TASKS = [f"T{i}" for i in range(1, 11)]


def require(value, message):
    if not value:
        raise ValueError(message)


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def source_hashes(mapping, run_dir):
    require(isinstance(mapping, dict) and bool(mapping), "Missing collection source hashes")
    required = {str(BASE / name) for name in ("failure_recovery_io.py", "build_failure_catalog_pickplace.py", "build_failure_catalog_articulated.py")}
    required |= {str(PROJECT / "vla_lab/scripts" / name) for name in
                 ("collect_failure_recovery.py", "oracle_recovery.py", "oracle_recovery_pickplace.py",
                  "oracle_recovery_articulated.py", "oracle.py", "recovery_recorder.py", "sim_env.py")}
    require(required <= set(mapping), "Collection source inventory is incomplete")
    for name, digest in mapping.items():
        require(Path(name).is_absolute() and len(digest) == 64, "Invalid source hash mapping")
        require(Path(name).is_relative_to(BASE.parent), "Source outside repository")
    # Each episode must match ONE complete immutable version, not a mixture of
    # matching individual files from unrelated launches. Current sources may
    # legitimately change after a successful pilot.
    roots = [Path(run_dir) / "source_versions"]
    roots.extend(p for p in Path(run_dir).glob("*/source_versions") if p not in roots)
    for root in roots:
        for version in sorted(root.glob("*")):
            if version.is_symlink() or not version.is_dir():
                continue
            paths = {name: version / Path(name).relative_to(BASE.parent) for name in mapping}
            if all(p.is_file() and not p.is_symlink() and io.sha(p) == mapping[name] for name, p in paths.items()):
                return {"version": str(version), "paths": paths}
    raise ValueError("No single immutable source version matches this collection")


def recorded_gate(case, trace, sources):
    name = "build_failure_catalog_pickplace.py" if case["task"] in {"T1", "T2", "T3", "T8", "T10"} else "build_failure_catalog_articulated.py"
    path = sources["paths"][str(BASE / name)]
    module = types.ModuleType("verified_failure_gate")
    module.__file__ = str(path)
    # Avoid import machinery writing __pycache__ into the immutable snapshot.
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    result = module.evaluate_case(case, trace)
    require(type(result.get("passed")) is bool, "Failure gate lacks boolean result")
    return result


def source_window_evidence(case, recording, sources, margin=45):
    """Independently rebuild eligible source times, preserving absent diagnostics.

    Uses the episode's frozen gate implementation. A source state after M
    actions is trace[M]; the final action has no observed successor if trace
    and actions have equal lengths. Never invent that terminal observation.
    """
    trace = [json.loads(str(x)) for x in recording["trace"]]
    start = case["prefix_frames"]
    require(type(start) is int and start > 0 and margin == 45, "Invalid catalog/window bound")
    end = min(start + margin, len(trace)-1, len(recording["actions"]))
    require(start <= end, "No observed source window")
    available = "diagnostics" in recording
    require(available or case["source_n_action_steps"] == 50,
            "Only legacy action50 evidence may lack raw-success diagnostics")
    diagnostics = [json.loads(str(x)) for x in recording["diagnostics"]] if available else None
    if available:
        require(len(diagnostics) > end, "Source diagnostics do not cover replay window")
    eligible, prior = {}, False
    for frame in range(end+1):
        if available:
            d = diagnostics[frame]
            require(d.get("phase") == "post_update_pre_action" and d.get("control_step") == frame+1
                    and not d.get("capture_errors"), "Misaligned/invalid source diagnostic")
            require(all(type(d[k]) is bool for k in ("raw_predicate", "success_original", "ever_success")),
                    "Missing boolean source success diagnostics")
            require(all(k in d["latch"] for k in ("_success_flag", "_success_cache")), "Missing source latch state")
            prior |= any(d[k] for k in ("raw_predicate", "success_original", "ever_success"))
            prior |= any(bool(np.asarray(d["latch"][k]).any()) for k in ("_success_flag", "_success_cache"))
            trace[frame]["raw_predicate"] = d["raw_predicate"]
            trace[frame]["success_original"] = d["success_original"]
        if frame >= start and not prior:
            gate = recorded_gate(case, trace[:frame+1], sources)
            if gate["passed"]:
                eligible[frame] = {"source_gate": gate, "source_raw_diagnostics_available": available,
                                   "source_has_no_prior_success": True if available else None}
    require(start in eligible, "Catalog cut has prior source success or fails its unchanged gate")
    return {"catalog_frame": start, "maximum_frame": max(eligible), "requested_bound_frame": end,
            "eligible_states": eligible, "source_raw_diagnostics_available": available}


def validate_replay_window(case, recording, handoff, live_trace, sources):
    """Verify actual M and earliest jointly passing state; retain legacy M=N."""
    selected = handoff["frame"]
    window = handoff.get("replay_window")
    new_source = str(BASE / "failure_replay_window.py") in sources["paths"]
    require((window is not None) == new_source, "Replay-window metadata/source version mismatch")
    if window is None:
        require(selected == case["prefix_frames"], "Legacy handoff must equal the original catalog frame")
        source_trace = [json.loads(str(x)) for x in recording["trace"][:selected+1]]
        require(recorded_gate(case, source_trace, sources)["passed"] is True, "Original legacy source gate failed")
        source_evidence = source_window_evidence(case, recording, sources)["eligible_states"][selected]
        return {"mode": "legacy_fixed_catalog_frame", "catalog_frame": selected, "selected_frame": selected,
                "source_raw_diagnostics_available": source_evidence["source_raw_diagnostics_available"],
                "source_has_no_prior_success": source_evidence["source_has_no_prior_success"],
                "source_prior_success_check": "independently verified from original evidence; legacy handoff has no window metadata"}
    expected = source_window_evidence(case, recording, sources)
    require(type(selected) is int and selected in expected["eligible_states"], "Selected source handoff is not eligible")
    expected_metadata = {key:expected[key] for key in ("catalog_frame", "maximum_frame", "requested_bound_frame")}
    expected_metadata.update(selected_frame=selected, **expected["eligible_states"][selected])
    require(window == expected_metadata, "Recorded replay-window evidence differs from source")
    require(len(live_trace) == selected+1, "Live state must follow exactly M source actions")
    require(recorded_gate(case, live_trace, sources)["passed"] is True, "Live gate at selected M failed")
    for frame in sorted(expected["eligible_states"]):
        if frame >= selected:
            break
        require(not recorded_gate(case, live_trace[:frame+1], sources)["passed"],
                f"Earlier jointly passing handoff skipped at frame {frame}")
    return {"mode": "earliest_source_and_live_gate", **window,
            "source_eligible_frames": sorted(expected["eligible_states"]), "earliest_joint_pass_verified": True}


@lru_cache(maxsize=1)
def model_joint_limit_evidence():
    """Same CPU USD/Pinocchio model used by TaskEnv; no simulator is started."""
    import kinematics
    import project_paths
    model = kinematics.build_rby()
    names = R.NAMES[:14]
    indexes = [model.model.joints[model.model.getJointId(name)].idx_q for name in names]
    lower = model.model.lowerPositionLimit[indexes].copy()
    upper = model.model.upperPositionLimit[indexes].copy()
    layers = sorted({str(Path(layer.realPath).resolve()) for layer in model.stage.GetUsedLayers() if layer.realPath})
    evidence = {"model_asset": str(Path(kinematics.RBY).resolve()), "joint_names": names,
                "lower_radians": lower.tolist(), "upper_radians": upper.tolist(),
                "composed_usd_layer_sha256": {path:io.sha(path) for path in layers},
                "model_loader_sha256": {str(Path(module.__file__).resolve()):io.sha(module.__file__)
                                        for module in (kinematics, project_paths)},
                "hash_scope": "Model loader and composed USD layers read at validation; legacy collector metadata did not hash these assets at collection time"}
    return lower, upper, evidence


def validate_policy_arm_prefix(observed, source_actions, sources):
    """Eval logs pre-clip policy commands; audit records actual post-clip targets.

    Both collector and evaluator call TaskEnv.finger_step(), whose final clip
    affects arms as well as fingers. Compare the exact float32 actuator targets,
    not a relaxed tolerance on different pre-/post-controller quantities.
    """
    frozen_env = sources["paths"][str(PROJECT / "vla_lab/scripts/sim_env.py")]
    tree = ast.parse(frozen_env.read_text())
    task_env = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "TaskEnv")
    finger_step = next(node for node in task_env.body if isinstance(node, ast.FunctionDef) and node.name == "finger_step")
    expected_clip = ast.parse("self.target = np.clip(self.target, self.limits[:, 0], self.limits[:, 1])").body[0]
    require(ast.dump(finger_step.body[-1], include_attributes=False) == ast.dump(expected_clip, include_attributes=False),
            "Frozen controller no longer uses the verified all-joint clip")
    lower, upper, evidence = model_joint_limit_evidence()
    commands = np.asarray(source_actions, dtype=np.float64)
    require(commands.shape == observed.shape and commands.shape[1:] == (14,), "Policy prefix arm shape mismatch")
    expected64 = np.clip(commands, lower, upper)
    expected = expected64.astype(np.float32)
    require(observed.dtype == np.float32 and np.array_equal(observed, expected),
            "Logged policy arm prefix differs from exact model-limited actuator targets")
    changed = commands != expected64
    stored_changed = commands.astype(np.float32) != expected
    return {"transform": "np.clip(source policy arms float64, model lower/upper limits).astype(float32)",
            "exact_actuator_targets": True, "clipped_joint_values": int(changed.sum()),
            "clipped_action_frames": int(np.any(changed, axis=1).sum()),
            "changed_float32_joint_values": int(stored_changed.sum()),
            "maximum_clip_delta_radians": float(np.abs(commands-expected64).max(initial=0)),
            "maximum_stored_delta_radians": float(np.abs(commands.astype(np.float32)-expected).max(initial=0)),
            "frozen_controller": str(frozen_env), "frozen_controller_sha256": io.sha(frozen_env),
            "model_evidence": evidence}


def frame_names(path, count, cameras):
    expected = {f"{i:06d}.png" for i in range(count)}
    for camera in cameras:
        require(Path(camera).name == camera, "Unsafe camera path")
        directory = path / camera
        require(not directory.is_symlink(), f"Linked image directory: {directory}")
        require({p.name for p in directory.iterdir()} == expected, f"Missing/extra images: {directory}")
        require(all(not p.is_symlink() and p.is_file() for p in directory.iterdir()), "Linked/non-file image")


def suffix_identity(path, audit, provenance, handoff):
    """Prove no failed prefix, changed targets, pixels, state or label enters BC."""
    metadata, full_metadata = io.read(path / "episode.json"), io.read(audit / "episode.json")
    subset, full = arrays(path / "trajectory.npz"), arrays(audit / "trajectory.npz")
    cut, start, end = (provenance[k] for k in
                       ("training_start_frame", "expert_handoff_frame", "training_end_exclusive"))
    require(all(type(x) is int for x in (cut, start, end)), "Non-integer suffix boundary")
    require(0 < start <= cut < end - 30 and cut - start < 16, "Invalid suffix boundary")
    require(end == full_metadata["frames"] and end-cut == metadata["frames"], "Frame boundary mismatch")
    require(provenance["audit_only_initial_correction_frames"] == cut-start, "Audit correction offset mismatch")
    require(set(subset) == set(full), "Array key loss at suffix extraction")
    require(all(len(v) == end and np.isfinite(v).all() for v in full.values()), "Invalid full audit arrays")
    require(all(np.array_equal(v, full[k][cut:]) for k, v in subset.items()), "Suffix numeric identity failed")
    expert = full["recovery.is_expert"]
    commands = full["action.gripper_command"]
    require(expert.shape == (end, 1) and commands.shape == (end, 2), "Expert/command shape mismatch")
    require(np.all(expert[:start] == 0) and np.all(expert[start:] == 1), "Policy/expert boundary mismatch")
    require(set(np.unique(commands)).issubset({0, 1}), "Nonbinary gripper command")
    require(np.array_equal(R.action16(subset["action"], metadata["joint_names"])[:, -2:],
                           subset["action.gripper_command"]), "Export would change binary gripper labels")
    # The selected boundary is the first exact one, never an unexplained omission.
    for before in range(start, cut):
        require(not np.array_equal(R.action16(full["action"][before:], metadata["joint_names"])[:, -2:],
                                   commands[before:]), "Earlier command-exact suffix boundary was skipped")
    full_states, states = lines(audit / "success_state.jsonl"), lines(path / "success_state.jsonl")
    require(len(full_states) == end and states == full_states[cut:], "Success snapshot identity failed")
    require(not any(bool(s["predicate"]) or bool(s["success_original"]) for s in full_states[:cut+1]),
            "Success or predicate already active at handoff")
    require(full_states[-1]["predicate"] is True and full_states[-1]["success_original"] is True,
            "Final measured predicate is false")
    expected_initial = dict(handoff["correction_initial_states"][str(cut)])
    require(expected_initial["joint_names"] == metadata["joint_names"]
            and np.allclose(expected_initial["joint_positions"], subset["observation.state"][0], atol=1e-7, rtol=0)
            and np.isclose(expected_initial["simulation_time"], subset["observation.sim_time"][0, 0], atol=1e-8, rtol=0),
            "Measured suffix initial joints/clock differ from first observation")
    expected_initial.update(physical_initial_state_source="measured at suffix start; use full audit prefix for dynamic replay",
                            physical_handoff_frame=start, suffix_start_frame=cut)
    require(io.read(path / "initial_state.json") == expected_initial, "Suffix initial state changed")
    require(io.read(path / "handoff_state.json") == handoff, "Handoff state differs from full audit")
    require(metadata["cameras"] == full_metadata["cameras"], "Camera schema changed")
    frame_names(path, end-cut, metadata["cameras"])
    frame_names(audit, end, full_metadata["cameras"])
    image_digest = hashlib.sha256()
    for camera in metadata["cameras"]:
        for local, source in enumerate(range(cut, end)):
            dest, original = path / camera / f"{local:06d}.png", audit / camera / f"{source:06d}.png"
            digest = io.sha(original)
            if not os.path.samestat(dest.stat(), original.stat()):
                require(io.sha(dest) == digest, f"Suffix image identity failed: {dest}")
            image_digest.update(f"{camera}/{local:06d}:{digest}\n".encode())
    return {"cut": cut, "handoff": start, "frames": end-cut,
            "all_camera_frames_sha256": image_digest.hexdigest(), "all_arrays_identical": True,
            "all_snapshots_identical": True, "binary_commands_exact": True}


def validate_recovery(path, task_root, row, catalog, catalog_sha, baseline_seeds, run_dir):
    from replay_success_original import replay
    metadata = io.read(path / "episode.json")
    provenance = io.read(path / "failure_recovery_provenance.json")
    require(metadata.get("failure_recovery") == provenance, "Metadata/provenance mismatch")
    require(metadata.get("eligible_for_training") is True and metadata.get("training_segment") == "expert_corrective_suffix",
            "Incorrect training eligibility")
    require(metadata["task"] == task_root.name and path.name == "episode-"+metadata["episode_id"], "Episode identity mismatch")
    require(provenance["failed_policy_actions_in_training"] == provenance["resets_within_episode"] == 0
            and provenance["binary_gripper_commands_exact"] is True, "Unsafe label/reset provenance")
    audit = Path(provenance["full_audit"]).resolve()
    require(audit.parent == (task_root / "failure_audit_raw").resolve() and audit.name.startswith("episode-"),
            "Full failed-prefix audit must be outside exportable oracle_raw")
    require(not (task_root / "failure_audit_raw").is_symlink() and not audit.is_symlink(), "Linked audit path")
    require(audit != path and str(audit) == str(Path(row["audit"]).resolve()), "Journal audit mismatch")
    full_meta = io.read(audit / "episode.json")
    require(full_meta.get("mix_origin") == "failure_reproduction_audit" and full_meta.get("eligible_for_training") is False,
            "Full audit must remain ineligible for training")
    require(full_meta.get("reset_within_episode") is False, "Reset declared in full audit")
    require(metadata.get("source_sha256") == full_meta.get("source_sha256"), "Collection source mapping mismatch")
    sources = source_hashes(full_meta["source_sha256"], run_dir)
    require(full_meta["catalog_sha256"] == metadata["catalog_sha256"] == catalog_sha, "Catalog changed since collection")
    if "source_sha256_collection" in row:
        require(row["source_sha256_collection"] == full_meta["source_sha256"], "Journal code source mismatch")
    case = provenance["case"]
    require(case == catalog[case["id"]] == io.read(audit / "failure_case.json"), "Case differs from catalog")
    require(case["task"] == task_root.name and case["id"] == row["case_id"], "Case task/ID mismatch")
    require(io.sha(case["source_path"]) == case["source_sha256"] == row["source_sha256"], "Failure source changed")
    require(row["source_path"] == case["source_path"], "Journal source path mismatch")
    require(case["source_seed"] >= 100000, "Unexpected failure evidence seed")
    handoff = io.read(audit / "handoff_state.json")
    start = provenance["expert_handoff_frame"]
    seed = handoff["training_seed"]
    require(seed == row["training_seed"] and 0 <= seed < 10000 and seed not in baseline_seeds,
            "Training seed overlaps baseline/evaluation or differs from journal")
    require(io.read(audit / "initial_state.json")["layout"]["seed"] == seed
            and io.read(path / "initial_state.json")["layout"]["seed"] == seed, "Training layout seed mismatch")
    require(handoff["frame"] == start == row["prefix_frames"], "Failure prefix length mismatch")
    require(handoff["case_id"] == case["id"] and handoff["raw_predicate"] is False
            and handoff["success_latch_active"] is False, "Dirty success handoff")
    trace = lines(audit / "reproduction_trace.jsonl")
    require(len(trace) == start+1, "Failure trace/action boundary mismatch")
    gate = recorded_gate(case, trace, sources)
    require(gate["passed"] is True and gate == provenance["gate"] == handoff["gate"]
            == row["gate"] == io.read(audit / "reproduction_gate.json"), "Measured failure gate changed or failed")
    require(not any(bool(r.get("success_original")) or bool(r.get("raw_predicate"))
                    or bool(r.get("self_contact")) for r in trace), "Unsafe/successful failure trace")
    source = arrays(case["source_path"])
    window_validation = validate_replay_window(case, source, handoff, trace, sources)
    for record in (row, provenance):
        if "replay_window" in record:
            require(record["replay_window"] == handoff.get("replay_window"), "Copied replay-window provenance differs")
    full = arrays(audit / "trajectory.npz")
    arm_idx, _ = R._idx(full_meta["joint_names"])
    prefix_validation = validate_policy_arm_prefix(full["action"][:start, arm_idx], source["actions"][:start, :14], sources)
    require(np.array_equal(full["action.gripper_command"][:start], (source["actions"][:start, 14:] > .5).astype(np.float32)),
            "Logged policy gripper prefix differs from failure source")
    require(io.sha(audit / "trajectory.npz") == provenance["full_trajectory_sha256"], "Full audit numeric source changed")
    summary = io.read(audit / "recovery_summary.json")
    if "replay_window" in summary:
        require(summary["replay_window"] == handoff.get("replay_window"), "Summary replay-window provenance differs")
    require(summary["training_seed"] == seed and summary["case"] == case and summary["gate"] == gate
            and summary["handoff_frame"] == start and summary["final_raw_predicate"] is True
            and summary["resets_within_episode"] == 0 and not summary["self_contacts"], "Recovery summary invalid")
    require(row.get("resets_within_episode") == 0 and not row.get("self_contacts"), "Journal reset/contact violation")
    require(summary["expert_frames"] == full_meta["frames"]-start, "Expert frame count mismatch")
    identity = suffix_identity(path, audit, provenance, handoff)
    require(row["frames"] == identity["frames"], "Journal suffix frame count mismatch")
    io.validate_raw(audit, "failure_reproduction_audit")
    io.validate_raw(path, "induced_recovery")
    return {"episode": str(path), "audit": str(audit), "task": task_root.name, "training_seed": seed,
            "case_id": case["id"], "mix_origin": "induced_recovery", "status": "PASS",
            "verified_source_version": sources["version"],
            "replay_window_validation": window_validation,
            "policy_arm_prefix_validation": prefix_validation,
            "identity": identity, "full_audit_success_replay": replay(audit), "suffix_success_replay": replay(path),
            "trajectory_sha256": io.sha(path / "trajectory.npz")}


def check(dataset_root, run_dir, tasks, expected_recovery):
    from replay_success_original import replay
    dataset_root, run_dir = Path(dataset_root).resolve(), Path(run_dir).resolve()
    manifest = io.read(run_dir / "baseline_selection.json")
    require(manifest["status"] == "complete" and manifest["validation"]["status"] == "PASS", "Incomplete baseline preparation")
    selection = manifest["selection"]
    require(baseline.json_sha(selection) == manifest["selection_sha256"], "Baseline selection SHA mismatch")
    require(Path(selection["dataset_root"]).resolve() == dataset_root, "Dataset does not match selection")
    catalog_path = run_dir / "catalog.json"
    catalog_data = io.read(catalog_path)
    catalog = {c["id"]: c for c in catalog_data["cases"]}
    require(len(catalog) == len(catalog_data["cases"]), "Duplicate catalog case IDs")
    report = {"schema": "failure-recovery-mix-preflight-v1", "status": "PASS",
              "checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
              "dataset_root": str(dataset_root), "run_dir": str(run_dir), "tasks": tasks,
              "baseline_per_task": 25, "expected_recovery_per_task": expected_recovery,
              "catalog_sha256": io.sha(catalog_path), "selection_sha256": manifest["selection_sha256"],
              "verification": "Full source SHA, numeric/pixel/snapshot identity, measured gates, CPU official success replay",
              "export_performed": False, "training_performed": False, "results": []}
    for task in tasks:
        task_root, raw = dataset_root / task, dataset_root / task / "oracle_raw"
        require(raw.is_dir() and not raw.is_symlink(), f"Missing/linked raw root: {raw}")
        with (raw / ".collection.lock").open("r") if (raw / ".collection.lock").exists() else _no_lock() as lock:
            if lock:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            require(not list(raw.glob("pending-*")) and not list(raw.glob(".baseline-building-*")), "Uncommitted training raw data")
            episodes = sorted(raw.glob("episode-*"))
            require(all(x.is_dir() and not x.is_symlink() for x in episodes), "Invalid raw episode directory")
            origins = Counter(io.read(x / "episode.json").get("mix_origin") for x in episodes)
            require(origins == Counter({"baseline": 25, "induced_recovery": expected_recovery}), f"{task}: expected exact25+{expected_recovery}, got {dict(origins)}")
            selected = selection["tasks"][task]
            require(io.sha(selected["source_journal"]) == selected["source_journal_sha256"], "Baseline source journal changed")
            history = Path(selection["source_root"]) / task / "oracle/meta/keyboard_episodes.json"
            require(io.sha(history) == selected["source_export_history_sha256"], "Baseline export history changed")
            records = {str(Path(r["destination_raw"]).resolve()): r for r in selected["selected"]}
            actual_baseline = {str(x.resolve()) for x in episodes if io.read(x / "episode.json")["mix_origin"] == "baseline"}
            require(actual_baseline == set(records) and len(records) == 25, "Selected baseline IDs changed")
            journal = task_root / "failure_recovery_attempts.jsonl"
            rows = lines(journal) if journal.exists() else []
            seed_start = catalog_data["training_seed_start"]
            require([r["training_seed"] for r in rows] == list(range(seed_start, seed_start+len(rows))), "Candidate journal seed gap/duplicate")
            saved = [r for r in rows if r.get("saved") is True]
            require(len(saved) == expected_recovery, "Saved journal count differs from expected")
            require(all(type(r.get("saved")) is bool and r.get("task") == task for r in rows), "Invalid candidate journal record")
            if task == "T10" and expected_recovery == 25:
                objects = Counter(catalog[r["case_id"]]["object"] for r in saved)
                require(objects == {"alphabet_soup": 13, "tomato_sauce": 12}, f"T10 object quotas not met: {dict(objects)}")
            by_raw = {str(Path(r["raw"]).resolve()): r for r in saved}
            actual_recovery = {str(x.resolve()) for x in episodes if io.read(x / "episode.json")["mix_origin"] == "induced_recovery"}
            require(len(by_raw) == len(saved) and set(by_raw) == actual_recovery, "Journal/raw mismatch")
            task_results = []
            for episode in episodes:
                path = str(episode.resolve())
                if path in records:
                    result = baseline.verify_episode(records[path], manifest["selection_sha256"], full_hashes=True)
                    result["success_replay"] = replay(episode)
                else:
                    result = validate_recovery(episode, task_root, by_raw[path], catalog, report["catalog_sha256"], set(selected["seeds"]), run_dir)
                task_results.append(result)
            report["results"].append({"task": task, "status": "PASS", "origins": dict(origins),
                                      "attempts": len(rows), "audit_only_rejected_attempts": len(rows)-len(saved),
                                      "episodes": task_results})
    report["episodes"] = sum(len(x["episodes"]) for x in report["results"])
    report["frames"] = sum(e.get("frames", e.get("identity", {}).get("frames", 0)) for x in report["results"] for e in x["episodes"])
    return report


class _no_lock:
    def __enter__(self):
        return None
    def __exit__(self, *exc):
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, default=BASE / "datasets/vla_lab_failure_recovery_20261128")
    p.add_argument("--run-dir", type=Path, default=BASE / "runs/failure_recovery_20261128")
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    p.add_argument("--expected-recovery", type=int, choices=range(26), default=25)
    p.add_argument("--output", type=Path, help="Optional new JSON report; never modifies dataset")
    args = p.parse_args()
    require(len(set(args.tasks)) == len(args.tasks), "Duplicate task argument")
    try:
        report = check(args.dataset_root, args.run_dir, args.tasks, args.expected_recovery)
    except Exception as exc:
        report = {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}",
                  "tasks": args.tasks, "expected_recovery_per_task": args.expected_recovery,
                  "export_performed": False, "training_performed": False}
        if args.output:
            io.write(args.output, report)
        print(json.dumps(report, ensure_ascii=False))
        raise SystemExit(1)
    if args.output:
        io.write(args.output, report)
    print(json.dumps({k:v for k,v in report.items() if k != "results"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
