#!/usr/bin/env python3
"""Validate and compare the completed T1/T3/T7 joint-target slew experiment.

Reads existing evaluations only. A final report is emitted only after all 75
candidate episodes and their saved, actually applied targets pass validation.
"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import html
import json
import math
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
ROOT = next((parent for parent in (HERE, *HERE.parents)
             if (parent / "lightwheel_rby1_transfer/vla_lab/scripts").is_dir()), None)
if ROOT is None:
    raise RuntimeError("Cannot locate repository containing the evaluation sources")
SCRIPTS = ROOT / "lightwheel_rby1_transfer/vla_lab/scripts"
CLASSIFIER = HERE / "failure_analysis.py" if (HERE / "failure_analysis.py").is_file() else SCRIPTS / "failure_analysis.py"
sys.path.insert(0, str(CLASSIFIER.parent))
from failure_analysis import classify

TASKS = ["T1", "T3", "T7"]
SEEDS = list(range(100000, 100025))
SPEED, FPS = 0.8, 15.0
CAP = SPEED / FPS
TOLERANCE = 2e-7
BASELINE = ROOT / "vla/runs/eval_smolvla_t1_t10"
POLICY = ROOT / "vla/runs/smolvla_t1_t10/checkpoints/025000/pretrained_model"
STAGES = {"approach": "접근", "grasp": "파지·들기", "transport": "운반", "place": "배치·조작", "timeout": "종료 후보"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ci(k, n):
    require(n > 0 and 0 <= k <= n, "Invalid binomial counts")
    return [0.0 if k == 0 else float(beta.ppf(.025, k, n - k + 1)),
            1.0 if k == n else float(beta.ppf(.975, k + 1, n - k))]


def paired_statistics(before, after):
    require(len(before) == len(after) and len(before) > 0, "Paired observations must have equal nonzero length")
    table = Counter((bool(a), bool(b)) for a, b in zip(before, after))
    gained, lost = table[False, True], table[True, False]
    discordant = gained + lost
    p = 1.0 if not discordant else min(1.0, 2 * sum(math.comb(discordant, j) for j in range(min(gained, lost) + 1)) / 2**discordant)
    n, old, new = len(before), sum(before), sum(after)
    return {"episodes": n, "baseline_successes": int(old), "candidate_successes": int(new),
            "baseline_rate": old / n, "candidate_rate": new / n, "rate_difference_pp": 100 * (new - old) / n,
            "baseline_ci95": ci(old, n), "candidate_ci95": ci(new, n),
            "both_success": table[True, True], "both_failure": table[False, False],
            "failure_to_success": gained, "success_to_failure": lost,
            "mcnemar_exact_two_sided_p": p, "discordant_pairs": discordant}


def describe(values, threshold=None):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    require(np.isfinite(values).all(), "Non-finite metric")
    result = {"count": int(values.size), "median": None, "p95": None, "maximum": None}
    if values.size:
        result.update(median=float(np.median(values)), p95=float(np.percentile(values, 95)), maximum=float(values.max()))
    if threshold is not None:
        count = int(np.count_nonzero(values > threshold))
        result.update(threshold=threshold, above_count=count, above_fraction=count / values.size if values.size else None)
    return result


def jump_summary(actions, replans):
    maximum = np.abs(np.diff(actions[:, :14], axis=0)).max(axis=1)
    boundary = np.asarray(replans, dtype=bool)[1:]
    return {"all": describe(maximum, CAP + TOLERANCE), "boundary": describe(maximum[boundary], CAP + TOLERANCE),
            "within_chunk": describe(maximum[~boundary], CAP + TOLERANCE)}


def validate_applied(data, label="episode"):
    required = {"actions", "applied_actions", "previous_arm_targets", "initial_arm_targets", "arm_joint_limits",
                "action_replan", "joint_target_speed_rad_s", "control_fps", "slew_reference",
                "slew_limited_joints", "joint_limit_clipped_joints", "applied_arm_target_deltas"}
    require(required <= set(data), f"{label}: incomplete applied-action instrumentation: {required - set(data)}")
    raw = np.asarray(data["actions"], dtype=np.float64)
    applied = np.asarray(data["applied_actions"], dtype=np.float64)
    prev = np.asarray(data["previous_arm_targets"], dtype=np.float64)
    limits = np.asarray(data["arm_joint_limits"], dtype=np.float64)
    initial = np.asarray(data["initial_arm_targets"], dtype=np.float64)
    n = len(raw)
    require(n > 0 and raw.shape == applied.shape == (n, 16) and prev.shape == (n, 14), f"{label}: invalid target shapes")
    require(limits.shape == (14, 2) and initial.shape == (14,), f"{label}: invalid limit/reset target shapes")
    require(all(np.isfinite(a).all() for a in (raw, applied, prev, limits, initial)), f"{label}: non-finite targets")
    require(np.all(limits[:, 0] <= limits[:, 1]), f"{label}: inverted joint limits")
    require(float(data["joint_target_speed_rad_s"]) == SPEED and float(data["control_fps"]) == FPS,
            f"{label}: slew speed/control frequency changed")
    require(str(data["slew_reference"]) == "previous_applied_arm_target", f"{label}: wrong slew reference")
    require(np.allclose(prev[0], initial, rtol=0, atol=TOLERANCE)
            and np.allclose(prev[1:], applied[:-1, :14], rtol=0, atol=TOLERANCE), f"{label}: previous target chain broken")
    require(np.all(prev >= limits[:, 0] - TOLERANCE) and np.all(prev <= limits[:, 1] + TOLERANCE),
            f"{label}: previous targets outside joint limits")
    limited = np.clip(raw[:, :14], prev - CAP, prev + CAP)
    expected = np.clip(limited, limits[:, 0], limits[:, 1])
    require(np.allclose(applied[:, :14], expected, rtol=0, atol=TOLERANCE), f"{label}: actual target differs from declared slew/limits")
    require(np.array_equal(applied[:, 14:], raw[:, 14:]), f"{label}: gripper policy output was modified")
    delta = applied[:, :14] - prev
    require(np.max(np.abs(delta)) <= CAP + TOLERANCE, f"{label}: applied target exceeds slew limit")
    require(np.allclose(data["applied_arm_target_deltas"], delta, rtol=0, atol=TOLERANCE), f"{label}: recorded applied delta mismatch")
    expected_slew = np.abs(raw[:, :14] - limited) > TOLERANCE
    expected_limit = np.abs(limited - expected) > TOLERANCE
    for key, expected_mask in [("slew_limited_joints", expected_slew), ("joint_limit_clipped_joints", expected_limit)]:
        mask = np.asarray(data[key])
        require(mask.shape == (n, 14) and mask.dtype == np.bool_, f"{label}: invalid {key}")
        # A producer may flag sub-tolerance floating point differences. Every
        # material change must be flagged and every flag must reflect a change.
        distance = np.abs(raw[:, :14] - limited) if key == "slew_limited_joints" else np.abs(limited - expected)
        require(np.all(mask[expected_mask]) and np.all(distance[mask] > 0), f"{label}: wrong {key}")
    replans = np.asarray(data["action_replan"])
    require(replans.dtype == np.bool_ and replans.shape == (n,) and np.array_equal(replans, np.arange(n) % 50 == 0),
            f"{label}: actual replanning differs from action50")
    return {"status": "PASS", "actions": n, "speed_rad_s": SPEED, "control_fps": FPS,
            "cap_rad_per_step": CAP, "numeric_tolerance_rad": TOLERANCE,
            "maximum_applied_step_rad": float(np.abs(delta).max()),
            "slew_limited_steps": int(np.any(data["slew_limited_joints"], axis=1).sum()),
            "joint_limit_clipped_steps": int(np.any(data["joint_limit_clipped_joints"], axis=1).sum()),
            "gripper_outputs_unchanged": True, "initial_and_previous_target_chain_verified": True}


def load_task(folder, task, candidate):
    directory = folder / task
    require((directory / "summary.json").is_file(), f"{task}: evaluation is incomplete; no final report")
    summary, rows = read(directory / "summary.json"), read(directory / "episodes.json")
    require(summary["task"] == task and summary["episodes"] == len(rows), f"{task}: summary count/task mismatch")
    require(summary["successes"] == sum(row["success"] for row in rows), f"{task}: summary success mismatch")
    selected = rows if candidate else rows[:25]
    require(len(selected) == 25 and [row["seed"] for row in selected] == SEEDS,
            f"{task}: need exactly the 25 paired seeds, in order; no partial reports")
    require(all(row["task"] == task and type(row["success"]) is bool for row in selected), f"{task}: invalid episode metadata")
    require(Path(summary["policy_path"]).expanduser().resolve() == POLICY.resolve(), f"{task}: original checkpoint not used")
    if candidate:
        require(summary["chunk_size"] == summary["n_action_steps"] == 50, f"{task}: candidate action configuration differs")
        expected_files = {f"episode_seed{seed}.npz" for seed in SEEDS}
        require({p.name for p in directory.glob("episode_seed*.npz")} == expected_files, f"{task}: unexpected episode artifacts")
    episodes, buffers, artifacts = [], [], {}
    for row in selected:
        seed = row["seed"]
        path = directory / f"episode_seed{seed}.npz"
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        raw = np.asarray(data["actions"], dtype=np.float64)
        trace = [json.loads(str(item)) for item in data["trace"]]
        marks = json.loads(str(data["landmarks"])) if "landmarks" in data else {}
        n = len(raw)
        require(n > 0 and raw.shape == (n, 16) and np.isfinite(raw).all() and len(trace) == n,
                f"{task}/{seed}: invalid actions/trace")
        require(bool(data["success"]) == row["success"] and row["steps"] == n + int(row["success"]),
                f"{task}/{seed}: official success or action count mismatch")
        require(1 <= row["steps"] <= summary["horizon_steps"] and
                (row["success"] or row["steps"] == summary["horizon_steps"]), f"{task}/{seed}: invalid termination")
        record = {"task": task, "seed": seed, "success": row["success"], "steps": row["steps"],
                  "actions": n, "wall_seconds": float(row["wall_seconds"]), "sim_seconds": float(row["sim_seconds"])}
        object_key = "ketchup" if task == "T3" else "bowl"
        positions = np.asarray([item[object_key] for item in trace], dtype=np.float64)
        require(positions.shape == (n, 3) and np.isfinite(positions).all(), f"{task}/{seed}: invalid object trace")
        record["max_lift_m"] = float(positions[:, 2].max() - positions[0, 2])
        record["lift_below_3cm"] = record["max_lift_m"] < .03
        if task == "T7":
            drawer = np.asarray([item["StorageFurniture136_Drawer001_joint"] for item in trace])
            record["drawer_final_m"] = float(drawer[-1])
            record["drawer_max_m"] = float(drawer.max())
            record["drawer_final_below_classifier_threshold"] = bool(drawer[-1] < .3 * .2296)
        if not row["success"]:
            record["failure_stage"], record["failure_reason"] = classify(task, trace, marks)
        replans = np.arange(n) % 50 == 0
        buffer = {"raw": raw, "replans": replans}
        if candidate:
            record["applied_validation"] = validate_applied(data, f"{task}/{seed}")
            require(row["chunk_size"] == row["n_action_steps"] == 50 and row["action_count"] == n,
                    f"{task}/{seed}: episode action configuration mismatch")
            diagnostics = [json.loads(str(item)) for item in data["diagnostics"]]
            terminal = json.loads(str(data["terminal_diagnostics"]))
            require(len(diagnostics) == row["steps"] and all(item["task"] == task and
                    item["control_step"] == index + 1 and not item.get("capture_errors")
                    for index, item in enumerate(diagnostics)), f"{task}/{seed}: invalid diagnostic ticks")
            require(not terminal.get("capture_errors"), f"{task}/{seed}: terminal diagnostics failed")
            if row["success"]:
                require(terminal["phase"] == "post_update_terminal_success" and terminal["success_original"] is True,
                        f"{task}/{seed}: success is not the original official predicate")
            else:
                require(terminal["phase"] == "post_action_refresh_only" and terminal["success_original"] is False,
                        f"{task}/{seed}: failure terminal state differs")
            record["raw_predicate_true_frames"] = sum(bool(item.get("raw_predicate")) for item in diagnostics)
            require(record["raw_predicate_true_frames"] == row["raw_predicate_true_frames"], f"{task}/{seed}: predicate counter mismatch")
            buffer.update(applied=np.asarray(data["applied_actions"], dtype=np.float64),
                          previous=np.asarray(data["previous_arm_targets"], dtype=np.float64))
            if "observed_arm_positions" in data:
                actual = np.asarray(data["observed_arm_positions"], dtype=np.float64)
                require(actual.shape == (n, 14) and np.isfinite(actual).all(), f"{task}/{seed}: invalid measured arm positions")
                buffer["observed"] = actual
        episodes.append(record)
        buffers.append(buffer)
        artifacts[path.name] = sha(path)
    artifacts.update({name: sha(directory / name) for name in ("summary.json", "episodes.json")})
    return summary, episodes, buffers, artifacts


def aggregate_jumps(buffers, key):
    pool = {"all": [], "boundary": [], "within_chunk": []}
    for buffer in buffers:
        delta = np.abs(np.diff(buffer[key][:, :14], axis=0)).max(axis=1)
        boundary = buffer["replans"][1:]
        for label, values in [("all", delta), ("boundary", delta[boundary]), ("within_chunk", delta[~boundary])]:
            pool[label].append(values)
    return {name: describe(np.concatenate(values), CAP + TOLERANCE) for name, values in pool.items()}


def condition_metrics(episodes, buffers, candidate=False):
    result = {"episodes": len(episodes), "successes": sum(row["success"] for row in episodes),
              "steps": describe([row["steps"] for row in episodes]),
              "wall_seconds": describe([row["wall_seconds"] for row in episodes]),
              "total_wall_seconds": sum(row["wall_seconds"] for row in episodes),
              "total_sim_seconds": sum(row["sim_seconds"] for row in episodes),
              "total_actions": sum(row["actions"] for row in episodes),
              "max_lift_m": describe([row["max_lift_m"] for row in episodes]),
              "lift_below_3cm_count": sum(row["lift_below_3cm"] for row in episodes),
              "failure_stage_counts": dict(Counter(row["failure_stage"] for row in episodes if not row["success"])),
              "raw_target_jumps_rad": aggregate_jumps(buffers, "raw")}
    if any(row["task"] == "T7" for row in episodes):
        result["t7_drawer_final_below_classifier_threshold"] = sum(row.get("drawer_final_below_classifier_threshold", False) for row in episodes)
    if candidate:
        result["applied_target_jumps_rad"] = aggregate_jumps(buffers, "applied")
        raw_gap = np.concatenate([np.abs(b["raw"][:, :14] - b["previous"]).max(axis=1) for b in buffers])
        applied_delta = np.concatenate([np.abs(b["applied"][:, :14] - b["previous"]).max(axis=1) for b in buffers])
        result["raw_request_from_previous_target_rad"] = describe(raw_gap, CAP + TOLERANCE)
        result["applied_step_from_previous_target_rad"] = describe(applied_delta, CAP + TOLERANCE)
        result["slew_limited_steps"] = sum(row["applied_validation"]["slew_limited_steps"] for row in episodes)
        result["joint_limit_clipped_steps"] = sum(row["applied_validation"]["joint_limit_clipped_steps"] for row in episodes)
        result["failures_never_reached_raw_predicate"] = sum(not row["success"] and row["raw_predicate_true_frames"] == 0 for row in episodes)
        measured = [b for b in buffers if "observed" in b]
        result["tracking_observation_episodes"] = len(measured)
        if measured:
            result["previous_target_minus_measured_pre_action_rad"] = describe(np.concatenate([
                np.abs(b["previous"] - b["observed"]).max(axis=1) for b in measured]))
            result["new_target_minus_measured_pre_action_rad"] = describe(np.concatenate([
                np.abs(b["applied"][:, :14] - b["observed"]).max(axis=1) for b in measured]))
    return result


def analyze(run, baseline):
    require(run != baseline, "Candidate and baseline directories must differ")
    require((run / "run.json").is_file(), "Missing experiment provenance")
    require((run / "validation.json").is_file(), "Evaluation validation is not complete; no final report")
    metadata = read(run / "run.json")
    validation = read(run / "validation.json")
    require(validation.get("status") == "PASS" and validation.get("episodes") == 75
            and validation.get("seeds") == SEEDS and validation.get("fixed_seed_set_verified") is True,
            "All 75 paired episodes need a completed validation receipt")
    model_sha = sha(POLICY / "model.safetensors")
    require(metadata.get("model_sha256") == model_sha, "Candidate does not identify the unchanged original model")
    require(validation.get("model_sha256") == model_sha and validation.get("model_unchanged") is True,
            "Completed evaluation does not identify the unchanged original model")
    policy_config = read(POLICY / "config.json")
    require(policy_config["chunk_size"] == policy_config["n_action_steps"] == 50, "Original model action configuration differs")
    all_old, all_new, old_buffers, new_buffers, tasks, artifacts = [], [], [], [], [], {}
    for task in TASKS:
        old_summary, old, old_b, old_hash = load_task(baseline, task, False)
        new_summary, new, new_b, new_hash = load_task(run, task, True)
        require(old_summary["horizon_steps"] == new_summary["horizon_steps"], f"{task}: horizon changed")
        paired = paired_statistics([row["success"] for row in old], [row["success"] for row in new])
        tasks.append({"task": task, "horizon_steps": new_summary["horizon_steps"], "paired": paired,
                      "baseline": condition_metrics(old, old_b), "candidate": condition_metrics(new, new_b, True),
                      "pairs": [{"seed": x["seed"], "baseline": x, "candidate": y} for x, y in zip(old, new)]})
        artifacts[task] = {"baseline": old_hash, "candidate": new_hash}
        all_old.extend(old); all_new.extend(new); old_buffers.extend(old_b); new_buffers.extend(new_b)
    require(len(all_new) == 75, "All 75 candidate episodes must be complete")
    require(sum(row["success"] for row in all_new) == validation["successes"], "Final validation success count differs")
    combined = {"paired": paired_statistics([row["success"] for row in all_old], [row["success"] for row in all_new]),
                "baseline": condition_metrics(all_old, old_buffers), "candidate": condition_metrics(all_new, new_buffers, True)}
    return {"schema": "joint-target-slew-paired-comparison-v1", "status": "PASS",
            "created_at": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
            "run_dir": str(run), "baseline_dir": str(baseline), "policy": str(POLICY), "model_sha256": model_sha,
            "tasks": tasks, "combined": combined, "seeds": SEEDS, "episodes_per_task": 25,
            "parameters": {"joint_target_speed_rad_s": SPEED, "control_fps": FPS, "action_chunk": 50,
                           "joint_target_cap_rad": CAP, "tolerance_rad": TOLERANCE},
            "validation": {"episodes": 75, "all_applied_target_caps_verified": True, "same_checkpoint": True,
                           "same_seeds_and_horizons": True, "official_success_predicate_preserved": True,
                           "complete_candidate_only": True},
            "artifact_sha256": artifacts, "run_metadata_sha256": sha(run / "run.json"),
            "evaluation_validation_sha256": sha(run / "validation.json"), "independent_holdout": False,
            "analysis_source_sha256": sha(Path(__file__)), "classifier_source_sha256": sha(CLASSIFIER),
            "method": {"success_ci": "95% Clopper-Pearson intervals for each condition",
                       "paired_test": "Two-sided exact McNemar binomial test on discordant pairs; unadjusted exploratory p-values",
                       "jump": "max absolute difference across 14 arm targets; inter-action comparisons exclude initial reset-to-first command",
                       "cap_verification": "Includes first applied command against saved initial target; checks previous-target chain, physical limits and unchanged gripper outputs",
                       "lift": "Maximum object center Z minus initial Z from pre-action traces; <3cm is diagnostic, not official grasp success",
                       "tracking": "Pre-action measured arm positions versus previous applied target; current-target gap is a new command demand, not realized post-action error",
                       "baseline_subset": "Only first 25 seeds100000..100024 in T1/T3/T7, never all50 or all10 tasks"},
            "limitations": ["Only three tasks, 25 initial layouts each, one model and one rollout per condition; no repeated-run variability estimate.",
                            "These public evaluation seeds informed the hypothesis: this is a diagnostic pilot, not an independent holdout evaluation.",
                            "The same nominal seeds pair reset configurations; RTX rendering is not bitwise deterministic, and simulator variability/instrumentation remain possible influences.",
                            "Success intervals are per-condition binomial intervals, not a confidence interval for the paired improvement.",
                            "Pooled 75-episode statistics are descriptive across three tasks; shared seeds/task differences can violate independent identical-trial assumptions.",
                            "Failure classification and 3cm lift/drawer thresholds are heuristics, not changes to the official success criterion.",
                            "Boundary/jump statistics pool transitions and are weighted by episode length; success causes early termination.",
                            "Baseline logs contain raw policy targets, not independently captured applied targets or measured arm positions.",
                            "Reduced target jumps alone do not establish improved physical contact, tracking, or task success.",
                            "Wall time includes changed trajectory duration and instrumentation; it is not an isolated inference-latency benchmark."]}


def render(report):
    esc = html.escape
    def number(value, digits=3):
        return "—" if value is None else f"{value:.{digits}f}"
    def rate(k, n):
        return f"{k}/{n} · {100*k/n:.1f}%"
    rows = [*report["tasks"], {"task": "합계", **report["combined"]}]
    success_rows, metric_rows, jump_rows = [], [], []
    for row in rows:
        p, old, new = row["paired"], row["baseline"], row["candidate"]
        success_rows.append(f"<tr><th>{row['task']}</th><td>{rate(p['baseline_successes'],p['episodes'])}<small>95% CI {100*p['baseline_ci95'][0]:.1f}–{100*p['baseline_ci95'][1]:.1f}%</small></td><td>{rate(p['candidate_successes'],p['episodes'])}<small>95% CI {100*p['candidate_ci95'][0]:.1f}–{100*p['candidate_ci95'][1]:.1f}%</small></td><td>{p['rate_difference_pp']:+.1f}%p</td><td>{p['failure_to_success']} / {p['success_to_failure']}</td><td>{p['mcnemar_exact_two_sided_p']:.4f}</td></tr>")
        metric_rows.append(f"<tr><th>{row['task']}</th><td>{old['lift_below_3cm_count']} → {new['lift_below_3cm_count']}</td><td>{number(100*old['max_lift_m']['median'],1)} → {number(100*new['max_lift_m']['median'],1)}</td><td>{old['failure_stage_counts'].get('grasp',0)} → {new['failure_stage_counts'].get('grasp',0)}</td><td>{number(old['steps']['median'],0)} → {number(new['steps']['median'],0)}</td><td>{old['total_wall_seconds']/60:.1f} → {new['total_wall_seconds']/60:.1f}</td></tr>")
        for label, values in [("원본 raw",old['raw_target_jumps_rad']),('제한 조건 raw',new['raw_target_jumps_rad']),('제한 조건 실제 적용',new['applied_target_jumps_rad'])]:
            b, w, all_ = values['boundary'],values['within_chunk'],values['all']
            jump_rows.append(f"<tr><th>{row['task']}</th><td>{label}</td><td>{number(b['median'])} / {number(b['p95'])}</td><td>{number(w['median'])} / {number(w['p95'])}</td><td>{all_['above_count']}/{all_['count']} · {100*(all_['above_fraction'] or 0):.2f}%</td></tr>")
    p = report["combined"]["paired"]
    direction = "증가" if p["rate_difference_pp"] > 0 else "감소" if p["rate_difference_pp"] < 0 else "동일"
    conclusion = f"이 75회 비교에서 성공률은 {p['rate_difference_pp']:+.1f}%p로 {direction}했습니다. 실패→성공 {p['failure_to_success']}회, 성공→실패 {p['success_to_failure']}회입니다."
    if p["mcnemar_exact_two_sided_p"] >= .05:
        conclusion += " 정확 McNemar 검정에서는 5% 기준의 차이 근거가 충분하지 않습니다. 이는 두 설정이 동등함을 입증하지 않습니다."
    else:
        conclusion += " 정확 McNemar 검정의 p값은 0.05 미만이지만, 세 과제와 단일 실행에 대한 탐색 결과입니다."
    cap = report["combined"]["candidate"]
    tracking = "실제 팔 관절 위치는 이 실행에서 별도 기록되지 않았습니다. 목표 변화량만으로 실제 추종 오차를 추정하지 않습니다."
    if cap["tracking_observation_episodes"]:
        v = cap['previous_target_minus_measured_pre_action_rad']
        tracking = f"실제 팔 관절 위치가 {cap['tracking_observation_episodes']}/75회 기록됐습니다. 이전 적용 목표 대비 현재 관측 위치의 최대 관절 오차 median {number(v['median'])}rad / p95 {number(v['p95'])}rad입니다. 원본에는 대응 계측이 없어 조건 간 추종 오차 차이는 계산하지 않습니다."
    return f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>관절 목표 변화율 제한 비교</title>
<style>body{{font:16px/1.65 system-ui,sans-serif;color:#193047;background:#f2f5f7;margin:0}}main{{max-width:1120px;margin:auto;padding:32px 22px}}h1{{font-size:32px}}h2{{margin-top:32px}}section,.lead{{background:white;border:1px solid #dbe3ea;border-radius:10px;padding:22px;margin-top:20px}}.lead{{border-left:5px solid #237b78}}table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{padding:11px;text-align:left;border-bottom:1px solid #dfe6ec}}thead{{background:#edf3f6}}small{{display:block;color:#52677a}}.scroll{{overflow:auto}}code{{font-size:13px;overflow-wrap:anywhere}}.muted{{color:#52677a;font-size:14px}}li{{margin:7px 0}}a{{color:#17677e}}</style><main>
<p class="muted">T1 · T3 · T7 / 원본 025000 체크포인트 / 액션청크 50</p><h1>관절 목표 변화율 0.8rad/s 제한 검증</h1><p>동일 seed100000–100024, 과제당25회. 기존 모델과 성공 판정·horizon을 유지하고 팔 관절 목표의 변화율 제한을 추가한 비교입니다.</p>
<div class="lead"><strong>{conclusion}</strong><p>75회 모두 실제 적용 목표가 주기당 {CAP:.6f}rad 이하이며, 초기 목표와 이전 목표의 연결·관절 한계·그리퍼 출력 보존 검증을 통과했습니다. 이 검증은 동작 품질 개선 자체를 뜻하지 않습니다.</p></div>
<section><h2>같은 초기 배치에서 성공이 바뀐 횟수</h2><div class="scroll"><table><thead><tr><th>과제</th><th>원본</th><th>변화율 제한</th><th>차이</th><th>실패→성공 / 성공→실패</th><th>정확 McNemar p</th></tr></thead><tbody>{''.join(success_rows)}</tbody></table></div><p class="muted">구간은 각 조건의95% Clopper–Pearson 구간입니다. p값은 다중 비교 보정 전 탐색값이며, 합계는 세 과제에 대한 기술통계입니다.</p></section>
<section><h2>파지·들기와 실행 길이</h2><div class="scroll"><table><thead><tr><th>과제</th><th>상승3cm 미달 횟수</th><th>최대 상승 중앙값(cm)</th><th>실패 중 파지 분류</th><th>step 중앙값</th><th>wall time 합계(분)</th></tr></thead><tbody>{''.join(metric_rows)}</tbody></table></div><p>각 칸은 원본 → 제한 조건입니다. 상승 미달은 성공을 포함한 전체 에피소드, 파지 분류는 실패 에피소드에만 적용했습니다. 분류기는 기존 자료와 동일하며 공식 파지/성공 판정이 아닙니다.</p></section>
<section><h2>청크 경계와 실제 적용 목표</h2><div class="scroll"><table><thead><tr><th>과제</th><th>기록 종류</th><th>경계 median / p95(rad)</th><th>내부 median / p95(rad)</th><th>전체 전이의 제한 초과</th></tr></thead><tbody>{''.join(jump_rows)}</tbody></table></div><p>14개 팔 관절 중 최대 목표 차이입니다. 0기준 action50−action49가 청크 경계이며, 전이 통계는 첫 명령을 제외합니다. 별도 적용 검증은 첫 명령까지 포함합니다. 초과 판정 수치 허용오차는 {TOLERANCE:g}rad입니다.</p><p>실제 제한이 작동한 주기: {cap['slew_limited_steps']:,}/{cap['total_actions']:,}. 물리 관절 한계로 추가 제한된 주기: {cap['joint_limit_clipped_steps']:,}.</p><p>{tracking}</p></section>
<section><h2>해석 범위</h2><p>관절 목표 점프의 감소와 과제 성공의 변화를 별도로 판단해야 합니다. 속도 제한은 급격한 목표 변화를 줄이지만, 접촉 시점이나 도달 시간도 바꾸므로 개선을 보장하지 않습니다. 같은 모델의 다음 관측이 바뀌어 raw 예측도 달라질 수 있습니다.</p><ul><li>세 과제·과제당25개 배치·단일 실행입니다. 반복 실행 변동이나 다른 학습 seed에 대한 결론은 없습니다.</li><li>동일한 nominal seed여도 RTX 렌더링은 비트 단위로 결정적이지 않으며, 시뮬레이터 변동과 계측 차이가 남습니다.</li><li>가설 수립에 참고한 기존 평가 seed를 재사용한 진단 실험이며, 독립 검증셋 평가가 아닙니다.</li><li>원본의50회 전체나 T1–T10 전체 성공률과 비교하지 않았습니다.</li><li>성공 조기종료 때문에 목표 전이 통계는 긴 에피소드의 영향을 더 받습니다.</li><li>물체 상승과 서랍 상태의 근사 지표를 공식 성공 조건으로 바꾸지 않았습니다.</li><li>wall time에는 궤적 길이와 계측 비용이 포함됩니다.</li><li>성공률 상승이 관측돼도 이것만으로 전체 실패의 단일 원인을 확정하지 않습니다.</li></ul></section>
<section><h2>원자료와 재현</h2><p><a href="comparison.json">전체 비교 JSON · 에피소드별 대응 결과 · 파일 SHA256</a></p><p>실험: <code>{esc(report['run_dir'])}</code><br>기준: <code>{esc(report['baseline_dir'])}</code><br>모델 SHA256: <code>{report['model_sha256']}</code></p><p class="muted">분석 시각 {esc(report['created_at'])}. 입력75회 검증 완료 후 생성된 최종 보고서입니다.</p></section></main></html>"""


def self_test():
    import copy
    n = 52
    raw = np.zeros((n, 16)); raw[:, :14] = 1; raw[:, 14:] = .7
    previous, applied, current = [], [], np.zeros(14)
    limits = np.tile([-2., 2.], (14, 1))
    for action in raw:
        previous.append(current.copy()); current = np.clip(action[:14], current - CAP, current + CAP)
        applied.append(np.r_[current, action[14:]])
    previous, applied = np.array(previous), np.array(applied)
    fixture = {"actions": raw, "applied_actions": applied, "previous_arm_targets": previous,
               "initial_arm_targets": np.zeros(14), "arm_joint_limits": limits, "action_replan": np.arange(n) % 50 == 0,
               "joint_target_speed_rad_s": SPEED, "control_fps": FPS, "slew_reference": "previous_applied_arm_target",
               "slew_limited_joints": np.abs(raw[:, :14] - applied[:, :14]) > 0,
               "joint_limit_clipped_joints": np.zeros((n, 14), dtype=bool),
               "applied_arm_target_deltas": applied[:, :14] - previous}
    validate_applied(fixture)
    cases = [("applied_actions", (0, 0), .9), ("applied_actions", (0, 14), .1),
             ("previous_arm_targets", (1, 0), .5), ("action_replan", (1,), True),
             ("slew_limited_joints", (0, 0), False)]
    for key, index, value in cases:
        bad = copy.deepcopy(fixture); bad[key][index] = value
        try:
            validate_applied(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Tampered {key} accepted")
    p = paired_statistics([False] * 6, [True] * 6)
    require(p["mcnemar_exact_two_sided_p"] == .03125 and p["rate_difference_pp"] == 100, "Incorrect exact paired test")
    require(paired_statistics([True, False], [True, False])["mcnemar_exact_two_sided_p"] == 1., "Incorrect zero-discordance test")
    jumps = jump_summary(applied, fixture["action_replan"])
    require(jumps["boundary"]["count"] == 1 and jumps["all"]["above_count"] == 0, "Wrong boundary index or cap count")
    require(ci(0, 25)[0] == 0 and ci(25, 25)[1] == 1, "Incorrect confidence interval edge cases")
    return {"status": "PASS", "checks": 10, "gpu_used": False,
            "coverage": "Applied cap, gripper preservation, target continuity, replan and mask tampering, exact McNemar, boundary indexing and confidence intervals"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--baseline-dir", type=Path, default=BASELINE)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2)); return
    require(args.run_dir is not None, "--run-dir is required")
    run, baseline = args.run_dir.expanduser().resolve(), args.baseline_dir.expanduser().resolve()
    report = analyze(run, baseline)
    rendered = render(report)
    output = args.output_dir.expanduser().resolve() if args.output_dir else run / "analysis"
    require(output != baseline and not output.is_relative_to(baseline), "Do not overwrite baseline analysis")
    output.mkdir(parents=True, exist_ok=True)
    for name, value in [("comparison.json", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"),
                        ("report.html", rendered)]:
        temporary = output / (name + ".tmp"); temporary.write_text(value); temporary.replace(output / name)
    print(json.dumps({"status": "PASS", "episodes": 75, "output": str(output), "paired": report["combined"]["paired"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
