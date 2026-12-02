#!/usr/bin/env python3
"""Completed GT-pose input diagnostic: matched C0/C1 comparisons, never simulation.

This experiment deliberately supplies simulator ground-truth geometry to C1.
Its results are privileged-input diagnostics, not an RGB-only deployment score.
"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import html
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import quote
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import beta

TASKS = ("T1", "T3", "T7")
SEEDS = list(range(100000, 100025))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def describe(values):
    a = np.asarray(values, dtype=np.float64).reshape(-1)
    require(np.isfinite(a).all(), "Non-finite metric")
    return {"count": int(a.size), "mean": float(a.mean()) if a.size else None,
            "median": float(np.median(a)) if a.size else None,
            "p95": float(np.percentile(a, 95)) if a.size else None,
            "maximum": float(a.max()) if a.size else None}


def interval(k, n):
    return [0.0 if k == 0 else float(beta.ppf(.025, k, n-k+1)),
            1.0 if k == n else float(beta.ppf(.975, k+1, n-k))]


def paired(before, after):
    require(len(before) == len(after) > 0, "Unequal or empty paired samples")
    counts = Counter(zip(map(bool, before), map(bool, after)))
    gain, loss = counts[False, True], counts[True, False]
    d, n = gain + loss, len(before)
    p = min(1., 2*sum(math.comb(d, k) for k in range(min(gain, loss)+1))/2**d) if d else 1.
    b, a = sum(before), sum(after)
    return {"episodes": n, "control_successes": int(b), "candidate_successes": int(a),
            "control_rate": b/n, "candidate_rate": a/n, "difference_pp": 100*(a-b)/n,
            "control_ci95": interval(b, n), "candidate_ci95": interval(a, n),
            "both_success": counts[True, True], "both_failure": counts[False, False],
            "failure_to_success": gain, "success_to_failure": loss,
            "mcnemar_exact_two_sided_p": p}


def classifier():
    here = Path(__file__).resolve().parent
    candidates = [here / "failure_analysis.py"]
    candidates += [p / "lightwheel_rby1_transfer/vla_lab/scripts/failure_analysis.py" for p in (here, *here.parents)]
    path = next((p for p in candidates if p.is_file()), None)
    require(path is not None, "Cannot locate frozen or project failure classifier")
    spec = importlib.util.spec_from_file_location("gt_pose_failure_classifier", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.classify, path


def validate_gt_pose(data, count, enabled, task, seed):
    label = f"{task}/{seed}"
    keys = {"gt_features", "gt_condition_l2", "gt_feature_wall_ms", "gt_conditioning_wall_ms",
            "gt_frame_index", "gt_episode_index", "observation_frame_index", "observation_episode_index",
            "gt_sim_time", "observation_sim_time", "gt_updated", "gt_conditioning_enabled",
            "gt_metadata", "action_replan", "select_action_wall_ms"}
    require(keys <= set(data), f"{label}: missing GT input instrumentation {keys-set(data)}")
    features = np.asarray(data["gt_features"], dtype=np.float64)
    metadata = json.loads(str(data["gt_metadata"]))
    names = metadata["feature_names"]
    require(isinstance(names, list) and len(names) == 21 and len(set(names)) == len(names)
            and features.shape == (count, len(names)) and np.isfinite(features).all(), f"{label}: invalid GT feature matrix")
    require(np.all(features[:, 20] == 1) and np.all(features[:, 19] == int(task == "T7")),
            f"{label}: supported-task/drawer flags differ from the feature schema")
    require(task == "T7" or np.all(features[:, 18] == 0), f"{label}: unexpected drawer input")
    require(metadata.get("privileged_input_diagnostic") is True and bool(metadata.get("feature_source")),
            f"{label}: privileged feature source not declared")
    require(metadata["feature_schema_sha256"] == metadata["gt_pose_manifest"]["feature_schema_sha256"],
            f"{label}: input/model GT schemas differ")
    for key in ("gt_frame_index", "observation_frame_index"):
        a = np.asarray(data[key])
        require(np.issubdtype(a.dtype, np.integer) and np.array_equal(a, np.arange(count)),
                f"{label}: stale, missing, or future frame index in {key}")
    for key in ("gt_episode_index", "observation_episode_index"):
        a = np.asarray(data[key])
        require(np.issubdtype(a.dtype, np.integer) and a.shape == (count,) and np.all(a == seed),
                f"{label}: wrong episode identity in {key}")
    gt_time, observed_time = (np.asarray(data[k], dtype=np.float64) for k in ("gt_sim_time", "observation_sim_time"))
    require(gt_time.shape == observed_time.shape == (count,) and np.isfinite(gt_time).all()
            and np.isfinite(observed_time).all() and np.allclose(gt_time, observed_time, rtol=0, atol=1e-9),
            f"{label}: GT and RGB/state simulation timestamps differ")
    require(np.allclose(np.diff(gt_time), 1/15, rtol=0, atol=1e-6), f"{label}: control frequency changed")
    updated, replan = np.asarray(data["gt_updated"]), np.asarray(data["action_replan"])
    require(updated.dtype == np.bool_ and updated.shape == (count,) and updated.all(), f"{label}: GT not captured every tick")
    require(replan.dtype == np.bool_ and replan.shape == (count,)
            and np.array_equal(replan, np.arange(count) % 50 == 0), f"{label}: action50 replanning changed")
    require(bool(data["gt_conditioning_enabled"]) is enabled, f"{label}: wrong C0/C1 gate")
    context = np.asarray(data["gt_condition_l2"], dtype=np.float64)
    require(context.shape == (count,) and np.isfinite(context).all() and (context >= 0).all()
            and (enabled or (context == 0).all()), f"{label}: invalid/ungated conditioning")
    latencies = {}
    for key in ("gt_feature_wall_ms", "gt_conditioning_wall_ms", "select_action_wall_ms"):
        values = np.asarray(data[key], dtype=np.float64)
        require(values.shape == (count,) and np.isfinite(values).all() and (values >= 0).all(), f"{label}: invalid {key}")
        latencies[key] = values
    return {"features": features, "metadata": metadata, "condition_l2": context, "replan": replan, **latencies}


def load_task(root, task, enabled, classify):
    folder = Path(root) / task
    require((folder / "summary.json").is_file(), f"{folder}: incomplete evaluation; no final report")
    summary, rows = read(folder / "summary.json"), read(folder / "episodes.json")
    require(summary.get("task") == task and summary.get("episodes") == len(rows) == 25,
            f"{task}: exactly 25 completed episodes required")
    require([r["seed"] for r in rows] == SEEDS and summary["successes"] == sum(r["success"] for r in rows),
            f"{task}: seed order or result count mismatch")
    require(summary.get("chunk_size") == summary.get("n_action_steps") == 50, f"{task}: action configuration differs")
    require(summary.get("gt_conditioning_enabled") is enabled, f"{task}: wrong C0/C1 condition")
    require({p.name for p in folder.glob("episode_seed*.npz")} == {f"episode_seed{s}.npz" for s in SEEDS},
            f"{task}: unexpected or missing episode archive")
    episodes, arrays, hashes = [], [], {}
    for row in rows:
        label = f"{task}/{row['seed']}"
        path = folder / f"episode_seed{row['seed']}.npz"
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        actions = np.asarray(data["actions"])
        trace = [json.loads(str(v)) for v in data["trace"]]
        n = len(actions)
        require(n > 0 and actions.shape == (n, 16) and np.isfinite(actions).all() and len(trace) == n,
                f"{label}: invalid actions/trace")
        require(type(row["success"]) is bool and row["task"] == task and bool(data["success"]) == row["success"]
                and row["steps"] == n + int(row["success"]), f"{label}: official outcome mismatch")
        require(1 <= row["steps"] <= summary["horizon_steps"] and (row["success"] or row["steps"] == summary["horizon_steps"]),
                f"{label}: horizon/termination mismatch")
        require(row["chunk_size"] == row["n_action_steps"] == 50 and row["action_count"] == n,
                f"{label}: per-episode action configuration mismatch")
        auxiliary = validate_gt_pose(data, n, enabled, task, row["seed"])
        require(row["gt_feature_count"] == n and row["inference_count"] == int(auxiliary["replan"].sum()),
                f"{label}: GT/action inference count mismatch")
        diagnostics = [json.loads(str(v)) for v in data["diagnostics"]]
        terminal = json.loads(str(data["terminal_diagnostics"]))
        require(len(diagnostics) == row["steps"] and all(d["task"] == task and d["control_step"] == i+1
                and not d.get("capture_errors") for i, d in enumerate(diagnostics)), f"{label}: invalid diagnostics")
        require(not terminal.get("capture_errors") and terminal["success_original"] is row["success"]
                and terminal["phase"] == ("post_update_terminal_success" if row["success"] else "post_action_refresh_only"),
                f"{label}: original success predicate not preserved")
        obj = "ketchup" if task == "T3" else "bowl"
        positions = np.asarray([t[obj] for t in trace], dtype=float)
        require(positions.shape == (n, 3) and np.isfinite(positions).all(), f"{label}: invalid diagnostic object positions")
        ep = {key: row[key] for key in ("task", "seed", "success", "steps", "wall_seconds", "sim_seconds")}
        ep.update(actions=n, max_lift_m=float(positions[:, 2].max()-positions[0, 2]),
                  replan_count=int(auxiliary["replan"].sum()))
        ep["lift_below_3cm"] = ep["max_lift_m"] < .03
        if not row["success"]:
            ep["failure_stage"], ep["failure_reason"] = classify(task, trace, json.loads(str(data["landmarks"])))
        if task == "T7":
            ep["drawer_final_m"] = float(trace[-1]["StorageFurniture136_Drawer001_joint"])
        episodes.append(ep); arrays.append(auxiliary); hashes[path.name] = sha(path)
    hashes.update({name: sha(folder/name) for name in ("summary.json", "episodes.json")})
    require(all(x["metadata"] == arrays[0]["metadata"] for x in arrays), f"{task}: GT metadata changed within task")
    require(summary["gt_metadata"] == arrays[0]["metadata"], f"{task}: GT summary metadata mismatch")
    return summary, episodes, arrays, hashes


def metrics(rows, arrays):
    names = arrays[0]["metadata"]["feature_names"]
    require(all(a["metadata"]["feature_names"] == names for a in arrays), "Feature names differ across tasks")
    f = np.concatenate([a["features"][a["replan"]] for a in arrays])
    result = {"episodes": len(rows), "successes": sum(r["success"] for r in rows),
              "failure_stage_counts": dict(Counter(r["failure_stage"] for r in rows if not r["success"])),
              "lift_below_3cm_count": sum(r["lift_below_3cm"] for r in rows),
              "max_lift_m": describe([r["max_lift_m"] for r in rows]),
              "steps": describe([r["steps"] for r in rows]), "wall_seconds": describe([r["wall_seconds"] for r in rows]),
              "conditioning_l2": describe(np.concatenate([a["condition_l2"] for a in arrays])),
              "conditioning_nonzero_frames": int(sum(np.count_nonzero(a["condition_l2"] > 0) for a in arrays)),
              "action_replan_count": sum(r["replan_count"] for r in rows),
              "gt_feature_count": sum(r["actions"] for r in rows),
              "features_at_replans": {name: describe(f[:, i]) for i, name in enumerate(names)}}
    for key in ("gt_feature_wall_ms", "gt_conditioning_wall_ms", "select_action_wall_ms"):
        result[key] = describe(np.concatenate([a[key] for a in arrays]))
    return result


def compare_manifests(control, candidate):
    c, t = control["gt_metadata"], candidate["gt_metadata"]
    required = ("initial_policy_sha256", "dataset_manifest_sha256", "training_steps", "training_seed",
                "batch_size", "learning_rate", "checkpoint_selection", "sample_order_sha256",
                "first_20_noise_time_sha256", "source_sha256", "processor_sha256", "feature_schema_sha256",
                "gt_feature_schema_sha256", "gt_feature_names", "gt_feature_source",
                "gt_sidecar_sha256", "gt_manifest_sha256", "gt_feature_helper_sha256", "gt_evaluator_sha256",
                "projection_initial_sha256", "train_episode_indices", "validation_episode_indices",
                "chunk_size", "n_action_steps", "frame_rate", "auxiliary_loss")
    for key in required:
        require(key in c and key in t and c[key] == t[key], f"Matched-training receipt missing/different: {key}")
    require(c.get("conditioning_enabled") is False and t.get("conditioning_enabled") is True,
            "Training manifests do not identify C0/C1")
    require(c["gt_pose_manifest"]["conditioning_gate"] == 0 and t["gt_pose_manifest"]["conditioning_gate"] == 1,
            "Loaded model gates differ from the training manifests")
    require(c["feature_names"] == t["feature_names"], "GT feature definitions differ between conditions")
    require(c["training_steps"] == 5000 and 0 <= c["training_seed"] <= 9999
            and c["chunk_size"] == c["n_action_steps"] == 50 and c["frame_rate"] == 15
            and c["auxiliary_loss"] is False, "Training/action protocol differs from the approved experiment")
    train, validation = c["train_episode_indices"], c["validation_episode_indices"]
    require(len(train) == len(set(train)) == 450 and len(validation) == len(set(validation)) == 50
            and not set(train).intersection(validation), "450/50 episode split changed or overlaps")
    for key in ("source_sha256", "feature_source_sha256", "architecture_version", "feature_schema_sha256", "feature_dim"):
        require(key in c["gt_pose_manifest"] and c["gt_pose_manifest"][key] == t["gt_pose_manifest"].get(key),
                f"GT model architecture/source differs: {key}")
    return {key: c[key] for key in required}


def analyze(control, candidate, baseline=None):
    classify, classifier_path = classifier()
    task_results, all_c, all_t, buffers_c, buffers_t, hashes = [], [], [], [], [], {}
    common, identity = None, None
    for task in TASKS:
        cs, ce, ca, ch = load_task(control, task, False, classify)
        ts, te, ta, th = load_task(candidate, task, True, classify)
        require(cs["horizon_steps"] == ts["horizon_steps"], f"{task}: horizons differ")
        receipt = compare_manifests(cs, ts)
        require(common is None or common == receipt, "Training conditions vary across tasks")
        common = receipt
        new_identity = [(s["policy_path"], s["gt_metadata"]) for s in (cs, ts)]
        require(identity is None or identity == new_identity, "Checkpoint or schema changes between tasks")
        identity = new_identity
        task_results.append({"task": task, "paired": paired([e["success"] for e in ce], [e["success"] for e in te]),
                             "control": metrics(ce, ca), "candidate": metrics(te, ta),
                             "pairs": [{"seed": s, "control": x, "candidate": y} for s, x, y in zip(SEEDS, ce, te)]})
        all_c.extend(ce); all_t.extend(te); buffers_c.extend(ca); buffers_t.extend(ta)
        hashes[task] = {"control": ch, "candidate": th}
    result = {"schema": "gt-pose-input-paired-pilot-v1", "status": "PASS",
              "created_at": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
              "privileged_input_diagnostic": True, "control_dir": str(control), "candidate_dir": str(candidate),
              "tasks": task_results,
              "combined": {"paired": paired([e["success"] for e in all_c], [e["success"] for e in all_t]),
                           "control": metrics(all_c, buffers_c), "candidate": metrics(all_t, buffers_t)},
              "matched_training": common, "seeds": SEEDS, "episodes_per_task": 25,
              "feature_names": buffers_t[0]["metadata"]["feature_names"],
              "validation": {"episodes_per_condition": 75, "live_gt_each_control_tick": True,
                             "feature_and_observation_frame_identity_verified": True, "action50_preserved": True,
                             "official_success_preserved": True, "matched_training_receipt_verified": True},
              "artifact_sha256": hashes, "source_sha256": sha(__file__), "classifier_sha256": sha(classifier_path),
              "limitations": [
                  "C1 deliberately receives simulator ground-truth geometry as policy input; this is a privileged-input diagnostic, not RGB-only performance or a deployable visual solution.",
                  "Improvement would support a state-information bottleneck but does not by itself identify which camera/visual representation failed.",
                  "No improvement cannot rule out perception limitations: optimization, feature choice, and action use may limit the intervention.",
                  "Only three tasks, 25 public seeds each, one rollout per condition; repeated-run variability was not measured.",
                  "Public seeds informed the hypothesis, so this is a diagnostic split, not an independent holdout.",
                  "Identical nominal seeds do not remove RTX rendering nondeterminism.",
                  "The paired test is exploratory; per-condition binomial intervals are not a paired-effect interval.",
                  "Action50 incorporates new GT information into planned actions at 3.33-second intervals, not continuously into the queued chunk.",
                  "Failure stages and the 3cm lift threshold are diagnostic heuristics, not changes to official success.",
                  "Object traces are rounded pre-action measurements; their final row precedes the final applied action.",
                  "The historical baseline has a different training budget and is descriptive reference only."]}
    if baseline is not None:
        historical = {}
        for task in TASKS:
            rows = read(Path(baseline)/task/"episodes.json")[:25]
            require(len(rows) == 25 and [r["seed"] for r in rows] == SEEDS, f"{task}: historical seeds mismatch")
            historical[task] = {"episodes": 25, "successes": sum(r["success"] for r in rows)}
        result["historical_reference"] = {"root": str(baseline), "controlled_comparison": False, "tasks": historical}
    return result



def append_finished_report(result, target, output):
    """Insert one completed comparison, retaining every original byte and a backup."""
    require(result.get("status") == "PASS" and result.get("validation", {}).get("episodes_per_condition") == 75,
            "Only a fully validated 75-per-condition comparison may be appended")
    require([task["task"] for task in result["tasks"]] == list(TASKS)
            and all(task["paired"]["episodes"] == 25 for task in result["tasks"])
            and result["combined"]["paired"]["episodes"] == 75, "Incomplete comparison; leave original report untouched")
    target, output = Path(target).expanduser().resolve(strict=True), Path(output).expanduser().resolve(strict=True)
    standalone = output / "report.html"
    require(standalone.is_file() and target != standalone, "Separate standalone report must exist before append")
    identity = json.dumps([result["schema"], result["control_dir"], result["candidate_dir"]], ensure_ascii=False)
    identifier = hashlib.sha256(identity.encode()).hexdigest()[:16]
    begin = f"<!-- gt-pose-comparison:{identifier}:begin -->"
    end = f"<!-- gt-pose-comparison:{identifier}:end -->"
    rows = []
    for task in [*result["tasks"], {"task": "합계", **result["combined"]}]:
        p = task["paired"]
        rows.append(f'<tr><th>{html.escape(task["task"])}</th><td>{p["control_successes"]}/{p["episodes"]} ({p["control_rate"]:.1%})</td>'
                    f'<td>{p["candidate_successes"]}/{p["episodes"]} ({p["candidate_rate"]:.1%})</td>'
                    f'<td>{p["difference_pp"]:+.1f}%p</td><td>{p["failure_to_success"]} / {p["success_to_failure"]}</td></tr>')
    p = result["combined"]["paired"]
    control, candidate = result["combined"]["control"], result["combined"]["candidate"]
    link = html.escape(quote(os.path.relpath(standalone, target.parent), safe="/"), quote=True)
    block = (f'{begin}\n<section id="gt-pose-{identifier}">\n'
             '<h2>후속 평가: 정답 위치 입력의 효과</h2>\n'
             '<p>C0는 GT 특징을 기록만 하고 C1은 정책 입력으로 받았습니다. 같은 추가 학습 조건, '
             'T1·T3·T7 각 25개 seed(100000–100024), action50, 기존 성공 판정으로 비교했습니다.</p>\n'
             '<div class="scroll"><table><thead><tr><th>과제</th><th>C0</th><th>C1</th><th>차이</th>'
             '<th>실패→성공 / 성공→실패</th></tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>\n'
             f'<p>관측 성공률 차이는 {p["difference_pp"]:+.1f}%p, 양측 exact McNemar p={p["mcnemar_exact_two_sided_p"]:.4f}입니다. '
             f'들기 3cm 미달은 {control["lift_below_3cm_count"]}→{candidate["lift_below_3cm_count"]}회입니다. '
             '단일 회차이므로 개선 효과나 원인을 확정하지 않습니다.</p>\n'
             '<ul><li>C1은 시뮬레이터 정답 위치·방향을 입력받는 특권 정보 진단 실험입니다. RGB만 사용하는 정책 성능이나 실환경 적용 결과가 아닙니다.</li>'
             '<li>태스크당 25회, 반복 측정 없음. 공개 seed는 가설 도출에 사용한 진단용 집합이며 독립 holdout이 아닙니다. '
             '동일 seed에서도 RTX 렌더링의 비결정성이 남습니다.</li>'
             '<li>원본 25k 모델은 학습량이 다른 참고 결과입니다. 이번 통제 비교의 기준은 같은 추가 학습을 수행한 C0입니다.</li>'
             '<li>물체·목표·서랍의 현재 정답 기하 정보가 C1 행동 입력에 사용됩니다. GT 입력은 action50 재계획 간격 약 3.33초마다 새 행동에 반영됩니다. 개선되더라도 구체적인 시각 오류의 원인이 바로 증명되지는 않습니다.</li></ul>\n'
             f'<p><a href="{link}">전체 GT 위치 입력 비교 보고서·신뢰구간·검증 자료</a></p>\n</section>\n{end}')
    original = target.read_bytes()
    original.decode("utf-8")  # Refuse to rewrite an unknown encoding.
    payload, start_marker, end_marker = block.encode("utf-8"), begin.encode(), end.encode()
    if start_marker in original or end_marker in original:
        require(original.count(start_marker) == original.count(end_marker) == 1, "Malformed or duplicate gt_pose markers")
        start, stop = original.index(start_marker), original.index(end_marker) + len(end_marker)
        require(start < stop and original[start:stop] == payload,
                "Different results already exist under this experiment marker; preserve original report")
        return {"status": "ALREADY_PRESENT", "target": str(target), "marker": identifier, "sha256": sha(target)}
    closing_body = list(re.finditer(br"</body\s*>", original, flags=re.IGNORECASE))
    require(bool(closing_body), "No closing body tag; original report left untouched")
    body_end = closing_body[-1].start()
    closing_main = list(re.finditer(br"</main\s*>", original[:body_end], flags=re.IGNORECASE))
    insertion = closing_main[-1].start() if closing_main else body_end
    previous_sha = hashlib.sha256(original).hexdigest()
    backup = output / f"{target.stem}.before_gt_pose_{identifier}_{previous_sha[:12]}.html"
    if backup.exists():
        require(backup.read_bytes() == original, "Existing report backup differs")
    else:
        with backup.open("xb") as stream:
            stream.write(original)
            stream.flush()
            os.fsync(stream.fileno())
    updated = original[:insertion] + b"\n" + payload + b"\n" + original[insertion:]
    # Abort rather than overwrite a concurrent edit made after the backup.
    require(target.read_bytes() == original, "Original report changed during append; backup retained")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.gt_pose-", suffix=".tmp", dir=target.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(updated)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, target.stat().st_mode & 0o777)
        require(target.read_bytes() == original, "Original report changed during append; backup retained")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return {"status": "APPENDED", "target": str(target), "backup": str(backup), "marker": identifier,
            "previous_sha256": previous_sha, "sha256": sha(target)}


def render(result):
    rows, failures = [], []
    for entry in [*result["tasks"], {"task": "합계", **result["combined"]}]:
        p, c, t = entry["paired"], entry["control"], entry["candidate"]
        cells = [html.escape(entry["task"]),
                 f'{p["control_successes"]}/{p["episodes"]} ({p["control_rate"]:.1%})<br><small>95% CI {p["control_ci95"][0]:.1%}–{p["control_ci95"][1]:.1%}</small>',
                 f'{p["candidate_successes"]}/{p["episodes"]} ({p["candidate_rate"]:.1%})<br><small>95% CI {p["candidate_ci95"][0]:.1%}–{p["candidate_ci95"][1]:.1%}</small>',
                 f'{p["difference_pp"]:+.1f}%p', f'{p["failure_to_success"]} / {p["success_to_failure"]}',
                 f'{p["mcnemar_exact_two_sided_p"]:.4f}']
        rows.append('<tr>'+''.join(f'<td>{v}</td>' for v in cells)+'</tr>')
        failures.append(f'<tr><th>{html.escape(entry["task"])}</th><td>{c["lift_below_3cm_count"]} → {t["lift_below_3cm_count"]}</td>'
                        f'<td>{html.escape(str(c["failure_stage_counts"]))}</td><td>{html.escape(str(t["failure_stage_counts"]))}</td>'
                        f'<td>{c["gt_conditioning_wall_ms"]["p95"]:.2f} → {t["gt_conditioning_wall_ms"]["p95"]:.2f}</td></tr>')
    p = result["combined"]["paired"]
    historical = ''
    if "historical_reference" in result:
        historical = '<p>학습량이 다른 원본 25k 참고: '+', '.join(f'{k} {v["successes"]}/{v["episodes"]}' for k,v in result["historical_reference"]["tasks"].items())+'. 통제 비교의 기준은 C0입니다.</p>'
    limits = ''.join(f'<li>{html.escape(v)}</li>' for v in result["limitations"])
    return f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GT 위치 입력 진단: C0/C1</title><style>body{{font:16px/1.65 system-ui,sans-serif;background:#f4f6fa;color:#172337;margin:0}}main{{max-width:1180px;margin:auto;padding:32px 22px}}section{{background:#fff;border:1px solid #dce3ed;border-radius:12px;padding:22px;margin:20px 0}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:10px;border-bottom:1px solid #dde4ed;text-align:left;vertical-align:top}}th{{background:#edf2f8}}.scroll{{overflow:auto}}.notice{{border-left:5px solid #b16b00;background:#fff5df;padding:18px}}code{{word-break:break-all}}</style><main><h1>정답 위치 정보를 주면 행동이 개선되는가?</h1><p class="notice">특권 정보 진단 실험입니다. C1은 RGB·관절 상태에 더해 시뮬레이터의 현재 물체·목표 위치/방향 및 서랍 관절을 입력받습니다. RGB만 사용하는 정책의 평가 성능이나 실환경 적용 결과로 해석하지 않습니다.</p><section><h2>같은 추가 학습 조건의 비교</h2><p>C0: GT 연결 0 · C1: GT 연결 1 · T1/T3/T7 각 25회 · action50 · 기존 성공 판정 유지. 성공 {p["control_successes"]} → {p["candidate_successes"]}/75, 차이 {p["difference_pp"]:+.1f}%p, 양측 exact McNemar p={p["mcnemar_exact_two_sided_p"]:.4f}입니다.</p><div class="scroll"><table><tr><th>태스크</th><th>C0</th><th>C1</th><th>차이</th><th>개선 / 악화</th><th>p</th></tr>{''.join(rows)}</table></div>{historical}<p>개선은 상태 정보 부족 가설을 지지할 수 있지만, 특정 카메라나 시각 표현이 원인임을 단독으로 입증하지 않습니다. 개선이 없더라도 특징 설계·학습량·행동 연결의 한계 때문에 시각 문제 전체를 기각할 수 없습니다.</p></section><section><h2>실패 위치와 입력 비용</h2><div class="scroll"><table><tr><th>태스크</th><th>들기 3cm 미달</th><th>C0 실패</th><th>C1 실패</th><th>GT projection p95 ms C0→C1</th></tr>{''.join(failures)}</table></div><p>매 제어 tick의 실제 GT 특징, 프레임/에피소드 ID, RGB·GT 시뮬레이션 시간과 입력 연결 크기를 검증했습니다. 새 정보는 청크 재계획 시점(약 3.33초 간격)에 행동에 반영됩니다.</p></section><section><h2>한계</h2><ul>{limits}</ul></section><section><h2>재현 자료</h2><p>C0 <code>{html.escape(result["control_dir"])}</code><br>C1 <code>{html.escape(result["candidate_dir"])}</code></p><p>21D 특징 순서: <code>{html.escape(', '.join(result["feature_names"]))}</code></p><p><a href="comparison.json">전체 지표·동일 학습 조건·파일 SHA256·검증 결과</a></p></section></main></html>'''


def self_test():
    count = 52
    features = np.zeros((count, 21), dtype=np.float32); features[:, 20] = 1
    meta = {"feature_names": [f"f{i}" for i in range(21)], "feature_schema_sha256": "a"*64,
            "gt_pose_manifest": {"feature_schema_sha256": "a"*64},
            "privileged_input_diagnostic": True, "feature_source": "CPU fixture"}
    data = {"gt_features": features, "gt_condition_l2": np.ones(count),
            "gt_feature_wall_ms": np.ones(count), "gt_conditioning_wall_ms": np.ones(count),
            "gt_frame_index": np.arange(count), "observation_frame_index": np.arange(count),
            "gt_episode_index": np.full(count, 100000), "observation_episode_index": np.full(count, 100000),
            "gt_sim_time": np.arange(count)/15, "observation_sim_time": np.arange(count)/15,
            "gt_updated": np.ones(count, dtype=bool), "gt_conditioning_enabled": True,
            "gt_metadata": json.dumps(meta), "action_replan": np.arange(count)%50 == 0,
            "select_action_wall_ms": np.ones(count)}
    validate_gt_pose(data, count, True, "T1", 100000)
    checks = 1
    for key, value in [("gt_frame_index", np.arange(count)+1), ("gt_episode_index", np.zeros(count, dtype=int)),
                       ("gt_features", np.full((count,21), np.nan)), ("gt_sim_time", np.arange(count)/15+.1),
                       ("gt_conditioning_enabled", False), ("action_replan", np.ones(count, dtype=bool)),
                       ("gt_updated", np.zeros(count, dtype=bool))]:
        try: validate_gt_pose({**data,key:value}, count, True, "T1", 100000)
        except ValueError: checks += 1
        else: raise AssertionError(f"Accepted invalid {key}")
    require(paired([False]*6,[True]*6)["mcnemar_exact_two_sided_p"] == .03125, "McNemar regression")
    return {"status":"PASS", "checks":checks+1, "gpu_used":False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-dir", type=Path)
    parser.add_argument("--candidate-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--append-report", type=Path, default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test())); return
    if not args.control_dir or not args.candidate_dir:
        parser.error("--control-dir and --candidate-dir are required")
    result = analyze(args.control_dir.expanduser().resolve(), args.candidate_dir.expanduser().resolve(), args.baseline_dir)
    document = render(result)
    output = (args.output_dir or args.candidate_dir/"analysis").expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name, value in [("comparison.json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)), ("report.html", document)]:
        temporary = output/(name+".tmp"); temporary.write_text(value); temporary.replace(output/name)
    appended = append_finished_report(result,args.append_report,output) if args.append_report else None
    if appended:
        temporary = output/"append_report_receipt.json.tmp"
        temporary.write_text(json.dumps(appended,ensure_ascii=False,indent=2));temporary.replace(output/"append_report_receipt.json")
    print(json.dumps({"status":"PASS","output_dir":str(output),"paired":result["combined"]["paired"],"append_report":appended}))


if __name__ == "__main__":
    main()
