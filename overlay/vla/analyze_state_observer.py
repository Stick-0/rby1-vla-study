#!/usr/bin/env python3
"""Validate completed observer C0/C1 pilot evaluations and write a paired report.

Reads logs only; never starts simulation or training. Proxy predictions describe
observation-derived signs, not simulator ground-truth grasp or task completion.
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
OFFSETS = np.array([-10, -5, 0], dtype=np.int64)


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
    spec = importlib.util.spec_from_file_location("observer_failure_classifier", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.classify, path


def validate_observer(data, count, enabled, label):
    keys = {"observer_probabilities", "observer_wall_ms", "observer_history_valid",
            "observer_history_indices", "observer_frame_count", "observer_updated",
            "observer_conditioning_enabled", "observer_condition_l2", "observer_metadata",
            "action_replan", "select_action_wall_ms"}
    require(keys <= set(data), f"{label}: missing observer instrumentation {keys-set(data)}")
    p = np.asarray(data["observer_probabilities"], dtype=np.float64)
    ms = np.asarray(data["observer_wall_ms"], dtype=np.float64)
    valid = np.asarray(data["observer_history_valid"])
    indices = np.asarray(data["observer_history_indices"])
    frame_count = np.asarray(data["observer_frame_count"])
    update = np.asarray(data["observer_updated"])
    replan = np.asarray(data["action_replan"])
    metadata = json.loads(str(data["observer_metadata"]))
    context = np.asarray(data["observer_condition_l2"], dtype=np.float64)
    action_latency = np.asarray(data["select_action_wall_ms"], dtype=np.float64)
    require(p.ndim == 2 and p.shape[0] == count and p.shape[1] > 0 and np.isfinite(p).all()
            and np.all((p >= 0) & (p <= 1)), f"{label}: invalid proxy probabilities")
    require(ms.shape == (count,) and np.isfinite(ms).all() and (ms >= 0).all(), f"{label}: invalid observer latency")
    require(valid.shape == (count, 3) and valid.dtype == np.bool_, f"{label}: invalid history mask")
    expected = np.arange(count)[:, None] + OFFSETS[None]
    require(np.array_equal(valid, expected >= 0), f"{label}: incorrect causal/reset history mask")
    require(indices.shape == (count, 3) and np.issubdtype(indices.dtype, np.integer)
            and np.array_equal(indices, np.maximum(expected, 0)), f"{label}: future/cross-episode history")
    require(np.array_equal(frame_count, np.arange(1, count+1)), f"{label}: history not updated once per control tick")
    require(update.shape == (count,) and update.dtype == np.bool_ and update.all(),
            f"{label}: observer inference must occur every control tick")
    require(replan.shape == (count,) and replan.dtype == np.bool_
            and np.array_equal(replan, np.arange(count) % 50 == 0), f"{label}: action50 replanning changed")
    require(np.all(update[replan]), f"{label}: action replan used a stale observer prediction")
    require(bool(data["observer_conditioning_enabled"]) is enabled, f"{label}: wrong conditioning arm")
    require(context.shape == (count,) and np.isfinite(context).all() and (context >= 0).all(),
            f"{label}: invalid conditioning norm")
    require(enabled or (context == 0).all(), f"{label}: control used nonzero auxiliary conditioning")
    require(action_latency.shape == (count,) and np.isfinite(action_latency).all() and (action_latency >= 0).all(),
            f"{label}: invalid complete select_action latency")
    require(metadata.get("history_offsets") == OFFSETS.tolist(), f"{label}: history specification mismatch")
    require(metadata.get("image_size") == 96 and metadata.get("input_state_dim") == 16,
            f"{label}: observer input specification mismatch")
    require(metadata.get("input_allowlist") == ["camera1", "camera2", "camera3", "normalized_state16"],
            f"{label}: unexpected observer input contract")
    names = metadata.get("proxy_names")
    require(isinstance(names, list) and len(names) == p.shape[1] and len(set(names)) == len(names),
            f"{label}: missing or invalid proxy names")
    stale = np.flatnonzero(~update)
    require(all(np.array_equal(p[i], p[i-1]) for i in stale), f"{label}: probabilities changed without inference")
    return {"probabilities": p, "latency_ms": ms, "updated": update, "replan": replan,
            "valid": valid, "condition_l2": context, "action_latency_ms": action_latency, "metadata": metadata}


def load_task(root, task, enabled, classify):
    folder = Path(root) / task
    require((folder / "summary.json").is_file(), f"{folder}: incomplete evaluation; no final report")
    summary, rows = read(folder / "summary.json"), read(folder / "episodes.json")
    require(summary.get("task") == task and summary.get("episodes") == len(rows) == 25,
            f"{task}: exactly 25 completed episodes required")
    require([r["seed"] for r in rows] == SEEDS and summary["successes"] == sum(r["success"] for r in rows),
            f"{task}: seed order or result count mismatch")
    require(summary.get("chunk_size") == summary.get("n_action_steps") == 50, f"{task}: action configuration differs")
    require(summary.get("observer_conditioning_enabled") is enabled, f"{task}: wrong C0/C1 condition")
    require({p.name for p in folder.glob("episode_seed*.npz")} == {f"episode_seed{s}.npz" for s in SEEDS},
            f"{task}: unexpected or missing episode archive")
    episodes, arrays, hashes = [], [], {}
    for r in rows:
        label = f"{task}/{r['seed']}"
        path = folder / f"episode_seed{r['seed']}.npz"
        with np.load(path, allow_pickle=False) as archive:
            data = {k: archive[k] for k in archive.files}
        actions = np.asarray(data["actions"])
        trace = [json.loads(str(v)) for v in data["trace"]]
        n = len(actions)
        require(n > 0 and actions.shape == (n, 16) and np.isfinite(actions).all() and len(trace) == n,
                f"{label}: invalid actions/trace")
        require(type(r["success"]) is bool and r["task"] == task and bool(data["success"]) == r["success"]
                and r["steps"] == n + int(r["success"]), f"{label}: official outcome mismatch")
        require(1 <= r["steps"] <= summary["horizon_steps"] and (r["success"] or r["steps"] == summary["horizon_steps"]),
                f"{label}: horizon/termination mismatch")
        require(r["chunk_size"] == r["n_action_steps"] == 50 and r["action_count"] == n,
                f"{label}: per-episode action configuration mismatch")
        auxiliary = validate_observer(data, n, enabled, label)
        require(r["observer_inference_count"] == int(auxiliary["updated"].sum())
                and r["observer_frame_count"] == n and r["inference_count"] == int(auxiliary["replan"].sum()),
                f"{label}: inference/history counters mismatch")
        diagnostics = [json.loads(str(v)) for v in data["diagnostics"]]
        terminal = json.loads(str(data["terminal_diagnostics"]))
        require(len(diagnostics) == r["steps"] and all(d["task"] == task and d["control_step"] == i+1
                and not d.get("capture_errors") for i, d in enumerate(diagnostics)), f"{label}: invalid diagnostics")
        require(not terminal.get("capture_errors") and terminal["success_original"] is r["success"]
                and terminal["phase"] == ("post_update_terminal_success" if r["success"] else "post_action_refresh_only"),
                f"{label}: original success predicate not preserved")
        obj = "ketchup" if task == "T3" else "bowl"
        positions = np.asarray([t[obj] for t in trace], dtype=float)
        require(positions.shape == (n, 3) and np.isfinite(positions).all(), f"{label}: invalid diagnostic object positions")
        ep = {k: r[k] for k in ("task", "seed", "success", "steps", "wall_seconds", "sim_seconds")}
        ep.update(actions=n, max_lift_m=float(positions[:, 2].max()-positions[0, 2]),
                  observer_inference_count=int(auxiliary["updated"].sum()),
                  replan_count=int(auxiliary["replan"].sum()))
        ep["lift_below_3cm"] = ep["max_lift_m"] < .03
        if not r["success"]:
            ep["failure_stage"], ep["failure_reason"] = classify(task, trace, json.loads(str(data["landmarks"])))
        if task == "T7":
            ep["drawer_final_m"] = float(trace[-1]["StorageFurniture136_Drawer001_joint"])
        episodes.append(ep)
        arrays.append(auxiliary)
        hashes[path.name] = sha(path)
    hashes.update({name: sha(folder/name) for name in ("summary.json", "episodes.json")})
    require(all(x["metadata"] == arrays[0]["metadata"] for x in arrays), f"{task}: observer metadata changes within task")
    require(summary["observer_metadata"] == arrays[0]["metadata"], f"{task}: observer summary metadata mismatch")
    return summary, episodes, arrays, hashes


def metrics(rows, arrays):
    names = arrays[0]["metadata"]["proxy_names"]
    require(all(a["metadata"]["proxy_names"] == names for a in arrays), "Proxy names differ across tasks")
    p = np.concatenate([a["probabilities"][a["updated"]] for a in arrays])
    replanned = np.concatenate([a["probabilities"][a["replan"]] for a in arrays])
    return {"episodes": len(rows), "successes": sum(r["success"] for r in rows),
            "failure_stage_counts": dict(Counter(r["failure_stage"] for r in rows if not r["success"])),
            "lift_below_3cm_count": sum(r["lift_below_3cm"] for r in rows),
            "max_lift_m": describe([r["max_lift_m"] for r in rows]),
            "steps": describe([r["steps"] for r in rows]),
            "wall_seconds": describe([r["wall_seconds"] for r in rows]),
            "observer_latency_ms": describe(np.concatenate([a["latency_ms"][a["updated"]] for a in arrays])),
            "select_action_latency_ms": describe(np.concatenate([a["action_latency_ms"] for a in arrays])),
            "replan_select_action_latency_ms": describe(np.concatenate([a["action_latency_ms"][a["replan"]] for a in arrays])),
            "conditioning_l2": describe(np.concatenate([a["condition_l2"] for a in arrays])),
            "conditioning_nonzero_frames": int(sum(np.count_nonzero(a["condition_l2"] > 0) for a in arrays)),
            "observer_inference_count": sum(r["observer_inference_count"] for r in rows),
            "action_replan_count": sum(r["replan_count"] for r in rows),
            "proxy_probability_at_updates": {name: describe(p[:, i]) for i, name in enumerate(names)},
            "proxy_probability_at_replans": {name: describe(replanned[:, i]) for i, name in enumerate(names)}}


def compare_manifests(control, candidate):
    """Enforce the matched-training receipt supplied by the training entrypoint."""
    c, t = control["observer_metadata"], candidate["observer_metadata"]
    required = ("initial_policy_sha256", "dataset_manifest_sha256", "training_steps", "training_seed",
                "batch_size", "learning_rate", "checkpoint_selection", "observer_warmup_steps",
                "observer_initial_sha256", "sample_order_sha256", "first_20_noise_time_sha256",
                "aux_loss_weight", "base_loss_protocol", "aux_label_sha256",
                "source_sha256", "processor_sha256", "train_episode_indices", "aux_validation_episode_indices")
    for key in required:
        require(key in c and key in t and c[key] == t[key], f"Matched-training receipt missing/different: {key}")
    require(c.get("conditioning_enabled") is False and t.get("conditioning_enabled") is True,
            "Training manifests do not identify C0/C1")
    require(c["observer_manifest"]["conditioning_gate"] == 0 and t["observer_manifest"]["conditioning_gate"] == 1,
            "Loaded model gates differ from the training manifests")
    for key in ("source_sha256", "architecture_version", "actual_state_dim", "conditioned_state_dim"):
        require(key in c["observer_manifest"] and c["observer_manifest"][key] == t["observer_manifest"].get(key),
                f"Observer architecture/source differs: {key}")
    require(c["proxy_names"] == t["proxy_names"] and c["history_offsets"] == t["history_offsets"],
            "Proxy definitions/history differ between conditions")
    return {key: c[key] for key in required}


def analyze(control, candidate, baseline=None):
    classify, classifier_path = classifier()
    task_results, all_c, all_t, buffers_c, buffers_t, hashes = [], [], [], [], [], {}
    common = None
    condition_identity = None
    for task in TASKS:
        cs, ce, ca, ch = load_task(control, task, False, classify)
        ts, te, ta, th = load_task(candidate, task, True, classify)
        require(cs["horizon_steps"] == ts["horizon_steps"], f"{task}: horizons differ")
        receipt = compare_manifests(cs, ts)
        require(common is None or common == receipt, "Training conditions vary across tasks")
        common = receipt
        identity = [(s["policy_path"], s["observer_metadata"]) for s in (cs, ts)]
        require(condition_identity is None or condition_identity == identity,
                "Checkpoint or observer metadata changes between tasks")
        condition_identity = identity
        task_results.append({"task": task, "paired": paired([e["success"] for e in ce], [e["success"] for e in te]),
                             "control": metrics(ce, ca), "candidate": metrics(te, ta),
                             "pairs": [{"seed": s, "control": x, "candidate": y} for s, x, y in zip(SEEDS, ce, te)]})
        all_c.extend(ce); all_t.extend(te); buffers_c.extend(ca); buffers_t.extend(ta)
        hashes[task] = {"control": ch, "candidate": th}
    result = {"schema": "state-observer-paired-pilot-v1", "status": "PASS",
              "created_at": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
              "control_dir": str(control), "candidate_dir": str(candidate), "tasks": task_results,
              "combined": {"paired": paired([e["success"] for e in all_c], [e["success"] for e in all_t]),
                           "control": metrics(all_c, buffers_c), "candidate": metrics(all_t, buffers_t)},
              "matched_training": common, "seeds": SEEDS, "episodes_per_task": 25,
              "validation": {"episodes_per_condition": 75, "history_updated_each_control_tick": True,
                             "causal_history_and_reset_padding_verified": True, "action50_preserved": True,
                             "official_success_preserved": True, "matched_training_receipt_verified": True},
              "artifact_sha256": hashes, "source_sha256": sha(__file__), "classifier_sha256": sha(classifier_path),
              "limitations": [
                  "Observation-derived proxy labels/probabilities are not physical grasp or completion ground truth.",
                  "Ground-truth object/fixture traces are used only for post-hoc failure analysis, never policy input.",
                  "This pilot has three tasks, 25 seeds per task and one rollout per condition; no repeat variability estimate.",
                  "Public seeds informed the hypothesis: this is a diagnostic split, not an independent holdout.",
                  "Identical nominal seeds do not make RTX rendering bitwise deterministic.",
                  "The paired test is exploratory; per-condition binomial intervals are not a paired-effect interval.",
                  "Proxy accuracy/calibration cannot be inferred from these probability logs without independent labels.",
                  "Higher proxy confidence or less target variation alone does not establish successful physical recovery.",
                  "Action50 permits observer feedback to affect newly planned actions only every 3.33 seconds.",
                  "Failure stages and the 3cm lift threshold are diagnostic heuristics, not the official success predicate.",
                  "Shared seeds and task differences limit interpretation of pooled 75-episode significance.",
                  "The historical model has a different training budget and is a separate descriptive reference only."]}
    if baseline is not None:
        historical = {}
        for task in TASKS:
            rows = read(Path(baseline)/task/"episodes.json")[:25]
            require(len(rows) == 25 and [r["seed"] for r in rows] == SEEDS, f"{task}: historical seeds mismatch")
            historical[task] = {"episodes": 25, "successes": sum(r["success"] for r in rows)}
        result["historical_reference"] = {"root": str(baseline), "controlled_comparison": False, "tasks": historical}
    return result


def render(result):
    def esc(v): return html.escape(str(v))
    success_rows, detail_rows, proxy_rows = [], [], []
    for t in [*result["tasks"], {"task": "합계", **result["combined"]}]:
        p, c, a = t["paired"], t["control"], t["candidate"]
        success_rows.append(f'<tr><th>{esc(t["task"])}</th><td>{p["control_successes"]}/{p["episodes"]} ({p["control_rate"]:.1%})<br><small>95% CI {p["control_ci95"][0]:.1%}–{p["control_ci95"][1]:.1%}</small></td><td>{p["candidate_successes"]}/{p["episodes"]} ({p["candidate_rate"]:.1%})<br><small>95% CI {p["candidate_ci95"][0]:.1%}–{p["candidate_ci95"][1]:.1%}</small></td><td>{p["difference_pp"]:+.1f}%p</td><td>{p["failure_to_success"]} / {p["success_to_failure"]}</td><td>{p["mcnemar_exact_two_sided_p"]:.4f}</td></tr>')
        detail_rows.append(f'<tr><th>{esc(t["task"])}</th><td>{c["lift_below_3cm_count"]} → {a["lift_below_3cm_count"]}</td><td>{esc(c["failure_stage_counts"])}</td><td>{esc(a["failure_stage_counts"])}</td><td>{c["observer_latency_ms"]["p95"]:.2f} → {a["observer_latency_ms"]["p95"]:.2f}</td></tr>')
    for name, value in result["combined"]["candidate"]["proxy_probability_at_replans"].items():
        before = result["combined"]["control"]["proxy_probability_at_replans"][name]
        proxy_rows.append(f'<tr><th>{esc(name)}</th><td>{before["mean"]:.3f}</td><td>{value["mean"]:.3f}</td></tr>')
    p = result["combined"]["paired"]
    limits = ''.join(f'<li>{esc(s)}</li>' for s in result["limitations"])
    historical = ''
    if "historical_reference" in result:
        historical = '<p>기존 25k 모델(학습량이 다른 별도 참고): ' + ', '.join(f'{t} {v["successes"]}/{v["episodes"]}' for t, v in result["historical_reference"]["tasks"].items()) + '.</p>'
    displayed_training = {k: (f"{len(v)} episodes" if isinstance(v, list) else v)
                          for k, v in result["matched_training"].items()}
    return f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>관측 상태 예측의 행동 연결: C0/C1 비교</title><style>body{{font:16px/1.65 system-ui,sans-serif;background:#f4f6fa;color:#172337;margin:0}}main{{max-width:1180px;margin:auto;padding:32px 22px}}h1{{font-size:30px}}section{{background:white;border:1px solid #dce3ed;border-radius:12px;padding:22px;margin:20px 0}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:10px;border-bottom:1px solid #dde4ed;text-align:left;vertical-align:top}}th{{background:#f0f4fa}}.note{{color:#526078}}code{{word-break:break-all}}</style><main><h1>관측 상태 예측을 행동에 연결하면 달라지는가?</h1><p>C0: 예측 기록만 · C1: 예측을 행동에 연결 · T1/T3/T7 각 25회 · action50 · 완료 및 이력 검증 PASS</p><section><h2>성공률</h2><p>같은 추가 학습 조건에서 {p["control_successes"]} → {p["candidate_successes"]}/75, 차이 {p["difference_pp"]:+.1f}%p입니다. 개선 {p["failure_to_success"]}회, 악화 {p["success_to_failure"]}회이며 양측 exact McNemar p={p["mcnemar_exact_two_sided_p"]:.4f}입니다. 단일 회차의 탐색 결과이며 반복 평가 없이 효과를 확정하지 않습니다.</p><div class="scroll"><table><tr><th>태스크</th><th>C0</th><th>C1</th><th>차이</th><th>개선 / 악화</th><th>p</th></tr>{''.join(success_rows)}</table></div>{historical}<p class="note">조건별 95% Clopper–Pearson 구간과 각 seed 결과는 comparison.json에 저장됩니다. 예측 정확도 향상과 실제 과제 성공 향상은 별도로 판정합니다.</p></section><section><h2>실패 위치와 추론 비용</h2><div class="scroll"><table><tr><th>태스크</th><th>들기 3cm 미달</th><th>C0 실패 분류</th><th>C1 실패 분류</th><th>관측기 p95 ms C0→C1</th></tr>{''.join(detail_rows)}</table></div><p>들기·서랍·물체 위치는 실행 이후 분석에만 사용합니다. 정책 입력은 기존 세 카메라와 로봇 관절 상태로 제한됩니다. 관측기는 매 제어 tick 이력을 갱신하며, 행동 연결은 청크 재계획 시점에 반영됩니다.</p></section><section><h2>재계획 시 예측 확률</h2><table><tr><th>관측 기반 징후</th><th>C0 평균</th><th>C1 평균</th></tr>{''.join(proxy_rows)}</table><p>이 값은 파지/완료 정답이나 정확도가 아닙니다. 독립 라벨 없이 확률 증가를 상태 인식 개선으로 해석할 수 없습니다.</p></section><section><h2>해석 범위</h2><ul>{limits}</ul></section><section><h2>재현 자료</h2><p>C0 <code>{esc(result["control_dir"])}</code><br>C1 <code>{esc(result["candidate_dir"])}</code></p><p>동일 학습 조건: <code>{esc(json.dumps(displayed_training,ensure_ascii=False))}</code></p><p>모든 입력 파일의 SHA256과 검증 결과: <a href="comparison.json">comparison.json</a></p></section></main></html>'''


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
    begin = f"<!-- state-observer-comparison:{identifier}:begin -->"
    end = f"<!-- state-observer-comparison:{identifier}:end -->"
    rows = []
    for task in [*result["tasks"], {"task": "합계", **result["combined"]}]:
        p = task["paired"]
        rows.append(f'<tr><th>{html.escape(task["task"])}</th><td>{p["control_successes"]}/{p["episodes"]} ({p["control_rate"]:.1%})</td>'
                    f'<td>{p["candidate_successes"]}/{p["episodes"]} ({p["candidate_rate"]:.1%})</td>'
                    f'<td>{p["difference_pp"]:+.1f}%p</td><td>{p["failure_to_success"]} / {p["success_to_failure"]}</td></tr>')
    p = result["combined"]["paired"]
    control, candidate = result["combined"]["control"], result["combined"]["candidate"]
    link = html.escape(quote(os.path.relpath(standalone, target.parent), safe="/"), quote=True)
    block = (f'{begin}\n<section id="state-observer-{identifier}">\n'
             '<h2>후속 평가: 관측 상태 예측의 행동 연결</h2>\n'
             '<p>C0는 예측을 기록만 하고 C1은 행동에 연결했습니다. 같은 추가 학습 조건, '
             'T1·T3·T7 각 25개 seed(100000–100024), action50, 기존 성공 판정으로 비교했습니다.</p>\n'
             '<div class="scroll"><table><thead><tr><th>과제</th><th>C0</th><th>C1</th><th>차이</th>'
             '<th>실패→성공 / 성공→실패</th></tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>\n'
             f'<p>관측 성공률 차이는 {p["difference_pp"]:+.1f}%p, 양측 exact McNemar p={p["mcnemar_exact_two_sided_p"]:.4f}입니다. '
             f'들기 3cm 미달은 {control["lift_below_3cm_count"]}→{candidate["lift_below_3cm_count"]}회입니다. '
             '단일 회차이므로 개선 효과나 원인을 확정하지 않습니다.</p>\n'
             '<ul><li>예측값은 영상·관절 관측에서 얻은 징후이며 실제 파지·과제 완료의 정답이나 정확도가 아닙니다.</li>'
             '<li>태스크당 25회, 반복 측정 없음. 공개 seed는 가설 도출에 사용한 진단용 집합이며 독립 holdout이 아닙니다. '
             '동일 seed에서도 RTX 렌더링의 비결정성이 남습니다.</li>'
             '<li>원본 25k 모델은 학습량이 다른 참고 결과입니다. 이번 통제 비교의 기준은 같은 추가 학습을 수행한 C0입니다.</li>'
             '<li>물체·서랍 정답 상태는 사후 분석에만 사용했습니다. 상태 피드백은 action50 재계획 간격 약 3.33초마다 행동에 반영됩니다.</li></ul>\n'
             f'<p><a href="{link}">전체 관측기 비교 보고서·신뢰구간·검증 자료</a></p>\n</section>\n{end}')
    original = target.read_bytes()
    original.decode("utf-8")  # Refuse to rewrite an unknown encoding.
    payload, start_marker, end_marker = block.encode("utf-8"), begin.encode(), end.encode()
    if start_marker in original or end_marker in original:
        require(original.count(start_marker) == original.count(end_marker) == 1, "Malformed or duplicate observer markers")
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
    backup = output / f"{target.stem}.before_observer_{identifier}_{previous_sha[:12]}.html"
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
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.observer-", suffix=".tmp", dir=target.parent)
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


def self_test():
    n = 52
    expected = np.arange(n)[:, None] + OFFSETS
    data = {"observer_probabilities": np.full((n, 2), .5), "observer_wall_ms": np.ones(n),
            "observer_history_valid": expected >= 0, "observer_history_indices": np.maximum(expected, 0),
            "observer_frame_count": np.arange(1, n+1), "observer_updated": np.ones(n, dtype=bool),
            "observer_conditioning_enabled": True, "action_replan": np.arange(n) % 50 == 0,
            "observer_condition_l2": np.ones(n), "select_action_wall_ms": np.ones(n)*2,
            "observer_metadata": json.dumps({"history_offsets": OFFSETS.tolist(), "image_size": 96,
                "input_state_dim": 16, "input_allowlist": ["camera1", "camera2", "camera3", "normalized_state16"],
                "proxy_names": ["closed", "moving"]})}
    validate_observer(data, n, True, "toy")
    checks = 1
    for key, value in [("observer_history_valid", np.ones((n, 3), bool)),
                       ("observer_history_indices", np.maximum(expected, 0)+1),
                       ("observer_frame_count", np.arange(n)),
                       ("observer_probabilities", np.full((n, 2), 1.1)),
                       ("observer_conditioning_enabled", False),
                       ("action_replan", np.ones(n, bool))]:
        try:
            validate_observer({**data, key: value}, n, True, "negative")
        except ValueError:
            checks += 1
        else:
            raise AssertionError(f"Did not reject {key}")
    require(paired([False]*6, [True]*6)["mcnemar_exact_two_sided_p"] == .03125, "McNemar regression")
    require(paired([True], [True])["mcnemar_exact_two_sided_p"] == 1, "Zero-discordance regression")
    common = {key: "same" for key in ("initial_policy_sha256", "dataset_manifest_sha256", "training_steps",
              "training_seed", "batch_size", "learning_rate", "checkpoint_selection", "observer_warmup_steps",
              "observer_initial_sha256", "sample_order_sha256", "first_20_noise_time_sha256", "aux_loss_weight",
              "base_loss_protocol", "aux_label_sha256", "source_sha256", "processor_sha256",
              "train_episode_indices", "aux_validation_episode_indices")}
    base_meta = {**common, "proxy_names": ["visible_hold"], "history_offsets": OFFSETS.tolist()}
    architecture = {"source_sha256": "same", "architecture_version": 1, "actual_state_dim": 16,
                    "conditioned_state_dim": 32}
    c = {"observer_metadata": {**base_meta, "conditioning_enabled": False,
                              "observer_manifest": {**architecture, "conditioning_gate": 0}}}
    t = {"observer_metadata": {**base_meta, "conditioning_enabled": True,
                              "observer_manifest": {**architecture, "conditioning_gate": 1}}}
    compare_manifests(c, t)
    for key in ("training_steps", "sample_order_sha256", "first_20_noise_time_sha256"):
        bad = {"observer_metadata": {**t["observer_metadata"], key: "different"}}
        try:
            compare_manifests(c, bad)
        except ValueError:
            checks += 1
        else:
            raise AssertionError(f"Accepted unmatched {key}")
    return {"status": "PASS", "checks": checks+3, "gpu_used": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-dir", type=Path)
    parser.add_argument("--candidate-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--append-report", type=Path, default=None,
                        help="Append validated results to an existing HTML report, preserving a backup")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test())); return
    parser.error("--control-dir and --candidate-dir are required") if not args.control_dir or not args.candidate_dir else None
    result = analyze(args.control_dir.expanduser().resolve(), args.candidate_dir.expanduser().resolve(), args.baseline_dir)
    document = render(result)
    output = (args.output_dir or args.candidate_dir / "analysis").expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name, value in [("comparison.json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)), ("report.html", document)]:
        temporary = output / (name+".tmp")
        temporary.write_text(value)
        temporary.replace(output/name)
    appended = append_finished_report(result, args.append_report, output) if args.append_report else None
    if appended:
        temporary = output / "append_report_receipt.json.tmp"
        temporary.write_text(json.dumps(appended, ensure_ascii=False, indent=2))
        temporary.replace(output / "append_report_receipt.json")
    print(json.dumps({"status": "PASS", "output_dir": str(output), "paired": result["combined"]["paired"],
                      "append_report": appended}))


if __name__ == "__main__":
    main()
