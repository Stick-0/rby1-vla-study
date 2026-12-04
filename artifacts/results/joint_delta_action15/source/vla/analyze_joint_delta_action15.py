#!/usr/bin/env python3
"""Validate and compare one frozen joint-delta checkpoint executing 50 vs 15 actions.

Only complete, committed official evaluations can produce a report. The action50
run is read-only. Appending the cumulative HTML uses a hash-linked intent so a
crash after replacing HTML but before writing the receipt can be resumed safely.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import html
import json
import os
from pathlib import Path
import sys
import tempfile
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "lightwheel_rby1_transfer"
RUN = ROOT / "vla/runs/joint_delta_action15_20261203"
PARENT = ROOT / "vla/runs/joint_delta_20261203"
BASELINE = ROOT / "vla/runs/eval_smolvla_t1_t10"
TARGET_HTML = ROOT / "vla/reports/failure_analysis_20261127/failure_analysis.html"
TASKS = [f"T{i}" for i in range(1, 11)]
SEEDS = list(range(100000, 100025))
SECTION_ID = "joint-delta-action15-20261203"
PARENT_SECTION_ID = "joint-delta-20261203"
sys.path.insert(0, str(PROJECT / "vla_lab/scripts"))
from analyze_joint_delta import paired, stages, validate_task as validate_action50_task


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def atomic_bytes(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(value); stream.flush(); os.fsync(stream.fileno())
        temporary.replace(path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def immutable_bytes(path, value):
    path = Path(path)
    if path.exists():
        require(path.read_bytes() == value, f"Completed artifact changed: {path}")
    else:
        atomic_bytes(path, value)


def evaluation_api():
    from eval_smolvla_joint_delta_action15 import validate_checkpoint, inspect_commits
    return validate_checkpoint, inspect_commits


def validate_reference(parent):
    parent = Path(parent)
    require(read(parent / "status.json")["status"] == "complete", "Action50 pipeline is not complete")
    report_path = parent / "analysis/comparison.json"
    report = read(report_path)
    require(report["status"] == "complete" and report["combined"]["episodes"] == 250,
            "Action50 comparison is not complete")
    require(len(report["validation"]) == 10 and {x["task"] for x in report["validation"]} == set(TASKS)
            and all(x["status"] == "PASS" and x["episodes"] == 25 for x in report["validation"]),
            "Action50 validation is incomplete")
    receipt_path = parent / "analysis/append_report_receipt.json"
    receipt = read(receipt_path)
    require(receipt["status"] == "APPENDED" and receipt["comparison_sha256"] == sha(report_path),
            "Action50 published comparison changed")
    return report, receipt


def checkpoint_identity(parent):
    policy = Path(parent) / "train/checkpoints/025000/pretrained_model"
    validate_checkpoint, _ = evaluation_api()
    value = validate_checkpoint(policy, policy / "joint_delta_manifest.json", smoke=False)
    return {"policy_path": str(policy.resolve()), "model_sha256": value["model_sha256"],
            "config_sha256": value["config_sha256"],
            "training_config_sha256": value["training_config_sha256"],
            "stats_sha256": value["stats_sha256"], "processor_sha256": value["processor_sha256"],
            "delta_manifest_sha256": sha(policy / "joint_delta_manifest.json")}


def validate_metadata(metadata, reference, checkpoint, task):
    expected = {"schema": "joint-delta-action15-evaluation-v1", "task": task, "seeds": SEEDS,
                "chunk_size": 50, "n_action_steps": 15, "checkpoint_n_action_steps": 50,
                "execution_policy": "first15_of_predicted50_reanchor_from_current_raw_state",
                "evaluation_mode": "official", "preflight_only": False, "preflight_steps": None,
                "smoke_only": False, "smoke_steps": None, "fps": 15,
                "completed_training_steps": 25000, "training_mode": "official"}
    require(all(metadata.get(key) == value for key, value in expected.items()), "Action15 protocol differs")
    require(reference["chunk_size"] == reference["n_action_steps"] == 50
            and not reference["smoke_only"], "Reference is not official action50")
    fields = {"policy_path": "policy_path", "model_sha256": "model_sha256",
              "policy_config_sha256": "config_sha256", "training_config_sha256": "training_config_sha256",
              "delta_manifest_sha256": "delta_manifest_sha256", "stats_sha256": "stats_sha256",
              "processor_sha256": "processor_sha256"}
    for field, key in fields.items():
        require(metadata[field] == reference[field] == checkpoint[key], f"Checkpoint identity differs: {field}")
    for field in ("task", "seeds", "fps", "horizon_steps", "horizons_sha256", "seed_file_sha256", "device"):
        require(metadata[field] == reference[field], f"Paired environment/protocol differs: {field}")
    for filename, expected_hash in metadata["source_sha256"].items():
        require(sha(filename) == expected_hash, f"Evaluation source changed: {filename}")
        if filename in reference["source_sha256"]:
            require(expected_hash == reference["source_sha256"][filename], f"Shared simulator source differs: {filename}")


def episode_metrics(path, row, interval):
    """Extra physical/latency summaries after the evaluator verifies its commit."""
    with np.load(path, allow_pickle=False) as data:
        actions, delta = data["actions"], data["raw_delta_actions"]
        anchors, measured = data["chunk_anchors"], data["measured_states"]
        applied = data["applied_arm_targets"]
        count = len(actions); indexes = np.arange(count)
        require(count > 0 and actions.shape == delta.shape == measured.shape == (count, 16), "Wrong action dimensions")
        require(anchors.shape == applied.shape == (count, 14), "Wrong anchor/applied dimensions")
        require(all(np.isfinite(x).all() for x in (actions, delta, anchors, measured, applied)), "Nonfinite trajectory")
        require(np.array_equal(data["action_replan"], indexes % interval == 0)
                and np.array_equal(data["chunk_offsets"], indexes % interval)
                and np.array_equal(data["chunk_indices"], indexes // interval), "Incorrect execution interval")
        require(np.array_equal(anchors, measured[indexes // interval * interval, :14]), "Chunk anchor changed or stale")
        require(np.array_equal(actions[:, :14], delta[:, :14] + anchors), "Physical delta reconstruction differs")
        require(np.array_equal(actions[:, 14:], delta[:, 14:]), "Gripper representation changed")
        if interval == 15:
            require(np.array_equal(data["predicted_chunk_lengths"], np.full(count, 50))
                    and np.array_equal(data["retained_chunk_lengths"], np.full(count, 15)),
                    "Prediction50/execution15 trace differs")
        require(not json.loads(str(data["diagnostic_metadata"])).get("capture_errors"), "Metadata capture failed")
        jumps = np.max(np.abs(np.diff(actions[:, :14], axis=0)), axis=1)
        boundary = jumps[indexes[1:] % interval == 0]
        latency = data["select_action_wall_ms"]
        require(latency.shape == (count,) and np.isfinite(latency).all() and (latency >= 0).all(), "Invalid latency")
        return {"seed": row["seed"], "actions": count, "inference_count": int((indexes % interval == 0).sum()),
                "select_action_seconds": float(latency.sum()/1000),
                "joint_limit_clipped_steps": int(np.any(np.abs(applied-actions[:, :14]) > 1e-6, axis=1).sum()),
                "max_command_jump_rad": float(jumps.max()) if len(jumps) else 0.,
                "max_replan_jump_rad": float(boundary.max()) if len(boundary) else 0.,
                "max_absolute_delta_rad": float(np.abs(delta[:, :14]).max()), "artifact_sha256": sha(path)}


def validate_task(run, task, parent=PARENT):
    require(task in TASKS, "Unknown task")
    run, parent = Path(run), Path(parent)
    validate_reference(parent)
    reference_check = validate_action50_task(parent, task)
    checkpoint = checkpoint_identity(parent)
    folder, reference_folder = run / "eval" / task, parent / "eval" / task
    rows, summary = read(folder / "episodes.json"), read(folder / "summary.json")
    metadata = read(folder / "run_metadata.json")
    reference_metadata = read(reference_folder / "run_metadata.json")
    validate_metadata(metadata, reference_metadata, checkpoint, task)
    require(summary["complete"] is True and summary["episodes"] == len(rows) == 25
            and summary["task"] == task and summary["joint_delta_metadata"] == metadata,
            "Action15 task is incomplete")
    require(summary["chunk_size"] == 50 and summary["n_action_steps"] == 15 and not summary["smoke_only"], "Invalid task summary")
    require(summary["policy_path"] == checkpoint["policy_path"] and summary["horizon_steps"] == metadata["horizon_steps"], "Summary provenance differs")
    require([row["seed"] for row in rows] == SEEDS and all(row["task"] == task and type(row["success"]) is bool for row in rows), "Wrong paired seeds/outcomes")
    require(summary["successes"] == sum(row["success"] for row in rows), "Success count differs")
    _, inspect_commits = evaluation_api()
    committed, videos = inspect_commits(folder, metadata)
    require(committed == rows and videos == summary["videos"], "Derived index differs from committed records")
    require({p.name for p in folder.glob("episode_seed*.npz")} == {f"episode_seed{s}.npz" for s in SEEDS}, "Unexpected NPZ files")
    details = [episode_metrics(folder / f"episode_seed{row['seed']}.npz", row, 15) for row in rows]
    return {"status": "PASS", "task": task, "episodes": 25, "successes": summary["successes"],
            "checkpoint": checkpoint, "episode_checks": details, "reference_validation": reference_check,
            "summary_sha256": sha(folder / "summary.json"), "episodes_sha256": sha(folder / "episodes.json"),
            "metadata_sha256": sha(folder / "run_metadata.json")}


def summarize_metrics(rows):
    actions = sum(row["actions"] for row in rows)
    clipped = sum(row["joint_limit_clipped_steps"] for row in rows)
    return {"actions": actions, "inference_count": sum(row["inference_count"] for row in rows),
            "select_action_seconds": sum(row["select_action_seconds"] for row in rows),
            "joint_limit_clipped_steps": clipped, "joint_limit_clipped_fraction": clipped/actions,
            "max_command_jump_rad": max(row["max_command_jump_rad"] for row in rows),
            "max_replan_jump_rad": max(row["max_replan_jump_rad"] for row in rows)}


def render_section(report):
    combined, context = report["combined"], report["absolute_baseline_context"]
    interpretation = ("성공 횟수가 늘었다." if combined["difference_pp"] > 0 else
                      "성공 횟수가 줄었다." if combined["difference_pp"] < 0 else "전체 성공 횟수가 같았다.")
    rows = "".join(f"<tr><td>{task}</td><td>{entry['absolute_baseline_context']['baseline_successes']}/25</td>"
                   f"<td>{entry['paired']['baseline_successes']}/25</td><td>{entry['paired']['candidate_successes']}/25</td>"
                   f"<td>{entry['paired']['difference_pp']:+.1f}%p</td>"
                   f"<td>{entry['paired']['failure_to_success']} / {entry['paired']['success_to_failure']}</td></tr>"
                   for task, entry in report["tasks"].items())
    return f'''<section id="{SECTION_ID}"><h2>같은 증분 모델의 재계획 주기: action50 → action15</h2>
<p>앞 절의 25,000스텝 증분 행동 모델을 추가 학습 없이 그대로 사용했다. 모델·config·정규화·processor·manifest의 SHA가 두 평가에서 같다. 매번 50개 행동을 예측하고 앞 15개만 실행한 뒤, 새 RGB·관절 상태로 다시 추론했다. 15개 실행 동안 같은 청크 시작 실측 관절각으로 절대 목표를 복원하며 그리퍼 명령은 유지했다.</p>
<p><strong>증분 action50 {combined['baseline_successes']}/250 ({100*combined['baseline_rate']:.1f}%) → action15 {combined['candidate_successes']}/250 ({100*combined['candidate_rate']:.1f}%), {combined['difference_pp']:+.1f}%p.</strong> {interpretation}</p>
<p>T1~T10 각각 같은 seed 100000~100024, 기존 horizon과 success_original을 적용했다. 실패→성공 {combined['failure_to_success']}쌍, 성공→실패 {combined['success_to_failure']}쌍; 양측 exact McNemar p={combined['mcnemar_exact_two_sided_p']:.6g}. 두 평가 모두 동일한 한 학습 모델을 사용한 대응 비교다.</p>
<table><thead><tr><th>태스크</th><th>원래 절대 action50</th><th>증분 action50</th><th>증분 action15</th><th>15−50</th><th>실패→성공 / 성공→실패</th></tr></thead><tbody>{rows}</tbody></table>
<p>별도 맥락으로 원래 절대 행동 모델은 {context['baseline_successes']}/250 ({100*context['baseline_rate']:.1f}%)이며, 증분 action15와 차이는 {context['difference_pp']:+.1f}%p다. 이 비교는 행동 표현·정규화·재계획 주기가 함께 달라져 주기 하나의 효과로 해석하지 않는다.</p>
<p>15틱마다 재계획하면 한 번 생성한 미래 경로의 실행 길이가 줄고 새 관측을 더 자주 반영한다. 계산량과 생성 난수 소비도 달라진다. 결과는 이번 모델·공개 평가 seed의 관측이며, 단일 학습과 단일 평가 실행만으로 일반적 인과관계나 반복 실행 분산을 확정하지 않는다. 여러 태스크의 p값은 탐색적이고 다중비교 보정하지 않았다.</p>
<h3>실패 단계와 실행 계측</h3><pre>{html.escape(json.dumps({'failure_stages': report['failure_stages'], 'execution_metrics': report['execution_metrics']}, ensure_ascii=False, indent=2))}</pre>
<p>실패 단계는 같은 사후 진단 분류기 결과이며 공식 성공 판정이 아니다. clip 비율은 각 실행의 전체 행동 수를 분모로 한다. 추론 시간은 select_action 구간의 실측 합계로, 에피소드 길이·GPU 상태에 영향을 받아 하드웨어 성능 비교로 해석하지 않는다. 250개 신규 NPZ에서 예측50/실행15, 청크 경계 기준각, 복원식, 그리퍼·물리 clipping·commit SHA를 검증했다.</p></section>'''


def publish_report(run, report, section, parent=PARENT, target=TARGET_HTML, append_html=False):
    """Publish complete reports; parent receipt and immutable intent bind HTML bytes."""
    run, parent, target = Path(run), Path(parent), Path(target)
    require(report["status"] == "complete" and report["combined"]["episodes"] == 250, "Cannot publish partial results")
    directory = run / "analysis"
    comparison_path, receipt_path = directory / "comparison.json", directory / "append_report_receipt.json"
    comparison_bytes = encoded(report)
    style = "body{max-width:1150px;margin:40px auto;padding:0 20px;font:16px/1.7 sans-serif;color:#172033}table{border-collapse:collapse;width:100%}td,th{padding:8px;border:1px solid #ccd3de}th{background:#eef2f8}pre{white-space:pre-wrap;background:#f3f5f8;padding:16px}"
    standalone = f'<!doctype html><html lang="ko"><meta charset="utf-8"><title>증분 모델 action50·15 비교</title><style>{style}</style><body>{section}</body></html>'.encode()
    for path, content in ((comparison_path, comparison_bytes), (directory / "report.html", standalone)):
        if path.exists(): require(path.read_bytes() == content, f"Completed result changed: {path}")
    intent, before, after = None, None, None
    if append_html or receipt_path.exists():
        parent_receipt_path = parent / "analysis/append_report_receipt.json"
        parent_receipt = read(parent_receipt_path)
        require(parent_receipt["status"] == "APPENDED" and Path(parent_receipt["target"]).resolve() == target.resolve(), "Wrong parent HTML target")
        require(parent_receipt["comparison_sha256"] == sha(parent / "analysis/comparison.json"), "Parent comparison changed")
        backup = directory / "failure_analysis_before_action15.html"
        before = backup.read_bytes() if backup.exists() else target.read_bytes()
        require(digest(before) == parent_receipt["after_sha256"], "HTML does not extend the completed action50 receipt")
        text_before = before.decode()
        require(text_before.count(f'id="{PARENT_SECTION_ID}"') == 1 and f'id="{SECTION_ID}"' not in text_before
                and text_before.count("</body>") == 1, "Missing parent section or duplicate action15 section")
        after = text_before.replace("</body>", section + "\n</body>").encode()
        intent = {"schema": "joint-delta-action15-html-intent-v1", "status": "PREPARED", "target": str(target.resolve()),
                  "parent_append_receipt_sha256": sha(parent_receipt_path),
                  "parent_comparison_sha256": parent_receipt["comparison_sha256"],
                  "before_sha256": digest(before), "after_sha256": digest(after),
                  "comparison_sha256": digest(comparison_bytes), "section_sha256": digest(section.encode())}
        intent_path = directory / "append_report_intent.json"
        if intent_path.exists(): require(read(intent_path) == intent, "HTML append intent changed")
        current = target.read_bytes()
        require(current in (before, after), "Cumulative HTML changed outside this append")
        if receipt_path.exists():
            receipt = {**intent, "schema": "joint-delta-action15-html-receipt-v1", "status": "APPENDED",
                       "intent_sha256": sha(intent_path)}
            require(read(receipt_path) == receipt and current == after, "Completed HTML receipt changed")
        # All preconditions have passed before writing any report or HTML.
        immutable_bytes(backup, before)
        immutable_bytes(intent_path, encoded(intent))
    immutable_bytes(comparison_path, comparison_bytes)
    immutable_bytes(directory / "report.html", standalone)
    if append_html and not receipt_path.exists():
        if target.read_bytes() != after: atomic_bytes(target, after)
        receipt = {**intent, "schema": "joint-delta-action15-html-receipt-v1", "status": "APPENDED",
                   "intent_sha256": sha(directory / "append_report_intent.json")}
        immutable_bytes(receipt_path, encoded(receipt))


def analyze(run=RUN, append_html=False, parent=PARENT):
    run, parent = Path(run).resolve(), Path(parent).resolve()
    parent_report, _ = validate_reference(parent)
    results, validation, before, after, absolute = {}, [], [], [], []
    counters = {name: Counter() for name in ("action50", "action15")}
    metrics = {name: [] for name in counters}
    for task in TASKS:
        check = validate_task(run, task, parent); validation.append(check)
        old_rows = read(parent / "eval" / task / "episodes.json")
        new_rows = read(run / "eval" / task / "episodes.json")
        baseline_path = BASELINE / task / "episodes.json"
        baseline_rows = read(baseline_path)[:25]
        frozen = read(parent / "immutable_manifest.json")["input_sha256"]
        require(sha(baseline_path) == frozen[str(baseline_path)], "Historical baseline records changed")
        require([r["seed"] for r in baseline_rows] == SEEDS
                and all(r["task"] == task and type(r["success"]) is bool for r in baseline_rows), "Wrong absolute-baseline subset")
        a, b, c = [r["success"] for r in baseline_rows], [r["success"] for r in old_rows], [r["success"] for r in new_rows]
        absolute.extend(a); before.extend(b); after.extend(c)
        require(sum(b) == parent_report["tasks"][task]["paired"]["candidate_successes"], "Parent task results changed")
        entry = {"paired": paired(b, c), "absolute_baseline_context": paired(a, c), "failure_stages": {}, "failure_details": {}}
        for name, folder, rows in (("action50", parent / "eval" / task, old_rows), ("action15", run / "eval" / task, new_rows)):
            counts, details = stages(folder, rows)
            entry["failure_stages"][name], entry["failure_details"][name] = counts, details
            counters[name].update(counts)
        old_metrics = [episode_metrics(parent / "eval" / task / f"episode_seed{r['seed']}.npz", r, 50) for r in old_rows]
        metrics["action50"].extend(old_metrics); metrics["action15"].extend(check["episode_checks"])
        entry["execution_metrics"] = {"action50": summarize_metrics(old_metrics), "action15": summarize_metrics(check["episode_checks"])}
        results[task] = entry
    combined, context = paired(before, after), paired(absolute, after)
    require(combined["episodes"] == 250 and context["baseline_successes"] == 126
            and combined["baseline_successes"] == parent_report["combined"]["candidate_successes"], "Overall paired counts differ")
    checkpoint = validation[0]["checkpoint"]
    require(all(check["checkpoint"] == checkpoint for check in validation), "Tasks used different checkpoints")
    existing = run / "analysis/comparison.json"
    created = read(existing)["created_at"] if existing.exists() else datetime.now(ZoneInfo("Asia/Seoul")).isoformat()
    report = {"status": "complete", "created_at": created, "experiment": "joint_delta_action15_20261203",
              "comparison_labels": {"baseline": "joint_delta_action50", "candidate": "joint_delta_action15"},
              "combined": combined, "absolute_baseline_context": context,
              "action50_vs_absolute_baseline": parent_report["combined"], "tasks": results,
              "checkpoint": checkpoint, "validation": validation, "protocol": read(run / "experiment_protocol.json"),
              "reference": {"run": str(parent), "comparison_sha256": sha(parent / "analysis/comparison.json"),
                            "append_receipt_sha256": sha(parent / "analysis/append_report_receipt.json")},
              "failure_stages": {name: dict(counter) for name, counter in counters.items()},
              "execution_metrics": {name: summarize_metrics(rows) for name, rows in metrics.items()},
              "comparison_limits": ["One shared trained checkpoint; one rollout per public seed and condition.",
                  "Same layout seeds do not imply identical policy noise consumption or deterministic physics/rendering.",
                  "Primary comparison changes execution horizon50 to15, including reanchoring and inference frequency.",
                  "Absolute-baseline context changes representation, normalization and execution horizon together.",
                  "Failure stages are post-hoc diagnostics; per-task p-values are unadjusted exploratory comparisons."]}
    publish_report(run, report, render_section(report), parent, TARGET_HTML, append_html)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--validate-only", choices=TASKS)
    parser.add_argument("--append-html", action="store_true")
    args = parser.parse_args()
    require(not (args.validate_only and args.append_html), "Task validation cannot append a partial report")
    if args.validate_only:
        result = validate_task(args.run, args.validate_only)
        immutable_bytes(args.run / "eval" / args.validate_only / "validation.json", encoded(result))
        print(json.dumps({key: result[key] for key in ("status", "task", "episodes", "successes")}))
    else:
        print(json.dumps(analyze(args.run, args.append_html)["combined"]))


if __name__ == "__main__":
    main()
