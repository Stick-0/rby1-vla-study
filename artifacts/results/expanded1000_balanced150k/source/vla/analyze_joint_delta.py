#!/usr/bin/env python3
"""Validate all 250 joint-delta evaluations and compare identical baseline seeds."""
from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "lightwheel_rby1_transfer"
RUN = ROOT / "vla/runs/joint_delta_20261203"
BASELINE = ROOT / "vla/runs/eval_smolvla_t1_t10"
TASKS = [f"T{i}" for i in range(1, 11)]
SEEDS = list(range(100000, 100025))
sys.path.insert(0, str(PROJECT / "vla_lab/scripts"))
from failure_analysis import classify


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def paired(before, after):
    assert len(before) == len(after) and before
    gained = sum(not a and b for a, b in zip(before, after))
    lost = sum(a and not b for a, b in zip(before, after))
    n = gained + lost
    p = min(1., 2 * sum(math.comb(n, j) for j in range(min(gained, lost) + 1)) / 2**n) if n else 1.
    return dict(episodes=len(before), baseline_successes=sum(before), candidate_successes=sum(after),
                baseline_rate=sum(before) / len(before), candidate_rate=sum(after) / len(after),
                difference_pp=100 * (sum(after) - sum(before)) / len(before),
                failure_to_success=gained, success_to_failure=lost, mcnemar_exact_two_sided_p=p)


def validate_episode(path, row, horizon):
    with np.load(path, allow_pickle=False) as data:
        actions = np.asarray(data["actions"])
        delta = np.asarray(data["raw_delta_actions"])
        anchors = np.asarray(data["chunk_anchors"])
        measured = np.asarray(data["measured_states"])
        applied = np.asarray(data["applied_arm_targets"])
        limits = np.asarray(data["arm_joint_limits"])
        n = len(actions)
        assert actions.shape == delta.shape == measured.shape == (n, 16) and n > 0
        assert anchors.shape == applied.shape == (n, 14) and limits.shape == (14, 2)
        assert all(np.isfinite(a).all() for a in (actions, delta, anchors, measured, applied, limits))
        replans = np.arange(n) % 50 == 0
        assert np.array_equal(data["action_replan"], replans), "Actual chunk execution differs from action50"
        assert np.array_equal(data["chunk_offsets"], np.arange(n) % 50)
        # Chunk ids may be zero- or one-based; their differences and boundaries must be exact.
        ids = np.asarray(data["chunk_indices"])
        assert ids.shape == (n,) and np.array_equal(ids - ids[0], np.arange(n) // 50)
        assert np.array_equal(anchors[replans], measured[replans, :14]), "Anchor is not raw replan observation"
        starts = np.arange(n) // 50 * 50
        assert np.array_equal(anchors, anchors[starts]), "Anchor drifted within an action chunk"
        expected = delta[:, :14].astype(np.float64) + anchors.astype(np.float64)
        error = float(np.max(np.abs(actions[:, :14] - expected)))
        assert np.array_equal(actions[:, :14], delta[:, :14] + anchors), f"Delta reconstruction mismatch: {error}"
        assert np.array_equal(actions[:, 14:], delta[:, 14:]), "Gripper was made relative"
        assert np.allclose(applied, np.clip(actions[:, :14], limits[:, 0], limits[:, 1]), atol=1e-6, rtol=0)
        assert bool(data["success"]) == row["success"]
        assert len(data["trace"]) == row["action_count"] == n
        diagnostics = [json.loads(str(x)) for x in data["diagnostics"]]
        terminal = json.loads(str(data["terminal_diagnostics"]))
        meta = json.loads(str(data["diagnostic_metadata"]))
        assert len(diagnostics) == row["steps"] == n + int(row["success"])
        assert all(not d.get("capture_errors") for d in [*diagnostics, terminal, meta])
        assert all(d["control_step"] == i + 1 and d["task"] == row["task"] for i, d in enumerate(diagnostics))
        assert int(replans.sum()) == row["inference_count"]
        if row["success"]:
            assert terminal["success_original"] and terminal["phase"] == "post_update_terminal_success"
        else:
            assert row["steps"] == horizon and terminal["phase"] == "post_action_refresh_only"
        jumps = np.max(np.abs(np.diff(actions[:, :14], axis=0)), axis=1)
        return dict(actions=n, reconstruction_max_error_rad=error,
                    joint_limit_clipped_steps=int(np.any(np.abs(applied - actions[:, :14]) > 1e-6, axis=1).sum()),
                    max_command_jump_rad=float(jumps.max()) if jumps.size else 0.,
                    max_absolute_delta_rad=float(np.abs(delta[:, :14]).max()),
                    artifact_sha256=sha(path))


def validate_task(run, task):
    from eval_smolvla_joint_delta import validate_checkpoint, inspect_commits
    folder = Path(run) / "eval" / task
    rows, summary = read(folder / "episodes.json"), read(folder / "summary.json")
    assert len(rows) == summary["episodes"] == 25
    assert summary["task"] == task and summary["chunk_size"] == summary["n_action_steps"] == 50
    assert not summary.get("smoke_only", False)
    assert [r["seed"] for r in rows] == SEEDS
    assert summary["successes"] == sum(r["success"] for r in rows)
    expected_policy = Path(run) / "train/checkpoints/025000/pretrained_model"
    assert Path(summary["policy_path"]).resolve() == expected_policy.resolve()
    checkpoint = validate_checkpoint(expected_policy, expected_policy / "joint_delta_manifest.json", smoke=False)
    metadata = read(folder / "run_metadata.json")
    assert summary["complete"] is True and summary["joint_delta_metadata"] == metadata
    assert metadata["completed_training_steps"] == 25000 and metadata["training_mode"] == "official"
    assert metadata["model_sha256"] == checkpoint["model_sha256"]
    assert metadata["stats_sha256"] == checkpoint["stats_sha256"]
    assert metadata["processor_sha256"] == checkpoint["processor_sha256"]
    assert metadata["delta_manifest_sha256"] == sha(expected_policy / "joint_delta_manifest.json")
    for filename, expected_hash in metadata["source_sha256"].items():
        assert sha(filename) == expected_hash, f"Evaluation source changed: {filename}"
    committed_rows, committed_videos = inspect_commits(folder, metadata)
    assert committed_rows == rows and committed_videos == summary["videos"], "Derived index differs from committed episodes"
    horizon = int(read(PROJECT / "vla_lab/eval_horizons.json")[task])
    assert summary["horizon_steps"] == horizon
    assert {p.name for p in folder.glob("episode_seed*.npz")} == {f"episode_seed{s}.npz" for s in SEEDS}
    receipts = []
    for row in rows:
        assert row["task"] == task and type(row["success"]) is bool
        assert row["chunk_size"] == row["n_action_steps"] == 50
        receipts.append(validate_episode(folder / f"episode_seed{row['seed']}.npz", row, horizon))
    return dict(status="PASS", task=task, episodes=25, successes=summary["successes"],
                validated_actions=sum(x["actions"] for x in receipts),
                reconstruction_max_error_rad=max(x["reconstruction_max_error_rad"] for x in receipts),
                joint_limit_clipped_steps=sum(x["joint_limit_clipped_steps"] for x in receipts),
                episode_checks=receipts,
                summary_sha256=sha(folder / "summary.json"), episodes_sha256=sha(folder / "episodes.json"))


def stages(folder, rows):
    counts, details = Counter(), []
    for row in rows:
        if row["success"]:
            continue
        with np.load(folder / f"episode_seed{row['seed']}.npz", allow_pickle=False) as data:
            trace = [json.loads(str(x)) for x in data["trace"]]
            marks = json.loads(str(data["landmarks"])) if "landmarks" in data else {}
            stage, reason = classify(row["task"], trace, marks) if trace else ("approach", "no action frames")
        counts[stage] += 1
        details.append(dict(task=row["task"], seed=row["seed"], stage=stage, reason=reason))
    return dict(counts), details


def analyze(run, append_html=False):
    run = Path(run).resolve()
    results, validations, before, after = {}, [], [], []
    stage_counts = {"baseline": Counter(), "candidate": Counter()}
    for task in TASKS:
        validations.append(validate_task(run, task))
        old = read(BASELINE / task / "episodes.json")[:25]
        new = read(run / "eval" / task / "episodes.json")
        assert [r["seed"] for r in old] == SEEDS
        assert all(r["task"] == task and type(r["success"]) is bool for r in old)
        b, c = [r["success"] for r in old], [r["success"] for r in new]
        before.extend(b); after.extend(c)
        entry = {"paired": paired(b, c), "failure_stages": {}, "failure_details": {}}
        for arm, folder, rows in [("baseline", BASELINE / task, old), ("candidate", run / "eval" / task, new)]:
            counts, details = stages(folder, rows)
            entry["failure_stages"][arm] = counts
            entry["failure_details"][arm] = details
            stage_counts[arm].update(counts)
        results[task] = entry
    combined = paired(before, after)
    assert combined["episodes"] == 250 and combined["baseline_successes"] == 126
    report_path = run / "analysis/comparison.json"
    prior = read(report_path) if report_path.exists() else None
    report = dict(status="complete", created_at=prior["created_at"] if prior else datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
                  experiment="joint_delta_20261203", combined=combined, tasks=results,
                  failure_stages={k: dict(v) for k, v in stage_counts.items()},
                  validation=validations, protocol=read(run / "experiment_protocol.json"),
                  comparison_limits=["One training run per representation; no repeated-run variance estimate.",
                                     "Same public layout seeds, not an independent holdout.",
                                     "Action arm normalization is recomputed for the new representation.",
                                     "RTX rendering and inference can remain nondeterministic.",
                                     "Failure stages are diagnostics, not official success predicates."])
    receipt_path = run / "analysis/append_report_receipt.json"
    if receipt_path.exists():
        # Validate an already published result before touching any saved bytes.
        saved = read(receipt_path)
        assert prior == report, "Completed comparison changed; inspect before replacing the appended report"
        assert saved["comparison_sha256"] == sha(report_path)
        assert saved["after_sha256"] == sha(saved["target"])
    write(report_path, report)
    rows_html = "".join(f"<tr><td>{task}</td><td>{r['paired']['baseline_successes']}/25</td>"
                        f"<td>{r['paired']['candidate_successes']}/25</td><td>{r['paired']['difference_pp']:+.1f}%p</td>"
                        f"<td>{r['paired']['failure_to_success']} / {r['paired']['success_to_failure']}</td></tr>"
                        for task, r in results.items())
    interpretation = ("이번 조건에서 관측 성공률이 높아졌다." if combined["difference_pp"] > 0 else
                      "이번 조건에서 관측 성공률이 낮아졌다." if combined["difference_pp"] < 0 else
                      "이번 조건에서 전체 성공 횟수가 같았다.")
    interpretation += " 단일 학습·평가 실행의 관측이며, 증분 표현의 일반적인 우월성 또는 무효를 확정하지 않는다."
    section = f'''<section id="joint-delta-20261203"><h2>관절 증분 행동 재학습 — T1~T10 각 25회</h2>
<p>원본 성공 시연 500개로 공개 smolvla_base에서 25,000스텝 학습했다. 현재 RGB 3개·관절 상태 16D·언어 입력과 action50을 유지했다. GT·관측기·추가 slew 제한은 사용하지 않았다.</p>
<p>팔 14개는 Δ[k] = 절대 목표[t+k] − 실측 관절각[t]로 표현했다. 정규화 전에 변환하고, 평가에서는 역정규화 뒤 청크 시작의 같은 기준각을 더해 복원했다. 청크 내에서 기준각을 갱신하거나 증분을 누적하지 않았다. 그리퍼 2개는 원래 명령을 유지했다.</p>
<p><strong>대응 베이스라인 {combined['baseline_successes']}/250 ({100*combined['baseline_rate']:.1f}%) → 증분 모델 {combined['candidate_successes']}/250 ({100*combined['candidate_rate']:.1f}%), {combined['difference_pp']:+.1f}%p</strong></p>
<p>동일 seed 100000~100024, 기존 태스크 horizon과 success_original. 실패→성공 {combined['failure_to_success']}쌍, 성공→실패 {combined['success_to_failure']}쌍; 양측 exact McNemar p={combined['mcnemar_exact_two_sided_p']:.6g}.</p>
<table><thead><tr><th>태스크</th><th>절대값</th><th>증분값</th><th>차이</th><th>실패→성공 / 성공→실패</th></tr></thead><tbody>{rows_html}</tbody></table>
<p>{interpretation}</p><p>학습 데이터·예산은 같으며 팔 행동의 정규화 통계는 증분 표현에 맞춰 다시 계산했다. 공개 평가 seed, 태스크당 25회, 단일 학습 seed라는 비교 한계가 있다. 실패 단계 분류는 사후 진단이다.</p>
<h3>실패 단계 집계</h3><pre>{html.escape(json.dumps(report['failure_stages'],ensure_ascii=False,indent=2))}</pre>
<p>250개 episode의 유한 행동값·청크 기준각·증분 복원·그리퍼 유지·관절 한계 clipping·성공 기록을 검증했다.</p></section>'''
    style = "body{max-width:1100px;margin:40px auto;padding:0 20px;font:16px/1.7 sans-serif;color:#172033}table{border-collapse:collapse;width:100%}td,th{padding:8px;border:1px solid #ccd3de}th{background:#eef2f8}pre{white-space:pre-wrap;background:#f3f5f8;padding:16px}"
    (run / "analysis/report.html").write_text(f'<!doctype html><html lang="ko"><meta charset="utf-8"><title>관절 증분 행동 실험</title><style>{style}</style><body>{section}</body></html>')
    if append_html:
        target = ROOT / "vla/reports/failure_analysis_20261127/failure_analysis.html"
        existing = target.read_text()
        receipt = run / "analysis/append_report_receipt.json"
        if 'id="joint-delta-20261203"' in existing:
            saved = read(receipt)
            assert saved["after_sha256"] == sha(target) and saved["comparison_sha256"] == sha(run / "analysis/comparison.json")
        else:
            assert existing.count("</body>") == 1
            backup = run / "analysis/failure_analysis_before_joint_delta.html"
            assert not backup.exists(), "Review an interrupted HTML append before retry"
            backup.write_text(existing)
            updated = existing.replace("</body>", section + "\n</body>")
            temporary = target.with_suffix(".html.tmp")
            temporary.write_text(updated); temporary.replace(target)
            write(receipt, dict(status="APPENDED", target=str(target), before_sha256=sha(backup), after_sha256=sha(target),
                                comparison_sha256=sha(run / "analysis/comparison.json")))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--append-html", action="store_true")
    args = parser.parse_args()
    if args.task:
        result = validate_task(args.run, args.task)
        write(args.run / "eval" / args.task / "validation.json", result)
        print(json.dumps({k: v for k, v in result.items() if k != "episode_checks"}))
    else:
        result = analyze(args.run, args.append_html)
        print(json.dumps(result["combined"]))


if __name__ == "__main__":
    main()
