#!/usr/bin/env python3
"""Audit 300 retained + 200 changed-strategy demonstrations and paired evaluation.

All reports require 250 complete original-predicate evaluations and a standard
absolute action50 checkpoint trained from the pinned public base for25k steps.
The cumulative report extends the completed action15 HTML receipt transactionally.
No simulator or GPU is loaded. --task validates only one completed evaluation.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime
import fcntl
import hashlib
import html
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from zoneinfo import ZoneInfo
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "lightwheel_rby1_transfer"
RUN = ROOT / "vla/runs/grasp_strategy_replacement_20261203"
PARENT = ROOT / "vla/runs/joint_delta_action15_20261203"
BASELINE = ROOT / "vla/runs/eval_smolvla_t1_t10"
BASE_MODEL = ROOT / "vla/runs/smolvla_t1_t10/checkpoints/025000/pretrained_model"
TARGET_HTML = ROOT / "vla/reports/failure_analysis_20261127/failure_analysis.html"
TASKS = [f"T{i}" for i in range(1, 11)]
CHANGED = {"T3", "T4", "T7", "T10"}
SEEDS = list(range(100000, 100025))
SECTION_ID = "grasp-strategy-replacement-20261203"
PARENT_SECTION_ID = "joint-delta-action15-20261203"
sys.path.insert(0, str(PROJECT / "vla_lab/scripts"))
from failure_analysis import classify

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


def paired(before, after):
    require(len(before) == len(after) > 0 and all(type(x) is bool for x in [*before, *after]),
            "Paired outcomes must be nonempty boolean lists of equal size")
    gained = sum(not a and b for a, b in zip(before, after))
    lost = sum(a and not b for a, b in zip(before, after)); discordant = gained + lost
    p = min(1., 2 * sum(math.comb(discordant, j) for j in range(min(gained, lost) + 1)) / 2**discordant) if discordant else 1.
    return dict(episodes=len(before), baseline_successes=sum(before), candidate_successes=sum(after),
                baseline_rate=sum(before)/len(before), candidate_rate=sum(after)/len(after),
                difference_pp=100*(sum(after)-sum(before))/len(before),
                failure_to_success=gained, success_to_failure=lost, mcnemar_exact_two_sided_p=p)


def checkpoint_identity(run, full_dataset=True):
    from prepare_strategy_replacement import check_manifest, DATASET_REL, MODEL_MANIFEST, PUBLIC_SHA, BASE_REVISION
    from train_strategy_replacement import verify_checkpoint
    dataset = check_manifest(run, full=full_dataset)
    require(dataset["episodes"] == 500 and dataset["original_episodes"] == 300
            and dataset["replacement_episodes"] == 200 and set(dataset["replaced_tasks"]) == CHANGED,
            "Wrong replacement composition")
    model = run / "train/checkpoints/025000/pretrained_model"
    manifest = verify_checkpoint(model, run, read(run / DATASET_REL / "meta/stats.json"), "official")
    require(manifest["completed_steps"] == 25000 and manifest["dataset_episodes"] == 500
            and manifest["dataset_frames"] == dataset["frames"] and manifest["original_episodes"] == 300
            and manifest["replacement_episodes"] == 200 and manifest["initial_policy_sha256"] == PUBLIC_SHA
            and manifest["initial_policy_revision"] == BASE_REVISION, "Wrong final training provenance")
    require(manifest["stats_sha256"] == sha(run / DATASET_REL / "meta/stats.json"), "Dataset normalization changed")
    status = read(run / "train/training_status.json")
    require(status["status"] == "complete" and status["step"] == status["steps"] == 25000
            and status["training_mode"] == "official", "Training is not complete")
    config, baseline = read(model / "config.json"), read(BASE_MODEL / "config.json")
    for key in ("type", "n_obs_steps", "input_features", "output_features", "chunk_size", "n_action_steps",
                "max_state_dim", "max_action_dim", "normalization_mapping", "freeze_vision_encoder",
                "train_expert_only", "train_state_proj", "use_amp", "adapt_to_pi_aloha",
                "use_delta_joint_actions_aloha", "num_steps", "resize_imgs_with_padding"):
        require(config[key] == baseline[key], f"Baseline policy option changed: {key}")
    require(config["chunk_size"] == config["n_action_steps"] == 50
            and config["output_features"]["action"]["shape"] == [16], "Wrong action representation")
    for marker in ("joint_delta_manifest.json", "gt_pose_config.json", "observer_config.json", "observer.safetensors"):
        require(not (model / marker).exists(), f"Nonstandard policy marker: {marker}")
    training, original = read(model / "train_config.json"), read(BASE_MODEL / "train_config.json")
    for key in ("steps", "batch_size", "seed", "num_workers", "save_freq", "log_freq", "eval_freq",
                "optimizer", "scheduler", "use_policy_training_preset", "rename_map"):
        require(training[key] == original[key], f"Baseline training option changed: {key}")
    audit = manifest["training_config_audit"]
    require(audit["status"] == "PASS" and audit["original_forward_loss_unchanged"] is True
            and audit["action_representation"] == "absolute_joint_targets_v1"
            and audit["baseline_train_config_sha256"] == sha(BASE_MODEL / "train_config.json"), "Training audit differs")
    require(manifest["action_representation"] == "absolute_joint_targets_v1", "Not original absolute actions")
    return dict(policy_path=str(model.resolve()), model_sha256=manifest["model_sha256"],
                config_sha256=manifest["config_sha256"], training_config_sha256=manifest["training_config_sha256"],
                processor_sha256=manifest["processor_sha256"], stats_sha256=manifest["stats_sha256"],
                checkpoint_manifest_sha256=sha(model / MODEL_MANIFEST),
                dataset_manifest_sha256=sha(run / "dataset_manifest.json"), dataset_frames=dataset["frames"],
                initial_policy_sha256=PUBLIC_SHA, training_attempt=manifest["attempt"],
                resume_from_step=manifest["resume_from_step"], resume_sampler_exact=manifest["resume_sampler_exact"])


def validate_metadata(metadata, checkpoint, task, horizon):
    expected = dict(task=task, seeds=SEEDS, horizon_steps=horizon, fps=15, chunk_size=50, n_action_steps=50)
    require(all(metadata.get(key) == value for key, value in expected.items()), "Evaluation conditions differ")
    for key in ("policy_path", "model_sha256", "config_sha256", "processor_sha256", "checkpoint_manifest_sha256"):
        require(metadata[key] == checkpoint[key], f"Evaluation checkpoint differs: {key}")
    source = metadata["source_sha256"]
    require(bool(source), "Missing evaluator/simulator source identity")
    required = {"eval_smolvla_instrumented.py", "sim_env.py", "eval_diagnostics.py", "rby1_format.py"}
    require(required <= {Path(p).name for p in source}, "Missing original evaluator/environment sources")
    for path, value in source.items():
        require(Path(path).is_absolute() and sha(path) == value, f"Evaluation source changed: {path}")


def episode_check(path, row, horizon):
    with np.load(path, allow_pickle=False) as data:
        actions = data["actions"]; count = len(actions)
        require(count > 0 and actions.shape == (count, 16) and np.isfinite(actions).all(), "Invalid absolute actions")
        require(bool(data["success"]) == row["success"] and row["action_count"] == len(data["trace"]) == count,
                "Episode outcome or action count differs")
        replans = np.arange(count) % 50 == 0
        require(np.array_equal(data["action_replan"], replans) and row["inference_count"] == int(replans.sum()),
                "Actual execution is not action50")
        diagnostics = [json.loads(str(x)) for x in data["diagnostics"]]
        terminal, metadata = json.loads(str(data["terminal_diagnostics"])), json.loads(str(data["diagnostic_metadata"]))
        require(len(diagnostics) == row["steps"] == count + int(row["success"]), "Wrong diagnostic step count")
        require(all(not x.get("capture_errors") for x in [*diagnostics, terminal, metadata]), "Incomplete diagnostic capture")
        require(all(x["control_step"] == i+1 and x["task"] == row["task"] for i, x in enumerate(diagnostics)),
                "Diagnostic task or frame identity differs")
        if row["success"]:
            require(row["steps"] <= horizon and terminal["success_original"] is True
                    and terminal["phase"] == "post_update_terminal_success", "Success was not originally latched")
        else:
            require(row["steps"] == horizon and not terminal["success_original"]
                    and terminal["phase"] == "post_action_refresh_only", "Failure horizon/latch differs")
        latency = data["select_action_wall_ms"]
        require(latency.shape == (count,) and np.isfinite(latency).all() and (latency >= 0).all(), "Invalid inference timing")
        jumps = np.max(np.abs(np.diff(actions[:, :14], axis=0)), axis=1)
        boundary = jumps[np.arange(1, count) % 50 == 0]
        return dict(seed=row["seed"], actions=count, inference_count=int(replans.sum()),
                    select_action_seconds=float(latency.sum()/1000),
                    max_command_jump_rad=float(jumps.max()) if len(jumps) else 0.,
                    max_replan_jump_rad=float(boundary.max()) if len(boundary) else 0.,
                    artifact_sha256=sha(path))


def validate_task(run, task, checkpoint=None, save=True):
    run = Path(run).resolve(); require(task in TASKS, "Unknown task")
    checkpoint = checkpoint or checkpoint_identity(run)
    folder = run / "eval" / task
    rows, summary, metadata = (read(folder / name) for name in ("episodes.json", "summary.json", "evaluation_manifest.json"))
    require(metadata["source_sha256"] == read(run / "immutable_manifest.json")["source_sha256"],
            "Evaluation source receipt differs from the frozen experiment")
    horizon = int(read(PROJECT / "vla_lab/eval_horizons.json")[task])
    validate_metadata(metadata, checkpoint, task, horizon)
    require(len(rows) == summary["episodes"] == 25 and summary["task"] == task
            and summary["policy_path"] == checkpoint["policy_path"] and summary["horizon_steps"] == horizon,
            "Incomplete task or wrong checkpoint")
    require(summary["chunk_size"] == summary["n_action_steps"] == 50
            and summary["diagnostic_schema"] == "success-snapshot-v1", "Wrong evaluation protocol")
    require([r["seed"] for r in rows] == SEEDS and summary["seeds"] == [SEEDS[0], SEEDS[-1]]
            and all(r["task"] == task and type(r["success"]) is bool for r in rows), "Wrong paired seeds/outcomes")
    require(summary["successes"] == sum(r["success"] for r in rows), "Wrong success count")
    require(all(r["chunk_size"] == r["n_action_steps"] == 50 for r in rows), "Per-episode chunk differs")
    require({p.name for p in folder.glob("episode_seed*.npz")} == {f"episode_seed{s}.npz" for s in SEEDS},
            "Missing or extra episode trajectories")
    checks = [episode_check(folder / f"episode_seed{r['seed']}.npz", r, horizon) for r in rows]
    require(summary["inference_count"] == sum(r["inference_count"] for r in rows), "Summary inference count differs")
    result = dict(status="PASS", task=task, episodes=25, successes=summary["successes"], checkpoint=checkpoint,
                  summary_sha256=sha(folder / "summary.json"), episodes_sha256=sha(folder / "episodes.json"),
                  evaluation_manifest_sha256=sha(folder / "evaluation_manifest.json"), episode_checks=checks)
    path = folder / "validation.json"
    if path.exists(): require(read(path) == result, "Previously validated evaluation changed")
    if save: immutable_bytes(path, encoded(result))
    return result


def stage_counts(folder, rows):
    counts, details, artifacts = Counter(), [], {}
    for row in rows:
        path = folder / f"episode_seed{row['seed']}.npz"
        artifacts[path.name] = sha(path)
        with np.load(path, allow_pickle=False) as data:
            require(bool(data["success"]) == row["success"], "Trace success differs from index")
            trace = [json.loads(str(x)) for x in data["trace"]]
            require(len(trace) == len(data["actions"]) == row["steps"]-int(row["success"]), "Trace count differs")
            if row["success"]: continue
            marks = json.loads(str(data["landmarks"])) if "landmarks" in data else {}
            stage, reason = classify(row["task"], trace, marks) if trace else ("approach", "no action frames")
            counts[stage] += 1; details.append(dict(task=row["task"], seed=row["seed"], stage=stage, reason=reason))
    return dict(counts), details, artifacts


def reference_ready(parent):
    require(read(parent / "status.json")["status"] == "complete", "Preceding action15 pipeline is not complete")
    report, receipt = read(parent / "analysis/comparison.json"), read(parent / "analysis/append_report_receipt.json")
    require(report["status"] == "complete" and report["combined"]["episodes"] == 250
            and len(report["validation"]) == 10 and {x["task"] for x in report["validation"]} == set(TASKS)
            and all(x["status"] == "PASS" and x["episodes"] == 25 for x in report["validation"]),
            "Preceding action15 analysis is incomplete")
    require(receipt["status"] == "APPENDED" and receipt["comparison_sha256"] == sha(parent / "analysis/comparison.json"),
            "Preceding HTML receipt differs")
    return dict(run=str(parent), comparison_sha256=sha(parent / "analysis/comparison.json"),
                append_receipt_sha256=sha(parent / "analysis/append_report_receipt.json"))


def collection_yield(run):
    """Count every consumed layout attempt, including saved-but-rejected successes."""
    from strategy_replacement_io import check_commit
    result = {}
    for label, phase, target in (("pilot", "preflight_oracles", 3), ("official", "oracles", 50)):
        result[label] = {}
        manifest_path = run / ("preflight_collection_manifest.json" if label == "pilot" else "collection_manifest.json")
        completed = read(manifest_path)
        require(completed["status"] == "complete" and set(completed["tasks"]) == CHANGED,
                "Missing immutable completed collection inventory")
        for task in TASKS:
            if task not in CHANGED: continue
            folder = run / phase / task
            # Per-task progress manifests refresh updated_at during resume.
            # The completed root inventory is stable and binds the same episodes.
            manifest = completed["tasks"][task]
            require(manifest["status"] == "complete" and manifest["task"] == task
                    and manifest["saved"] == manifest["target"] == len(manifest["episodes"]) == target,
                    "Collection yield requires complete pilot and official tasks")
            entries = {entry["seed"]: entry for entry in manifest["episodes"]}
            require(len(entries) == target, "Duplicate collection seeds")
            attempts = sorted(folder.glob("episodes/seed*/attempt.json"))
            require(len(attempts) >= target, "Missing consumed-attempt records")
            failures, method_failures, hashes = Counter(), Counter(), {}
            accepted, method_failed, success_failed, contact_failed, interrupted = 0, 0, 0, 0, 0
            drawer_parameters = None
            seen = set()
            for path in attempts:
                value = read(path); seed = value["seed"]
                require(value["task"] == task and seed not in seen and path.parent.name == f"seed{seed:06d}",
                        "Attempt identity differs")
                require((9000 <= seed < 9015) if label == "pilot" else (0 <= seed < 150), "Wrong collection seed range")
                seen.add(seed); hashes[str(path)] = sha(path)
                commit_path = path.parent / "commit.json"
                if commit_path.exists():
                    require(seed in entries and check_commit(commit_path) == entries[seed], "Accepted commit inventory differs")
                    require(value["success_original"] is True and value["strategy_report"]["passed"] is True
                            and not value["self_contacts"], "Accepted attempt did not pass all collection gates")
                    accepted += 1; hashes[str(commit_path)] = sha(commit_path)
                    if task in ("T4", "T7"):
                        parameters = value["strategy_report"]["parameters"]
                        selected = {key: parameters[key] for key in (
                            "inserted_finger", "other_finger", "gripper_command", "insertion_path",
                            "nominal_axis_degrees", "commanded_axis_degrees", "maximum_measured_axis_degrees",
                            "insertion_depth_m", "insertion_xy_tolerance_m")}
                        require(drawer_parameters is None or drawer_parameters == selected, "Drawer method changed within one task")
                        drawer_parameters = selected
                    continue
                require(seed not in entries, "Committed success has no commit file")
                stage = value.get("failure_stage") or value.get("status", "unknown")
                failures[stage] += 1
                method_bad = bool(value.get("strategy_report")) and value["strategy_report"].get("passed") is not True
                if method_bad: method_failures[stage] += 1
                method_failed += int(method_bad)
                success_failed += int(value.get("success_original") is not True)
                contact_failed += int(bool(value.get("self_contacts")))
                interrupted += int(value.get("status") == "INTERRUPTED")
            require(accepted == target and set(entries) <= seen, "Missing accepted collection attempts")
            result[label][task] = dict(attempts=len(attempts), accepted=accepted, acceptance_rate=accepted/len(attempts),
                rejected=len(attempts)-accepted, method_failed_attempts=method_failed,
                original_success_failed_attempts=success_failed, self_contact_failed_attempts=contact_failed,
                interrupted_attempts=interrupted, rejected_stage_counts=dict(failures),
                method_failed_stage_counts=dict(method_failures), drawer_parameters=drawer_parameters,
                completed_collection_manifest_sha256=sha(manifest_path), attempt_and_commit_sha256=hashes)
    return result


def render_section(report):
    combined = report["combined"]
    rows = "".join(f"<tr><td>{task}</td><td>{'교체' if task in CHANGED else '유지'}</td>"
        f"<td>{entry['paired']['baseline_successes']}/25</td><td>{entry['paired']['candidate_successes']}/25</td>"
        f"<td>{entry['paired']['difference_pp']:+.1f}%p</td><td>{entry['paired']['failure_to_success']} / {entry['paired']['success_to_failure']}</td>"
        f"<td>{entry['paired']['mcnemar_exact_two_sided_p']:.5g}</td></tr>" for task, entry in report["tasks"].items())
    groups = "".join(f"<li>{'수집 동작 교체 4개' if name == 'changed4' else '원본 시연 유지 6개'}: "
        f"{value['baseline_successes']}/{value['episodes']} → {value['candidate_successes']}/{value['episodes']}, "
        f"{value['difference_pp']:+.1f}%p; exact McNemar p={value['mcnemar_exact_two_sided_p']:.5g}</li>"
        for name, value in report["groups"].items())
    direction = "늘었다" if combined["difference_pp"] > 0 else "줄었다" if combined["difference_pp"] < 0 else "같았다"
    yields = "".join(f"<tr><td>{'파일럿' if phase == 'pilot' else '본 수집'}</td><td>{task}</td>"
        f"<td>{value['accepted']}/{value['attempts']} ({100*value['acceptance_rate']:.1f}%)</td>"
        f"<td>{value['method_failed_attempts']}</td><td>{value['original_success_failed_attempts']}</td>"
        f"<td>{value['self_contact_failed_attempts']}</td><td>{value['interrupted_attempts']}</td></tr>"
        for phase, tasks in report["collection_yield"].items() for task, value in tasks.items())
    drawer = "; ".join(f"{task}: 손목 축 명령 {report['collection_yield']['official'][task]['drawer_parameters']['commanded_axis_degrees']:g}°, "
                       f"측정 허용 한계 {report['collection_yield']['official'][task]['drawer_parameters']['maximum_measured_axis_degrees']:g}°"
                       for task in ("T4", "T7"))
    return f'''<section id="{SECTION_ID}"><h2>T3·T4·T7·T10 수집 동작 교체 후 절대 행동 재학습</h2>
<p>T3·T4·T7·T10은 새 수집 전략으로 원래 성공 조건과 전략 검증을 통과한 시연을 각 50개씩 모았다. 나머지 6개 태스크의 기존 시연 각 50개를 그대로 유지했다. 총 500개(원본 300개+신규 200개)로 공개 smolvla_base에서 25,000스텝을 새로 학습했다. 배치 16, 학습 seed 1000, 기존 손실·optimizer·scheduler를 유지했다.</p>
<p><strong>수집 동작:</strong> T3 케첩은 위에서 내려찍는 파지 없이 수평 측면으로 접근해 잡았다. T10의 두 캔은 수평 기준 아래로 35° 기울인 사선 측면으로 접근해 잡았다. T4·T7 서랍은 그리퍼를 완전히 벌린 채 한 손가락만 손잡이 틈에 수직으로 삽입한 뒤 바깥으로 당겼다. 양 손가락으로 집는 동작으로 전환하는 fallback은 없다. {drawer}. T4의 작은 손목 기울기는 IK 접근성을 위한 것으로, 삽입 경로는 수직이고 측정 축 각도를 별도로 검증했다.</p>
<p>명령만으로 요청한 파지 방법을 달성했다고 간주하지 않았다. 측면 파지는 실제 TCP 접근·자세·물체와 손의 연속 동반 상승을 확인했고, 서랍은 한 손가락의 배타적 삽입·접촉과 당기는 동안의 열림을 확인했다. 원래 성공 판정, 방법 측정 gate와 자기 충돌 검사를 모두 통과한 시연만 사용했다. 파일럿은 태스크당 3개, 본 수집은 50개 성공을 목표로 하고 한 layout seed는 한 번만 시도했다.</p>
<p>입력은 현재 RGB 3개·관절 상태 16D·언어, 출력은 팔 절대 관절 목표 14개와 기존 그리퍼 명령 2개다. 50개 행동을 예측하고 50개를 실행한다. 증분 행동·GT 입력·관측기·추가 관절 속도 제한은 적용하지 않았다. 정규화 통계는 교체 후 500개 데이터로 다시 계산했다.</p>
<p><strong>원래 절대 행동 모델 {combined['baseline_successes']}/250 ({100*combined['baseline_rate']:.1f}%) → 수집 동작 교체 모델 {combined['candidate_successes']}/250 ({100*combined['candidate_rate']:.1f}%), {combined['difference_pp']:+.1f}%p.</strong> 이번 실행의 성공 횟수는 {direction}.</p>
<p>T1~T10 각 25회, 동일한 공개 layout seed 100000~100024와 기존 horizon·success_original을 사용했다. 실패→성공 {combined['failure_to_success']}쌍, 성공→실패 {combined['success_to_failure']}쌍; 양측 exact McNemar p={combined['mcnemar_exact_two_sided_p']:.6g}.</p>
<ul>{groups}</ul>
<table><thead><tr><th>태스크</th><th>시연</th><th>원래 모델</th><th>교체 모델</th><th>차이</th><th>실패→성공 / 성공→실패</th><th>exact p</th></tr></thead><tbody>{rows}</tbody></table>
<p>평가 seed를 맞춘 대응 비교이며, 동일 모델의 설정만 바꾼 비교는 아니다. 데이터의 길이·분포·정규화와 학습 중 표본 순서가 함께 달라진다. 공유 모델을 다시 학습하므로 유지한 6개 태스크의 성공률도 달라질 수 있다. 유지 그룹은 학습 영향을 받지 않는 독립 대조군이 아니다. 단일 학습 seed와 단일 rollout에 기반하므로 전략 자체의 인과 효과나 일반적 우월성을 확정하지 않는다. 태스크별·그룹별 p값은 탐색적이며 다중비교 보정하지 않았다.</p>
<h3>수집 시도와 채택률</h3><table><thead><tr><th>단계</th><th>태스크</th><th>채택 / 시도</th><th>방법 gate 실패</th><th>원래 성공 미달</th><th>자기 충돌</th><th>중단</th></tr></thead><tbody>{yields}</tbody></table>
<p>실패 사유 집계는 서로 겹칠 수 있다. 새 데이터는 성공과 방법 gate를 모두 통과한 시도만 채택했으므로 선택된 layout과 시연 길이의 분포도 달라질 수 있다. 수집 채택률을 학습 모델의 평가 성공률과 혼동하지 않는다. 중단 시도도 분모에 포함한다.</p>
<pre>{html.escape(json.dumps({phase: {task: {'전체 거부 단계': value['rejected_stage_counts'], '방법 실패 단계': value['method_failed_stage_counts']} for task, value in tasks.items()} for phase, tasks in report['collection_yield'].items()}, ensure_ascii=False, indent=2))}</pre>
<h3>실패 단계 집계</h3><pre>{html.escape(json.dumps(report['failure_stages'], ensure_ascii=False, indent=2))}</pre>
<p>접근·파지·운반·배치·시간 초과 분류는 기존 trace 분류기의 사후 진단이며 공식 성공 판정이 아니다. baseline에는 추가 성공 스냅샷 계측이 없으므로 단계 집계는 양쪽에 공통으로 저장된 trace만 사용했다. 250개 신규 NPZ의 행동 차원·유한값·action50 재계획·원래 성공 latch·horizon·해시를 검증했다. 실제 물리 관절값과 모델 명령값의 오차는 이 평가기의 저장 항목만으로 판단하지 않는다.</p>
<p>학습 데이터 {report['checkpoint']['dataset_frames']:,}프레임. 최종 학습 attempt={report['checkpoint']['training_attempt']}, 마지막 resume 시작 step={report['checkpoint']['resume_from_step']}. 재개가 있었다면 optimizer·scheduler·RNG는 복원하지만 DataLoader sampler 위치의 완전한 재현은 보장하지 않는다.</p></section>'''

def publish_report(run, report, section, parent=PARENT, target=TARGET_HTML, append_html=False):
    """Publish complete reports; parent receipt and immutable intent bind HTML bytes."""
    run, parent, target = Path(run), Path(parent), Path(target)
    require(report["status"] == "complete" and report["combined"]["episodes"] == 250, "Cannot publish partial results")
    directory = run / "analysis"
    comparison_path, receipt_path = directory / "comparison.json", directory / "append_report_receipt.json"
    comparison_bytes = encoded(report)
    style = "body{max-width:1150px;margin:40px auto;padding:0 20px;font:16px/1.7 sans-serif;color:#172033}table{border-collapse:collapse;width:100%}td,th{padding:8px;border:1px solid #ccd3de}th{background:#eef2f8}pre{white-space:pre-wrap;background:#f3f5f8;padding:16px}"
    standalone = f'<!doctype html><html lang="ko"><meta charset="utf-8"><title>수집 동작 교체 학습 비교</title><style>{style}</style><body>{section}</body></html>'.encode()
    for path, content in ((comparison_path, comparison_bytes), (directory / "report.html", standalone)):
        if path.exists(): require(path.read_bytes() == content, f"Completed result changed: {path}")
    intent, before, after = None, None, None
    if append_html or receipt_path.exists():
        parent_receipt_path = parent / "analysis/append_report_receipt.json"
        parent_receipt = read(parent_receipt_path)
        require(parent_receipt["status"] == "APPENDED" and Path(parent_receipt["target"]).resolve() == target.resolve(), "Wrong parent HTML target")
        require(parent_receipt["comparison_sha256"] == sha(parent / "analysis/comparison.json"), "Parent comparison changed")
        backup = directory / "failure_analysis_before_strategy_replacement.html"
        before = backup.read_bytes() if backup.exists() else target.read_bytes()
        require(digest(before) == parent_receipt["after_sha256"], "HTML does not extend the completed action15 receipt")
        text_before = before.decode()
        require(text_before.count(f'id="{PARENT_SECTION_ID}"') == 1 and f'id="{SECTION_ID}"' not in text_before
                and text_before.count("</body>") == 1, "Missing parent section or duplicate strategy-replacement section")
        after = text_before.replace("</body>", section + "\n</body>").encode()
        intent = {"schema": "strategy-replacement-html-intent-v1", "status": "PREPARED", "target": str(target.resolve()),
                  "parent_append_receipt_sha256": sha(parent_receipt_path),
                  "parent_comparison_sha256": parent_receipt["comparison_sha256"],
                  "before_sha256": digest(before), "after_sha256": digest(after),
                  "comparison_sha256": digest(comparison_bytes), "section_sha256": digest(section.encode())}
        intent_path = directory / "append_report_intent.json"
        if intent_path.exists(): require(read(intent_path) == intent, "HTML append intent changed")
        current = target.read_bytes()
        require(current in (before, after), "Cumulative HTML changed outside this append")
        if receipt_path.exists():
            receipt = {**intent, "schema": "strategy-replacement-html-receipt-v1", "status": "APPENDED",
                       "intent_sha256": sha(intent_path)}
            require(read(receipt_path) == receipt and current == after, "Completed HTML receipt changed")
        # All preconditions have passed before writing any report or HTML.
        # Persist created_at before an append intent can survive a crash. A retry
        # then renders byte-identical comparison/section content from that date.
        immutable_bytes(comparison_path, comparison_bytes)
        immutable_bytes(backup, before)
        immutable_bytes(intent_path, encoded(intent))
    immutable_bytes(comparison_path, comparison_bytes)
    immutable_bytes(directory / "report.html", standalone)
    if append_html and not receipt_path.exists():
        if target.read_bytes() != after: atomic_bytes(target, after)
        receipt = {**intent, "schema": "strategy-replacement-html-receipt-v1", "status": "APPENDED",
                   "intent_sha256": sha(directory / "append_report_intent.json")}
        immutable_bytes(receipt_path, encoded(receipt))


def analyze(run=RUN, append_html=True, parent=PARENT):
    run, parent = Path(run).resolve(), Path(parent).resolve()
    from prepare_strategy_replacement import cancelled
    cancelled(run)
    reference = reference_ready(parent)
    checkpoint = checkpoint_identity(run)
    frozen_inputs = read(run / "immutable_manifest.json")["input_sha256"]
    results, validations = {}, []
    before, after = [], []
    groups = {name: [[], []] for name in ("changed4", "retained6")}
    counters = {name: Counter() for name in ("baseline", "candidate")}
    baseline_hashes = {}
    for task in TASKS:
        cancelled(run)
        validations.append(validate_task(run, task, checkpoint, save=False))
        old_path = BASELINE / task / "episodes.json"
        for path in (old_path, BASELINE / task / "summary.json",
                     *(BASELINE / task / f"episode_seed{seed}.npz" for seed in SEEDS)):
            require(sha(path) == frozen_inputs[str(path)], f"Frozen historical result changed: {path}")
        old = read(old_path)[:25]; new = read(run / "eval" / task / "episodes.json")
        require([row["seed"] for row in old] == SEEDS and all(row["task"] == task and type(row["success"]) is bool for row in old),
                "Historical baseline subset differs")
        baseline_summary = read(BASELINE / task / "summary.json")
        require(baseline_summary["task"] == task and baseline_summary["horizon_steps"] ==
                read(run / "eval" / task / "summary.json")["horizon_steps"], "Baseline horizon differs")
        b, c = [row["success"] for row in old], [row["success"] for row in new]
        before.extend(b); after.extend(c)
        group = "changed4" if task in CHANGED else "retained6"
        groups[group][0].extend(b); groups[group][1].extend(c)
        entry = dict(paired=paired(b, c), demonstration_group=group, failure_stages={}, failure_details={})
        for arm, folder, rows in (("baseline", BASELINE / task, old), ("candidate", run / "eval" / task, new)):
            counts, details, artifacts = stage_counts(folder, rows)
            entry["failure_stages"][arm], entry["failure_details"][arm] = counts, details
            counters[arm].update(counts)
            if arm == "baseline":
                baseline_hashes[task] = dict(episodes_sha256=sha(old_path), summary_sha256=sha(folder / "summary.json"),
                                             npz_sha256=artifacts)
        results[task] = entry
    combined = paired(before, after)
    require(combined["episodes"] == 250 and combined["baseline_successes"] == 126, "Baseline paired counts differ")
    protocol_path = run / "experiment_protocol.json"
    protocol = read(protocol_path)
    require(sha(protocol_path) == frozen_inputs[str(protocol_path)], "Experiment protocol changed")
    existing = run / "analysis/comparison.json"
    created = read(existing)["created_at"] if existing.exists() else datetime.now(ZoneInfo("Asia/Seoul")).isoformat()
    collection = collection_yield(run)
    report = dict(schema="strategy-replacement-paired-comparison-v1", status="complete", created_at=created,
        experiment="grasp_strategy_replacement_20261203",
        comparison_labels=dict(baseline="original_absolute_action50", candidate="strategy_replacement_absolute_action50"),
        combined=combined, groups={key: paired(*value) for key, value in groups.items()}, tasks=results,
        checkpoint=checkpoint, validation=validations, protocol=protocol, protocol_sha256=sha(protocol_path), collection_yield=collection,
        reference=reference, historical_baseline=dict(root=str(BASELINE), model_sha256=sha(BASE_MODEL / "model.safetensors"),
            config_sha256=sha(BASE_MODEL / "config.json"), artifacts=baseline_hashes),
        failure_stages={key: dict(value) for key, value in counters.items()},
        comparison_limits=["One fresh training run per dataset; one rollout per public layout seed.",
            "Changed collection trajectories also change episode lengths, action/state statistics and training samples.",
            "Retained6 tasks share the newly trained model and are not an unaffected independent control group.",
            "Same layout seeds do not imply deterministic rendering, physics or identical policy noise consumption.",
            "Resume restores optimizer/scheduler/RNG but not an exact DataLoader sampler cursor.",
            "Failure stages are shared post-hoc trace diagnostics, not the original success predicate.",
            "Task/group p-values are exploratory and not adjusted for multiple comparisons."])
    # Completed receipts protect against silent edits; no report is published on partial input.
    cancelled(run)
    for result in validations:
        immutable_bytes(run / "eval" / result["task"] / "validation.json", encoded(result))
    publish_report(run, report, render_section(report), parent, TARGET_HTML, append_html)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--task", choices=TASKS, help="Validate one complete task only; do not append HTML")
    parser.add_argument("--no-append", action="store_true", help="Write standalone reports without changing cumulative HTML")
    args = parser.parse_args(); run = args.run.expanduser().resolve()
    require(not (args.task and args.no_append), "Task validation never appends HTML")
    from prepare_strategy_replacement import cancelled
    cancelled(run)
    with (run / "strategy_analysis.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = validate_task(run, args.task) if args.task else analyze(run, append_html=not args.no_append)
        print(json.dumps({key: result[key] for key in ("status", "task", "episodes", "successes")} if args.task
                         else result["combined"], ensure_ascii=False))


if __name__ == "__main__": main()
