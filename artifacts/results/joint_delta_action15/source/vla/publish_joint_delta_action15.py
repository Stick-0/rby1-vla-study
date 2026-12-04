#!/usr/bin/env python3
"""Publish completed joint-delta action50/action15 evidence, never trajectories.

Default/--dry-run validates completed evidence and prints an exact file plan.
--no-push materializes and verifies the archive without Git writes. --push also
commits the exact release and performs a normal fast-forward push. A durable
receipt outside Git permits retries; foreign changes or cancellation stop work.
This script never starts a simulator, trains, deletes artifacts, or force pushes.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.parse import quote, unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "vla/runs/joint_delta_20261203"
NEW = ROOT / "vla/runs/joint_delta_action15_20261203"
REPO = ROOT / "rby1-vla-study"
EXPECTED_HEAD = "080cf976093148b58d6424bdda692350ba4fde21"
REMOTE = "https://github.com/Stick-0/rby1-vla-study.git"
TASKS = [f"T{i}" for i in range(1, 11)]
SEEDS = list(range(100000, 100025))
REPORT = ROOT / "vla/reports/failure_analysis_20261127/failure_analysis.html"
MODEL_REL = "train/checkpoints/025000/pretrained_model"
PREFIXES = ("joint_delta", "joint_delta_action15")
MAX_FILE = 12 * 1024 * 1024
SAFE_SUFFIXES = {".json", ".jsonl", ".py", ".sh", ".html", ".md", ".txt", ".csv"}


def require(value, message):
    if not value:
        raise ValueError(message)


def now():
    return datetime.now().astimezone().isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def atomic(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        temporary.replace(path)
        directory = os.open(path.parent, os.O_RDONLY)
        try: os.fsync(directory)
        finally: os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def cancel_check(*runs):
    for run in runs:
        for parent in (Path(run), *Path(run).parents):
            for name in ("CANCELLED_BY_USER", "CANCEL_PIPELINE", "CANCEL_PUBLICATION", "CANCEL_TRAINING"):
                require(not (parent / name).exists(), f"Cancellation marker: {parent / name}")


def git(repo, *args, binary=False):
    result = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                            text=not binary, timeout=120)
    return result.stdout if binary else result.stdout.strip()


def relative_source(path):
    return str(Path(path).resolve().relative_to(ROOT))


def safe_destination(repo, relative):
    path = Path(relative)
    require(not path.is_absolute() and ".." not in path.parts and ".git" not in path.parts,
            f"Unsafe publication path: {relative}")
    result = repo / path
    require(result.resolve().is_relative_to(repo.resolve()) and not result.is_symlink(),
            f"Publication path leaves repository: {relative}")
    return result


def paired(left, right):
    require(left.keys() == right.keys() and left, "Paired task/seed mismatch")
    gained = sum(not left[k] and right[k] for k in left)
    lost = sum(left[k] and not right[k] for k in left)
    discordant = gained + lost
    p = min(1., 2 * sum(math.comb(discordant, j) for j in range(min(gained, lost) + 1)) / 2**discordant) if discordant else 1.
    n = len(left)
    return dict(episodes=n, baseline_successes=sum(left.values()), candidate_successes=sum(right.values()),
                baseline_rate=sum(left.values()) / n, candidate_rate=sum(right.values()) / n,
                difference_pp=100 * (sum(right.values()) - sum(left.values())) / n,
                failure_to_success=gained, success_to_failure=lost, mcnemar_exact_two_sided_p=p)


def compare_pairs(actual, saved, label):
    for name, value in actual.items():
        require(name in saved and isinstance(saved[name], (int, float))
                and math.isclose(value, saved[name], rel_tol=1e-12, abs_tol=1e-12), f"Paired evidence differs: {label}/{name}")


def checkpoint_identity(parent):
    model = parent / MODEL_REL; manifest = read(model / "joint_delta_manifest.json")
    require(manifest["completed_steps"] == 25000 and manifest["training_mode"] == "official", "Training incomplete/smoke")
    require(manifest["action_representation"] == "chunk_start_joint_delta_v1"
            and manifest["dataset_episodes"] == 500 and manifest["dataset_frames"] == 188315
            and manifest["chunk_size"] == manifest["n_action_steps"] == 50
            and manifest["state_dim"] == manifest["action_dim"] == 16, "Wrong delta training definition")
    train = read(parent / "train/training_status.json")
    require(train["status"] == "complete" and train["step"] == 25000, "Training did not complete")
    fields = {"model_sha256": "model.safetensors", "config_sha256": "config.json",
              "training_config_sha256": "train_config.json", "stats_sha256": "joint_delta_stats.json"}
    for key, name in fields.items():
        require(sha(model / name) == manifest[key], f"Checkpoint identity mismatch: {name}")
    for name, expected in manifest["processor_sha256"].items():
        require(Path(name).name == name and sha(model / name) == expected, "Processor identity mismatch")
    config = read(model / "config.json"); training = read(model / "train_config.json")
    require(config["chunk_size"] == config["n_action_steps"] == 50 and training["steps"] == 25000
            and training["seed"] == 1000 and training["batch_size"] == 16, "Wrong training configuration")
    return manifest


def validate_runs(parent, run, repo):
    """Only read completed receipts. The analyzers already audited private NPZs."""
    cancel_check(parent, run)
    require(read(parent / "status.json")["status"] == "complete", "Action50 pipeline is not complete")
    require(read(run / "status.json")["status"] in ("evaluation_complete", "complete", "publication_failed"),
            "Action15 evaluation/analysis is not complete")
    manifest = checkpoint_identity(parent); model = parent / MODEL_REL
    comparisons = [read(p / "analysis/comparison.json") for p in (parent, run)]
    for folder, comparison in zip((parent, run), comparisons):
        require(comparison["status"] == "complete" and comparison["experiment"] == folder.name, "Analysis incomplete")
        require(comparison["protocol"] == read(folder / "experiment_protocol.json"), "Analysis protocol changed")
    baseline = {}
    for task in TASKS:
        rows = read(repo / "artifacts/results/baseline" / task / "episodes.json")[:25]
        require([r["seed"] for r in rows] == SEEDS, "Archived baseline seeds changed")
        baseline.update({(task, r["seed"]): r["success"] for r in rows})
    require(sum(baseline.values()) == 126, "Wrong baseline comparison subset")
    outcomes = []
    for folder, steps, comparison in zip((parent, run), (50, 15), comparisons):
        current = {}; validations = {r["task"]: r for r in comparison["validation"]}
        require(set(validations) == set(TASKS) and len(comparison["validation"]) == 10, "Missing trajectory validations")
        for task in TASKS:
            sub = folder / "eval" / task
            rows, summary, metadata = [read(sub / name) for name in ("episodes.json", "summary.json", "run_metadata.json")]
            require(summary["complete"] is True and not summary.get("smoke_only", False), f"Incomplete task: {folder}/{task}")
            require(len(rows) == summary["episodes"] == 25 and [r["seed"] for r in rows] == SEEDS, "Episode count/seeds differ")
            require(summary["task"] == task and summary["chunk_size"] == 50 and summary["n_action_steps"] == steps,
                    "Wrong inference execution length")
            require(summary["joint_delta_metadata"] == metadata, "Summary metadata mismatch")
            horizon = read(repo / "artifacts/results/baseline" / task / "summary.json")["horizon_steps"]
            require(summary["horizon_steps"] == metadata["horizon_steps"] == horizon and metadata["fps"] == 15,
                    "Evaluation environment timing changed")
            require(Path(summary["policy_path"]).resolve() == model.resolve(), "Wrong checkpoint path")
            for key in ("model_sha256", "training_config_sha256", "stats_sha256", "processor_sha256"):
                require(metadata[key] == manifest[key], f"Evaluation checkpoint differs: {key}")
            require(metadata["policy_config_sha256"] == manifest["config_sha256"]
                    and metadata["delta_manifest_sha256"] == sha(model / "joint_delta_manifest.json"), "Evaluation config/manifest differs")
            require(metadata["completed_training_steps"] == 25000 and metadata["training_mode"] == "official"
                    and metadata["chunk_size"] == 50 and metadata["n_action_steps"] == steps, "Evaluation identity changed")
            for source, expected in metadata["source_sha256"].items():
                require(sha(source) == expected, f"Evaluation source changed: {source}")
            for row in rows:
                require(row["task"] == task and type(row["success"]) is bool and row["chunk_size"] == 50
                        and row["n_action_steps"] == steps, "Malformed episode outcome")
                current[(task, row["seed"])] = row["success"]
            require(summary["successes"] == sum(r["success"] for r in rows), "Task success sum differs")
            validation = validations[task]
            require(validation["status"] == "PASS" and validation["episodes"] == 25
                    and validation["summary_sha256"] == sha(sub / "summary.json")
                    and validation["episodes_sha256"] == sha(sub / "episodes.json"), "Stale trajectory validation receipt")
        require(len(current) == 250, "Missing completed outcomes")
        left = baseline if steps == 50 else outcomes[0]
        compare_pairs(paired(left, current), comparison["combined"], folder.name)
        for task in TASKS:
            select = lambda table: {k: v for k, v in table.items() if k[0] == task}
            compare_pairs(paired(select(left), select(current)), comparison["tasks"][task]["paired"], task)
        outcomes.append(current)
    compare_pairs(paired(baseline, outcomes[1]), comparisons[1]["absolute_baseline_context"], "absolute baseline context")
    compare_pairs(comparisons[0]["combined"], comparisons[1]["action50_vs_absolute_baseline"], "action50 reference")
    receipts = [read(p / "analysis/append_report_receipt.json") for p in (parent, run)]
    for folder, receipt in zip((parent, run), receipts):
        require(receipt["comparison_sha256"] == sha(folder / "analysis/comparison.json"), "Stale HTML analysis receipt")
        require(Path(receipt["target"]).resolve() == REPORT.resolve(), "Unexpected cumulative report")
    require(receipts[0]["after_sha256"] == receipts[1]["before_sha256"]
            and receipts[1]["after_sha256"] == sha(REPORT), "Broken sequential report append chain")
    contents = REPORT.read_text()
    require(contents.count('id="joint-delta-20261203"') == contents.count('id="joint-delta-action15-20261203"') == 1,
            "Both unique report sections are required")
    return {"manifest": manifest, "comparisons": comparisons, "outcomes": outcomes,
            "baseline": baseline, "receipts": receipts}


def source_plan(parent, run):
    """Explicit bounded file classes: no weights, trajectories, frames or assets."""
    plan = {}
    def add(source, destination):
        source = Path(source)
        require(source.is_file() and not source.is_symlink(), f"Missing/nonregular publication input: {source}")
        require(source.suffix in SAFE_SUFFIXES and source.stat().st_size <= MAX_FILE, f"Excluded/large publication input: {source}")
        if destination in plan:
            require(sha(plan[destination]) == sha(source), f"Different versions share publication destination: {destination}")
            return
        plan[destination] = source
    required = ("experiment_protocol.json", "immutable_manifest.json", "status.json",
                "analysis/comparison.json", "analysis/append_report_receipt.json")
    optional = ("joint_delta_manifest.json", "joint_delta_stats.json", "cpu_checks.json", "cpu_data_check.json",
                "gpu_preflight.json", "sim_preflight.json", "protocol_validation.json", "preflight.json",
                "analysis/append_report_intent.json", "cpu_checkpoint_preflight.json", "parent_completion.json")
    for folder, label in zip((parent, run), PREFIXES):
        for name in required:
            add(folder / name, f"artifacts/results/{label}/{name}")
        for name in optional:
            if (folder / name).is_file(): add(folder / name, f"artifacts/results/{label}/{name}")
        for path in sorted((folder / "stages").glob("*.json")):
            add(path, f"artifacts/results/{label}/stages/{path.name}")
        for task in TASKS:
            for name in ("episodes.json", "summary.json", "run_metadata.json"):
                add(folder / "eval" / task / name, f"artifacts/results/{label}/eval/{task}/{name}")
        immutable = read(folder / "immutable_manifest.json")
        for original, expected in immutable["source_sha256"].items():
            relative = relative_source(original)
            frozen = folder / "source" / relative
            require(sha(original) == sha(frozen) == expected, f"Frozen source mismatch: {original}")
            # Keep dependency snapshots with their existing license headers.
            add(frozen, f"artifacts/results/{label}/source/{relative}")
            if relative.startswith("vla/") and ("joint_delta" in Path(relative).name):
                add(frozen, f"overlay/{relative}")
            if relative.startswith("lightwheel_rby1_transfer/") and "joint_delta" in Path(relative).name:
                add(frozen, f"overlay/{relative}")
        add(folder / "analysis/report.html", f"reports/{label}/report.html")
    for name in ("training_status.json", "training_config_audit.json", "metrics.jsonl"):
        add(parent / "train" / name, f"artifacts/results/joint_delta/train/{name}")
    for path in sorted((parent / "train").glob("attempt_*.json")):
        add(path, f"artifacts/results/joint_delta/train/{path.name}")
    for name in ("joint_delta_manifest.json", "joint_delta_stats.json", "config.json", "train_config.json",
                 "policy_preprocessor.json", "policy_postprocessor.json"):
        add(parent / MODEL_REL / name, f"artifacts/configs/joint_delta/{name}")
    add(Path(__file__), "overlay/vla/publish_joint_delta_action15.py")
    test = ROOT / "vla/test_publish_joint_delta_action15.py"
    if test.is_file(): add(test, "overlay/vla/test_publish_joint_delta_action15.py")
    add(REPORT, "reports/failure_analysis.html")
    return plan


def transform_html(source_text, source_path, destination, mapping, date):
    """Preserve report content; rewrite links to archived files or omission notice."""
    def link(match):
        prefix, quotation, original = match.group(1), match.group(2), match.group(3)
        value = html.unescape(original)
        if value.startswith(("#", "data:", "mailto:", "javascript:")):
            return match.group(0)
        parsed = urlsplit(value)
        if parsed.scheme in ("http", "https") or parsed.netloc:
            return match.group(0)
        notice = os.path.relpath("reports/local_artifacts.html", Path(destination).parent)
        if "${" in value:
            require(value == "${esc(r.file)}", "Unknown dynamic report URL")
            replacement = notice + "?path=${encodeURIComponent(r.file)}"
        else:
            local = (source_path.parent / unquote(parsed.path)).resolve()
            mapped = mapping.get(str(local))
            if mapped:
                replacement = os.path.relpath(mapped, Path(destination).parent)
                if parsed.query: replacement += "?" + parsed.query
                if parsed.fragment: replacement += "#" + parsed.fragment
            else:
                replacement = notice + "?path=" + quote(value, safe="")
        return prefix + quotation + html.escape(replacement, quote=True) + quotation
    updated = re.sub(r"((?:href|src)=)([\"'])(.*?)\2", link, source_text)
    if destination == "reports/failure_analysis.html":
        banner = ('<aside style="padding:18px;margin:18px;background:#fff4d9;border:1px solid #d5b86b;color:#20304a">'
                  f'공개용 보존본 · {html.escape(date)}. 수치와 해석은 원본을 보존했습니다. 미포함 영상·NPZ 링크는 로컬 자료 안내로 연결됩니다. '
                  '전체 실험 목록은 <a href="../docs/EXPERIMENTS.md">실험 기록</a>을 참고하세요.</aside>')
        require(updated.count("<body>") == 1, "Unexpected report body")
        updated = updated.replace("<body>", "<body>" + banner, 1)
    return updated


def replace_once(text, before, after):
    require(text.count(before) == 1, f"Publication template changed: {before[:100]}")
    return text.replace(before, after, 1)


def comparison_line(value):
    return (f"**{value['baseline_successes']}/250 → {value['candidate_successes']}/250**, "
            f"{value['difference_pp']:+.1f}%p, p={value['mcnemar_exact_two_sided_p']:.4f}")


def document_updates(repo, evidence):
    first, second = evidence["comparisons"]
    a, b = first["combined"], second["combined"]
    context = second["absolute_baseline_context"]
    short = comparison_line
    headline = (f"절대 목표 Baseline의 대응 250회는 126회 성공했다. 증분 모델 action50은 {a['candidate_successes']}회, "
                f"같은 증분 가중치의 action15는 {b['candidate_successes']}회 성공했다. "
                "모델 재학습 효과와 같은 모델의 실행 길이 효과를 서로 다른 비교로 기록한다.")
    rows = "\n".join(f"| {t} | {first['tasks'][t]['paired']['baseline_successes']} | "
                     f"{first['tasks'][t]['paired']['candidate_successes']} | {second['tasks'][t]['paired']['candidate_successes']} | "
                     f"{second['tasks'][t]['paired']['difference_pp']:+.1f} |" for t in TASKS)
    detailed = f'''# 관절 증분 행동과 실행 길이 15 비교

{headline}

## 무엇을 비교했는가

1. **행동 표현 재학습:** 절대 목표각 Baseline action50과 새 증분 목표 모델 action50을 비교했다. 공개 `lerobot/smolvla_base`에서 각각 출발한 별도 학습 실행이다.
2. **같은 모델의 실행 길이:** 새 증분 모델의 가중치·정규화·저장 config 50/50은 그대로 두고 실행 queue만 50에서15로 바꿨다. 재학습은 없다.

첫 비교는 {short(a)}. 두 번째 주 비교는 {short(b)}다. 절대 목표 Baseline에서 증분 action15까지의 참고 비교는 {short(context)}이며, 표현과 실행 길이가 함께 달라진다.

## 행동의 정확한 의미

청크 시작 시점 t의 **실측 관절각** q[t]를 기준으로 50개 미래 팔 목표를 정의한다.

```text
학습: delta[t,k,:14] = absolute_target[t+k,:14] - measured_q[t,:14]
실행: absolute_target[t+k,:14] = denormalized_delta[t,k,:14] + same_q[t,:14]
```

미래 tick마다 q를 다시 더하거나 증분을 누적하지 않는다. action50에서는 50개를 실행하는 동안, action15에서는 앞 15개를 실행하는 동안 같은 기준각을 유지한다. 다음 재계획 때 새 관측 q로 기준각을 다시 잡는다. 그리퍼 2개는 원래 절대 명령이며 0.5 기준의 열기/닫기 처리를 유지한다. 관절 한계 clipping도 기존 환경 동작을 따른다.

## 학습 조건과 바뀌지 않은 부분

| 항목 | 조건 |
|---|---|
| 초기 모델 | 공개 `lerobot/smolvla_base`, revision `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6` |
| 학습 데이터 | 기존 T1~T10 성공 시범 500개, 188,315프레임; 원본 데이터 파일 불변 |
| 입력 | 현재 RGB 3개 + 현재 로봇 상태 16D + 언어 지시, `n_obs_steps=1` |
| 출력 | 50×16; 팔14는 청크 기준 증분, 그리퍼2는 원래 명령 |
| 예산 | 25,000스텝, batch16, seed1000, workers4, 매5,000스텝 저장 |
| 최적화 | AdamW lr1e-4, betas(0.9,0.95), weight_decay1e-10, gradient clip10 |
| 스케줄 | warmup1,000, cosine25,000, 최종 lr2.5e-6 |
| 학습 대상 | VLM 고정, 기존 행동 expert와 상태/행동 투영층 학습 |
| 정규화 | 팔 행동14 mean/std만 다시 계산; 관절 상태·그리퍼 통계와 원래 이미지 처리 유지 |
| 통계 표본 | 실제 미래 프레임 쌍 8,803,250개; 통계 계산에서만 끝 패딩 612,500쌍 제외 |
| 학습 패딩·손실 | 기존 episode 끝 목표 반복과 설치된 LeRobot v0.4.3 손실을 유지 |
| 추가 입력·제어 | GT, 상태 관측기, 추가 slew 제한 없음 |

wrapper는 원본 dataset factory가 만든 50개 미래 목표를 정규화 전에 바꾼다. factory 상태 `[1,16]`의 마지막 관측을 기준각으로 쓰고 관측 텐서는 보존한다. CPU 검사, 실제 GPU 학습·저장·재로드 smoke와 시뮬레이터 검사를 통과한 기록을 함께 공개한다. 표준 가중치 파일만 일반 평가기로 열면 증분을 절대값으로 잘못 적용하므로 전용 평가기와 `joint_delta_manifest.json`을 함께 사용해야 한다.

## 평가 조건과 과제별 결과

두 평가 모두 **T1~T10 각 25회**, seed100000~100024, 15Hz, 기존 task별 horizon과 `success_original`을 유지했다. 모델은 50개 행동을 예측한다. action50은 약3.33초, action15는1초마다 새 관측으로 재계획한다. 성공 또는 기존 시간 제한에서 종료한다.

| 태스크 | 절대 Baseline /25 | 증분 action50 /25 | 증분 action15 /25 | action50→15 차이(%p) |
|---|---:|---:|---:|---:|
{rows}
| 합계 | 126/250 | {a['candidate_successes']}/250 | {b['candidate_successes']}/250 | {b['difference_pp']:+.1f} |

주 비교 action50→15의 실패→성공은 **{b['failure_to_success']}쌍**, 성공→실패는 **{b['success_to_failure']}쌍**이다. 과제별 실패 단계와 복원 오차·관절 clipping 검증은 [action50 분석](../artifacts/results/joint_delta/analysis/comparison.json), [action15 분석](../artifacts/results/joint_delta_action15/analysis/comparison.json)에 있다.

이 차이는 동일 task/seed의 관측 차이다. 공개 seed로 가설을 세웠으므로 독립 holdout이 아니며, 단일 학습 seed·단일 평가 실행으로 반복 분산을 추정하지 않는다. exact McNemar p는 탐색적이고 다중 비교 보정을 하지 않았다. RTX 렌더링·물리 실행 비결정성이 남는다. 실패 단계 분류는 사후 진단이며 성공 판정을 대체하지 않는다.

## 공개 근거와 재현 범위

- [action50 protocol](../artifacts/results/joint_delta/experiment_protocol.json) / [action15 protocol](../artifacts/results/joint_delta_action15/experiment_protocol.json)
- [체크포인트 표현·SHA manifest](../artifacts/configs/joint_delta/joint_delta_manifest.json) / [훈련 config](../artifacts/configs/joint_delta/train_config.json) / [정규화 통계](../artifacts/configs/joint_delta/joint_delta_stats.json)
- [증분 코드](../overlay/vla/joint_delta.py), [데이터 wrapper](../overlay/vla/joint_delta_data.py), [훈련](../overlay/vla/train_joint_delta.py), [action15 제어](../overlay/vla/joint_delta_action15.py)
- [통합 HTML](../reports/failure_analysis.html), [action50 보고서](../reports/joint_delta/report.html), [action15 보고서](../reports/joint_delta_action15/report.html)

두 run의 `status.json`은 게시 직전의 시점 기록이다. action15는 평가 완료 후 Git 게시를 기다리므로 `evaluation_complete`로 남을 수 있다. 최종 분석은 `comparison.json`의 complete와 250개 episode 기록으로 확인한다. 실행 조건·소스 snapshot·경량 JSON만 공개하며 모델, 원본 학습 데이터, NPZ, 영상과 시뮬레이터 asset은 포함하지 않는다. snapshot의 upstream 파일은 원래 저작권 헤더와 각 upstream 사용 조건을 유지한다.

공개 검증기는 결과·동일 seed 짝 비교·체크포인트 식별자·파일 SHA를 재계산한다. 생략한 원시 궤적의 물리 성공 판정을 다시 실행하지는 않는다. 원시 NPZ 검증의 완료 receipt를 보존하며, 새 환경의 전체 재실행에는 [환경과 재현 절차](REPRODUCE.md)가 필요하다.
'''
    result = {"docs/JOINT_DELTA.md": detailed}
    readme = (repo / "README.md").read_text()
    old = "이후 액션 실행 길이, 실패·복구 시범, 관절 목표 변화 제한, 시각적 상태 관측기, 시뮬레이터 물체 포즈 입력을 실험했다. **현재까지 전반적인 성능 개선을 뒷받침하는 뚜렷한 결과는 얻지 못했다.** 실패한 가설과 중단한 실험도 보존한다. 마지막 GT 포즈 비교는 2026-12-02에 완료했다."
    readme = replace_once(readme, old, "이후 액션 실행 길이, 실패·복구 시범, 관절 목표 변화 제한, 시각 상태 관측기, GT 포즈 입력과 **관절 증분 행동**을 실험했다. 실패한 가설과 중단한 실험도 보존하며, 서로 다른 대조군과 변경점을 구분한다. " + headline)
    new_rows = (f"| [증분 행동 action50](docs/EXPERIMENTS.md#joint-delta) | 원본500개·공개 base에서25k, 팔 목표를 청크 시작각 기준 증분으로 학습 | {short(a)} | 표현·정규화가 바뀐 별도 학습 실행 |\n"
                f"| [증분 모델 action15](docs/EXPERIMENTS.md#joint-delta-action15) | 같은 증분 가중치, 예측50 중15개 실행 후 재계획 | {short(b)} | 동일 모델의 실행 길이 짝 비교 |\n")
    readme = replace_once(readme, "\n\n각 행의 대조군·학습 예산·평가 seed가 같지 않다.", "\n" + new_rows + "\n각 행의 대조군·학습 예산·평가 seed가 같지 않다.")
    readme = replace_once(readme, "예측값은 손끝 XYZ나 관절 증분이 아니라 각 시점의 절대 목표 관절각이다.",
                         "Baseline의 예측값은 손끝 XYZ나 관절 증분이 아니라 각 시점의 절대 목표 관절각이다. 새 증분 모델은 팔14개를 청크 시작 실측 관절각 대비 차이로 예측하고 실행 전에 절대 목표로 복원한다.")
    section = f'''## 8–9. 관절 증분 행동과 더 짧은 실행 길이

같은 절대 목표라도 현재 자세에 따라 필요한 움직임이 다르다는 가설로 팔14개 출력을 `미래 목표 − 청크 시작 실측 관절각`으로 바꿨다. 그리퍼2개는 그대로다. 원본 성공 시범500개로 공개 base에서25,000스텝 새로 학습했고 팔 행동 정규화만 다시 계산했다. RGB·상태·언어 입력, VLM 고정과 기존 손실을 유지했다.

- **증분 action50:** 원래 절대 목표 모델과 같은250개 task/seed에서 {short(a)}. 서로 다른 학습 실행이므로 표현과 정규화가 함께 바뀐다.
- **증분 action15:** 같은 새 체크포인트가 예측한50개 중15개만 실행하고 다시 관측한다. 추가 학습 없이 action50 대비 {short(b)}.
- **기준각:** 매 재계획 때만 갱신한다. 같은 청크 안에서는 현재 관절각을 계속 더하거나 증분을 누적하지 않는다.

두 실험 모두 T1~T10 각25회다. 단일 학습·평가 실행, 공개 seed와 렌더링 비결정성이라는 한계가 있다. [조건·입출력·태스크별 결과·해석](docs/JOINT_DELTA.md)

'''
    readme = replace_once(readme, "## 비교를 읽을 때 지켜야 할 범위", section + "## 비교를 읽을 때 지켜야 할 범위")
    readme = replace_once(readme, "Baseline, Action10, 관측기, GT 결과와 해석.", "Baseline, Action10, 관측기, GT, 증분 action50/action15 결과와 해석.")
    result["README.md"] = readme
    exp = (repo / "docs/EXPERIMENTS.md").read_text()
    exp = replace_once(exp, "기록 범위는 2026-12-02 GT 위치 입력 평가 및 보고서 추가 완료까지다.",
                       "기록 범위는 관절 증분 action50 및 동일 모델 action15의 각각250회 평가·분석 완료까지다.")
    exp = replace_once(exp, "- `action10` 외에는 한 번 예측한 행동 50개를 실행한다. 50개 실행 간격은 약 **3.33초**, 10개는 약 **0.67초**다.",
                       "- 실행 길이 변경은 기존 `action10`과 증분 모델 `action15`다. 예측 길이는 모두50개이며 실행 간격은 각각 약0.67초,1초다. 기본 action50은 약3.33초다.")
    exp += f'''\n<a id="joint-delta"></a>
## 8. 관절 증분 행동 action50

공개 base에서 원본500개 성공 시범으로25k 학습했다. 팔14개 행동은 미래 절대 목표에서 청크 시작 관절각을 뺀 값이고 그리퍼2개는 원래 명령이다. 정규화 전에 변환하며 팔14개 행동 mean/std를 다시 계산했다. 기존 손실, 데이터·상태·RGB·언어, 예측50·실행50은 유지했다. 이전 모델의 추가학습이나 GT/관측기 모델의 후속 단계가 아니다.

동일 task/seed의 원래 절대 모델과 {short(a)}. 태스크당25회,총250회다. 실패→성공 {a['failure_to_success']}쌍, 성공→실패 {a['success_to_failure']}쌍이다. 별도 학습 실행과 행동 정규화 변경이 함께 있으므로 숫자를 표현 하나만의 인과 효과로 단정하지 않는다.

<a id="joint-delta-action15"></a>
## 9. 같은 증분 모델 action15

위25k 체크포인트와 전처리 통계를 그대로 사용했다. 매번50개를 예측하지만 앞15개만 실행하고 새 관측으로 기준각을 갱신한다. 학습은 추가하지 않았고 task별 horizon·success_original도 유지했다.

주 비교는 증분 action50→15로 {short(b)}. 실패→성공 {b['failure_to_success']}쌍, 성공→실패 {b['success_to_failure']}쌍이다. 원래 절대 모델과의 {short(context)}는 두 변경이 합쳐진 참고 비교다. 자세한 태스크별 결과·실패 변화·해석 한계와 출처는 [관절 증분 실험 상세](JOINT_DELTA.md)를 따른다.
'''
    result["docs/EXPERIMENTS.md"] = exp
    model = (repo / "docs/MODEL_IO.md").read_text()
    model = replace_once(model, '    P -->|"원본 250개 + 복구 250개 · 25k"| M["복구 혼합 모델"]',
                         '    P -->|"원본 250개 + 복구 250개 · 25k"| M["복구 혼합 모델"]\n'
                         '    P -->|"원본 500개 · 증분 행동 · 25k"| D["증분 action50"]\n'
                         '    D -->|"동일 가중치 · 실행15"| D15["증분 action15"]')
    model += '''\n## 관절 증분 행동: 표현과 실행 길이를 분리

새 모델은 현재 RGB3개·q16·언어 입력과50×16 출력을 유지한다. 팔14개는 `absolute_target[t+k] - measured_q[t]`, 그리퍼2개는 기존 절대 명령이다. delta의 정규화는 팔14 mean/std만 재계산하며 입력 q의 기존 정규화와 분리한다.

평가기는 역정규화한 delta14에 **청크 시작 시 저장한 raw q14**를 더한다. action50은50개, action15는15개 동안 같은 anchor를 사용하고 다음 추론에서만 갱신한다. per-tick 누적 증분이 아니다. VLM은 고정하고 기존 expert·projection을 공개 base부터25k 학습했다. action15는 가중치나 저장 config를 변경하지 않고 실행 queue 길이만 바꾼다.

표준 SmolVLA 평가기는 이 의미를 자동 감지하지 않으므로 전용 DeltaChunkPolicy와 checkpoint manifest가 필요하다. [정의·통계·학습·평가 조건](JOINT_DELTA.md)
'''
    result["docs/MODEL_IO.md"] = model
    reproduce = (repo / "docs/REPRODUCE.md").read_text()
    reproduce += '''\n## 관절 증분 action50 / action15 재현

원본500개 데이터와 공개 base revision을 준비한 뒤 새 overlay를 작업공간에 배치한다. 아래는 실제 사용한 entrypoint이며 기존 증거 디렉터리에 덮어쓰는 명령이 아니다. 새 머신에서는 소스의 workspace·모델 cache 경로와 고정 SHA 검증 조건을 확인하고, 별도 출력 디렉터리에서 CPU/GPU/simulator preflight부터 실행한다.

```bash
cd "$VLA_WORK"
python vla/prepare_joint_delta_data.py --run "$VLA_RUNS/joint_delta_20261203"
python vla/train_joint_delta.py --run "$VLA_RUNS/joint_delta_20261203" --cpu-check
# 실제 저장·재로드 smoke는 별도 preflight 출력이며 공식 학습 예산과 구분한다.
python vla/train_joint_delta.py --run "$VLA_RUNS/joint_delta_20261203" \\
  --output "$VLA_RUNS/joint_delta_20261203/preflight_train" --smoke --steps 2 --save-freq 2 --max-vram-gb 7.0
```

공식 학습은25k·batch16·seed1000·save5000이고 `train/checkpoints/025000/pretrained_model`을 평가했다. `run_joint_delta_pipeline.py`는 action50 평가와 분석을, `run_joint_delta_action15_pipeline.py`는 그 완료를 기다린 후 같은 모델의 action15 평가·분석·게시를 감독한다. 실행 전 각 스크립트의 `--help`와 protocol을 확인한다. 자동 감독 스크립트에는 당시 머신의 경로·GPU/취소·source hash 검사가 포함돼 있어 clone만으로 바로 재개되지 않는다.

학습 resume은 완료 checkpoint의 `train_config.json`과 optimizer/scheduler/RNG를 복원하지만 DataLoader sampler 위치는 저장하지 않아 bit-exact 연속 실행은 보장하지 않는다. 평가의 per-seed commit은 완료된 episode를 보존한다. 취소된 다른 실험을 재개하지 않는다.

공개 `scripts/verify_archive.py`는 두250회 평가의 seed, 집계, primary action50→15 및 참고 절대 baseline 비교, 모델 식별자와 해시를 검증한다. 데이터·weights·NPZ·전체 영상은 별도 확보해야 한다. [실험별 조건과 파일](JOINT_DELTA.md)
'''
    result["docs/REPRODUCE.md"] = reproduce
    next_steps = (repo / "docs/NEXT_STEPS.md").read_text()
    next_steps = replace_once(next_steps, "아래는 저장된 관측기·GT 결과에서 이어지는 검증 아이디어다.",
                             "아래는 저장된 관측기·GT와 관절 증분 action50/action15 결과에 이어 검토할 아이디어다.")
    next_steps += "\n관절 목표각을 청크 시작 기준 증분으로 학습하고 같은 모델의 실행 길이를50/15로 비교한 결과는 [완료된 관절 증분 실험](JOINT_DELTA.md)에 있다. 위2번의 손끝 위치·회전 및 IK 표현은 이번 관절 증분과 별도 가설이다.\n"
    result["docs/NEXT_STEPS.md"] = next_steps
    return {name: text.encode() for name, text in result.items()}


VERIFIER_INSERT = '''    # Joint-delta publication: derive both comparisons from archived outcomes.
    delta_rows = []
    summary_entries = {r["id"]: r for r in read(RESULTS / "experiment_summary.json")["experiments"]}
    identity = read(ROOT / "artifacts/configs/joint_delta/joint_delta_manifest.json")
    assert identity["completed_steps"] == 25000 and identity["training_mode"] == "official"
    assert identity["dataset_episodes"] == 500 and identity["dataset_frames"] == 188315
    for name, steps in (("joint_delta", 50), ("joint_delta_action15", 15)):
        folder = RESULTS / name
        right = outcomes(folder / "eval")
        assert len(right) == 250 and set(k[0] for k in right) == {f"T{i}" for i in range(1, 11)}
        assert all(100000 <= k[1] <= 100024 for k in right)
        left = {k: base[k] for k in right} if steps == 50 else delta_rows[0]
        measured = paired(left, right)
        comparison = read(folder / "analysis/comparison.json")
        assert comparison["status"] == "complete"
        saved = comparison["combined"]
        for key, value in measured.items():
            other = saved.get("baseline_successes") if key == "control_successes" else saved[key]
            assert math.isclose(value, other, abs_tol=1e-12), (name, key)
        entry = summary_entries[name]
        assert entry["episodes"] == 250 and entry["successes"] == sum(right.values())
        assert entry["model_sha256"] == identity["model_sha256"] and entry["n_action_steps"] == steps
        for task in {k[0] for k in right}:
            sub = folder / "eval" / task
            task_rows = read(sub / "episodes.json")
            task_summary = read(sub / "summary.json")
            metadata = read(sub / "run_metadata.json")
            assert [r["seed"] for r in task_rows] == list(range(100000, 100025))
            assert task_summary["complete"] and task_summary["episodes"] == 25
            assert task_summary["successes"] == sum(r["success"] for r in task_rows)
            assert task_summary["n_action_steps"] == metadata["n_action_steps"] == steps
            assert task_summary["chunk_size"] == metadata["chunk_size"] == 50
            assert task_summary["joint_delta_metadata"] == metadata
            assert metadata["model_sha256"] == identity["model_sha256"]
            assert metadata["stats_sha256"] == identity["stats_sha256"]
            assert metadata["processor_sha256"] == identity["processor_sha256"]
            assert metadata["policy_config_sha256"] == identity["config_sha256"]
            assert metadata["training_config_sha256"] == identity["training_config_sha256"]
            assert all(r["n_action_steps"] == steps and r["chunk_size"] == 50 for r in task_rows)
        if steps == 15:
            context = paired({k: base[k] for k in right}, right)
            for key, value in context.items():
                field = "baseline_successes" if key == "control_successes" else key
                assert math.isclose(value, comparison["absolute_baseline_context"][field], abs_tol=1e-12)
        delta_rows.append(right); report[name] = measured
    for name, field in (("config.json", "config_sha256"), ("train_config.json", "training_config_sha256"),
                        ("joint_delta_stats.json", "stats_sha256")):
        assert hashlib.sha256((ROOT / "artifacts/configs/joint_delta" / name).read_bytes()).hexdigest() == identity[field]
'''


def archive_bytes(parent, run, repo, evidence):
    plan = source_plan(parent, run)
    copies = read(repo / "artifacts/provenance/copied_files.json")
    existing = {row["published"]: i for i, row in enumerate(copies["files"])}
    mapping = {str((ROOT / row["source"]).resolve()): row["published"] for row in copies["files"]}
    mapping.update({str(source.resolve()): name for name, source in plan.items()})
    published = {}; inputs = {}; date = now()[:10]
    for destination, source in plan.items():
        data = source.read_bytes(); original_sha = digest(data)
        transformation = "none"
        if source.suffix == ".html":
            data = transform_html(data.decode(), source, destination, mapping, date).encode()
            transformation = "Publication banner and links only; absent raw artifacts redirect to local_artifacts.html."
        snapshot = source.name == "status.json" and source.parent in (parent, run)
        if snapshot: transformation = "Snapshot of live supervisor status at publication preparation; final evaluation evidence is analysis/comparison.json."
        row = dict(source=relative_source(source), published=destination, sha256=digest(data), bytes=len(data), transformation=transformation)
        if transformation != "none": row["original_sha256"] = original_sha
        if destination in existing: copies["files"][existing[destination]] = row
        else: existing[destination] = len(copies["files"]); copies["files"].append(row)
        inputs[str(source)] = {"sha256": original_sha, "snapshot": snapshot}
        published[destination] = data
    copies["updated_at"] = now(); copies["latest_publication"] = "joint_delta_action50_and_action15"
    published["artifacts/provenance/copied_files.json"] = encoded(copies)
    published.update(document_updates(repo, evidence))
    verifier = (repo / "scripts/verify_archive.py").read_text()
    verifier = replace_once(verifier, "    # Every evidence file copied to the publication is checked against its manifest.",
                            VERIFIER_INSERT + "    # Every evidence file copied to the publication is checked against its manifest.")
    published["scripts/verify_archive.py"] = verifier.encode()
    summary = read(repo / "artifacts/results/experiment_summary.json")
    require(not any(x["id"] in PREFIXES for x in summary["experiments"]), "Delta results are already in this baseline checkout")
    for label, steps, comparison in zip(PREFIXES, (50, 15), evidence["comparisons"]):
        combined = comparison["combined"]
        summary["experiments"].append(dict(id=label, status="complete", episodes=250,
            successes=combined["candidate_successes"], success_rate=combined["candidate_rate"],
            training_steps=25000, additional_training_steps=0 if steps == 15 else None,
            training_episodes=500, training_frames=188315, training_seed=1000, batch_size=16,
            chunk_size=50, n_action_steps=steps, action_representation="chunk_start_joint_delta_v1",
            model_sha256=evidence["manifest"]["model_sha256"],
            comparison_baseline="absolute_baseline_action50" if steps == 50 else "joint_delta_action50",
            paired=combined, task_pairs=[dict(task=t, paired=comparison["tasks"][t]["paired"]) for t in TASKS],
            paired_evidence=f"artifacts/results/{label}/analysis/comparison.json",
            comparison_sha256=sha((parent if steps == 50 else run) / "analysis/comparison.json")))
    summary["evidence_cutoff"] = "Completed joint-delta action50 and same-model action15, 250 episodes each; " + date
    report = summary["report"]
    report["sha256"] = sha(REPORT); report["published_sha256"] = digest(published["reports/failure_analysis.html"])
    report["headings"] = [html.unescape(re.sub("<[^>]+>", "", h)) for h in re.findall(r"<h2[^>]*>(.*?)</h2>", REPORT.read_text(), re.S)]
    report["included_experiment_sections"] += list(PREFIXES)
    report["latest_gt_append_sha_matches"] = False
    report["latest_gt_append_note"] = "Historical GT append hash predates the subsequent joint-delta sections."
    report["latest_joint_delta_append_chain_verified"] = True
    summary["comparability_notes"].append("Joint-delta action15 uses the exact action50 model; its primary comparator is delta action50, not the absolute baseline.")
    published["artifacts/results/experiment_summary.json"] = encoded(summary)
    tracked = git(repo, "ls-files", "-z", binary=True).decode().split("\0")
    relative_paths = set(filter(None, tracked)) | set(published)
    relative_paths.discard("artifacts/provenance/files.sha256")
    hashes = []
    for name in sorted(relative_paths):
        path = safe_destination(repo, name)
        data = published[name] if name in published else path.read_bytes()
        hashes.append(f"{digest(data)}  {name}\n")
    published["artifacts/provenance/files.sha256"] = "".join(hashes).encode()
    return published, inputs


def changed_paths(repo):
    records = git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all", binary=True).decode().split("\0")
    paths = set()
    for record in filter(None, records):
        require(len(record) > 3 and record[2] == " ", "Unexpected Git status format")
        require(not any(letter in record[:2] for letter in "DRCU"), "Deleted/renamed/conflicted files require review")
        paths.add(record[3:])
    return paths


def repository_guard(repo, allowed=None, heads=(EXPECTED_HEAD,)):
    require(Path(git(repo, "rev-parse", "--show-toplevel")).resolve() == repo.resolve(), "Not the intended repository root")
    require(git(repo, "symbolic-ref", "--short", "HEAD") == "main", "Publication branch changed")
    require(git(repo, "rev-parse", "HEAD") in heads, "Repository HEAD changed")
    require(git(repo, "remote", "get-url", "--all", "origin") == REMOTE
            and git(repo, "remote", "get-url", "--push", "--all", "origin") == REMOTE, "Repository fetch/push remote changed")
    changed = changed_paths(repo)
    if allowed is None: require(not changed, "Repository has unrelated working/index changes")
    else: require(changed <= set(allowed), f"Unrelated changes appeared: {sorted(changed - set(allowed))}")
    return changed


def verify_inputs(inputs):
    for name, expected in inputs.items():
        if expected["snapshot"]: continue
        require(sha(name) == expected["sha256"], f"Publication input changed: {name}")


def release_check(repo, receipt, *, partial=False, index=False, committed=False):
    indexed = {}
    if partial:
        for entry in filter(None, git(repo, "ls-files", "--stage", "-z", binary=True).decode().split("\0")):
            header, name = entry.split("\t", 1); mode, blob, stage_number = header.split()
            require(stage_number == "0", "Unmerged index entry requires review")
            indexed[name] = blob
    for name, item in receipt["files"].items():
        path = safe_destination(repo, name)
        current = sha(path) if path.is_file() else None
        acceptable = (item["sha256"], item["before_sha256"]) if partial else (item["sha256"],)
        require(current in acceptable, f"Foreign edit to publication destination: {name}")
        if partial:
            staged_sha = digest(git(repo, "cat-file", "blob", indexed[name], binary=True)) if name in indexed else None
            require(staged_sha in acceptable, f"Foreign staged edit to publication destination: {name}")
        if index:
            require(digest(git(repo, "show", f":{name}", binary=True)) == item["sha256"], f"Git index differs: {name}")
        if committed:
            require(digest(git(repo, "show", f"HEAD:{name}", binary=True)) == item["sha256"], f"Commit differs: {name}")


def remote_head(repo):
    lines = git(repo, "ls-remote", "--heads", "origin", "refs/heads/main").splitlines()
    require(len(lines) == 1 and lines[0].split()[1] == "refs/heads/main", "Unexpected remote branch state")
    return lines[0].split()[0]


def recover_commit(repo, receipt):
    """Close the local commit→receipt crash window without creating another commit."""
    head = git(repo, "rev-parse", "HEAD")
    if head == receipt.get("commit", receipt["base_head"]): return
    require(receipt["phase"] == "committing" and git(repo, "rev-parse", "HEAD^") == receipt["base_head"],
            "Unrecorded repository commit requires review")
    expected_trailer = "Publication-Manifest-SHA256: " + receipt["release_sha256"]
    require(expected_trailer in git(repo, "log", "-1", "--format=%B"), "Unrecognized publication commit")
    actual = set(git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD").splitlines())
    require(actual <= set(receipt["files"]) and actual, "Publication commit includes foreign files")
    release_check(repo, receipt, committed=True)
    receipt["commit"] = head; receipt["phase"] = "committed"; receipt["status"] = "committed"


def publish(args):
    parent, run, repo = args.parent_run.resolve(), args.run.resolve(), args.repo.resolve()
    require(parent == OLD.resolve() and run == NEW.resolve(), "This publication is scoped to the two approved experiment runs")
    require(repo != run and not run.is_relative_to(repo), "Publication receipt must live outside Git")
    cancel_check(parent, run)
    evidence = validate_runs(parent, run, repo)
    receipt_path = run / "publication_receipt.json"
    stage = run / "publication_stage"
    fingerprint = {str(p): sha(p) for p in [REPORT, parent / "analysis/comparison.json", run / "analysis/comparison.json",
                    parent / "analysis/append_report_receipt.json", run / "analysis/append_report_receipt.json",
                    parent / "experiment_protocol.json", run / "experiment_protocol.json", parent / MODEL_REL / "joint_delta_manifest.json"]}
    if receipt_path.exists():
        receipt = read(receipt_path)
        require(receipt["schema"] == "joint-delta-publication-v1" and receipt["repo"] == str(repo)
                and receipt["base_head"] == EXPECTED_HEAD and receipt["remote"] == REMOTE, "Wrong publication receipt")
        require(receipt["evidence_sha256"] == fingerprint, "Completed publication evidence changed")
        verify_inputs(receipt["inputs"])
        if args.dry_run:
            print(json.dumps({"status": "DRY_RUN", "existing_phase": receipt["phase"], "files": sorted(receipt["files"])}, ensure_ascii=False))
            return receipt
        recover_commit(repo, receipt)
        repository_guard(repo, receipt["files"], heads=(receipt.get("commit", EXPECTED_HEAD),))
        release_check(repo, receipt, partial=not receipt.get("commit"))
    else:
        repository_guard(repo)
        payload, inputs = archive_bytes(parent, run, repo, evidence)
        require(payload and len(payload) < 500, "Unexpected archive plan size")
        for name in payload: safe_destination(repo, name)
        if args.dry_run:
            print(json.dumps({"status": "DRY_RUN", "files": sorted(payload), "bytes": sum(map(len, payload.values()))}, ensure_ascii=False, indent=2))
            return {"status": "DRY_RUN"}
        require(not stage.exists(), "Unjournaled publication stage exists; inspect it before retry")
        files = {name: {"sha256": digest(data), "before_sha256": sha(repo / name) if (repo / name).is_file() else None,
                        "bytes": len(data)} for name, data in payload.items()}
        receipt = dict(schema="joint-delta-publication-v1", status="preparing", phase="preparing", created_at=now(),
                       repo=str(repo), base_head=EXPECTED_HEAD, remote=REMOTE, branch="main", files=files, inputs=inputs,
                       evidence_sha256=fingerprint, release_sha256=digest(encoded(files)),
                       evaluation_complete=True, model_sha256=evidence["manifest"]["model_sha256"])
        # Persist the exact planned hashes before materializing any repository file.
        atomic(receipt_path, encoded(receipt))
        for name, data in payload.items(): atomic(stage / name, data)
        receipt["phase"] = "prepared"; receipt["status"] = "prepared"
        atomic(receipt_path, encoded(receipt))
    try:
        cancel_check(parent, run)
        if not receipt.get("commit"):
            # A crash during staging is safe but requires a fresh checked plan;
            # incomplete stage bytes are never accepted or silently reconstructed.
            for name, item in receipt["files"].items():
                require((stage / name).is_file() and sha(stage / name) == item["sha256"], f"Publication stage incomplete/changed: {name}")
            verify_inputs(receipt["inputs"])
            repository_guard(repo, receipt["files"])
            release_check(repo, receipt, partial=True)
            for name in receipt["files"]:
                cancel_check(parent, run)
                atomic(safe_destination(repo, name), (stage / name).read_bytes())
            release_check(repo, receipt)
            cancel_check(parent, run)
            verification = subprocess.run([sys.executable, str(repo / "scripts/verify_archive.py")],
                cwd=repo, check=True, capture_output=True, text=True, timeout=120)
            parsed = json.loads(verification.stdout)
            require(parsed["checks"]["status"] == "PASS" and all(name in parsed for name in PREFIXES), "Archive verifier did not audit delta experiments")
            atomic(run / "publication_verification.json", encoded(parsed))
            receipt["verification_sha256"] = sha(run / "publication_verification.json")
            receipt["status"] = "archived"; receipt["phase"] = "archived"
            atomic(receipt_path, encoded(receipt))
            cancel_check(parent, run)
            repository_guard(repo, receipt["files"])
            release_check(repo, receipt)
            if not args.push:
                print(json.dumps({"status": "archived", "files": len(receipt["files"]), "receipt": str(receipt_path)}, ensure_ascii=False))
                return receipt
            require(remote_head(repo) == EXPECTED_HEAD, "Remote advanced; do not merge or overwrite automatically")
            cancel_check(parent, run)
            repository_guard(repo, receipt["files"])
            verify_inputs(receipt["inputs"]); release_check(repo, receipt)
            git(repo, "add", "--", *sorted(receipt["files"]))
            staged = set(git(repo, "diff", "--cached", "--name-only", "-z", binary=True).decode().strip("\0").split("\0"))
            require(staged and staged <= set(receipt["files"]), "Git index contains unrelated staged changes")
            release_check(repo, receipt, index=True)
            cancel_check(parent, run)
            repository_guard(repo, receipt["files"])
            receipt["status"] = "committing"; receipt["phase"] = "committing"
            atomic(receipt_path, encoded(receipt))
            message = ("Archive joint-delta action50 and same-model action15 results\n\n"
                       "Record matched 250-episode evaluations, conditions, source snapshots and provenance.\n\n"
                       "Publication-Manifest-SHA256: " + receipt["release_sha256"] + "\n")
            message_path = run / "publication_commit_message.txt"; atomic(message_path, message.encode())
            git(repo, "commit", "--file", str(message_path))
            receipt["commit"] = git(repo, "rev-parse", "HEAD")
            receipt["status"] = "committed"; receipt["phase"] = "committed"
            atomic(receipt_path, encoded(receipt))
        if not args.push:
            print(json.dumps({"status": receipt["status"], "commit": receipt.get("commit")}, ensure_ascii=False))
            return receipt
        cancel_check(parent, run)
        repository_guard(repo, heads=(receipt["commit"],))
        verify_inputs(receipt["inputs"]); release_check(repo, receipt, committed=True)
        remote = remote_head(repo)
        require(remote in (EXPECTED_HEAD, receipt["commit"]), "Remote advanced outside this publication")
        if remote != receipt["commit"]:
            cancel_check(parent, run)
            repository_guard(repo, heads=(receipt["commit"],))
            git(repo, "push", "origin", f"{receipt['commit']}:refs/heads/main")
        cancel_check(parent, run)
        require(remote_head(repo) == receipt["commit"], "Push not visible at the intended remote")
        repository_guard(repo, heads=(receipt["commit"],))
        receipt["status"] = "complete"; receipt["phase"] = "complete"; receipt["completed_at"] = now()
        receipt.pop("last_error", None)
        atomic(receipt_path, encoded(receipt))
        print(json.dumps({"status": "complete", "commit": receipt["commit"], "remote": REMOTE, "receipt": str(receipt_path)}, ensure_ascii=False))
        return receipt
    except BaseException as error:
        receipt["last_error"] = {"type": type(error).__name__, "message": str(error), "at": now()}
        atomic(receipt_path, encoded(receipt))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=NEW)
    parser.add_argument("--parent-run", type=Path, default=OLD)
    parser.add_argument("--repo", type=Path, default=REPO)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--push", action="store_true")
    mode.add_argument("--no-push", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.dry_run = args.dry_run or not (args.push or args.no_push)
    require(args.run.is_dir(), "Action15 run has not been prepared")
    if args.dry_run:
        publish(args)
    else:
        with (args.run / "publication.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            publish(args)


if __name__ == "__main__":
    main()
