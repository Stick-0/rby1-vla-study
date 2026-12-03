# SmolVLA 손실 처리의 출처 및 검증 범위

출처 감사일: 2026-12-02. 이 문서는 로컬 Git 객체, 설치 기록, 보존 소스를 읽기 전용으로 대조한 코드 감사다. 아래 근거는 구현의 출처와 동작을 설명하며 정책의 성능 비교 결과를 다루지 않는다.

**확인한 손실 처리는 우리 실험에서 새로 만든 코드가 아니다. 실습 자료가 지정한 Hugging Face LeRobot v0.4.3에 이미 포함된 구현이다.** 그중 시간 패딩 마스크의 키 불일치는 upstream에서 이후 수정한 버그다. 사용하지 않는 행동 차원의 손실 포함과 평균 분모는 별도로 평가할 기존 설계이며, 세 항목을 모두 성능 저하의 확정 원인으로 취급하지 않는다.

## 1. 사용 버전과 설치 당시 기록

| 증거 | 확인 결과 |
|---|---|
| 실습 자료 `VLA_실습_lightwheel_SmolVLA.md:66` | `git clone --branch v0.4.3 https://github.com/huggingface/lerobot.git`를 지정 |
| LeRobot `origin` | `https://github.com/huggingface/lerobot.git` |
| 현재 `HEAD`, `v0.4.3^{commit}` | 모두 `0b067df57d21d3a02d6c511f1609172fa39ac29b` |
| 현재 `git describe --tags --exact-match HEAD` | `v0.4.3` |
| 현재 `git status --short` | 출력 없음: LeRobot 저장소에 추적·미추적 변경 없음 |
| `vla/setup/result.json:3,19–21` | 2026-11-25 설치 검증 당시 같은 commit 기록 |
| `vla/setup/logs/pip_freeze_before.txt:197` | 사전 환경도 같은 commit의 editable 설치 |
| `vla/setup/logs/pip_freeze_vla.txt:144` | 전용 실습 환경도 같은 commit의 editable 설치 |

로컬 reflog에는 2026-09-16 21:42:18 +09:00 upstream clone, 21:42:23 v0.4.3 checkout이 남아 있다. 이는 저장소가 가진 이력이며, 2026-11-25 프로젝트 준비 단계에서 새 clone을 했다는 뜻은 아니다. 제공된 자료의 `PLAN.md:13` 역시 v0.4.3과 `0b067df5`를 명시한다.

## 2. 문제별 출처

아래 행 번호는 사용한 v0.4.3의 `src/lerobot/policies/smolvla/modeling_smolvla.py`를 기준으로 한다.

| 항목 | v0.4.3 구현 | Git 이력과 판정 |
|---|---|---|
| 시간 패딩 마스크 키 | 378행: `batch.get("actions_id_pad")` | 최초 SmolVLA 추가 commit `bfd26eef5a781c8b6d74c43a2d8be318e5888515`(2025-06-03)에 이미 존재. 우리 코드에서 유입되지 않음 |
| 행동 차원 제거 | 389행: `losses[:, :, : self.config.max_action_dim]` | 같은 최초 commit에 이미 존재. 실제 행동은 16차원이지만 `max_action_dim=32`이므로 이 프로젝트에서는 패딩 16차원이 남음 |
| 평균 분모 | 399행: `losses.mean()` | 최초 commit에서도 단순 평균. 현재의 `reduction="none"` 분기는 `f04958527e70cac3aa95265badd97b53f3ef7633`(2025-12-18)에 추가됐으나 기본 단순 평균은 유지 |

데이터셋의 `src/lerobot/datasets/lerobot_dataset.py:959–963`은 `f"{key}_is_pad"`를 만든다. 행동 키가 `action`이므로 실제 키는 `action_is_pad`다. 데이터셋 파일 또한 v0.4.3 대비 로컬 차이가 없다. 실제 데이터와 저장 전처리기를 사용한 기존 CPU 검증에서도 `action_is_pad`는 있고 `actions_id_pad`는 없음을 확인했다(`vla/train_gt_pose.py:83–102`, `cpu_data_check.json`).

마스크에 0을 곱한 뒤 단순 평균하면 분모에는 마스킹된 슬롯도 남는다. 유효 항 전체의 평균을 원한다면 별도 분모가 필요하다. 다만 유효 항 전체 평균과 샘플별 평균은 서로 다른 가중 방식을 정의하므로, 이 항목은 목표를 명시한 후 비교해야 한다.

### 이후 upstream 수정

로컬에 보존된 upstream 이력에는 다음 수정이 있다.

- commit: `f311ca3dcee0969966cd3ff174f33becf4e0d850`
- 제목: `Fix action padding key at SmolVLA (#1717)`
- 작성 시각: 2026-03-12 04:12:21 +09:00
- 관련 issue: `#1707`
- 변경 범위: 아래 한 줄. 차원 제거와 평균 분모까지 수정한 commit은 아니다.

```diff
-        actions_is_pad = batch.get("actions_id_pad")
+        actions_is_pad = batch.get("action_is_pad")
```

자료가 지정한 v0.4.3은 2026-01-20 commit이므로 이 후속 수정이 포함되지 않는다. 따라서 정확한 표현은 **“자료가 지정한 구버전의 upstream 마스크 키 버그를 그대로 사용했다”**이다. “자료 작성자가 버그를 작성했다”, “우리의 복구 데이터/상태 관측기/GT 입력 수정이 버그를 만들었다”, “현재 최신 LeRobot에도 이 버그가 있다”는 결론은 이 증거로 뒷받침되지 않는다.

## 3. 파일 동일성과 로컬 수정의 분리

현재 작업 파일, `git show HEAD:...`, `git show v0.4.3:...`는 바이트 단위로 동일하다. 파일 전체 SHA-256:

```text
d626cdf9f97db942588b959fb3e9649834b9f3259766a1496486bea991890e22
```

다음 8개 실행 폴더 안에 보존된 `modeling_smolvla.py`도 모두 같은 SHA-256이며 원본과 바이트 단위로 일치했다.

1. `recovery_pipeline_20261127`
2. `failure_recovery_pipeline_20261129`
3. `eval_smolvla_failure_recovery_action50_n25_20261129`
4. `finetune_recovery_only_20261130`
5. `eval_smolvla_recovery_only_finetune_action50_n25_20261130`
6. `eval_smolvla_joint_slew08_action50_T1_T3_T7_n25_20261130`
7. `state_observer_20261201`
8. `gt_pose_20261202`

모두 `vla/runs/` 아래에 있으며 `source/lerobot/...` 또는 `source/environment/lerobot/...`에 보존돼 있다. 실험 manifest들도 동일한 해시를 기록한다. 특히 복구 혼합 학습의 `run.json:184–185`는 기존 마스크 동작을 바꾸지 않았고 수정도 적용하지 않았다고 기록한다.

우리 쪽에서는 데이터 구성, 평가 시 실행 액션 수, 목표각 속도 제한, 별도 상태 관측기 및 GT 조건 입력 등을 바꿨다. 이 변경은 기존 손실 함수를 새로 작성한 것이 아니다. GT 모델도 기본 정책의 `forward`를 호출하며 원래 행동 손실을 유지한다(`vla/gt_pose_policy.py:147–156`).

현재 확인한 로컬 차이는 다음 명령에서 **빈 출력**이다.

```bash
git -C lerobot diff v0.4.3 -- \
  src/lerobot/policies/smolvla/modeling_smolvla.py \
  src/lerobot/datasets/lerobot_dataset.py
```

## 4. 영향의 크기와 한계

원본 500개 시범 중 후속 추가학습에 사용한 450개는 169,521프레임이다. 매 프레임에서 현재부터 49스텝 뒤까지 조회할 때, 에피소드 경계 밖 슬롯은 551,250 / 8,476,050 = **6.5036%**다. 하나 이상의 경계 패딩이 있는 관측은 22,050 / 169,521 = **13.0072%**다. 최초 기준 모델은 500개 전부로 학습했으며, 그 전체 데이터의 경계 패딩 비율은 **6.5051%**다.

사용하지 않는 행동 차원은 16/32이므로 손실 스칼라 항 개수의 50%다. 시간 경계 패딩과 합친 항 개수 비율은 450개 기준 약 53.25%다. 이 수치는 **손실값이나 경사, 연산량, 성능 악화의 기여율이 아니다.**

흐름 매칭 목표는 `noise - action`이므로 액션을 0으로 패딩해도 해당 차원의 손실이 자동으로 0이 되지 않는다. 기준 체크포인트의 출력층 뒤 16행에도 Adam 모멘트가 실제로 남아 있었다. 다만 고정 차원의 보조 목표가 반드시 성능을 낮춘다는 의미는 아니며, 개선 여부는 동일 조건 대조 실험으로 확인해야 한다.

이번 감사는 출처와 구현 동작을 확인한 것이다. 실패 원인을 단독 확정하거나 수정 후 성공률 향상을 입증한 실험은 아직 아니다. 마스크 수정, 실제 행동 차원만의 손실, 분모 변경은 서로 분리해 비교할 수 있는 변경이다.

## 5. 재현 가능한 출처 확인 명령

다음 명령은 저장소를 변경하지 않는다.

```bash
git -C lerobot remote -v
git -C lerobot status --short
git -C lerobot rev-parse HEAD 'v0.4.3^{commit}'
git -C lerobot reflog --date=iso-strict -10
git -C lerobot blame -L 373,401 -- src/lerobot/policies/smolvla/modeling_smolvla.py
git -C lerobot show v0.4.3:src/lerobot/policies/smolvla/modeling_smolvla.py
git -C lerobot show bfd26eef5a781c8b6d74c43a2d8be318e5888515:lerobot/common/policies/smolvla/modeling_smolvla.py
git -C lerobot show f311ca3dcee0969966cd3ff174f33becf4e0d850 -- src/lerobot/policies/smolvla/modeling_smolvla.py
sha256sum lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py
```

고정된 upstream 객체에 대한 링크:

- [사용한 v0.4.3 정책 소스](https://github.com/huggingface/lerobot/blob/0b067df57d21d3a02d6c511f1609172fa39ac29b/src/lerobot/policies/smolvla/modeling_smolvla.py#L373-L401)
- [사용한 데이터셋의 마스크 생성](https://github.com/huggingface/lerobot/blob/0b067df57d21d3a02d6c511f1609172fa39ac29b/src/lerobot/datasets/lerobot_dataset.py#L955-L964)
- [최초 SmolVLA 추가 commit](https://github.com/huggingface/lerobot/commit/bfd26eef5a781c8b6d74c43a2d8be318e5888515)
- [upstream 마스크 키 수정 commit](https://github.com/huggingface/lerobot/commit/f311ca3dcee0969966cd3ff174f33becf4e0d850)

이 감사는 이미 저장된 Git 객체로 검증했다. 위 링크는 해당 remote와 commit으로 구성한 고정 주소이며, 감사 중 네트워크로 현재 웹페이지나 최신 브랜치를 다시 조회하지는 않았다.
