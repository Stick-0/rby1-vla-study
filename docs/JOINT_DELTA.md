# 관절 증분 행동과 실행 길이 15 비교

절대 목표 Baseline의 대응 250회는 126회 성공했다. 증분 모델 action50은 122회, 같은 증분 가중치의 action15는 140회 성공했다. 모델 재학습 효과와 같은 모델의 실행 길이 효과를 서로 다른 비교로 기록한다.

## 무엇을 비교했는가

1. **행동 표현 재학습:** 절대 목표각 Baseline action50과 새 증분 목표 모델 action50을 비교했다. 공개 `lerobot/smolvla_base`에서 각각 출발한 별도 학습 실행이다.
2. **같은 모델의 실행 길이:** 새 증분 모델의 가중치·정규화·저장 config 50/50은 그대로 두고 실행 queue만 50에서15로 바꿨다. 재학습은 없다.

첫 비교는 **126/250 → 122/250**, -1.6%p, p=0.7310. 두 번째 주 비교는 **122/250 → 140/250**, +7.2%p, p=0.0505다. 절대 목표 Baseline에서 증분 action15까지의 참고 비교는 **126/250 → 140/250**, +5.6%p, p=0.1456이며, 표현과 실행 길이가 함께 달라진다.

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
| T1 | 18 | 25 | 22 | -12.0 |
| T2 | 10 | 13 | 15 | +8.0 |
| T3 | 5 | 0 | 5 | +20.0 |
| T4 | 10 | 7 | 22 | +60.0 |
| T5 | 17 | 14 | 10 | -16.0 |
| T6 | 24 | 25 | 25 | +0.0 |
| T7 | 5 | 8 | 2 | -24.0 |
| T8 | 21 | 16 | 25 | +36.0 |
| T9 | 12 | 9 | 12 | +12.0 |
| T10 | 4 | 5 | 2 | -12.0 |
| 합계 | 126/250 | 122/250 | 140/250 | +7.2 |

주 비교 action50→15의 실패→성공은 **47쌍**, 성공→실패는 **29쌍**이다. 과제별 실패 단계와 복원 오차·관절 clipping 검증은 [action50 분석](../artifacts/results/joint_delta/analysis/comparison.json), [action15 분석](../artifacts/results/joint_delta_action15/analysis/comparison.json)에 있다.

이 차이는 동일 task/seed의 관측 차이다. 공개 seed로 가설을 세웠으므로 독립 holdout이 아니며, 단일 학습 seed·단일 평가 실행으로 반복 분산을 추정하지 않는다. exact McNemar p는 탐색적이고 다중 비교 보정을 하지 않았다. RTX 렌더링·물리 실행 비결정성이 남는다. 실패 단계 분류는 사후 진단이며 성공 판정을 대체하지 않는다.

## 공개 근거와 재현 범위

- [action50 protocol](../artifacts/results/joint_delta/experiment_protocol.json) / [action15 protocol](../artifacts/results/joint_delta_action15/experiment_protocol.json)
- [체크포인트 표현·SHA manifest](../artifacts/configs/joint_delta/joint_delta_manifest.json) / [훈련 config](../artifacts/configs/joint_delta/train_config.json) / [정규화 통계](../artifacts/configs/joint_delta/joint_delta_stats.json)
- [증분 코드](../overlay/vla/joint_delta.py), [데이터 wrapper](../overlay/vla/joint_delta_data.py), [훈련](../overlay/vla/train_joint_delta.py), [action15 제어](../overlay/vla/joint_delta_action15.py)
- [통합 HTML](../reports/failure_analysis.html), [action50 보고서](../reports/joint_delta/report.html), [action15 보고서](../reports/joint_delta_action15/report.html)

두 run의 `status.json`은 게시 직전의 시점 기록이다. action15는 평가 완료 후 Git 게시를 기다리므로 `evaluation_complete`로 남을 수 있다. 최종 분석은 `comparison.json`의 complete와 250개 episode 기록으로 확인한다. 실행 조건·소스 snapshot·경량 JSON만 공개하며 모델, 원본 학습 데이터, NPZ, 영상과 시뮬레이터 asset은 포함하지 않는다. snapshot의 upstream 파일은 원래 저작권 헤더와 각 upstream 사용 조건을 유지한다.

공개 검증기는 결과·동일 seed 짝 비교·체크포인트 식별자·파일 SHA를 재계산한다. 생략한 원시 궤적의 물리 성공 판정을 다시 실행하지는 않는다. 원시 NPZ 검증의 완료 receipt를 보존하며, 새 환경의 전체 재실행에는 [환경과 재현 절차](REPRODUCE.md)가 필요하다.
