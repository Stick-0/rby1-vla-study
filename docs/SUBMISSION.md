# 과제 제출 준비 상태

최신 선택 모델은 **개선한 기존 500개 시연에 신규 500개를 더해, 공개 base에서 태스크 균등 추출로 새로 150,000스텝 학습한 SmolVLA**다. 공개 seed의 태스크당 50회 평가를 완료해 **438/500, 87.6%**다. 이전 100k의 **213/250, 85.2%**와 동일 데이터 25k 대조는 과거 근거로 보존한다. **최종 가중치 다운로드 링크와 조교의 미공개 평가는 아직 없다.**

사용자가 전달한 제출 마감은 **2026년 12월 15일 23:59**, 발표 예정일은 **12월 17일**이다. 이 문서는 확인된 실험 기록과 남은 제출 작업을 구분한다. 문서 작성 과정에서 학습·평가를 실행하거나 가중치를 업로드하지 않았다.

## 조건별 확인 결과

| 항목 | 상태 | 확인 근거 또는 남은 작업 |
|---|---|---|
| 제공 환경·물리·카메라·제어기·성공 판정·평가 horizon 유지 | 확인 | 변경 대상은 수집 oracle의 접근·파지·철수 경로다. 원래 성공 판정에 더 엄격한 시연 수락 조건을 적용했다. [실험 프로토콜](../artifacts/results/expanded1000_balanced150k/experiment_protocol.json), [동결 소스·입력 해시](../artifacts/results/expanded1000_balanced150k/immutable_manifest.json) |
| SmolVLA 사용 | 확인 | 공개 `smolvla_base`에서 새로 학습. 원래 모델 구조·forward loss·optimizer 유지. 입력은 RGB 3개·로봇 상태 16D·태스크 문장, 출력은 절대 관절 목표와 그리퍼 명령 50×16. [체크포인트 manifest](../artifacts/results/expanded1000_balanced150k/train/checkpoints/150000/pretrained_model/expanded1000_manifest.json) |
| 학습 시연 1000개, 태스크당 100개 | 확인 | 직전 500개를 그대로 보존하고 같은 전략으로 태스크당 50개씩 추가. 총 453,175프레임. [데이터 manifest](../artifacts/results/expanded1000_balanced150k/dataset_manifest.json), [검증](../artifacts/results/expanded1000_balanced150k/dataset_validation.json) |
| 학습 배치 구성 | 확인 | 모든 태스크가 실제 소비 표본의 10%씩 차지. 총 2,400,000개 표본, 태스크당 240,000개. 배치 16, 학습 RNG seed 1000. [manifest의 소비 표본·sampler 상태](../artifacts/results/expanded1000_balanced150k/train/checkpoints/150000/pretrained_model/expanded1000_manifest.json) |
| 학습 레이아웃 시드 `0..9999` | 확인 | 최신 1000개 provenance의 실제 시드는 기존 500개 0..61, 신규 500개 100..167 범위다. 모두 학습 범위 안에 있고 평가 시드와 겹치지 않는다. 사전 점검 시연은 학습에 포함하지 않았다. 학습 RNG seed 1000과 레이아웃 시드는 서로 다른 설정이다. |
| 최종 학습 예산과 체크포인트 | 확인 | 150,000 업데이트, warmup 1,000, cosine decay 150,000. 마지막 완전 체크포인트는 `150000/pretrained_model`. [학습 완료 기록](../artifacts/results/expanded1000_balanced150k/train/training_status.json) |
| GPU 메모리 16GB 이하 | 관측 기록상 확인 | nvidia-smi 표본 최댓값: 학습 6,714MiB, 평가 5,760MiB. 10초 간격 관측이므로 연속 측정의 절대 최고값이라고 주장하지 않는다. 아래 측정 범위 참고. |
| 최종 공개 평가 태스크당 50회 | **완료** | 시드 `100000..100049`, 총 500회. 10개 태스크 validation PASS, 438회 성공. [완료 비교](../artifacts/results/expanded1000_balanced150k/analysis/comparison.json) |
| 조교의 미공개 최종 평가 | **미평가** | 공개 layout 자체 검증과 별개다. 87.6%를 미공개 평가 결과로 표기하지 않는다. |
| 최종 가중치와 다운로드 링크 | **미완료** | 로컬 파일과 SHA는 확인했다. Hugging Face 또는 Git LFS의 제출용 가중치 링크는 아직 없다. 이번 문서 작업에서는 업로드하지 않았다. |
| 다운로드한 모델로 실행하는 평가 명령 | 로컬 참고안 | [eval_command.local.txt](../submission/eval_command.local.txt)는 로컬 경로용이다. 공유 모델을 다운로드한 경로와 일치시키고 실행 가능성을 확인하기 전에는 제출용 명령이 완성됐다고 볼 수 없다. |
| 발표 자료·성공/실패 영상·역할 분담 | **준비·공개 확인 대기** | 실험 중 생성된 로컬 영상과 제출용으로 선정·정리한 영상은 구분한다. 제출용 PPT, 영상 묶음, 팀원별 역할은 이 문서에서 준비 완료로 주장하지 않는다. |

## 성능 수치의 의미

| 모델·비교 범위 | 성공 / 평가 | 태스크 성공률 평균 ± 표준편차 |
|---|---:|---:|
| 원래 baseline, 50회/태스크 | 274 / 500 | 54.8% ± 28.79pp |
| 원래 baseline, 동일한 첫 25시드만 | 126 / 250 | 50.4% ± 26.90pp |
| 이전 100k, 25회/태스크 | 213 / 250 | **85.2% ± 15.39pp** |
| 이전 100k와 동일 데이터·균등 샘플링, 25k | 138 / 250 | 55.2% ± 21.53pp |
| **최신 1000개·150k, 50회/태스크** | **438 / 500** | **87.6% ± 13.4104pp** |
| 최신 150k, 부모와 공통 첫 25시드 | 219 / 250 | 87.6% ± 13.5588pp |

평균은 10개 태스크 성공률의 산술평균이고, 표준편차는 같은 10개 값의 **모집단 표준편차(ddof=0)**다. 단위 `pp`는 퍼센트포인트다. 이는 태스크 간 성능 편차이며, 여러 학습 seed로 반복한 평균·표준편차나 신뢰구간이 아니다. 각 모델은 학습 seed 1000의 한 번의 학습 결과다. 최신 모델과 원래 baseline은 동일한 500쌍, 이전 100k와는 공통 250쌍을 비교한다. 분모가 다른 결과를 전체 짝 비교처럼 표현하지 않는다.

이전 100k의 동일 25시드에서 원래 baseline 대비 개선은 실패→성공 104회, 성공→실패 17회다. 동일 데이터의 25k와 100k 비교에서는 100k만 성공한 경우 83회, 25k만 성공한 경우 8회다. 학습 예산과 cosine 감쇠 길이가 함께 달라졌으므로, 이 차이를 업데이트 횟수만의 효과로 분리해서 주장하지 않는다. [100k 비교 분석](../artifacts/results/drawer_clearance_balanced/analysis/comparison.json), [25k 대조 분석](../artifacts/results/drawer_clearance_budget25k/analysis/comparison.json), [실행 차이·학습량 해석](../reports/drawer_clearance_budget25k/report.html)

최신 모델은 원래 Baseline 전체 500회 대비 **+32.8%p**, 실패→성공 184쌍·역전 20쌍이다. 이전 100k와 공통 250회에서는 **+2.4%p**, 24쌍 개선·18쌍 역전, **p=0.4408**로 추가 확장의 확실한 효과는 확인하지 못했다. 데이터 수·업데이트·cosine 기간·정규화 통계가 함께 바뀌었다. [확장 실험 상세](EXPANDED1000_150K.md)

이전 모델들과 같은 25시드의 실패 단계 집계는 다음과 같다. 이는 trace 기반의 순서 있는 휴리스틱 분류이며, 공식 성공 판정의 완전한 분해나 검증된 물리적 원인이 아니다. 여러 실패가 동시에 발생해도 하나의 범주로 집계될 수 있다.

| 모델 | 접근 | 파지 | 운반 | 배치·조작 | 시간 초과 | 합계 |
|---|---:|---:|---:|---:|---:|---:|
| 원래 baseline | 3 | 60 | 14 | 45 | 2 | 124 |
| 이전 100k | 1 | 10 | 7 | 18 | 1 | 37 |
| 동일 데이터 25k | 4 | 61 | 14 | 26 | 7 | 112 |
| 최신 150k, 공통 250회만 | 0 | 11 | 5 | 14 | 1 | 31 |

baseline은 [실패 분석의 episodes](../artifacts/results/failure_analysis/analysis.json)를 동일 25시드로 제한한 값이다. 후속 실험은 각 `analysis/comparison.json`의 실패 기록을 사용했다. 최신 모델 전체 500회의 62실패는 접근 0·파지 25·운반 8·배치 28·timeout 1이며, 위 250회 표와 구분한다.

## 학습 시간과 메모리 측정

| 모델 | 학습 단계 벽시계 시간 | nvidia-smi 학습 최고 관측값 | nvidia-smi 평가 최고 관측값 |
|---|---:|---:|---:|
| 원래 baseline 25k | 1시간 31분 31초 | 6,896MiB | 5,769MiB |
| 이전 100k | 6시간 6분 21초 | **6,742MiB (6.584GiB)** | **5,771MiB (5.636GiB)** |
| 동일 데이터 25k | 1시간 31분 30초 | 6,744MiB | 5,691MiB |
| **최신 1000개·150k** | **9시간 8분 42초** | **6,714MiB (6.557GiB)** | **5,760MiB (5.625GiB)** |

새 실험 시간은 모델 초기화·종료와 감독 프로세스의 확인 시간을 포함하는 학습 stage 기록이다. trainer 내부 시간과는 다르다. 이전 100k의 trainer 내부 시간은 21,965.797초, 최신 150k는 32,902.215초(9시간 8분 22초)다. 최신 `max_torch_reserved_gib=6.08984375`는 **PyTorch가 예약한 메모리**로 위 nvidia-smi 수치와 다른 지표다.

새 실험 메모리는 `nvidia-smi --query-compute-apps=pid,used_memory`의 compute 프로세스 사용량 합계를 10초 간격으로 읽었다. 실제 학습·평가 샘플에서는 최대 한 개의 compute 프로세스가 관측되었다. 디스플레이 등 GPU 전체 사용량을 뜻하지 않으며, 표본 사이의 순간 최고값을 보장하지 않는다. 원래 baseline의 모니터 간격은 1초다.

공개 근거는 [최신 150k 학습 stage](../artifacts/results/expanded1000_balanced150k/stages/training.json), [100k 학습 stage](../artifacts/results/drawer_clearance_balanced/stages/training.json), [평가 T10 stage: 최고 관측값](../artifacts/results/drawer_clearance_balanced/stages/eval_T10.json), [25k 학습 stage](../artifacts/results/drawer_clearance_budget25k/stages/training.json)다. 이전 실험의 VRAM CSV와 baseline 감독 기록은 공개 묶음에 복사하지 않았다. 최신 150k의 [vram.csv](../artifacts/results/expanded1000_balanced150k/vram.csv)는 공개 묶음에 포함했다. **원본 경로·SHA256, 공개 근거 파일의 SHA256과 집계 수치**는 [submission_resources.json](../artifacts/results/submission_resources.json)에 기록했다.

## 최종 모델 전달 상태

현재 로컬 추론 체크포인트:

```text
/home/jm/robot_sim/vla/runs/expanded1000_balanced150k_20261207/train/checkpoints/150000/pretrained_model
```

`model.safetensors`는 실제 존재하며 크기 906,712,520바이트, SHA256은 다음과 일치한다.

```text
7e6b7ff09207f970878b2db2e45237721f9a918d9b4268451ec2b734690ed82b
```

전달 대상은 추론용 `pretrained_model`의 모델 가중치·설정·전처리/후처리 설정·정규화 텐서다. **학습 재개용 `training_state`와 optimizer 가중치는 추론 모델 전달에 포함하지 않는다.** 현재 GitHub 체크포인트 폴더에 있는 JSON은 검증용 메타데이터이며, 모델 또는 optimizer 가중치를 배포했다는 의미가 아니다. 가중치 공유 후 다운로드 파일 해시와 실제 평가 명령의 경로를 다시 확인해야 한다.

## 10분 발표 구성 제안

1. **1분 — 과제와 비교 기준:** 환경·성공 판정·입출력, 원본 500개 시연과 평가 시드, 처음 baseline 소개.
2. **2분 — 실패 진단:** 단순 성공률 뒤의 접근·파지·운반·마무리 문제를 같은 시드의 대표 실행으로 설명. 휴리스틱 분류의 한계도 표시.
3. **2분 — 가설과 실험:** 데이터 복구, 실행 주기·표현 변경, 시연 경로 개선을 연구 질문에 연결하고 개선되지 않은 실험도 구분.
4. **2분 — 최종 방법:** T4·T7 불필요 접촉을 줄인 시연·균등 추출·100k의 근거를 설명한 뒤 1000개·150k 확장을 구분. 여러 변경이 함께 들어간 점을 명시.
5. **2분 — 대조와 최종 결과:** 같은 데이터 25k/100k 대조, 최신 500회 결과와 부모 공통 250쌍, 대표 성공/실패 영상. 150k의 추가 개선이 확정되지 않은 점도 명시.
6. **1분 — 결론과 한계:** 남은 실패, 학습량과 LR 일정의 혼재, 제출물·재현 경로, 팀원별 기여. **역할은 아직 확인되지 않았으므로 실제 담당 내용을 받아 기입한다.**

이 구성은 발표 자료 제작을 위한 제안이며, PPT나 영상 편집이 완료됐다는 뜻은 아니다.
