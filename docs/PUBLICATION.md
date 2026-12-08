# 공개 범위와 출처

이 저장소는 RB-Y1 VLA 실험의 코드·결과·재현 기록을 정리한 연구 기록이다. 기존 Ant·모방학습 저장소와 같은 GitHub 계정에 공개한다.

과제 공지에 맞춘 README와 실험 문서의 순서는 **설명용 편집 순서**다. 원본 실행일·프로토콜·평가 결과를 바꾸지 않았으며, 뒤에 실행한 25k 대조를 앞에서 설명하고 100k를 당시 개선안으로 정리했다. 이후 완료된 1000개·150k 확장은 별도 최신 실험으로 추가했다. [보고용 통계](../artifacts/results/submission_evidence.json)는 공개 episode 기록을 재계산한 값이고 [자원 측정 근거](../artifacts/results/submission_resources.json)는 기존 기록의 요약이다. 최신 모델의 공개 500회 평가는 완료했지만, 이 문서 공개가 모델 가중치 업로드나 조교의 미공개 평가 완료를 뜻하지는 않는다. [제출 준비 상태](SUBMISSION.md)에 남은 항목을 별도로 적었다.

## 포함

- 프로젝트에서 추가한 수집·변환·검증·학습·평가·분석 스크립트의 기록용 복사본. 평가기 등에는 강의 upstream 코드를 기반으로 확장한 파일도 포함한다.
- 실험 집계 JSON, 에피소드 성공 요약, 소규모 학습 로그, 환경·설정·해시 기록.
- 통합 HTML, 관측기·GT·목표각 제한 상세 HTML, 실패 영상의 정지 표본, 결과 그림.
- 원본 구현과 자체 변경의 구분, 완료·중단된 실험의 구분, 다음 실험 계획.

## 포함하지 않은 자료

학습용 이미지·영상·parquet, 원시 rollout NPZ와 전체 상태 JSONL, 모델 가중치, conda 환경, Hugging Face 캐시, Isaac Sim·Lightwheel·RB-Y1 USD 에셋, 강의 PDF·ZIP 원문은 로컬에 남긴다. 기본 모델 하나의 가중치는 약 865MiB다. 체크포인트를 공개 배포한 저장소로 해석하면 안 된다.

`artifacts/results`에 있는 파일·디렉터리 이름은 공개 저장소용 이름이다. JSON 안의 절대 경로와 해시, `overlay`의 기존 경로는 실험 당시 기록이므로 그 경로의 모든 파일이 여기 포함됐다는 의미가 아니다. [copied_files.json](../artifacts/provenance/copied_files.json)은 원본 위치·공개 위치·바이트 수·SHA256을 연결한다. [files.sha256](../artifacts/provenance/files.sha256)은 최종 공개 파일을 검증한다.

2026-12-05 완료한 [파지·서랍 시범 교체](STRATEGY_REPLACEMENT.md)는 [별도 결과 묶음](../artifacts/results/strategy_replacement/)에 수집·병합 검증 기록, 학습 설정, 250회 평가 결과, 분석과 사용 소스 복사본을 보관한다. 이 묶음의 [archive_provenance.json](../artifacts/results/strategy_replacement/archive_provenance.json)은 원본과 공개 파일의 경로·해시·제외 범위를 기록한다. 기존 실험의 소스·결과는 보존하고 통합 HTML에 새 결과를 추가했다.

2026-12-08 완료한 [1000개·150k 확장](EXPANDED1000_150K.md)은 [별도 결과 묶음](../artifacts/results/expanded1000_balanced150k/), [설정](../artifacts/configs/expanded1000_balanced150k/), [HTML](../reports/expanded1000_balanced150k/report.html)에 추가했다. 1000개 데이터 검증·수집 기록, 150k 학습 설정·상태·경량 로그, 500회 평가 JSON, 공통 250회 및 전체 500회 비교와 동결 소스를 포함한다. 이전 100k·25k의 결과는 보존한다. 이 신규 묶음에는 모델·optimizer 가중치와 `training_state` 전체(JSON 포함), 전체 데이터·영상·원시 NPZ를 넣지 않는다. 소비 표본·sampler 상태의 검증 근거는 추론용 체크포인트 manifest와 `training_status.json`에 보존했다. 가중치 다운로드 링크는 아직 없으며, 이전 archive의 공개 범위는 소급 변경하지 않았다.

## HTML의 공개용 링크

2026-12-07 업데이트에는 완료된 [T4·T7 접촉 회피 및 학습 예산 비교](DRAWER_CLEARANCE_BUDGET.md)를 추가했다. [100k 결과 묶음](../artifacts/results/drawer_clearance_balanced/)과 [25k 대조 실험 묶음](../artifacts/results/drawer_clearance_budget25k/)에는 수집·데이터 검증, 학습 설정·기록, 각각 250회 평가, 해석과 동결 소스를 보관한다. 각 묶음의 `archive_provenance.json`이 복사 범위와 변환 전후 해시를 기록한다. [25k·100k 최종 HTML](../reports/drawer_clearance_budget25k/report.html)에는 학습 곡선과 실제 소비한 표본의 시작 프레임 범위 분석을 포함했다. 원시 궤적과 가중치를 제외했으므로 공개 검증기는 기록된 결과·설정·해시를 확인하며 시뮬레이터의 성공 판정을 다시 수행하지 않는다.

통합 보고서의 수치·해석·삽입 그림은 보존한다. 별도 관측기·GT 보고서는 이 저장소 내부 링크로 바꾼다. 미포함 영상·NPZ 링크는 [로컬 자료 안내](../reports/local_artifacts.html)로 연결하고 원래 경로를 query에 기록한다. 동적 에피소드 표의 NPZ 링크도 같은 처리를 한다. 이 링크 변경과 안내 배너 때문에 공개 HTML의 해시는 로컬 원본과 다르며, 변환 전후 해시는 manifest에 기록한다.

## 외부 프로젝트

| 의존성 | 사용 commit | 취급 |
|---|---|---|
| [lightwheel_rby1_transfer](https://github.com/cailab-hy/lightwheel_rby1_transfer) | `6e869d5c95341c740e38fa8bebcc658bfaa6c64f` | upstream 전체 복사 없이 고정 commit을 참조. overlay만 추가 |
| [LeRobot](https://github.com/huggingface/lerobot) | `0b067df57d21d3a02d6c511f1609172fa39ac29b` (`v0.4.3`) | Apache-2.0. 이번 공개 과정에서 수정하지 않음 |
| [IsaacLab_RS](https://github.com/cailab-hy/IsaacLab_RS) | `e83a5d2f11ca1b5f03b690e1978479e620c500e2` | BSD-3-Clause. 별도 설치 |
| [rby1-sim-isaac](https://github.com/cailab-hy/rby1-sim-isaac) | `146bec3b6530df919bcda1b0e8a646fcbe6766bf` | 로봇 에셋 별도 취득 |

실습 저장소와 로봇 저장소의 확인한 root에는 전체를 포괄하는 LICENSE가 없었다. vendor 성공 판정은 별도의 Apache-2.0 고지를 가진다. 외부 프로젝트와 로봇·시뮬레이터 에셋에 임의의 새 라이선스를 부여하지 않는다. 이 저장소 전체가 하나의 오픈소스 라이선스로 재배포된다고 주장하지 않는다.

`overlay/lightwheel_rby1_transfer/vla_lab/scripts/eval_smolvla_*.py`는 [고정 upstream 평가기](https://github.com/cailab-hy/lightwheel_rby1_transfer/blob/6e869d5c95341c740e38fa8bebcc658bfaa6c64f/vla_lab/scripts/eval_smolvla.py)의 환경·성공 판정·실행 흐름을 기반으로 계측 또는 입력 분기를 추가한 코드다. 수집 확장도 같은 저장소의 oracle·sim 환경을 사용한다. 파일이 이 저장소에 새로 추가되었다는 이유로 전체 내용을 독자 작성한 것으로 주장하지 않는다. 정확한 사용 소스 해시는 실험 manifest에 보존했다.
