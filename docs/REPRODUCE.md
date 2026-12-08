# 환경과 재현 절차

이 문서는 저장소에 보존한 실험의 실제 실행 기록에 근거한다. 설치·실행 순서와 정확한 실험 조건을 구분하며, 각 결과의 변경점과 비교 범위는 [실험 기록](EXPERIMENTS.md)을 따른다.

최신 제출 후보는 **기존 개선 시연 500개 + 신규 500개·태스크 균등 추출·150,000스텝** 모델이다. 공개 base에서 새로 학습했으며 100k 모델을 이어 학습한 것이 아니다. 공개 50회/태스크는 완료했고, 가중치 배포와 조교의 미공개 평가는 남아 있다. 이전 100k와 동일 데이터 25k 대조의 실제 실행 이력과 재현 조건은 아래에 그대로 보존한다. [제출 준비 상태](SUBMISSION.md)와 [로컬 최종 모델의50회 평가 명령](../submission/eval_command.local.txt)을 구분해 확인한다.

## 공개 파일로 바로 확인하기

```bash
git clone https://github.com/Stick-0/rby1-vla-study.git
cd rby1-vla-study
python3 scripts/verify_archive.py
# 과제 보고용 평균·태스크 간 표준편차와 평가 seed 범위를 재계산한다.
python3 scripts/summarize_submission_evidence.py --check
# 그림 재생성에만 numpy와 matplotlib이 필요하다.
python3 scripts/plot_results.py
```

`reports/failure_analysis.html`을 브라우저에서 열면 표 필터와 그림을 볼 수 있다. `verify_archive.py`는 집계·짝 비교·링크·파일 해시를 확인한다. 물리 시뮬레이션의 성공 판정을 재실행하는 검증은 아니다.

## 설치 환경과 고정한 외부 의존성

현재 설치 기록 `vla/setup/result.json`에서 확인한 commit:

| 의존성 | 원본 저장소 | commit |
| --- | --- | --- |
| 환경·수집·평가 | cailab-hy/lightwheel_rby1_transfer | `6e869d5c95341c740e38fa8bebcc658bfaa6c64f` |
| RB-Y1 asset | cailab-hy/rby1-sim-isaac | `146bec3b6530df919bcda1b0e8a646fcbe6766bf` |
| Isaac Lab 2.3 | cailab-hy/IsaacLab_RS | `e83a5d2f11ca1b5f03b690e1978479e620c500e2` |
| LeRobot 0.4.3 | huggingface/lerobot | `0b067df57d21d3a02d6c511f1609172fa39ac29b` |

기록된 환경은 Python 3.11.16, Isaac Sim 5.1, PyTorch 2.7.0+cu128, NumPy 1.26.0, SciPy 1.15.3, Pinocchio 4.1.0, FFmpeg 7.1.1이며 실제 프로젝트 GPU는 RTX 4090이다. 강의 매뉴얼의 RTX 3090 시간·메모리 수치를 이 실험의 측정값으로 표기하지 않는다.

`vla_lab/requirements-lock.txt`는 314개 항목의 당시 환경 기록이다. 현재 새 환경의 해결 가능한 최소 의존성 목록으로 검증된 것은 아니다. 원래 매뉴얼은 네이티브 의존성을 먼저 설치하고 pip lock을 `--no-deps`로 설치한다. GPU 실험 전 실제 import·asset·모델·1회 수집·변환 검증이 필요하다.

준비 순서는 다음과 같다.

1. Conda 환경 생성 및 Isaac Sim 실행 환경 준비. EULA 동의는 설치 사용자가 직접 수행.
2. 위 네 저장소를 지정 commit으로 checkout. 움직이는 `main`/`git pull` 대신 commit 고정.
3. Pinocchio/FFmpeg와 pip lock 설치, LeRobot·IsaacLab 패키지 editable 설치.
4. `RBY1_ISAACLAB_ROOT`, `RBY1_SIM_ROOT`, `RBY1_LEROBOT_ROOT`, `RBY1_PYTHON`을 실제 환경에 설정.
5. Lightwheel asset 다운로드 및 Hugging Face 모델 다운로드.
6. 설치 점검, 1회 수집과 변환 검증 통과 후 장시간 작업 시작.

다운로드가 필요한 모델과 설치 당시 revision:

- `lerobot/smolvla_base`: `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6`
- `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`: `4cde9d208e19519c36917aa170fffc7e381aa0ad`

모델·Lightwheel cache·Isaac Sim·USD asset은 공개 저장소에 넣지 않는다. asset 다운로드 도구는 원본에서 고정한 version ID를 유지한다. 최초 모델 다운로드 시에는 offline 환경변수를 해제해야 하며, 준비 뒤 실행 스크립트의 offline 모드를 사용한다.

## 기본 수집 → 변환 → 병합 → 학습 → 평가

아래는 upstream에 실제 존재하는 명령을 개인 경로 없이 표현한 것이다. `$VLA_WORK`는 네 의존성 저장소를 둔 작업 폴더, `$VLA_DATA`와 `$VLA_RUNS`는 사용자가 선택한 생성물 경로다. 아래 변수는 실행 전에 실제 경로로 설정한다.

```bash
export VLA_WORK=/path/to/vla-work
export VLA_DATA="$VLA_WORK/vla/datasets/vla_lab"
export VLA_RUNS="$VLA_WORK/vla/runs"
export RBY1_ISAACLAB_ROOT="$VLA_WORK/vla/runtime/IsaacLab_RS"
export RBY1_SIM_ROOT="$VLA_WORK/rby1-sim-isaac"
export RBY1_LEROBOT_ROOT="$VLA_WORK/lerobot"
export RBY1_PYTHON="$CONDA_PREFIX/bin/python"
cd "$VLA_WORK/lightwheel_rby1_transfer"

./vla_lab/check_env.sh
./vla_lab/check_install.sh
./vla_lab/fetch_assets.sh
./vla_lab/check_install.sh

./vla_lab/collect_oracle.sh --task T1 --num-demos 1 --seed-start 0 \
  --output "$VLA_DATA/_smoke/T1/oracle"
./export_dataset.sh --output "$VLA_DATA/_smoke/T1/oracle" --format rby1 --validate

for task in T{1..10}; do
  ./vla_lab/collect_oracle.sh --task "$task" --num-demos 50 --seed-start 0 \
    --output "$VLA_DATA/$task/oracle"
  ./export_dataset.sh --output "$VLA_DATA/$task/oracle" --format rby1 --validate
done

./run_python.sh vla_lab/scripts/merge_datasets.py \
  --inputs "$VLA_DATA"/T{1,2,3,4,5,6,7,8,9,10}/oracle \
  --output "$VLA_DATA/merged/RBY1-T1-T10-Oracle"
./run_python.sh vla_lab/scripts/summarize_dataset.py \
  --root "$VLA_DATA/merged/RBY1-T1-T10-Oracle"
./replay_dataset.sh --root "$VLA_DATA/T1/oracle" --episode 0,1 \
  --mode action --headless --video "$VLA_RUNS/replay/"

VLA_DATASET_ROOT="$VLA_DATA/merged/RBY1-T1-T10-Oracle" \
  ./vla_lab/train_smolvla.sh --output_dir "$VLA_RUNS/smolvla_t1_t10"
./vla_lab/eval_smolvla.sh \
  --policy-path "$VLA_RUNS/smolvla_t1_t10/checkpoints/last/pretrained_model" \
  --output "$VLA_RUNS/eval_smolvla_t1_t10"
```

수집기는 `<output>_raw`에 원본을 기록한다. 변환 결과 `<output>/meta/info.json`과 replay용 메타데이터를 함께 확인한다. raw 경로와 변환 경로를 혼동하면 과거와 같은 FileNotFoundError가 난다. 홈 폴더 alias를 만들기보다 명령마다 같은 명시적 경로를 사용한다.

기준 자료는 10 tasks × 50 성공 시범 = 500 episodes, 188,315 frames, 15Hz, state/action 16차원, RGB 카메라 3개다. 수집 seed는 0부터 시작하고 실패 시도를 기록하므로 task별 저장 seed 목록이 단순히 0~49와 같다고 가정하지 않는다. 검증은 raw 수치 일치, 영상 frame 수, 성공 판정 재계산, task 지시문·episode/frame 연속성을 포함한다.

기준 학습은 25,000 steps, batch 16, action chunk 50, n_action_steps 50이다. 기본 평가는 10 tasks × 50 seeds(100000~100049)이며 원래 success 판정과 task별 horizon을 유지한다. 지표 비교에는 실제 측정 파일을 사용하고, 강의 README의 조교 baseline 57.2%를 사용자의 실험 결과와 섞지 않는다.

## 추가 실험의 재현 범위

목표 관절각 변화 제한 실험은 원본 25k 모델에 추론 시 0.8rad/s에 해당하는 명령 변화 제한을 적용한다. 실제 관절 속도 상한을 보장하지 않는다. 시각 보조 상태 및 GT pose 실험은 원본 25k에서 C0/C1를 각각 5,000 steps 추가 학습했다. C0/C1의 sample 순서·noise/time·초기 모델을 맞췄고 action50을 유지했다. T1/T3/T7 × 각 25 seeds(100000~100024)로 평가한다.

시각 보조 상태는 과거 RGB와 정규화 관절 이력 `[-10,-5,0]`으로 왼손 파지·배치 완료 확률을 추정한다. 원본 훈련 영상의 sparse interval annotation과 별도 warmup을 사용한다. 라벨 근거 영상·검사 프레임을 미배포하면 이 부분은 완전한 재학습 재현을 제공하지 못하므로 공개 범위를 명시한다.

GT pose는 현재 물체와 목표의 상대 위치·회전, drawer 상태 등 21차원을 별도 projection으로 16차원에 연결한다. T1/T3/T7에서만 지원 플래그가 1이고 나머지 task는 조건 벡터가 정확히 0이다. 시뮬레이터 GT 입력을 쓰는 진단 실험이며, 일반 RGB-only 성능으로 해석하지 않는다. 정확한 학습 sidecar를 만들려면 원본 raw `success_state.jsonl`이 필요하다. 병합 LeRobot 영상·parquet만으로 원본 GT 로그를 대체할 수 없다.

추가 업데이트는 task별 local episodes 0~44의 450 episodes를 사용하고 45~49의 50 episodes를 분리한다. 원본 25k 모델은 이미 500 episodes 전체로 학습했으므로 이 50개는 완전한 미관측 평가셋이 아니다.

현재 실험 runner는 원본 모델 SHA와 dataset의 크기·mtime·SHA를 강제 확인한다. 새로 학습한 모델을 넣으면 동일 절차라도 해시가 달라 실패할 수 있다. 공개 파일에서 이를 조용히 우회하지 않는다. 다음 두 재현 범위를 구분한다.

- **공개 결과 재집계:** 경량 episode outcomes와 프로토콜에서 성공 횟수·paired outcome·exact McNemar p를 다시 계산하고 저장된 구간을 그림으로 표시. GPU·데이터·checkpoint 불필요.
- **새 실험 재현:** 외부 asset, 원본 수집, 25k 학습부터 새 run ID로 수행. 새 모델·데이터의 provenance manifest를 생성하고 그 실행에서 C0/C1를 비교. 수치·파일의 비트 단위 동일성은 보장하지 않음.

기존 25k 및 최종 checkpoint를 배포하지 않으므로 즉시 정책 replay를 제공한다고 쓰지 않는다. 현행 strict analyzer는 전체 NPZ trace와 diagnostics를 요구한다. NPZ를 제외할 경우 경량 JSON 결과는 이 저장소의 `scripts/verify_archive.py`로 재집계한다. 경량 파일만으로 물리적 성공 판정이나 영상의 실패 단계를 완전히 재검증할 수 있다는 주장은 피한다.


## 보존한 코드의 설치 위치와 실행 한계

`overlay/` 아래는 원본 workspace의 상대 구조를 유지한 기록용 코드다. **새 작업 폴더**에 기반 프로젝트를 준비한 뒤 `overlay/vla`는 `$VLA_WORK/vla`, `overlay/lightwheel_rby1_transfer/vla_lab`은 기반 실습 저장소의 같은 경로에 놓는다. 기존 연구 workspace 위에 덮어쓰는 절차가 아니다.

다음 항목은 새 환경에 맞춰 명시적으로 준비해야 한다.

- `vla/activate.sh`, `resume_gt_pose.sh`, 일부 supervisor의 `/home/jm/robot_sim` 및 `/home/jm/miniforge3` 경로. 현재 보존본은 원래 실행 경로를 유지한다.
- 고정 run ID와 원본 체크포인트·데이터 SHA. 새 학습 결과는 새 run ID와 새 provenance manifest를 만든다. 원본 SHA 확인을 조용히 무력화하지 않는다.
- 관측기의 라벨·원본 학습 영상, GT의 raw `success_state.jsonl`. 이 저장소에는 전체 데이터가 없다.
- 분석 스크립트의 원시 NPZ·상태 로그 의존성. 공개 집계 검증은 경량 검증기를 사용한다.
- 취소·폐기한 recovery runner는 자동 실행하지 않는다. 코드 보존은 해당 실험 재개를 뜻하지 않는다.

기반 수집·학습 명령은 위 upstream의 고정 commit을 사용한다. 후속 구조 실험의 정확한 학습량·seed·입력 정의는 [실험 기록](EXPERIMENTS.md), [모델 입출력](MODEL_IO.md), 각 `experiment_protocol.json`과 `training_manifest.json`에서 확인한다.

## 파일과 출처 확인

```bash
python3 scripts/verify_archive.py
sha256sum -c artifacts/provenance/files.sha256
```

원본 복사 목록은 [copied_files.json](../artifacts/provenance/copied_files.json), 공개 범위는 [PUBLICATION.md](PUBLICATION.md)다. 보존한 실험들은 자료 지정 v0.4.3 손실을 사용한다. 그 구현의 출처 감사는 [LOSS_PROVENANCE.md](LOSS_PROVENANCE.md), 후속 검증 아이디어는 [NEXT_STEPS.md](NEXT_STEPS.md)에 별도로 정리했다.

## 관절 증분 action50 / action15 재현

원본500개 데이터와 공개 base revision을 준비한 뒤 새 overlay를 작업공간에 배치한다. 아래는 실제 사용한 entrypoint이며 기존 증거 디렉터리에 덮어쓰는 명령이 아니다. 새 머신에서는 소스의 workspace·모델 cache 경로와 고정 SHA 검증 조건을 확인하고, 별도 출력 디렉터리에서 CPU/GPU/simulator preflight부터 실행한다.

```bash
cd "$VLA_WORK"
python vla/prepare_joint_delta_data.py --run "$VLA_RUNS/joint_delta_20261203"
python vla/train_joint_delta.py --run "$VLA_RUNS/joint_delta_20261203" --cpu-check
# 실제 저장·재로드 smoke는 별도 preflight 출력이며 공식 학습 예산과 구분한다.
python vla/train_joint_delta.py --run "$VLA_RUNS/joint_delta_20261203" \
  --output "$VLA_RUNS/joint_delta_20261203/preflight_train" --smoke --steps 2 --save-freq 2 --max-vram-gb 7.0
```

공식 학습은25k·batch16·seed1000·save5000이고 `train/checkpoints/025000/pretrained_model`을 평가했다. `run_joint_delta_pipeline.py`는 action50 평가와 분석을, `run_joint_delta_action15_pipeline.py`는 그 완료를 기다린 후 같은 모델의 action15 평가·분석·게시를 감독한다. 실행 전 각 스크립트의 `--help`와 protocol을 확인한다. 자동 감독 스크립트에는 당시 머신의 경로·GPU/취소·source hash 검사가 포함돼 있어 clone만으로 바로 재개되지 않는다.

학습 resume은 완료 checkpoint의 `train_config.json`과 optimizer/scheduler/RNG를 복원하지만 DataLoader sampler 위치는 저장하지 않아 bit-exact 연속 실행은 보장하지 않는다. 평가의 per-seed commit은 완료된 episode를 보존한다. 취소된 다른 실험을 재개하지 않는다.

공개 `scripts/verify_archive.py`는 두250회 평가의 seed, 집계, primary action50→15 및 참고 절대 baseline 비교, 모델 식별자와 해시를 검증한다. 데이터·weights·NPZ·전체 영상은 별도 확보해야 한다. [실험별 조건과 파일](JOINT_DELTA.md)

## T3·T4·T7·T10 시범 교체 실험

완료 실행은 `grasp_strategy_replacement_v3_20261204`다. 공개 base에서 새로 학습했으며 증분 행동 모델이나 기존 Baseline 체크포인트를 이어 학습하지 않았다. [상세 조건](STRATEGY_REPLACEMENT.md)과 [실행 프로토콜](../artifacts/results/strategy_replacement/experiment_protocol.json)을 먼저 확인한다.

1. T3 수평 측면, T10 하향 35° 측면, T4·T7 한 손가락 삽입·당김 전략으로 각 3개 시범 검증을 통과했다. 이 12개는 학습에서 제외했다.
2. 각 과제에서 원래 성공·최종 성공 상태·방법·자기 접촉 기준을 모두 통과한 50개를 채택했다. 공식 수집은 seed 0부터 한 seed당 한 번 시도했다. 거절된 시도도 기록했다.
3. 나머지 6개 과제의 원본 300개와 합쳐 500개·215,641프레임으로 구성했다. 수치 배열·과제 매핑·영상 참조를 검증하고 새 정규화 통계를 계산했다.
4. 공개 base에서 25,000스텝, batch 16, seed 1000으로 절대 행동을 학습했다. 입력·손실·구조와 예측/실행 길이 50을 유지했다.
5. 최종 25k 체크포인트를 T1~T10 각 25회, seed 100000–100024로 평가했다. 기존 절대 행동 모델의 같은 seed와 짝 비교했다.

사용한 수집기·오라클·감독·학습·평가·분석 코드의 동결 복사본은 [실험 source](../artifacts/results/strategy_replacement/source/)에 있다. 기존 `overlay`를 소급 수정하지 않았다. 소스는 원래 작업공간 상대 구조와 경로·해시 검사를 보존한다. 새 환경에서는 필요한 외부 의존성·원본 데이터·모델을 준비하고 새 run ID와 그에 맞는 출처 manifest를 생성해야 한다. 완료된 run의 재개 스크립트를 그대로 실행하는 것으로 새 실험을 시작하지 않는다.

`python3 scripts/verify_archive.py`는 공개된 episode 결과에서 전체·태스크별·교체/유지 그룹의 짝 비교를 재계산하고, 500개 데이터 검증 기록·학습 설정·평가 모델 식별자·복사 해시를 확인한다. 데이터·가중치·원시 궤적은 공개하지 않아 물리 시뮬레이션을 다시 실행하거나 모든 수집 접촉을 재판정하는 검사는 아니다.

## T4·T7 접촉 회피와 25k·100k 학습 예산 비교

완료 실행은 `drawer_clearance_balanced_20261205`와 `drawer_clearance_budget25k_20261206`이다. [상세 비교](DRAWER_CLEARANCE_BUDGET.md), [100k 프로토콜](../artifacts/results/drawer_clearance_balanced/experiment_protocol.json), [25k 프로토콜](../artifacts/results/drawer_clearance_budget25k/experiment_protocol.json)에 실제 조건을 보존했다.

1. 100k 실행은 T4·T7의 서랍 접근·삽입·당김·철수 경로를 수정하고, 의도하지 않은 로봇–캐비닛 양의 충격량 접촉이 없는 성공 시범을 각 50개 채택했다. 의도한 손잡이 접촉은 별도 허용 기준을 적용했다. v3의 나머지 8개 과제 400개를 유지해 500개·226,547프레임을 구성했다.
2. 공개 base에서 RGB 3개·상태 16차원·언어 입력과 절대 행동 50×16, 원래 forward/loss를 유지해 새로 학습했다. 태스크별 동일 표본 수를 보장하는 추출기를 사용했고, 100k·batch16·seed1000·warmup1000·cosine decay100k였다.
3. 대조 실험은 동일 데이터·정규화 통계·초기 모델·태스크 균등 추출을 그대로 사용하고, 기본 예산 25k와 cosine decay25k로 새로 학습했다. 100k 모델을 이어 학습하거나 잘라 쓴 모델이 아니다. 실제 소비한 처음 400,000개 표본의 인덱스와 태스크 해시가 일치하는지 확인했다.
4. 각 최종 모델에서 실행 길이 50, T1~T10 각 25회, seed 100000–100024로 평가했다. 100k의 213/250과 25k의 138/250을 같은 task/seed로 짝 비교했다.

사용 소스는 [100k source](../artifacts/results/drawer_clearance_balanced/source/)와 [25k source](../artifacts/results/drawer_clearance_budget25k/source/)에 기록했다. `run_drawer_clearance_balanced_pipeline.py`와 `run_drawer_budget25k_pipeline.py`가 감독 실행을, 각 `train_*.py`가 학습을 담당한다. 스냅샷은 실험 당시의 경로·해시 검사를 보존하므로 새 환경에는 외부 의존성·데이터·모델과 새 run ID에 맞는 manifest가 필요하다. 완료된 run에 덮어쓰는 재개 명령으로 재현하지 않는다.

공개 검증기는 양쪽 250회 집계·짝 비교·seed·모델 식별자와 학습 기록을 확인한다. 학습 스텝과 LR 궤적을 함께 바꾼 비교이며, 같은 LR 스케줄의 25k 체크포인트 평가나 여러 학습 seed 재현은 아직 수행하지 않았다.

## 최신 1000개·150k 확장과 공개 500회 평가

완료 실행은 `expanded1000_balanced150k_20261207`이다. [상세 문서](EXPANDED1000_150K.md), [실험 프로토콜](../artifacts/results/expanded1000_balanced150k/experiment_protocol.json), [동결 소스](../artifacts/results/expanded1000_balanced150k/source/)와 [최종 학습 설정](../artifacts/results/expanded1000_balanced150k/train/checkpoints/150000/pretrained_model/train_config.json)을 함께 확인한다.

1. 직전 100k의 검증된 500개 시연을 정확히 유지한다. 같은 oracle 전략으로 각 태스크에서 새 성공 시연 50개를 수집한다. 추가 채택 seed의 실제 범위는 100–167이며 pilot은 학습에서 제외한다. T3/T10 측면 파지, T4/T7 접촉 회피와 나머지 원래 oracle의 동작은 그대로다.
2. `prepare_expanded1000.py`가 원본 500개 provenance 보존, 신규 500개의 성공·전략·접촉 검증, 배열·영상·태스크 매핑을 확인하고 **1000개·453,175프레임**을 병합한다. 전체 전역 정규화 통계를 다시 계산한다.
3. `train_expanded1000.py`는 같은 고정 공개 base에서 새로 **150k·batch16·seed1000·warmup1000·cosine150k** 학습한다. 태스크 균등 추출로 실제 240만 표본·각 태스크24만 표본을 소비한다. 마지막 완료 `150000/pretrained_model`을 사용한다.
4. `eval_smolvla_instrumented.py`로 원래 horizon·성공 판정과 action50, 공개 seed100000–100049를 각 태스크에 적용했다. 저장된 10개 validation이 모두 PASS이며 **438/500**이다.
5. `analyze_expanded1000.py`는 직전100k와 공통250쌍(213→219), 원래 Baseline과 전체500쌍(274→438)을 분리해 집계한다. 전체 NPZ가 없는 공개 묶음에서는 경량 검증기로 집계·식별자·복사 해시만 재검사한다.

원래 작업공간에서 사용한 entrypoint 형태는 다음과 같다. 새 실행에서는 외부 의존성·데이터·모델 cache와 새 run의 protocol·manifest를 먼저 준비해야 한다. 현재 동결 경로와 해시를 제거하고 완료된 run에 덮어쓰는 재현 절차가 아니다.

```bash
# CPU 데이터 검사: 새로 준비한 run을 지정한다.
python vla/train_expanded1000.py --run "$EXPANDED_RUN" --cpu-check
# 공식 학습: 공개 base에서 시작. 감독 파이프라인이 같은 명령을 실행한다.
python vla/train_expanded1000.py --run "$EXPANDED_RUN" \
  --output "$EXPANDED_RUN/train" --steps 150000 --save-freq 5000 --max-vram-gb 7.0
# 수집·검증·학습·평가·분석 전체를 감독하는 entrypoint
python vla/run_expanded1000_pipeline.py --run "$EXPANDED_RUN" --resume
```

`EXPANDED_RUN`은 준비한 별도 실험 디렉터리다. 위 개별 학습 명령과 전체 감독 명령을 동시에 실행하지 않는다. 재개 시 optimizer·scheduler·RNG와 실제 소비한 sampler cursor를 검증한다. 이전 완료 실험이나 폐기한 실험을 자동으로 재시작하지 않는다.

완료 평가와 같은 모델·seed·action50을 쓰는 로컬 재평가 명령은 [eval_command.local.txt](../submission/eval_command.local.txt)에 있다. 완료 결과는 계측 평가기가 생성했고, 해당 파일은 원래 `eval_smolvla.sh` 인터페이스를 쓰는 **별도 출력 경로의 재평가 예시**다. 이번 문서 갱신에서 재실행하지 않았다. 가중치 배포 후 다운로드 경로와 파일 해시를 확인해야 외부 제출용 실행 명령이 된다.
