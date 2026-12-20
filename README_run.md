# TinyShop 월드 모델 실행 안내

IE532 텀 프로젝트. TinyShop에서 작업당 평균 납기 지연을 줄이는 정책을 월드 모델 안에서 학습한다. 영어 소개와 결과 요약은 `README.md`에 있다.

## 1. 폴더

| 경로 | 내용 |
|---|---|
| `pydes_v05/` | PyDES v0.5 원본 (수정 없음) |
| `third_party/r2dreamer/` | DreamerV3 PyTorch 구현 원본 (수정 없음). 출처는 `third_party/SOURCES.md` |
| `tinyshop/shop.py` | HW2 TinyShop을 PyDES v0.5로 옮긴 모델. 규칙 모드와 외부 결정 모드 |
| `tinyshop/env.py` | `reset()` / `step()` 환경. 배차 행동 16개 (행동·마스크 배열에는 늘 막힌 17번째 칸 `NO_ACTION`이 있다: 에피소드 마지막 줄의 행동 표시이고, 학습된 망이 모두 이 17칸 크기다), 관측 311차원, 보상 (납기를 넘긴 미완료 작업 수 × 경과 시간), 경과 시간 |
| `tinyshop/rules.py` | 환경을 거쳐 동작하는 ATCS, 가중합, 무작위 정책 |
| `agent/model.py` | r2dreamer의 Dreamer 클래스에 경과 시간 헤드, 선택지 가리기, `replay_context`, ATCS 일치율 지표를 더한 `ShopDreamer`. 손실은 DreamerV3 그대로 |
| `agent/collect.py` | CPU 병렬 수집 (학습용은 정책, 확인·그림용은 규칙), 재생 버퍼 |
| `agent/train.py` | 학습 실행 진입점. 수집 프로세스가 다시 불러오므로 가볍게 둔다 |
| `agent/runner.py` | 실행 상태, 기록, 체크포인트, 짧은 평가 (`Run` 클래스) |
| `agent/dreamerv3.py` | DreamerV3 학습 일정: 수집 프로세스, `train_ratio` 제한기, 자라는 에피소드를 담는 재생 버퍼와 새 구간 대기열 |
| `agent/evaluate.py` | HW2 조건 평가, 월드 모델 정확도, 속도 비교 |
| `viz/decode.py` | 관측 311차원을 대기열·기계 상태로 되돌리기, 결정 시점 관측으로 기계별 시간표 재구성 |
| `viz/gantt.py` | 실제 (PyDES) 대 상상 (월드 모델) 간트 차트 |
| `viz/feasibility.py` | 상상 schedule이 공장 제약상 가능한지 검사, 제약 범주 4개 (Dispatching, Processing time, Setup, Breakdown) |
| `viz/violation_rates.py` | 여러 구간에서 제약별 위반율 (열린 고리·닫힌 고리), 질문 스테이션·가림 벡터 예측 정확도 |
| `viz/rollout.py` | 궤적 첫 결정부터 걸러 낸 사후 잠재 상태, 그 지점에서 시작하는 열린 고리 예측 (간트·위반율 공용) |
| `viz/checkpoint.py` | 실행 폴더의 체크포인트 읽기. `--device cpu`면 설정 안의 모든 `device`를 바꾼다 |
| `configs/default.yaml` | 설정 기본값 |
| `scripts/` | 확인 스크립트 (`check_*.py`), 실행 스크립트 (`run_dreamerv3`, `run_eval`), 여러 seed 평가 (`compare_policies.py`, `compare_checkpoints.py`, `behaviour_vs_atcs.py`) |

## 2. 새 PC 준비 (RTX 4090 PC)

1. 저장소를 submodule과 함께 받는다. `pydes_v05`와 `third_party/r2dreamer`는 원본 저장소의 고정 커밋을 가리키는 submodule이다 (`third_party/SOURCES.md`). 체크포인트 (`*.pt`)와 수집 에피소드 (`results/*/data/`)는 저장소에 없다.

```bash
git clone --recurse-submodules <저장소 주소>
# 이미 받았다면: git submodule update --init
```

2. Python 3.12에서 GPU용 torch를 먼저 설치한 뒤 나머지를 설치한다.

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

```powershell
pip install -r requirements.txt
```

3. 설치 확인 (각 1분 안팎). 세 개가 모두 아래 값과 맞으면 준비가 끝난 것이다.

```powershell
python scripts\check_port.py
```

```powershell
python scripts\check_env.py atcs_best
```

```powershell
python scripts\check_model.py
```

- `check_port.py`: 규칙 모드 평균 지연이 HW2 값과 같아야 한다 (가중합 기본 200.680, 가중합 최적 162.293, ATCS 기본 147.545, ATCS 최적 44.687분).
- `check_env.py`: 환경을 거친 ATCS 최적이 44.130분, `sum B`와 `log` 값이 같고 `mask ok=True`.
- `check_model.py`: 학습 갱신 (joint, 월드 모델 + 정책 + 가치)과 확인용 월드 모델만 갱신 (wm), 평가, `restore ok`까지 출력.

### 이 PC (WSL2 Linux, RTX 4090, 28코어)

torch를 새로 설치하지 않고 공용 환경 `~/venvs/ml` (Python 3.13, torch 2.15.0+cu132)을 그대로 쓴다. `.venv`는 그 위에 얹은 환경이고, 공용 환경에 없는 패키지 (tensordict, PyQt5, pyzmq, omegaconf, tensorboard, openpyxl 등)만 들어 있다. 공용 환경은 바뀌지 않는다.

```bash
./scripts/setup_env.sh
```

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python scripts/check_port.py
```

아래 3·4절의 `.ps1` 명령은 같은 이름의 `.sh`로 실행한다. 첫 인자가 로그 폴더, 둘째가 프로세스 수, 그 뒤는 `키=값` 설정과 `--resume`이다.

```bash
./scripts/run_dreamerv3.sh results/run 16
```

```bash
./scripts/run_eval.sh results/run --rules
```

2026-12-17에 이 PC에서 확인 스크립트 3개가 위 값과 모두 일치했다 (requirements.txt의 고정 버전과 달리 numpy 2.5.4, pandas 3.1.2, scipy 1.18.1 사용).

## 3. 학습

본 학습은 감시 프로그램 아래에서 돌린다 (이 PC, WSL). 터미널과 분리되어 돌고, 학습이 죽거나 25분 동안 갱신이 늘지 않으면 프로세스 묶음 (학습자, 수집, 시뮬레이터)을 끊고 `--resume`으로 다시 띄운다 (`scripts/watch_train.py`). 다시 띄울 때 잃는 것은 마지막 저장 (5,000회마다, 약 10분) 이후의 갱신과 재시작 시간 (재생 버퍼 읽기와 컴파일, 약 5분)이다.

```bash
./scripts/run_watched.sh results/r1_main "dreamerv3.stop_at='2026-12-18 08:45'"
tail -f results/r1_main/train.log        # 학습 출력
cat results/r1_main/watchdog.log         # 시작·재시작 기록, 10분마다 진행 상황
kill $(cat results/r1_main/watchdog.pid) # 멈춤 (같은 명령으로 이어 감)
```

- `latest.pt`가 마지막 모델, `best.pt`가 검증 seed에서 가장 좋았던 모델이다. 10,000회마다와 끝날 때 검증 seed 8001~8005에서 최종 평가와 같은 방식 (101일, 하루 배치 중 첫 배치 제외)으로 정책을 돌린다. 다섯 seed를 한 정책 배치로 함께 돌려 50M에서 약 75초 걸린다. HW2 지연에 끝까지 남은 늦은 작업의 지연도 넣은 값 (`tardy_all_hw2`)의 평균이 가장 낮으면 `best.pt`를 새로 쓴다 (완료 작업만 세면 늦은 작업을 끝내지 않는 정책이 좋아 보인다). `metrics.jsonl`의 `"kind": "validation"` 줄에 HW2 지연 (`tardy`)과 seed별 값도 남는다. 2026-12-19 오후부터는 늦은 작업 비율 (`late_share`: `tardy_all_hw2`와 같은 작업 집합, 둘째 날부터 끝난 작업 + 끝에 남은 작업 중 납기를 넘긴 것의 비율)과 늦은 작업의 평균 지연 (`late_mean_h`, 시간), seed별 비율 (`per_seed_late_share`)도 남는다. 검증 환경을 `record_jobs=True`로 만들어 PyDES 작업 기록에서 읽는다 (궤적은 그대로). 그 전 런은 스냅샷을 `viz/learning_curve.py`나 `agent.evaluate.evaluate_policies`로 다시 돌리면 같은 키가 나온다.
- 평가 seed 42는 최종 평가 (4절)에만 쓴다. 학습 수집은 검증 seed와 평가 seed를 건너뛴다.
- `dreamerv3.stop_at`을 주면 그 시각에 `updates`에 닿은 것처럼 끝낸다 (마지막 검증, 저장).
- 끝난 런을 몇 시간 더 학습할 때 (2026-12-20, `scripts/continue_run.py`):
  - 원래 폴더는 그대로 두고 새 폴더에서 이어 간다.
    ```bash
    .venv/bin/python -m scripts.continue_run --src results/r7_main --dst results/r7_cont --hours 8
    ./scripts/run_watched.sh results/r7_cont
    ```
  - 원래 폴더에서 복사하는 것: `latest.pt` (모델, 옵티마이저, 학습률 스케줄러, 런 상태), `best.pt`, `data/` (재생 에피소드), `metrics.jsonl`, `config.yaml`. 스냅샷은 원래 폴더에 남는다.
  - 새 config: `stop_at` = 지금 + 시간, `updates` 상한 = 원래 갱신 수 + 원래 설정의 총 갱신 수. 상한은 보통 닿지 않고 시간이 끝을 정한다.
  - 학습 seed는 원래 런의 다음 seed부터 이어진다.
  - 끝나지 않은 에피소드는 저장되지 않아 이어받지 않는다 (`--resume`과 같다).
  - `agent/dreamerv3.train`은 끝난 (`done`) 런이라도 config가 더 허락하면 이어 학습한다: `updates`가 더 크고 `stop_at`이 아직 지나지 않았을 때다. 이때 `metrics.jsonl`에 `copied_from`·`continue` 줄이 남는다.
- 학습 시간 분해 (2026-12-20부터, 다른 세션 요청): `"kind": "train"` 줄마다 `log_every` 구간의 시간을 초로 남긴다 (`time.perf_counter`).

  | 키 | 측정하는 시간 |
  |---|---|
  | `time_sample_s` | 재생 배치 샘플링 (호스트 → GPU) |
  | `time_update_s` | `agent.update` 전체. 지표를 float로 읽으며 GPU를 기다리므로 갱신 시간 전체다 |
  | `time_latents_s` | latent 되쓰기. update 안에서 GPU 계산과 겹쳐 돌고 `time_update_s`에 들어 있다 |
  | `time_receive_s` | 수집기 에피소드를 버퍼에 넣는 시간 |
  | `time_wait_s` | 수집기를 기다린 시간 |
  | `time_validation_s`, `time_save_s` | 검증, 체크포인트 저장 |
  | `time_other_s` | 나머지 (로그, 수집기로 가중치 보내기 등) |
  | `time_interval_s` | 구간 길이 |

  - 검증은 `log_every` 경계 직후에 돌아서 다음 train 줄에 잡힌다.
  - r7_cont, 50M 기준: 갱신 89%, 나머지 8~9%, 샘플링·되쓰기·수신 각 1~3%, 대기 0%. 초당 5.7~6.1회다.
- 감시 프로그램은 실행이 진전 없이 20번 연달아 실패하면 포기하고 `watchdog.log`에 남긴다. Windows가 잠들면 학습도 멈춘다 (이 PC는 고성능 전원 구성에 절전·최대 절전 "사용 안 함", 2026-12-17 확인). Windows 업데이트 재시작은 막지 못한다.

아래는 감시 없이 한 번 돌리는 명령이다 (Windows PowerShell). `-Processes`는 수집에 쓸 CPU 프로세스 수다.

기본 설정 (보상은 납기를 넘긴 미완료 작업 수 × 경과 시간):

```powershell
.\scripts\run_dreamerv3.ps1 -Logdir results\run -Processes 16
```

중단된 학습 이어하기는 같은 명령에 `-Resume`을 붙인다. 설정은 `Logdir\config.yaml`에 저장된 값을 쓴다. 2026-12-17 밤 이전 코드 (규칙 자료·모방 단계가 있던 학습)로 만든 폴더는 이어 할 수 없다.

### 학습 일정 (`agent/dreamerv3.py`, 공식 DreamerV3 코드의 골격)

| 단계 | 내용 |
|---|---|
| 시작 | 규칙 자료나 사전학습 없이 처음부터 시작한다. 수집 프로세스가 초기 정책 (무작위 초기화)으로 시뮬레이터 16개를 돌리고, 재생 버퍼가 batch_size × batch_length (16 × 64 = 1,024) 결정을 넘으면 갱신을 시작한다 (공식 코드의 최소 크기) |
| 학습 | 갱신마다 월드 모델과 모델 안 정책·가치를 함께 갱신한다 (DreamerV3), 250,000회 (`dreamerv3.updates`). 배치는 논문과 같은 16 × 64. `train_ratio` 32 (공식 기본값): 갱신 1회 (1,024 결정 재생)마다 32 결정을 새로 모아 전체 약 800만 결정. 정책 손실은 DreamerV3의 REINFORCE (정규화한 이점 + 엔트로피 3e-4) |

- 공식 DreamerV3 코드 (danijar/dreamerv3)의 `parallel` 실행을 따른다. `train_ratio` (재생한 결정 / 모은 결정)는 SamplesPerInsert 제한기 (`embodied/core/limiters.py`)처럼 지킨다. 허용 오차는 4 × batch_size라서 학습자는 최대 4회, 수집은 최대 64 결정 앞설 수 있고, 둘 중 느린 쪽이 속도를 정한다. 재생 버퍼가 batch_size × batch_length 결정보다 작으면 학습하지 않는다.
- 수집 프로세스는 시뮬레이터 16개가 한 걸음 나아갈 때마다 새 결정을 학습자에게 보낸다 (공식 코드가 걸음마다 재생 버퍼에 넣는 것과 같다). 시뮬레이터마다 64 결정이 모이면 그 구간을 다음 배치에 먼저 넣고 나머지는 균등 표본으로 채운다 (`replay.online`). 끝나지 않은 에피소드도 자라는 대로 재생 버퍼에서 뽑힌다. 2026-12-17 밤까지는 시뮬레이터마다 64 결정씩 묶어 보냈는데, 그러면 1,024 결정이 한꺼번에 도착해 학습자가 다음 묶음을 기다렸다 (100M에서 시간의 27%, 200M에서 32%).
- 수집 프로세스의 정책은 사본이다 (`dreamerv3.actor_device`, 기본 `auto`: 50M까지 CPU 스레드 2개, 그보다 크면 학습과 같은 GPU). 가중치는 공유 메모리로 4회 갱신마다 복사한다. 공식 코드는 행위자와 학습자가 한 프로세스의 스레드 둘로 에이전트를 공유하는데, 여기서는 Python 부담이 큰 PyTorch 갱신 루프와 겹치지 않게 프로세스를 나눴다.
- 구간 시작 잠재 상태는 논문 (Methods, Experience replay)과 공식 코드의 `replay_context`를 따른다. 수집 프로세스가 결정마다 행위자의 잠재 상태 (그 결정을 관찰한 뒤의 사후 상태)를 자료와 함께 보내 재생 버퍼에 저장하고, 학습 배치가 그 결정을 지날 때마다 학습자의 새 사후 상태로 덮어쓴다 (`agent/collect.py`의 `put_latents`, `write_latents`). 구간은 바로 앞 결정의 저장값에서 이어 시작하고, 에피소드 첫 결정에서 시작하는 구간만 리셋에서 시작한다. `metrics.jsonl`의 `ctx_share`가 이어 시작한 구간의 비율이다 (GPU 축소 시험 0.999). 잠재 상태는 메모리에만 두고 디스크에는 쓰지 않는다. 재개하면 디스크에서 읽은 에피소드는 학습 배치가 지나가며 다시 채운다.
- 정책은 학습 수집에서 행동을 샘플링하고 (DreamerV3), 검증과 최종 평가에서는 가장 확률이 높은 행동을 고른다 (r2dreamer 평가 방식, `Dreamer.act(eval=True)`; 2026-12-19 사용자 결정). 사후 잠재 상태는 평가에서도 표본이라 평가 seed로 난수를 고정해 같은 체크포인트면 같은 결과가 나온다. 근거: r6 best.pt가 검증 seed에서 표본 행동 86.2, 최댓값 행동 55.7.
- r7부터 (2026-12-19 사용자 결정, `shop.events`, `shop.actor`; 순수 DreamerV3 비교군은 r6_main): (1) 기계 사건 채널. 기계마다 '수리 중' 칸이 직전 결정과 달라졌는지 (고장 시작 또는 수리 끝)를 연속한 실제 관측에서 읽어 행동 옆에 붙여 RSSM에 넣는다 (입력 17 → 25). 사건 head가 상태와 고른 행동으로 다음 구간의 사건을 예측하고, 상상에서는 그 head에서 뽑는다. `metrics.jsonl`의 `event_rate` (실제), `event_pred` (예측 평균), `imag_event_rate` (상상)는 결정당 사건 수다. (2) 공유 채점 정책. 잠재 상태 요약과, 디코더가 복원한 상태에서 읽은 그 행동의 행 (슬롯 대기 정보 4칸, 기계 정보 24칸, 슬롯·기계 번호)을 같은 신경망에 넣어 행동마다 점수를 낸다. 늘 막힌 17번째 칸은 요약에서 따로 낸다 (매개변수 이름 `actor.wait`는 학습된 체크포인트를 그대로 읽으려고 남겼다). 정책 입력은 여전히 잠재 상태뿐이고, 행은 관측의 고정 위치다. 공장 규칙 (셋업 시간 등)은 계산하지 않는다. 예전 런의 `config.yaml`에는 두 키가 없어 원래 구조 (`events=false`, `actor=mlp`)로 읽는다.
- ATCS 최적의 행동은 결정마다 기록만 하고 학습에는 쓰지 않는다. `metrics.jsonl`의 `expert_agree`는 실제 상태에서 정책의 가장 확률 높은 행동이 ATCS와 같은 비율이다. 선택지가 하나뿐인 결정도 포함된다.
- 처음에는 보상·가치 머리의 출력이 0으로 초기화돼 있어 (DreamerV3) 이점이 0이고, 정책 기울기는 엔트로피 항뿐이다. 보상을 배우기 시작하면 정책 기울기가 생긴다.
- 10,000회마다 검증 (검증 seed 5개 × 101일, 약 75초)과 `best.pt` 갱신, 5,000회마다 `latest.pt`. `metrics.jsonl`의 `"kind": "collect"` 줄에 공장-일당 지연 누적 시간, 실제 재생 비율 (`replay_ratio`), 학습자 대기 비율, 수집 속도와 쉬는 비율, 쓰인 새 구간 수가 남는다.
- 학습 기록 보완 (2026-12-19, r7부터, 사용자 지시: 계획한 분석이 학습 로그로 안 되면 로그를 고친다):
  - 검증 직후 저장 때 `snapshots/update_<갱신 수>.pt`도 쓴다 (`agent/runner.py` `save`). 가중치와 run state만 넣고 optimizer는 뺀다. r6 best.pt로 시험하니 182 MiB (`latest.pt` 520 MiB)라 25만 회 런 26개면 약 4.7 GB. 학습 과정을 다른 평가 방식으로 다시 재거나 (E3), 체크포인트 순위를 비교하는 데 (F6) 쓴다. `viz/checkpoint.load_agent`, `agent/evaluate.py --ckpt snapshots/update_0100000.pt`로 읽는다 (`restore`가 optimizer 없는 파일을 받는다). 재개는 여전히 `latest.pt`로 한다. r6_main까지는 `latest.pt`와 `best.pt`만 있다.
  - collect 줄에 `factory_days`가 새로 들어간다: 그 구간 결정들의 모의 시간 (분 / 1440). 줄마다 더하면 실제 경험의 공장-일이다. 전에는 `data/`의 에피소드에서 다시 계산했다 (`viz/experience.py`는 두 방식 모두 읽는다).
  - validation 줄의 `actions` (06:44부터)로 검증 방식을 구분한다. 이 키가 없는 줄은 표본 행동이다.

### 자주 바꾸는 설정 (`-Extra "키=값"`)

| 키 | 기본값 | 뜻 |
|---|---|---|
| `env.episode_days` | `${eval.days}` (101) | 학습 에피소드 길이 (일). 평가와 같다. 첫날 (KPI에서 빠짐)도 학습에 쓴다: 첫날에는 늦은 작업이 없어 보상이 0이고, 첫날 결정이 뒤의 날들을 정한다 |
| `env.wip_limit` | 100 | 재공이 이 값을 넘으면 학습 에피소드가 끝난다 (마인크래프트의 죽음처럼 종료, 이후 가치 0). 그 결정의 보상은 −(한계 × 에피소드 길이 시간) = −242,400: 한계만큼의 작업이 에피소드 내내 늦은 경우로, 한계 안에서 끝까지 가는 어떤 런보다 나쁘다. 교수님 논문 (Kim et al., 5.1절, 같은 공장)의 "재공 100 초과 시 종료하고 충분히 큰 점수". 규칙은 최대 재공 26~53 (101일·417일, seed 20개)으로 닿지 않고, 무작위 정책은 13~17일에 닿는다. 검증과 최종 평가는 종료 없는 HW2 런. `null`이면 한계 없음. 수집 기록에 끝난 에피소드 수, 그중 한계로 끝난 수, 평균 길이 (일)가 나온다 |
| `model_size` | size50M | r2dreamer 모델 크기 파일 이름 (size12M~size400M, 아래 크기 점검 표). 50M은 재생 용량 500만이 RAM에 들어가고 하룻밤에 끝나는 가장 큰 크기 |
| (할인) | 결정마다 1 − 1/333 = 0.997 | DreamerV3 논문과 r2dreamer 그대로 (r2dreamer 모델 설정 `horizon: 333`). 논문은 에피소드 길이와 상관없이 (마인크래프트 36,000스텝 포함) 모든 과제에 이 값을 쓴다. 따로 정하는 값이 아니다. 이 공장에서 333결정은 약 1.5일이다 |
| `dreamerv3.updates` | 250000 | 갱신 횟수 (매번 월드 모델 + 정책 + 가치) |
| `dreamerv3.train_ratio` | 32 | 재생 결정 / 모은 결정 (공식 기본값, 논문의 Atari 예시). 높이면 같은 갱신 수에 실제 자료가 준다 (64면 약 400만 결정). 64일 때보다 수집이 두 배라 12M 갱신이 8% 느렸다 (13.1 → 12.1회/초) |

### 수집과 학습이 도는 방식, RTX 4090 기준 설정 (2026-12-17 측정)

- 수집은 CPU에서만 돈다. 프로세스 하나가 PyDES 공장 하나를 맡는다. 시뮬레이터 프로세스들이 관측을 보내면 수집 프로세스가 CPU 정책 사본으로 결정을 한꺼번에 계산해 돌려준다.
- 학습은 GPU에서 돈다. 갱신 1회는 재생 버퍼에서 `batch_size`개의 구간 (각 `batch_length` 결정)을 뽑아 월드 모델을 갱신하고, 그 모든 결정 지점에서 15 결정 앞까지 모델 안에서 굴려 정책과 가치를 갱신한다.
- 수집은 12M~50M에서 병목이 아니다. 12M, `train_ratio` 32에서 필요한 양은 초당 약 390 결정이고, CPU 정책 사본 (스레드 2개)은 50M에서도 초당 약 290 결정까지 낸다. 100M부터는 CPU 사본이 따라가지 못해 정책 사본을 GPU에 둔다 (`actor_device` auto). WSL에서는 시뮬레이터를 16개 이하로 둔다 (256개에서 WSL이 멈췄다. `collect.max_processes`가 넘으면 거부).
- 수집 프로세스가 CPU를 많이 쓰면 학습자가 느려진다. 50M에서 수집 스레드 4개 → 2개로 갱신이 12% 빨라졌다 (7.4 → 8.2회/초). 정책 사본을 GPU에 두면 50M에서는 6% 느렸다.
- 수집 프로세스는 torch를 불러오지 않는다. PyDES (`DES.py`)는 torch를 시드 설정과 스레드 수 설정에만 쓰므로, 수집 프로세스에는 그 함수들만 가진 대역 모듈을 넣는다 (`agent/collect.py`의 `_single_thread`). 프로세스당 메모리가 660 MB에서 180 MB로, 시작 시간이 2.2초에서 0.7초로 줄었고 수집된 에피소드는 완전히 같다. PyDES 원본은 고치지 않았다.
- 컴파일하지 않으면 갱신 시간은 `batch_length`에는 비례하지만 `batch_size`에는 거의 영향이 없었다. 그래서 컴파일을 켜고 배치를 키워 GPU를 채운다.

배치 크기별 (12M, 2026-12-17 낮 측정. 기본값은 그 뒤 논문 배치 16 × 64로 바꿨다):

| 설정 (12M 모델, bfloat16) | 월드 모델만 | 정책 포함 | 정책 포함 처리량 (결정/초) | GPU 메모리 |
|---|---|---|---|---|
| 32 × 32, float32, 컴파일 없음 (처음 기본값) | 98 ms | 143 ms | 7,100 | 1.0 GB |
| 256 × 32, 컴파일 없음 | 129 ms | 333 ms | 24,600 | 7.5 GB |
| 512 × 32, 컴파일 없음 | 156 ms | 600 ms | 27,000 | 14.8 GB |
| 512 × 32, 컴파일 | 63 ms | 203 ms | 81,000 | 5.6 GB |
| 1024 × 32, 컴파일 | 119 ms | 399 ms | 82,000 | 10.9 GB |
| 2048 × 32, 컴파일 | 155 ms | 8.7초 | — | 21.7 GB (넘침) |
| 16 × 64 (논문 배치, 현재 기본값), 컴파일, 학습 중 측정 | — | 83 ms (12.1회/초) | 12,400 | 1.5 GB |

- 월드 모델은 순환 구조라 구간의 결정을 Python 반복문으로 하나씩 넘긴다. 컴파일하지 않으면 작은 GPU 연산을 호출하는 준비 시간이 대부분이라 GPU가 논다. `model.compile=true` (기본값)로 같은 배치가 3배 빨라지고 메모리가 1/3로 준다.
- 컴파일은 실행마다 첫 갱신에서 한 번 약 4분 (400M은 약 7분)이 걸린다. 컴파일 결과는 남기지 않는다: 프로세스마다 `~/.cache/ie532_compile/<pid>`에 임시로 쓰고 끝나면 지운다 (강제로 죽어 남은 폴더는 다음 실행이 지운다). torch 기본 캐시는 /tmp에 계속 쌓이는데 (모델 크기 여섯 개에 10 GB), 이 PC의 WSL에서 /tmp는 RAM (tmpfs, 최대 48 GB)이고 같은 설정을 다시 컴파일할 일이 드물어서다. `--resume`도 다시 컴파일한다.
- 컴파일은 일반 방식을 쓴다. r2dreamer 원본의 `reduce-overhead` (CUDA 그래프) 방식은 처음 보는 배치 크기에서 CUDA 오류가 났다. Windows에서는 컴파일을 건너뛴다.
- 컴파일한 상태에서는 512와 1024의 처리량이 같다 (GPU 계산이 시간을 차지한다). 큰 배치는 처리량이 높지만 논문과 맞추려고 16 × 64를 기본값으로 바꿨다 (2026-12-17 밤).

#### 모델 크기 점검 (논문 배치 16 × 64, 2026-12-17 밤, 이 PC)

r2dreamer의 크기 파일을 그대로 쓰고 (논문 Extended Data Table 4), 크기마다 처음부터 짧게 (갱신 300~1,500회) 컴파일한 학습을 돌려 쟀다. 현재 기본 설정 (`train_ratio` 32, 정책 사본 auto)이다. 200M, 400M의 갱신 속도는 정책 사본을 CPU에 두고 `train_ratio` 64로 잰 값이다 (그때 학습자 대기 0%). `train_ratio` 32에서 CPU 사본으로는 수집을 기다려 각 1.5회, 0.6회였다.

| 크기 | 학습 파라미터 | 갱신/초 | GPU 메모리 최대 | 결정당 RAM (×1.1) | 재생 500만 결정 | 갱신 25만 회 |
|---|---|---|---|---|---|---|
| 12M | 1,128만 | 12.1 | 1.5 GB | 6.0 KB | 28 GB | 약 5시간 50분 |
| 25M | 2,507만 | 10.3 | 2.2 GB | 8.3 KB | 39 GB | 약 6시간 50분 |
| 50M (기본) | 4,431만 | 8.0 | 3.1 GB | 10.5 KB | 49 GB | 약 8시간 45분 |
| 100M | 9,910만 | 4.2 (정책 사본 GPU) | 8.3 GB | 15.0 KB | 70 GB (안 됨. 약 400만까지) | 약 16시간 |
| 200M (논문 기본) | 1억 7,565만 | 약 2.7 | 12.1 GB + 정책 사본 | 19.5 KB | 91 GB (안 됨. 약 300만까지) | 약 26시간 |
| 400M | 3억 9,402만 | 약 0.8 | 20.6 GB + 정책 사본 | 28.5 KB | 133 GB (안 됨. 약 210만까지) | 약 87시간 |

- GPU 메모리로는 400M까지 들어간다 (24 GB 중 20.6 GB). 400M에 정책 사본을 GPU에 두면 약 2 GB가 더해져 한계에 가깝다 (재지 않음).
- RAM으로는 재생 용량 500만 (논문 값)을 지키면 50M까지다. 100M부터는 `buffer_steps`를 줄여야 시작한다 (안전장치가 들어갈 크기를 알려 준다).
- 시간으로는 갱신 25만 회 기준 50M까지가 하룻밤 (9시간 안쪽)이다. 크기를 두 배로 늘려도 갱신이 두 배 느려지지 않는 것은 갱신 시간의 대부분이 64 결정을 하나씩 넘기는 반복 구간의 호출 부담이기 때문이다 (12M에서 GPU 사용률 약 50~70%).
- 학습 프로세스 말고도 수집 프로세스, 시뮬레이터 16개, 컴파일이 약 8~10 GB를 쓴다 (400M을 처음 컴파일할 때 약 14 GB).
- 12M 축소판 (처음부터 갱신 1,500회): 갱신 초당 12.1회, 실제 재생 비율 32.1, 학습자 대기 0%, 구간의 99.9%가 저장된 잠재 상태에서 이어 시작 (`ctx_share`), 수집 초당 약 390 결정 (수집 프로세스가 쉬는 비율 67%). 12M 전체 (갱신 25만 회)는 약 5시간 50분, 기본값 50M은 약 8시간 45분 (갱신 초당 8.0회, 수집 프로세스가 쉬는 비율 17%, 학습자 대기 0%)에 평가 10회 (21일씩)가 더해진다. 실제 자료는 약 800만 결정, 디스크는 결정당 약 160 B로 약 1.3 GB.

#### 이 PC가 터지지 않게 (안전장치, `memory:` 설정과 `agent/dreamerv3.py`의 `Resources`)

- 시작할 때 재생 버퍼가 다 찼을 때의 메모리 (저장할 결정 수 × 결정당 바이트 × 1.1)를 지금 쓸 수 있는 메모리 (`MemAvailable`) − `reserve_gb` (12, 수집·시뮬레이터·컴파일 몫) − `min_free_gb` (8)와 비교한다. 넘으면 시작하지 않고 들어갈 `buffer_steps`를 알려 준다. 시작할 때 `[memory]` 줄에 예상치를 찍는다.
- 학습 중 1초마다 쓸 수 있는 메모리를 보고 `min_free_gb` 아래로 떨어지면 저장하고 멈춘다. `--resume`으로 이어 간다.
- PyTorch가 쓸 GPU 메모리를 24 GB의 90%로 묶는다 (`gpu_fraction`). WSL에서는 24 GB를 넘으면 오류 없이 공유 메모리로 넘어가 갱신 1회가 수 초로 느려지는데, 상한이 있으면 그 전에 이유를 밝히고 멈춘다.
- 시뮬레이터가 `collect.max_processes` (16)보다 많으면 시작하지 않는다.
- 이 PC의 WSL에서 /tmp는 RAM (tmpfs, 최대 48 GB)이다. /tmp에 큰 파일을 두면 그만큼 메모리가 준다. 컴파일 결과는 /tmp에 두지 않고 실행이 끝나면 지운다.
- 시험 (CPU, 작은 모델): 시뮬레이터 17개 거부, 메모리 부족 거부, 학습 중 메모리 부족을 흉내 내면 저장하고 멈춘 뒤 `--resume`으로 완주, 남은 프로세스 없음.
- 기본 배치 (16 × 64)는 50M에서 GPU 메모리 3.1 GB라 8 GB GPU에도 들어간다. 컴파일 없이 돌릴 때는 `model.compile=false`.

### 개발 PC (RTX 3070 Ti, i7-9700)에서 잰 시간

| 항목 | 값 |
|---|---|
| PyDES 규칙 모드 100일 1회 | 약 5초 |
| 환경을 거친 결정 | 초당 약 2,600회 (1코어), 하루 약 230 결정 |
| 갱신 1회 (12M 모델, 32 × 32) | 월드 모델만 0.40초, 정책 포함 0.61초 |

갱신 시간은 시퀀스 길이에 비례하는 반복 구간이 대부분을 차지해 CPU 단일 코어 속도의 영향을 받는다. 그래서 개발 PC에서는 배치를 16 × 64 대신 32 × 32로 두었다 (현재 기본값은 논문 배치 16 × 64).

## 4. 평가 (HW2 조건)

seed 42, 1일 배치 101개 중 첫 배치 제외 (n = 100). seed 42는 이 최종 평가에만 쓴다 (모델 선택은 검증 seed로 한다).

```powershell
.\scripts\run_eval.ps1 -Logdir results\run -Rules
```

WSL에서 best 모델: `./scripts/run_eval.sh results/r1_main --ckpt best.pt --rules` → `eval_101d_best.json` (`latest.pt`는 `eval_101d.json`).

`Logdir\eval_101d.json`에 저장되는 것:

- `world_model_policy`: 평균 지연 (`tardy`, 완료 작업 기준), SE. 정책은 가장 확률이 높은 행동을 고르고 (r2dreamer 평가 방식), 사후 잠재 상태 표본의 난수는 평가 seed로 고정한다. 2026-12-19 전의 평가 파일은 표본 행동이다 (`condition.actions`). 미완료 작업을 포함한 값도 함께 저장한다: `wip_end` (종료 시 미완료 작업 수), `overdue_open` (그중 납기를 넘긴 수), `open_tardy_h` (그 작업들의 지금까지 지연 합), `tardy_all` (완료 작업 지연 + 미완료 작업 지연을 도착한 전체 작업 수로 나눈 값, 분)
- `rules_through_env`: 같은 환경을 거친 규칙 4종 (`-Rules`를 붙였을 때)
- `hw2_rule_mode`: HW2 제출 값 (규칙 모드)
- `world_model_accuracy`: PyDES 궤적 대비 1·5·15 결정 앞 예측 오차 (경과 시간, 보상, 관측, 가림 벡터)와 15 결정 합계 비교
- `speed`: PyDES 1코어와 월드 모델의 초당 결정 수

### 여러 seed 평가 (E2)와 행동 분석 (E4)

seed 42 한 run의 SE는 하루 배치 평균끼리의 상관 때문에 실제 변동보다 2.8~3.7배 작다. 그래서 정책 비교는 새 seed 여러 개로 한다. 비교 대상은 r7·r6 `best.pt`와 규칙 4종이다.

- 정책을 비교하는 기본값은 짝지은 차이다. 모든 정책이 같은 seed를 쓰고 (공통 난수), seed별 값의 짝지은 차이로 t 신뢰구간을 낸다.
- seed는 9001~9020이다. 학습 seed (1000부터), 검증 seed (8001~8005), 평가 seed (42)와 겹치지 않는다.

```bash
.venv/bin/python -m scripts.compare_policies      # 규칙 80 run (CPU 8개, 30초) + 모델 4번 (GPU, 20 seed 한 배치, 2~3분씩)
.venv/bin/python -m scripts.behaviour_vs_atcs      # E2 다음: r7 대 ATCS 최적의 행동 (같은 seed, r7 run은 E2와 같음)
# --report-only: 저장된 결과로 표와 그림만 다시 만든다
.venv/bin/python -m viz.late_jobs_figure             # E4 그림 (e4_per_seed.json만 읽음, CPU 몇 초)
```

결과는 `results/e2/`에 저장된다.

| 파일 | 내용 |
|---|---|
| `per_seed.json`, `per_seed.csv` | 정책 × seed마다 `agent.evaluate._summary`의 지표 전부 |
| `summary.md`, `summary.json` | 정책별 seed 평균·SD, 한 run SE와 seed 간 SD의 비율, 짝지은 차이의 95% 구간 |
| `e2_multiseed.pdf`, `e2_multiseed.png` | 상자 그림 + 짝지은 차이 구간 |
| `e4_per_seed.json` | r7·ATCS의 행동 지표 (seed별) |
| `e4_summary.md`, `e4_summary.json` | ATCS와 같은 선택 비율, 스테이션별 셋업·대기열·기계 상태 시간, 작업 종류별 늦은 작업, 짝지은 차이 |
| `e4_behaviour.pdf`, `e4_behaviour.png` | 포스터 15번 그림 (`viz/late_jobs_figure.py`): (a) 작업 종류별·전체 늦은 작업 비율, (b) 늦은 작업 하나의 평균 지연, (c) seed별 늦은 작업 지연의 중앙값·90%·99%·최댓값. 점은 seed, ◆는 평균. 값은 `e4_summary.md` 표에 있다 |

결과 (2026-12-19, 20 seed 평균 HW2 지연, 분/작업):

| 정책 | HW2 지연 | 늦은 작업 비율 | 늦은 작업 평균 지연 |
|---|---|---|---|
| r7 `best.pt` (최댓값 행동) | 25.27 | 21.4% | 1.78시간 |
| ATCS 최적 | 39.12 | 17.2% | 3.63시간 |
| r6 `best.pt` (최댓값 행동) | 50.36 | 34.3% | 2.30시간 |

- 짝지은 차이: r7 − ATCS 최적 −13.85 [−18.82, −8.89], 19/20 seed에서 r7이 낮다. r7 − r6 −25.09 [−31.99, −18.19].
- 자세한 표: `results/e2/summary.md`, `results/e2/e4_summary.md`.

다른 체크포인트를 같은 E2 조건으로 평가하고 위 정책들과 짝지어 비교할 때 (`results/e2/`는 읽기만 하고, 결과는 `results/e2_extra/`의 `per_seed.json`, `summary.md`, `summary.json`):

```bash
.venv/bin/python -m scripts.compare_checkpoints --model r7_cont=results/r7_cont:best.pt   # GPU, 20 seed 한 배치 약 3분
# --model은 여러 번 줄 수 있다. --against로 비교 대상 (기본 r7 atcs_best r6), --sampled로 표본 행동
```

최종 모델 (2026-12-20): r7을 25만 회에서 42만 회까지 이어 학습한 `results/r7_cont`의 `best.pt` (37만 회)다. 검증 seed (8001~8005) 기준으로 골랐다 (21.96, 24만 회는 29.87). E2 seed는 모델을 고르는 데 쓰지 않고 보고에만 쓴다.

| 정책 | E2 HW2 지연 (20 seed) | 늦은 작업 비율 | 늦은 작업 평균 지연 | seed 42 HW2 지연 (SE) |
|---|---|---|---|---|
| r7_cont `best.pt` (37만 회) | 20.17 | 18.8% | 1.62시간 | 34.13 (4.93) |
| r7 `best.pt` (24만 회) | 25.27 | 21.4% | 1.78시간 | 38.16 (5.40) |
| ATCS 최적 | 39.12 | 17.2% | 3.63시간 | 44.13 (5.11) |

- 짝지은 차이 (E2): 37만 회 − ATCS 최적 −18.95 [−24.53, −13.38], 20/20 seed에서 낮다. 37만 회 − 24만 회 −5.10 [−8.23, −1.97], 14/20. 늦은 작업 비율은 37만 회 − ATCS +1.62 %p [−0.59, +3.83]로 차이가 구간 안에 0을 포함한다.
- seed 42 최종 평가: `./scripts/run_eval.sh results/r7_cont --ckpt best.pt --rules` → `results/r7_cont/eval_101d_best.json`.

### 실제 대 상상 간트 차트

학습된 체크포인트로 그린다. 모델은 PyDES 궤적을 첫 결정부터 자르는 지점까지 관찰하고 (에이전트가 행동할 때처럼 잠재 상태를 이어 감), 같은 행동만 넣어 상상 학습 지평만큼 (`model.imag_horizon`, 15결정) 예측한다. 그림에는 자르는 지점 앞 16결정을 관찰 부분으로 보인다.

- 예측 길이 15결정의 근거 (2026-12-18 확인): `agent/model.py` `_actor_critic`은 학습 묶음의 실제 결정마다 사후 잠재 상태에서 상상을 시작해 `_imagine`을 `imag_horizon + 1` = 16걸음 돌린다. 정책 손실은 앞 15개 행동에만 걸리고 (`logpi[:, :-1]`), 보상·계속 여부·가치는 예측 상태 1~15에서 읽어 15번째 상태의 가치로 마무리한다. 16번째 행동은 뽑기만 하고 쓰지 않는다. 그래서 정책이 배우는 예측은 실제 상태에서 15결정 앞까지다. 값은 r2dreamer 기본 설정 (`configs/model/_base_.yaml`의 `imag_horizon: 15`)에서 오고, r1~r5 설정 모두 15다. 시각화의 closed 모드는 학습과 같은 시작 상태, 첫 걸음의 실제 가림 벡터, 이후 예측 가림 벡터 (평균 > 0.5), 표본 행동을 쓴다 (학습의 `_frozen_*`는 같은 가중치를 공유한다).
- `--horizon`을 주면 더 길게 그린다 (예: `--horizon 48`). 위반율은 그때 h1–15와 그 뒤로 나눠 낸다.

- 2026-12-18 변경 (`viz/rollout.py`): 전에는 구간마다 에피소드 중간에서 잠재 상태를 리셋하고 16결정만 관찰했다. 학습은 구간의 98%를 앞 결정의 저장된 잠재 상태에서 이어 시작하므로 (`ctx_share`) 중간 리셋은 모델이 거의 겪지 않은 조건이다. r3_nodisc에서 같은 구간 (ATCS seed 7)의 기계 상태 일치율: 리셋 뒤 16결정 관찰이면 사후 복원 0.89, 1결정 앞 예측 0.76, 64결정 관찰이면 0.99, 0.96. 그 전에 잰 수치 (작은 확인 모델)는 리셋 방식이라 이후 수치와 비교하지 않는다. `agent/evaluate.py`의 `world_model_accuracy`는 아직 리셋 방식이다.
- 학습 중에 그릴 때 (2026-12-18 측정): GPU는 학습이 57~95% 쓰고 있어 CPU로 그린다 (`CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 nice -n 19 ... --device cpu`). 그래도 r4_main 학습이 초당 8.0회에서 6.5~6.7회로 느려졌다 (CPU 2스레드, 19분). 학습 루프가 Python 한 스레드에 묶여 있어 다른 코어 부하에도 영향을 받는다. 50M 모델로 위반율은 CPU 2스레드 9분, 간트 한 창 5분. 그래서 학습 중에는 그리지 않고, `agent.train`과 `scripts/watch_train.py`가 모두 끝난 뒤 GPU로 그린다 (2026-12-19, 15결정: 위반율 15초, 간트 한 창 13~20초, 모델 하나에 약 1분 반) (watchdog은 학습이 죽었다 재시작하는 사이에도 살아 있고, 학습이 끝나면 같이 끝난다).

```bash
.venv/bin/python -m viz.gantt --logdir results/run
```

```bash
.venv/bin/python -m viz.gantt --logdir results/run --traj atcs_best --horizon 64 --device cpu
```

```bash
.venv/bin/python -m viz.gantt --logdir results/run --window observed
```

- `--window predicted` (기본): 예측 부분에서 고장이 시작되는 구간. `--window observed`: 관찰 부분에서 고장이 시작돼 수리가 예측 부분까지 이어지는 구간. `--start`를 주면 그 결정부터 그린다.
- `Logdir/figs/gantt_<window>.{pdf,png,npz,json}`에 저장한다. npz에는 구간의 실제·상상 상태와 시계가 들어 있어 다시 그리거나 영상에 쓸 수 있다. json에는 수치가 들어 있다: 예측 부분 상태 일치율 (`state_match`), "아무것도 안 바뀐다" 기준선, 실제·상상 구간 길이, 규칙 위반 수 (`infeasible_dream`, `infeasible_real`).
- 위 패널은 실제 (PyDES), 아래 패널은 상상. 같은 시간 축을 쓰고 점선이 관찰과 예측의 경계다. 그림에는 글자를 거의 넣지 않는다 (범례, Real/Dream, 기계·스테이션 이름, observed/predicted, 시간 축). 수치는 json이나 화면 출력에서 가져다 슬라이드 본문에 쓴다. 작은 표시가 필요하면 `--note "..."`.
- 상상 패널은 `viz/feasibility.py`로 공장 제약을 검사한다. 제약 범주 4개 (교수님 논문의 용어): Dispatching (`////`, 불가능한 dispatch event는 ×: 바쁜 기계나 빈 waiting queue, dispatch 없는 셋업·가공), Processing time (`\\\\`: operation이 PT보다 짧거나 김), Setup (점: S1·S3 셋업, operation 중간 셋업, sequence-dependent setup time과 다른 셋업), Breakdown (`++++`: S2·S4 고장, 가공 중이 아닌 기계 고장, Uptime 범위 밖 (age + 현재 operation이 하한 전에 고장, 210 h까지 고장 없음), repair time 범위 밖). 유형은 8개 (`feasibility.TYPES`). 빗금 아래 막대 색이 어느 상태인지 알려 준다. 범주·유형별 개수는 json의 `infeasible_dream`, `infeasible_dream_types`. 실제 패널은 위반이 0이어야 하며, 0이 아니면 시간표 재구성이나 검사기가 틀린 것이다.
- 허용 오차 (2026-12-19 변경, `TOL` = 1분): 모든 시간 검사에서 1분 미만 차이는 위반이 아니다. 정답 PT는 분 단위 정수이고 (대기 job PT의 99.8%, 나머지는 고장 뒤 남은 PT), 기계 age도 79%가 분 단위 정수인데, 모델은 실수 분을 예측한다 (0.05분 안으로 정수에 가까운 비율 11%·8%, r6_main open loop 400구간). 그래서 정수 분은 상상한 길이를 내림과 올림 둘 다 해 보고 더 관대한 쪽으로 판정한다 (PT 50분은 49분 초과 51분 미만이면 가능). 정수가 아닌 값 (셋업 10.02·40.02분, repair·Uptime 한계, 고장 뒤 남은 PT)도 같은 1분이다: repair와 Uptime의 실제 길이는 연속 범위에서 뽑혀 어떤 단위로도 정수가 아니므로 시간 단위 허용 (±1 h)은 근거가 없다. 대기열 칸의 PT는 내림이나 올림이 Table 1 값이면 그 값으로 본다 (closed loop의 상상 job 데이터도 실수다). 실제 배정 6,781건 (ATCS seed 42, 30일) 중 6,765건이 표의 PT, 16건이 남은 PT. 전에는 모든 검사가 0.5분이었다.
- `--traj model`(기본)은 학습한 정책의 궤적, 규칙 이름을 주면 그 규칙의 궤적.
- 궤적은 기본 10일. 새 기계는 가공 시간 기준으로 고장이 나므로 스테이션 3은 약 3일, 스테이션 1은 약 4.8일 전에는 고장이 나지 않는다.

CPU 확인 (GPU 사용 안 함, 2,000회 갱신에 약 4분):

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python scripts/check_feasibility.py
QT_QPA_PLATFORM=offscreen .venv/bin/python scripts/check_gantt.py results/check_gantt 2000
```

- `check_feasibility.py`: 실제 PyDES 4개 실행에서 규칙 위반이 0인지, 8유형을 깨는 17가지 경우를 일부러 넣었을 때 그 유형 이름으로 잡는지 본다. 2026-12-17: 결정 16,505개에서 위반 0, 17/17 검출. 2026-12-19 허용 오차 1분으로 바꾼 뒤: 허용 오차 확인 (`check_tolerance`), 위반 0, 넣은 경우 16개 모두 검출 (지금 스크립트의 경우는 16개다).
- 제약별 위반율 (체크포인트마다): `python -m viz.violation_rates --logdir results/<run>` → `figs/violation_rates.json`. 학습에 안 쓴 궤적 4개 (ATCS seed 42·7, WS 123, random 5, 각 10일)에서 구간 100개씩, 궤적 첫 결정부터 자르는 지점까지 관찰한 뒤 상상 학습 지평만큼 (15결정) 예측 (구간에서 자르는 지점 앞 16결정이 실제 부분). open = 실제 행동을 넣음 (간트 차트와 같음), closed = 학습 때 상상처럼 actor와 예측 가림 벡터로 스스로 고름. 제약마다 분모가 다르다: Dispatching은 dispatch event, Processing time·Setup은 operation, Breakdown은 고장 (예측 구간 시작 때 수리 중이던 것 포함). `--horizon`을 15보다 길게 주면 h1–15와 그 뒤로도 나눈다. 2026-12-18 전의 48결정 결과는 `figs/*_h48.*`로 남겨 두었다.
- `check_gantt.py`: 10일 PyDES 실행에서 시간표 재구성을 PyDES가 실제로 바꾼 기계 상태와 분 단위로 비교한다. 2026-12-17: seed 42 / 7 / 123, 30일 모두 99.4~99.5% 일치 (구간 끝 상태로 칠하는 단순 방식은 83~84%). 그 뒤 작은 모델 (약 200만 파라미터)을 규칙 자료로 갱신 (CPU 갱신 1회 약 0.11초)하고 두 창의 그림 `gantt_check_{observed,predicted}.*`을 그린다. 그림에는 표시가 없지만 결과가 아니니 포스터에 쓰지 않는다.

### 정확도·속도 그림 (F0~F9, E2~E4; 최종본은 `results/report/`)

학습이 끝난 뒤 GPU로 그린다. 다른 세션의 학습·측정이 돌고 있으면 기다린다 (F7은 속도를 재므로 특히). 모두 `<logdir>/figs/`에 pdf·png와 수치 json을 쓴다. 색과 글꼴은 `viz/style.py` (실제 진한 회색, 상상 보라, 두 번째 궤적 청록).

```bash
.venv/bin/python -m viz.accuracy --logdir results/r6_main --ckpt best.pt     # F2·F3, 약 2분
.venv/bin/python -m viz.dream_band --logdir results/r6_main --ckpt best.pt   # F4, 약 2분
.venv/bin/python -m viz.speed --logdir results/r6_main --ckpt best.pt        # F7, 약 1분, 빈 PC에서만
.venv/bin/python -m viz.learning_curve --logdir results/r6_main --ckpts best.pt latest.pt   # E3, 체크포인트마다 약 75초
.venv/bin/python -m viz.experience --logdir results/r6_main                  # F8, CPU 몇 초
.venv/bin/python -m viz.speed --logdir results/r7_main --policy-cpu          # PyDES + CPU 정책 추론 속도 (빈 PC, 약 14분); 신경망이 같아 r7_cont는 이 speed.json을 복사해 쓴다
.venv/bin/python -m viz.train_time --logdir results/r7_cont                  # 학습 시간 분해 (빈 GPU, 약 10분) → train_time.json, F8 (b)(c)
.venv/bin/python -m viz.hazard --logdir results/r7_cont --ckpt best.pt        # F5 배운 고장·수리 확률과 ROC (GPU, seed 20개 × 101일; --replot)
.venv/bin/python -m viz.gantt --logdir results/r7_cont --ckpt best.pt --window breakdown --out results/r7_cont/figs/gantt_breakdown.pdf   # F1, 고장을 맞힌 창
.venv/bin/python -m viz.factory_movie --logdir results/r7_cont --ckpt best.pt --window-cache results/r7_cont/video/factory_window.pkl   # 공장 영상 (F1 창, 말풍선; 맥락은 마지막 5결정만 보여 25:75)
.venv/bin/python -m viz.gantt --logdir results/r7_cont --window breakdown --replot   # F1 다시 그리기 (모델 없이, 시간축 맥락 25% : 예측 75%)
.venv/bin/python -m viz.components --logdir results/r7_cont --ckpt best.pt    # F6 예측 항목별 정확도 (accuracy.py와 같은 궤적 2개 × 지점 512개, 예전 F2 포함; --replot)
.venv/bin/python -m viz.method_diagram --logdir results/r7_cont [--parts]   # F0 학습 과정 그림 (DreamerV3 Fig. 3 형식; --parts는 공장 장면·복원 이미지를 GPU로 다시 만듦)
.venv/bin/python -m viz.breakdown_response --out results/breakdown         # F9 고장 전후 지연 (최종 모델·DreamerV3·Tuned ATCS, E2 seed 20개; --replot)
.venv/bin/python -m viz.accuracy --logdir results/r7_cont --ckpt best.pt      # 최종 모델 (r7_cont best.pt, 37만 회)의 F3과 accuracy.json·npz (F6이 같은 지점을 확인)
.venv/bin/python -m viz.dream_band --logdir results/r7_cont --ckpt best.pt    # F4 (F1 창)
.venv/bin/python -m viz.learning_curve --logdir results/r7_cont               # E3: 이어 학습은 원래 런 (r7_main)의 스냅샷 측정 캐시도 쓴다
.venv/bin/python -m viz.experience --logdir results/r7_cont                   # F8: 학습 시간은 train.log의 프로세스별 구간 합 (멈춘 시간 제외)
.venv/bin/python -m scripts.compare_checkpoints --model r7_cont=results/r7_cont:best.pt --report-only --final r7_cont   # 최종 모델로 E2 표·그림 → results/e2_extra/final/
.venv/bin/python -m scripts.behaviour_vs_atcs --logdir results/r7_cont --out results/e2_extra/final   # 최종 모델로 E4 (ATCS 줄은 results/e2/e4_per_seed.json에서 복사)
.venv/bin/python -m viz.late_jobs_figure --data results/e2_extra/final/e4_per_seed.json --out results/e2_extra/final/e4_behaviour
.venv/bin/python -m viz.speed --logdir results/r7_cont --replot              # F7 (r7_main에서 복사한 speed.json)
.venv/bin/python -m scripts.collect_report                                   # 최종 그림·영상을 results/report/에 모으고 README (원본, 명령) 작성. 그림을 다시 그린 뒤 매번
```

- `viz.accuracy` (F3 `f3_cumulative`, `accuracy.json`·`.npz`; 예전 F2 곡선은 `viz.components`의 F6이 그린다): 궤적 2개 (학습한 정책, 학습에 안 쓴 노이즈 ATCS `atcs_noisy`; HW2 조건 `eval.days` = 101일, `eval.seed` = 42)에서 무작위 자르는 지점 512개씩, 첫 결정부터 걸러 낸 사후 잠재 상태에서 실제 행동만 넣고 15결정 예측 (open loop). F2는 1~15결정 앞마다 경과 시간 MAE (분), 누적 지연 (보상) MAE (시간), 기계 상태 일치율, 가림 벡터 전체 일치율, 각각 단순 기준선 (궤적 평균 / "아무것도 안 바뀐다"). F3은 구간마다 15결정 합계 (경과 시간, 쌓인 지연) 실제 대 상상.
- `viz.dream_band` (F4 `f4_dream_band`, `dream_band.json`·`.npz`): 같은 사후 잠재 상태에서 같은 행동으로 20번 상상 (사전 분포에서 매 걸음 확률적으로 뽑힘). 그림 창은 간트 F1의 predicted 창 (같은 시작 잠재 상태). WIP와 수리 중 기계 수의 띠 (범위와 중앙값), 실제 경로, 관찰 부분에서 모델이 읽은 값 (사후 잠재 상태를 디코더로 되돌린 값, 점선). 오른쪽은 F2와 같은 궤적·지점에서 실제 WIP가 20개 상상의 범위 안에 든 비율, 기준 19/21 = 90.5% (실제가 같은 분포의 한 표본이면 N개 범위 밖에 나올 확률 2/(N+1)).
- `viz.speed` (F7 `f7_speed`, `speed.json`): 월드 모델 `imagination_speed` (정책이 모델 안에서 행동, 기울기 없음, eager) 공장 1~16,384개 동시, 크기마다 학습 갱신 한 번 분량 (1,024 × 16걸음)을 잰다. PyDES는 ATCS로 101일, 1프로세스와 16프로세스 (`collect.processes`). 공장-일 환산은 PyDES 실행의 하루 결정 수 (229.9). 학습 중 수집 속도와 학습 안 상상 속도 (`metrics.jsonl` 중앙값)를 참고로 함께 그린다. `--replot`은 측정 없이 json에서 다시 그린다.
- `viz.learning_curve` (E3 `e3_learning_curve`, `learning_curve.json`): `metrics.jsonl`만으로 그린다. 네 패널은 다음과 같다. (1) 검증 `tardy_all_hw2` (seed 5개 평균과 범위, `best.pt` 표시). (2) 검증의 늦은 작업 비율 (`late_share`, seed 범위). 검증 줄에 있으면 그 값을, 없으면 (r7까지) 다시 잰 체크포인트 값을 쓴다. (3) 학습 시뮬레이터의 공장-일당 지연 시간 (collect 줄)과 WIP 한도로 끝난 에피소드 위치. (4) `expert_agree`. 같은 절차로 돈 ATCS (k1=30, k2=1.5) 검증 seed 값을 기준선으로 그린다. 검증 방식은 줄의 `actions`를 따르고, 없으면 표본 행동이다. `--ckpts`는 체크포인트를 지금 방식 (가장 확률 높은 행동)으로 검증 seed에서 다시 재서 ◇로 표시한다. 기본값은 `snapshots/update_*.pt` 전부다. ATCS와 체크포인트 결과는 `learning_curve_evals.json`에 파일·수정 시각·방식별로 저장해 다시 그릴 때는 재지 않는다. 단, `late_share`가 생기기 전에 저장된 항목은 다시 잰다. 검증 줄과 같은 방식으로 다시 잰 체크포인트는 (1)에 ◇를 다시 찍지 않고, 두 값을 `learning_curve.json`의 `checkpoint_vs_logged`에 남긴다.
- `viz.learning_compare` (E3 비교 `e3_compare`, `e3_compare.json`): 여러 런의 검증 곡선을 같은 절차끼리만 겹친다. r6까지는 표본 행동으로, r7부터는 가장 확률 높은 행동으로 검증했다. 그래서 로그 곡선을 그대로 겹치면 절차가 어긋난다. 세 패널: (1) 표본 행동의 `tardy_all_hw2`, (2) 가장 확률 높은 행동의 `tardy_all_hw2`, (3) 가장 확률 높은 행동의 늦은 작업 비율. 두 `tardy` 패널은 y축 범위가 같다. 런마다, 절차마다 그 절차의 로그 줄이 없는 (현재 절차는 `late_share`도 없는) 갱신의 체크포인트를 `agent.evaluate.evaluate_policies(..., sample=True/False)`로 다시 잰다. 스냅샷이 있으면 스냅샷을, 없으면 `best.pt`·`latest.pt`를 쓴다. 결과는 각 런의 `learning_curve_evals.json`을 `viz.learning_curve`와 함께 쓴다. r6+r7이면 r7 스냅샷 × 2절차 + r6 두 개, 약 54개 × 75초 ≈ 70분 (GPU). `sample=True`는 2026-12-19 이전 검증과 같은 절차다 (같은 시드 고정 `manual_seed(seeds[0])`, `agent.act(eval=False)`).
- r7부터 (`shop.events`): 상상 (`viz/rollout.open_loop_from`, violation_rates의 closed loop)은 학습의 상상처럼 `agent.imag_step`으로 기계 사건을 사건 head에서 뽑는다. 실제 사건은 넣지 않는다. 넣으면 고장 시점을 알려 주는 셈이라 "행동만 넣은 예측"이 아니게 된다. 관찰 부분 (`history_posterior`)은 행위자처럼 실제 관측에서 읽은 사건을 넣는다. r6 이전 런은 전과 비트 단위로 같다 (best.pt로 확인, 2026-12-19).
- `viz.factory_movie` (영상 `video/factory_<window>.mp4`, 첫 상상 결정의 정지 화면 `.png`, `.json`): 실제 공장 (PyDES)과 상상 공장 (월드 모델)을 같은 대표 배치로 나란히 그린다 (1920×1080, 30 fps, 결정당 1.2초, 약 43초). 창은 간트 F1과 같다. 앞 16결정은 Context (모델이 관찰), 뒤 15결정은 Open-loop prediction (같은 행동만 넣은 상상)이고, 아래 결정 막대에 이 두 이름만 적는다 (DreamerV3 Fig. 3 방식). 스테이션은 고리형 컨베이어 위에 S1→S2→S4→S3가 시계 방향이 되게 놓았다. 대기열은 열이 Job 1~4, 행이 그 스테이션을 지나는 Step 번호 (S1은 1·6, S2는 2·5, S3는 4·7, S4는 3·8; HW2·교수님 논문 Table 1의 번호)이고, 기계 칸에는 Job·Step을 적는다. 상태 색은 간트와 같고, 상상에서 실제 규칙에 어긋나는 구간은 빗금, 불가능한 배정은 ✕다. MP4는 `imageio-ffmpeg`의 ffmpeg로 쓴다.
- `viz.speed_race` (영상 `video/speed_race.mp4`, 월드 모델이 끝나는 순간의 정지 화면 `.png`, 칸별 시간 `.json`): 공장-일 4,096개 (64×64 칸)를 세 방식이 채우는 경주. 속도는 F7 측정값 (`figs/speed.json`)이고 여기서 재지 않는다. PyDES 1프로세스는 한 칸씩, 16프로세스는 16칸씩, 월드 모델은 4,096칸이 한꺼번에 진행한다. 16프로세스가 끝나고 1.5초 뒤부터 ×10 빨리 감기 (화면 오른쪽 위에 표시). r7: 월드 모델 3.4초, PyDES 16프로세스 8.9초, 1프로세스 89.2초. 영상 24.8초. 화면 글자는 제목, 칸 이름, 속도, 시계, 끝난 시간뿐이다.
- `viz.experience` (F8 `f8_experience`, `experience.json`): 실제 결정 수 (`env_steps`), 실제 공장-일 (저장된 에피소드의 경과 시간 합 + 끝날 때 진행 중이던 결정), 상상 결정 수 (갱신 × 1,024 × 15)와 상상 공장-일 (`imag_dt`).

## 5. 지금까지 확인한 것 (2026-12-17, 개발 PC)

| 확인 | 결과 |
|---|---|
| v0.5 이식 | 규칙 4종 모두 HW2 값과 소수 셋째 자리까지 일치 |
| 환경 | ATCS 최적 44.130분 (규칙 모드 44.687분), 가림 벡터 위반 0건, 보상 합 = 작업 로그 지연 합 |
| 모델 | 학습 갱신과 확인용 월드 모델 갱신, 평가, 저장·복원 동작 |
| DreamerV3 골격으로 정리 (2026-12-17 밤) | CPU 단위 검사: 손실은 DreamerV3 항목뿐 (모방·prior·PMPO 없음), ATCS 라벨을 바꿔도 모든 기울기가 비트 단위로 같음, 확인용 `wm` 갱신은 정책·가치를 건드리지 않음, 평가는 같은 seed에서 행동 360개가 모두 같고 바깥 난수 상태를 바꾸지 않음, 새 체크포인트 왕복과 `results/check_gantt/latest.pt` 읽기 성공, prior가 든 예전 체크포인트는 이유를 밝히고 거부. 작은 모델: 두 수집 방식 완주 (설정 4에 실제 재생 비율 4.0~4.3), 40회에서 끊고 `--resume`으로 80회까지 완주. `check_model.py`, `check_gantt.py` 통과. GPU 축소 시험 (3절). 논문 대조 뒤 수집 때 행위자 잠재 상태 저장 (CPU 검사: 끝난 에피소드의 잠재 상태 배열이 에피소드 길이로 잘림, 저장값에서 이어 시작한 첫 deter가 행위자 값과 최대 2e-4 차이, `ctx_share` 0.94~1.0) |
| 학습 일정 (2026-12-17, 이 PC) | CPU, 작은 모델: 한 프로세스 교대와 병렬 수집 모두 완주. 학습 중 SIGTERM으로 끊어도 수집·시뮬레이터 프로세스가 남지 않고, `--resume`이 저장 지점부터 이어 끝남. 버퍼·제한기 단위 검사 (새 구간 배치가 `EpisodeBuffer.sample`과 같은 값, 학습자는 최대 4회·수집은 최대 4 × batch_size 결정 앞섬, 교착 없음). RTX 4090, 기본 설정 (컴파일, 1024 × 32) 축소판 (공동 갱신 400회): 3절 수치 |
| 논문 배치와 모델 크기 점검 (2026-12-17 밤, 이 PC) | 배치 16 × 64, `train_ratio` 32로 바꾸고 12M~400M을 하나씩 짧게 학습 (3절 표). 수집을 결정 단위로 보내도록 고친 뒤 CPU 검사: 결정마다 조각 1개 (마지막은 2행), 새 구간이 에피소드마다 0, 64, 128 … 결정에서 빠짐없이 시작, 행위자 잠재 상태 이어받기 그대로 (첫 deter 차이 2e-4). 작은 모델로 병렬·교대 수집 완주 (재생 비율 4.05~4.3), SIGTERM으로 40회에서 끊고 `--resume`으로 80회 완주. 안전장치 시험 (3절) |

본 학습과 100일 평가는 아직 돌리지 않았다.

## 6. 알아 둘 점

- `tardy` (완료 작업의 평균 지연)는 끝나지 않은 작업을 세지 않아서, 늦은 작업을 끝내지 않으면 낮아진다. 그래서 학습 보상은 납기를 넘긴 미완료 작업 수 × 경과 시간이고, 정책을 비교할 때는 `tardy_all`과 `wip_end`를 함께 본다. 완료 시 지연을 보상으로 쓴 런은 r2_tardy 하나다 (그 보상 옵션은 2026-12-20에 코드에서 뺐다).

- 환경을 거친 규칙 값은 규칙 모드와 조금 다르다 (가중합 기본 186.0 대 200.7분, 가중합 최적 172.6 대 162.3분, ATCS 기본 145.2 대 147.5분). 환경에서는 칸마다 납기가 가장 급한 작업만 후보가 되고, 빈 기계가 2대면 기계-칸 조합 전체를 비교한다. 월드 모델 정책과 비교할 때는 같은 환경을 거친 값을 함께 본다.
- 관측에는 기계의 실제 남은 수명, 수리 종료 시각, 앞으로 도착할 작업의 종류가 없다.
- 공장이 빈 상태에서 시작하므로 처음 며칠은 지연이 거의 없고, 지연은 20일 넘게 올라간다 (규칙 기준). 그래서 학습 에피소드는 평가와 같은 101일이다. 10일 에피소드와 21일 검증으로 고른 r3_nodisc `best.pt`는 21일 검증에서 50.2분 (ATCS 기본 수준)이었지만 101일 새 검증에서는 170.6분으로 규칙 넷보다 나빴다 (`results/r3_nodisc/val101_new_procedure.json`).
- 평가용 seed 42는 학습 수집에 쓰지 않는다 (학습 seed는 1000부터).
- Windows에서는 torch를 PyQt5보다 먼저 불러와야 한다 (`tinyshop/__init__.py`가 처리). PyDES를 직접 불러오는 새 스크립트를 쓸 때는 `import tinyshop`을 먼저 둔다.
