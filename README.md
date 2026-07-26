<div align="center">

# Omok AI Lab

15×15 자유형 오목에서 두 Policy–Value Network를 학습하고 MCTS 대국을 시각화하는 로컬 프로젝트

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Policy--Value-EE4C2C?logo=pytorch)
![PySide6](https://img.shields.io/badge/UI-PySide6-41CD52?logo=qt)

</div>

## 주요 기능

- 15×15 자유형 규칙(정확히 5개 또는 6개 이상 연결 시 승리)
- PySide6 로컬 데스크톱 UI와 AI 자동 대국
- 흑·백 교체, 진행 속도 조절, 마지막 착수 및 승리선 표시
- 실제 체크포인트를 이용하는 Policy–Value Network + PUCT MCTS
- 즉시 승리·즉시 방어·열린 4·이중 열린 3을 먼저 검사하는 전술 안전장치
- ResNet과 Nested Bottleneck을 같은 조건에서 비교
- Karesis 실전 대국, Gomocup 강한 엔진 대국, 합성 공격·방어 전술의 혼합 학습

현재 규칙은 렌주가 아닌 **자유형 오목**입니다. 흑의 3-3, 4-4, 장목 금수는 적용하지 않습니다.

## 모델

공통 입력은 `[batch, 4, 15, 15]`입니다.

1. 현재 플레이어의 돌
2. 상대 돌
3. 마지막 착수
4. 흑 차례 여부

Policy Head는 225개 교차점의 다음 착수를, Value Head는 현재 플레이어 관점의 승패를 예측합니다.

| 모델 | 구조 | 역할 |
|---|---|---|
| `resnet8-96` | 96채널 Residual Block 8개 | 널리 쓰이는 단순 기준 구조 |
| `nested14-128-48` | 외부 128·내부 48채널 Nested Bottleneck Block 14개 | 비슷한 파라미터 수의 깊은 비교 구조 |

두 모델은 약 238만 파라미터로 크기를 맞춰 구조 차이를 비교합니다.

```mermaid
flowchart LR
    A["15×15 보드<br/>4개 feature plane"] --> B{"비교 모델"}
    B --> C["ResNet<br/>8 × Residual Block<br/>96 channels"]
    B --> D["Nested Bottleneck<br/>14 × Nested Block<br/>128/48 channels"]
    C --> E["Policy Head<br/>225개 착수 확률"]
    C --> F["Value Head<br/>현재 차례의 승패 예측"]
    D --> E
    D --> F
    E --> G["PUCT MCTS + 전술 안전장치"]
    F --> G
    G --> H["PySide6 AI 자동 대국"]
```

## 설치 및 실행

```powershell
cd omok_ai
conda env create -f environment.yml
conda activate omok-ai
python -m app.desktop
```

기존 `baduk-ai` 환경을 재사용한다면:

```powershell
pip install -r requirements-train.txt
python -m app.desktop
```

UI는 `outputs/<MODEL>/<RUN>/checkpoints/best.pt` 중 모델별 최신 파일을 자동 연결합니다. 체크포인트가 없을 때만 휴리스틱 AI로 동작합니다.

### 현재 연결된 체크포인트

| 돌 | 표시 이름 | 체크포인트 | Best epoch | 검증 Policy top-1 |
|---|---|---|---:|---:|
| 흑 | ResNet | `resnet8-96/20260726-204933/best.pt` | 15 | 81.70% |
| 백 | Nested Bottleneck | `nested14-128-48/20260726-204942/best.pt` | 12 | 82.26% |

두 파일 모두 실제 `NeuralMctsBot`에 로딩되는 것을 확인했습니다. UI의 `흑·백 교체`를 누르면 모델과 체크포인트가 함께 교체됩니다. 위 정확도는 실전과 합성 전술이 섞인 검증 세트의 수치이며 실제 승률과 같지는 않습니다.

## 데이터 준비

### 1. Karesis 대국

```powershell
python -m training.download_dataset
```

### 2. Gomocup 엔진 대국

2024·2025 공식 결과 ZIP을 받은 뒤 15×15 자유형 리그의 PSQ만 변환합니다.

```powershell
python -m training.download_gomocup
python -m training.prepare_gomocup
```

현재 변환 결과는 중복과 비정상 대국을 제외한 **11,524국**입니다.

### 3. 공격·방어 전술

즉시 승리, 즉시 방어, 열린 4, 열린 3 방어, 이중 3, 끊어진 5 등의 균형 잡힌 포지션을 만듭니다.

```powershell
python -m training.generate_tactics --train-count 100000 --validation-count 10000
```

학습과 검증은 기본적으로 매 5개 표본마다 실전 착수 2개와 전술 착수 3개를 사용합니다. 전술 데이터는 정답 착수만 감독하고 Value loss에는 포함하지 않습니다. Test 평가는 합성 전술 없이 Karesis 원본 대국만 사용합니다.

### 현재 데이터 규모

| 구분 | 학습 | 검증 | 테스트 |
|---|---:|---:|---:|
| Karesis 유효 대국 | 628국 | 68국 | 175국 |
| Karesis 착수 | 19,073개 | 2,254개 | 5,156개 |
| Gomocup 유효 대국 | 10,371국 | 1,153국 | 사용 안 함 |
| Gomocup 착수 | 500,853개 | 54,059개 | 사용 안 함 |
| 합성 전술 | 100,000개 | 10,000개 | 사용 안 함 |
| 사용 가능한 표본 풀 | **619,926개** | **66,313개** | **5,156개** |

기존 Karesis 학습 표본 19,073개와 비교하면 학습 가능한 표본 풀은 약 **32.5배** 증가했습니다. 한 epoch의 길이는 실전 데이터 크기인 519,926이며, 인덱싱 단계에서 실전 40%와 전술 60% 비율로 표본을 선택합니다.

## 학습

처음부터 학습:

```powershell
python -m training.train --model resnet8-96 --epochs 20 --batch-size 128 --workers 2
python -m training.train --model nested14-128-48 --epochs 20 --batch-size 128 --workers 2
```

기존 체크포인트에서 이어서 새 데이터로 미세조정:

```powershell
python -m training.train --model resnet8-96 --resume "outputs\resnet8-96\<RUN>\checkpoints\best.pt" --epochs 25 --batch-size 128 --workers 2
python -m training.train --model nested14-128-48 --resume "outputs\nested14-128-48\<RUN>\checkpoints\best.pt" --epochs 25 --batch-size 128 --workers 2
```

`--epochs`는 추가 횟수가 아니라 최종 epoch 번호입니다. 예를 들어 checkpoint가 epoch 20이면 `--epochs 25`가 5 epoch를 더 학습합니다.

결과 구조:

```text
outputs/<MODEL>/<RUN>/
├─ config.json
└─ checkpoints/
   ├─ best.pt
   └─ latest.pt
```

평가:

```powershell
python -m training.evaluate --checkpoint "outputs\<MODEL>\<RUN>\checkpoints\best.pt"
```

새 학습이 끝나면 프로그램을 다시 시작하세요. 별도의 경로 수정 없이 모델별로 가장 최근에 저장된 `best.pt`가 선택됩니다.

## 경로 설정

기본 경로에는 사용자 PC의 절대 경로를 저장하지 않습니다. 다른 디스크를 쓰고 싶을 때만 환경변수를 지정합니다.

```powershell
$env:OMOK_DATA_ROOT = "D:\omok-data\karesis"
$env:OMOK_GOMOCUP_ROOT = "D:\omok-data\gomocup"
$env:OMOK_TACTICS_ROOT = "D:\omok-data\tactics"
$env:OMOK_OUTPUT_ROOT = "D:\omok-runs"
```

모두 상대 경로와 절대 경로를 지원합니다. 대용량 데이터와 체크포인트는 `.gitignore`에 포함되며, 각 생성 명령으로 재현할 수 있습니다.

## MCTS 설정

```powershell
$env:OMOK_MCTS_VISITS = "100"
$env:OMOK_OPENING_RANDOM_MOVES = "16"
$env:OMOK_OPENING_TEMPERATURE = "1.0"
$env:OMOK_DIRICHLET_ALPHA = "0.3"
$env:OMOK_DIRICHLET_EPSILON = "0.25"
python -m app.desktop
```

모델 비교를 완전히 결정적으로 수행하려면 `OMOK_OPENING_RANDOM_MOVES=0`을 사용합니다.

## 테스트

```powershell
python -m unittest discover -s tests -v
```

현재 단위 테스트 11개와 두 모델의 checkpoint 로딩, 혼합 데이터 한 배치의 forward/backward를 통과했습니다.

## 프로젝트 구조

```text
omok_ai/
├─ app/
│  ├─ desktop.py              # PySide6 데스크톱 UI
│  ├─ omok_game.py            # 15×15 자유형 규칙
│  └─ bots.py                 # 전술 검사, 신경망 추론, PUCT MCTS
├─ training/
│  ├─ models.py               # 두 Policy–Value Network
│  ├─ dataset.py              # 실전·전술 혼합 Dataset
│  ├─ train.py                # 학습 및 checkpoint 저장
│  ├─ evaluate.py             # 독립 Test 평가
│  ├─ download_dataset.py     # Karesis 다운로드
│  ├─ download_gomocup.py     # Gomocup 결과 다운로드
│  ├─ prepare_gomocup.py      # PSQ → JSONL 변환
│  └─ generate_tactics.py     # 공격·방어 전술 생성
├─ data/                      # 재생성 가능한 데이터(기본 Git 제외)
├─ outputs/                   # 학습 실행별 결과(기본 Git 제외)
├─ tests/
├─ environment.yml
└─ requirements-train.txt
```

## 해석 시 주의사항

- Policy top-1 정확도만으로 실제 기력을 판단하지 말고, 같은 MCTS 방문 수로 여러 판을 교차 대국해 승률도 함께 비교하세요.
- 합성 전술 비율이 높아 현재 검증 정확도는 이전 Karesis 전용 정확도와 직접 비교할 수 없습니다.
- `best.pt`는 validation loss가 가장 낮았던 epoch이며 `latest.pt`는 마지막 epoch입니다.
