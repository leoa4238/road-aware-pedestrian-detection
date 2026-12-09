# 인수인계 (2026-12-08 기준)

새 세션(다른 PC, 맥북, 새 Claude 대화)에서 이 파일을 먼저 읽는다. 자세한 실험 기록은 `PROGRESS.md`, 저장소 규칙은 `CLAUDE.md`.

## 1. 지금 어디까지 왔나 (한 문단)

논문 가제는 「생활도로 환경에서 주행가능영역 정보를 활용한 위험 보행자 탐지 모델」이다.
제안 모델은 YOLOv8s에 도로(주행가능영역) head를 붙인 단일 네트워크(`road_head`)다.
위험 등급은 도로 head 출력으로 만든 자차 통로 규칙으로 판정하며 위험/주의/안전 3단계다.
test 결과는 SegFormer 2단계 방식(상한)에 근접했다. 위험+주의 recall은 0.878 대 0.888로 유의차가 없다(clip 단위 -1.0%p [-3.5, +1.3]).
다만 같은 탐지기에서 도로 출처만 바꾸면 위험+주의 -1.6%p [-3.4, -0.1], 위험 -4.2%p [-8.5, -0.5]로 작지만 유의하다. "동등"이 아니라 "근접, 계산량 0.10배"로 쓴다.
추가 연산은 +3%(56.2 → 58.0 GFLOPs)이고, YOLOP 도로를 쓸 때보다 위험 recall이 크게 높다(0.842 대 0.447).
학습형 위험도 head(분리 학습, 3-task 통합 학습)는 규칙을 이기지 못했다. 정답 등급 자체가 규칙으로 만들어졌기 때문이다.
그래서 사람이 직접 단 라벨로 검증하는 중이다. 12-08 1차(3단계 위험, 200명)는 평가자 자신의 일관성이 낮아(반복 문항 kappa 0.10)
결론을 내지 못했다(1차 결과는 보존). 2차는 Q1(자차 예상 주행 통로 포함)과 Q2(같은 저속 주행 가정에서 감속·정지 필요, 경보 필요성)를
예/아니오로 묻고, 사전 검증 20문항으로 기준을 확정한 뒤 본 평가 100문항을 한다. P2(작은 객체 head)는 이득이 없어 제외했다.
위험은 **공간적 잠재 위험**(자차 관점, 통로 위치와 거리)으로 정의한다. 실제 충돌 위험이 아니다.
연구 질문, 기여 3가지, 검증 계획 8항목은 `PROGRESS.md`의 "12-08 밤: 연구 정의와 검증 계획 확정" 절에 있다.
원칙: 새 모델을 늘리지 않고 현재 제안 모델의 타당성, 연산 효율, 재현성 검증을 우선한다.

## 2. 핵심 숫자 (test, 896 해상도)

| 모델 | mAP50 | 보행자 AP50 | GFLOPs | ms |
|---|---|---|---|---|
| baseline (YOLOv8s) | 0.782 | 0.863 | 56.2 | 8.5 |
| **road_head (제안)** | 0.776 | 0.850 | 58.0 | 8.8 |
| P2 + road_head | 0.770 | 0.851 | 76.2 | 14.6 |
| P2만 | 0.766 | 0.856 | 72.4 | 13.9 |
| road_risk 통합 학습 (e10) | 0.770 | 0.848 | 58.0 | - |

| 위험 등급 판정 | 도로 IoU | 위험 recall | 위험 정밀도 | 위험+주의 recall | 등급 정확도 |
|---|---|---|---|---|---|
| SegFormer 2단계 `:seg` (상한) | - | 0.898 | 0.814 | 0.888 | 0.960 |
| **도로 head + 규칙 `:head`** | 0.965 | 0.842 | 0.745 | 0.878 | 0.897 |
| 통합 학습 `:joint` | 0.942 | 0.833 | 0.572 | 0.860 | 0.782 |
| YOLOP 도로 `:yolop` | 0.749 | 0.447 | 0.733 | 0.737 | 0.755 |

| 속도 (L4, batch 1, 12-09) | GFLOPs (실제 입력) | forward fp32 ms | 전체 처리 fp32 ms |
|---|---|---|---|
| 2단계 baseline + SegFormer-B2 1024x576 | 326.85 | 51.78 | 86.61 |
| **제안 road_head** | 32.91 (0.10배) | 7.24 (0.14배) | 20.68 (0.24배) |

위 표의 GFLOPs는 실제 입력 896x512 기준이라 첫 표(Ultralytics 정사각형 기준 56.2, 58.0)와 다르다. 섞어 쓰지 않는다.
전체 표와 해석은 `PROGRESS.md`의 2026-12-08 절에 있다.

## 3. 바로 다음 할 일 (우선순위 순, 12-08 밤 갱신)

새 실험을 늘리지 않고 남은 약점 두 개(순환 평가, 비교 계산량 미측정)를 닫는다. 자세한 근거는 `PROGRESS.md`의 "다음 (12-08 밤)" 절.

1. **7-6 속도·계산량**: 같은 GPU, 해상도, batch 1, 정밀도에서 순수 모델 추론 시간과 전체 처리 시간(전처리·후처리 포함)을 따로 낸다.
2. **7-4b 재실행**: bootstrap이 clip 단위로 바뀌었고 판단불가(-1) 개수가 나온다. `road_head ...@896:seg`도 추가.
3. **사람 라벨 2차 (7-4e, `aihub/human_label2.py`)**: 사전 검증 20문항 → 기준 확정 → 본 평가 100 + 반복 15.
   Q1 ↔ path, Q2 ↔ 도로 기반 / 자차 통로 기반 / 통로+거리 기반. Accuracy, Precision, Recall, F1, FPR, Kappa + clip bootstrap CI.
4. **7-7 임계값 민감도** (`aihub/risk_sensitivity.py`): lat_m, edge_m, near_h, ped_height, road_thr를 한 번에 하나씩. 고를 일이 생기면 val에서만.
5. 핵심 모델 seed 1~2개 추가 (재현성).
6. 3장, 4장 초안 시작.
7. 선택: YOLO11s(7-1b), 블랙박스 영상(7-5, 정성적 예시), 통합 학습 보완.

12월 말에 교수님과 첫 미팅(킥오프)이 있다. 12월 작업은 그 자료를 목표로 한다.

## 4. 맥북에서 이어 가는 법

### Colab (학습, 평가)

1. 브라우저에서 GitHub의 `notebooks/colab_baseline_analysis.ipynb`를 Colab으로 연다(브랜치 `claude/colab-setup`).
2. **런타임 → 런타임 유형 변경 → L4 GPU.**
3. 매 세션 다음 셀을 실행한다.
   - 맨 위 `nvidia-smi`
   - **1. 설정** 셀 2개 (Drive 마운트)
   - **2. 코드와 패키지**
   - **3. 데이터 풀기** (몇 분)
4. 원하는 실험 셀을 실행한다. 학습 셀은 `--resume`이라 끊겨도 다시 누르면 이어서 학습한다.
5. 맥북 잠자기를 막는다: 전원을 연결하고 터미널에서 `caffeinate -d`를 실행한다(끝나면 Ctrl+C). 덮개는 닫지 않는다.
6. 다 쓰면 **런타임 → 런타임 연결 해제 및 삭제**를 눌러 컴퓨팅 단위를 아낀다.

Drive 경로는 다음과 같다.
- 데이터 백업: `MyDrive/rapd/rapd_backup_20261010.zip`
- 학습 결과(가중치 포함): `MyDrive/rapd/runs/<실험이름>/`
- 결과 JSON/CSV: `MyDrive/rapd/results/`
- 위험 등급 평가: `MyDrive/rapd/results/risk_eval_896/`

### 노트북 셀 지도

| 셀 | 내용 |
|---|---|
| 7-0 | 진행 상황 (완료 epoch, 가중치 유무) |
| 7-1 | YOLOv8s 896 실험 4종 (완료) |
| 7-1b | YOLO11s baseline, road_head (진행 예정) |
| 7-2 | 결과 표 (`*_i896_*.json` 자동 수집) |
| 7-3 | 생활도로 실패 유형별 탐지율 |
| 7-4a | 위험도 head 분리 학습 (완료) |
| 7-4c | 3-task 통합 학습 `road_risk` (완료, e10) |
| 7-4b | 위험 등급 평가 (`:seg`, `:head`, `:learned`, `:joint`, `:yolop`) |
| 7-4d | 사람 라벨 검증 1차 (3단계, 완료, 결과 보존) (`aihub/human_label.py`) |
| 7-4e | 사람 라벨 2차 Q1/Q2: 사전 검증 표본·일치도, 본 평가 표본·일치도 (`aihub/human_label2.py`) |
| 7-6 | 계산량·속도: 순수 추론 + 전체 처리 시간 (`aihub/bench_pipeline.py`) |
| 7-7 | 위험 규칙 임계값 민감도 (`aihub/risk_sensitivity.py`) |
| 7-5 | 블랙박스 영상: 추적 + TTC + 통로 진입 시간 |

### 사람 라벨링 (맥에서)

1. Colab 7-4d 첫 셀로 표본을 뽑는다(한 번만). Drive `rapd/human_labels/`가 생긴다.
2. 그 폴더만 맥으로 내려받는다(`rapd/human_labels_key.csv`는 규칙 등급이 들어 있으니 내려받지 않는다).
3. 맥 터미널에서 다음을 실행한다. 키는 1 안전, 2 주의, 3 위험, 0 판단 불가, b 이전, q 종료다. 끊어도 이어서 한다.
   ```bash
   cd road-aware-pedestrian-detection && git pull && source venv/bin/activate
   pip install opencv-python pandas numpy   # venv에 이미 있으면 생략
   python aihub/human_label.py label --dir ~/Downloads/human_labels
   ```
4. `human_labels/labels.csv`를 Drive `rapd/human_labels/`에 올리고 Colab 7-4d 두 번째 셀을 실행한다.

2차(7-4e)도 같은 방식이다. 폴더는 `rapd/human_labels_v2_pilot/`(사전 검증 20문항), `rapd/human_labels_v2/`(본 평가).
key 파일(`rapd/human_labels_v2_pilot_key.csv`, `rapd/human_labels_v2_key.csv`)은 내려받지 않는다.
```bash
python aihub/human_label2.py label --dir ~/Downloads/human_labels_v2_pilot
```
문항마다 Q1(자차 통로 안?) → Q2(감속·정지 필요?) 순서로 묻는다. 키: 1 예, 2 아니오, 0 판단 불가, b 이전 질문, q 종료.
판단 기준 전문은 실행하면 터미널에 출력된다.
로컬에 파일을 받을 수 없는 PC(회사 PC)에서는 Colab 7-4e 표본 셀 바로 아래의 버튼 라벨링 셀(`human_label2.colab_label`)을 쓴다.
labels.csv가 Drive에 바로 저장되므로 올리는 단계가 없다. AI-Hub 이미지를 git으로 옮기는 것은 재배포라 쓰지 않는다. 사전 검증 뒤 기준을 바꾸면 `human_label2.py`의 GUIDE와 PROGRESS.md를 함께 고친다.

### 맥북에서 Claude Code로 코드 작업할 때

```bash
git clone https://github.com/leoa4238/road-aware-pedestrian-detection.git
cd road-aware-pedestrian-detection && git checkout claude/colab-setup
python3 -m venv venv && source venv/bin/activate
pip install -r aihub/requirements.txt   # Apple Silicon은 torch 기본 설치(MPS)로 충분, 스모크 테스트용
```

- 데이터가 없는 환경이다. 코드 수정과 문법 확인만 맥북에서 하고, 실행은 Colab에서 한다.
- 다른 세션도 같은 브랜치에 push하므로 push 전에 반드시 `git pull --rebase`를 한다.
- Claude의 자동 메모리는 PC마다 따로 저장된다. 그래서 아래 5절의 작업 원칙을 새 세션에 그대로 적용한다.

## 5. 작업 원칙 (사용자와 합의한 것)

- **결과를 먼저 보고 얘기한다.**
  - Colab 실행이 필요한 작업은 "실행할 셀 + 끝나면 무엇을 붙여 달라" 한 줄만 준다.
  - 해석, 기대 효과, 계획은 실제 숫자가 나온 뒤에 말한다.
- 한국어로 소통한다.
- **AI-Hub 데이터 규칙**
  - 이미지, 라벨, 학습 가중치를 커밋하지 않는다(`.gitignore` 처리됨).
  - 데이터셋 이미지를 외부 AI 서비스에 보내지 않는다. Claude도 예시 이미지를 직접 보지 않는다.
  - 사람 라벨링은 사용자가 직접 한다.
- 블랙박스 영상은 사용자 본인 영상만 쓴다.
- 모델 설계는 AI-Hub 전용 가정에 기대지 않는다(블랙박스 적용 예정). 외부 SegFormer보다 자체 도로 head를 쓰고, 카메라 위치를 고정 가정하지 않는다.
- 참고 논문 이가은(2023, 한양대 공학대학원, 「딥러닝 기반 불법 주정차 탐지 결과에 따른 골목길 소방차 진입 가능성 예측」)은 교수님 추천이다.
  - CC BY-NC-ND이므로 인용만 하고, 문장과 그림은 가져오지 않는다.
  - 형식(5장, 시스템 구성도, 기존 대비 비교표)을 참고한다.
  - 차별점(12-08 원문 확인): 그 논문은 고정 CCTV에서 도로를 bbox 하나로 탐지하고 투시 변환·바퀴 탐지·비례식으로 폭을 구하는 여러 단계 방식이다.
    본 연구는 차량 전방 카메라에서 도로를 픽셀 단위로 분할하고 탐지와 한 네트워크로 통합했다. 공통점은 알려진 실제 크기로 m 환산(GIS 도로 폭 대 보행자 키).
  - 형식에서 참고할 것: 5장 구성(서론, 관련 연구, 설계 및 구현, 성능 평가, 결론 및 향후 연구), 3장 첫머리 시스템 구성도 1장, 연구 환경 표, 국문요지에 핵심 수치.
  - 따르지 않을 것: 정의가 불분명한 "정확도"와 "211% 향상" 같은 비율 표현, 아주 작은 test(9~89장), 웹 블로그·위키 인용.
- 커밋은 브랜치 `claude/colab-setup`에만 한다. 커밋 메시지 끝에는 Co-Authored-By 줄을 붙인다.
- PC방 같은 공용 PC를 썼다면 끝낼 때 GitHub 자격 증명을 삭제한다.

## 6. 코드 지도 (제안 모델 관련)

| 파일 | 역할 |
|---|---|
| `aihub/rga.py` | 모델 변형(`baseline`, `road_head`, `road_risk` 등), 4채널 로더, 위험도 head, 자차 통로 규칙(`geo_features_rule`, `RISK_RULE`) |
| `aihub/train_rga.py` | 모든 비교 실험의 학습 + test 평가 (`--variant`, `--model`, `--init`, `--resume`) |
| `aihub/eval_risk.py` | 위험 등급 평가, 소스별 비교와 bootstrap CI (기본 clip 단위), 판단불가(-1) 집계 |
| `aihub/human_label.py`, `human_label2.py` | 사람 라벨 1차(3단계), 2차(Q1/Q2) 표본 추출·라벨링·일치도 |
| `aihub/risk_sensitivity.py` | 위험 규칙 임계값 민감도 (one-at-a-time) |
| `aihub/bench_pipeline.py` | 제안 대 SegFormer 2단계 계산량, 순수 추론·전체 처리 시간 |
| `aihub/risk_head.py` | 위험도 head 분리 학습 (7-4a) |
| `aihub/video_risk.py` | 블랙박스 영상 추론 (추적, TTC) |
| `aihub/eval_failure_modes.py`, `eval_path_recall.py` | 실패 유형별 탐지율, 주행 경로 근처 거리별 탐지율 |

실험 이름 규칙은 `<variant>_<구조>_i<imgsz>_e<epochs>_s<seed>`다. 구조는 `--cfg`나 `--model` 파일 이름이다(예: `road_head_yolov8s-p2_i896_e50_s0`).
학습한 가중치는 `rga` 모듈을 pickle로 참조하므로 `python aihub/xxx.py` 형태로 실행한다.

## 7. 12-08 저녁 추가 메모 (맥북 세션용)

### 12월 남은 기간 계획 (사용자와 합의)

- 이번 주: 사람 라벨 도구(맥에서 실행) 준비, TAAS 조회(사용자), 심사 예상 질문 1~5 설명
- 다음 주: 라벨링 200명(사용자), 4.1·4.3·4.4절 초안(사용자가 쓰고 Claude는 수치 확인과 문장 다듬기), 질문 6~10
- 셋째 주: 블랙박스 적용, 교수님 미팅 준비
- 병행: Colab 7-1b YOLO11s 학습

코드 작업은 맥북 세션 한 곳에서만 한다. 작업 시작 전에 `git pull`.

### 12-08 밤 진행 (사람 라벨 1차)

- 맥 라벨링 환경: 저장소 `~/road-aware-pedestrian-detection`, venv(pyenv Python 3.9.4). 처음에 pip이 오래돼 numpy를 소스로 빌드하려 해서
  `pip install --upgrade pip` 후 `pip install numpy pandas opencv-python`으로 해결. 라벨링 폴더는 `~/human_labels`.
- Colab 새 런타임마다 설정 → Drive 마운트 → 코드와 패키지 → 데이터 풀기 셀을 먼저 실행해야 한다(건너뛰면 `/content/road-aware-pedestrian-detection` 없음 오류).
- Colab 파일 창에서는 폴더째 다운로드가 안 된다. `shutil.make_archive`로 zip을 만들어 `files.download`로 받는다.
- 1차 결과와 결정 사항은 `PROGRESS.md` 7-4d. 라벨링이 힘들다는 피드백이 있어 2차는 예/아니오, 100문항으로 줄였다.

### 논문 작성 메모

- 데이터셋: Validation K 5,501장, clip 단위 분할. train 3,894 / val 798 / test 809. test 보행자 1,348명.
- 위험 등급 규칙의 기준은 네 가지다(`RISK_RULE`). 심사 때 각각의 근거를 설명할 수 있어야 한다.
  - 자차 통로 중심에서 가로 거리 2.0m
  - 도로 가장자리까지 거리 1.0m
  - 보행자 키 1.7m (픽셀을 m로 환산하는 기준)
  - 가까운 보행자: 박스 높이가 화면 높이의 10% 이상
- 심사 예상 질문 목록:
  1. 기준값(2.0m, 1.0m, 1.7m, 10%)의 근거
  2. 자차 통로 추출 방법 (화면 하단 가운데와 연결된 도로 영역)
  3. SegFormer 정답의 신뢰성 → 사람 라벨 검증으로 답한다
  4. bootstrap 신뢰구간을 이미지 단위로 다시 뽑는 이유
  5. 도로 head가 탐지 성능을 올리지 못했는데도 넣은 이유
  6. 학습형 head가 규칙을 이기지 못한 이유
  7. 통합 학습 과적합의 원인과 발견 방법
  8. YOLOP와의 차이
  9. RoIAlign
  10. clip 단위로 split한 이유
- 백본을 새로 설계하지 않는다. 사전학습 비용이 크고 기여도 흐려진다. 대신 YOLOv8s와 YOLO11s 두 백본에서 같은 효과를 보여 플러그인 구조임을 주장한다.

### 서론 통계 후보 (12-08 웹 검색, 원출처 확인 전)

| 수치 | 출처 | 상태 |
|---|---|---|
| 2024 교통사고 사망 2,521명, 보행 사망 920명(36.5%), 65세 이상 67.0% | 도로교통공단 발표(보도) | TAAS에서 직접 조회 필요 |
| 보행 사망 비율 2021~2024: 34.9 / 34.1 / 34.7 / 36.5% | 국회의원 자료(대경일보) | 확인 필요 |
| 9m 미만 도로 사망사고 54.0%, 보차 미분리 74.9% (2019) | references.md 1번 = codil 2022 보고서와 같은지 확인 | 원문 표 번호·쪽수 확인 |
| 9m 미만 사망자 57.4% (2012) | references.md 2번(국토연구원) | 사망자 기준. 사고 건수 기준(60.2%)과 섞지 않는다 |
| 삼성화재 보상 데이터 75.0% | 기사 | 보험사 내부 자료라 쓰지 않는다 |

생활도로 정의:
- 법령상 정의는 없다.
- 경찰청 생활도로구역은 경찰청 지침으로 운영되며, 도로 폭 3~9m(9~15m는 선택 지정), 30km/h 제한이다.
- 도로교통법의 보행자우선도로(제2조, 제28조의2: 20km/h 이내 제한 가능)와 안전속도 5030을 함께 인용한다.
- 본 연구는 AI-Hub 058 도로 유형(R01~R06)을 따른다. 보차도로(R03)가 41.5%다.

사용자가 직접 할 일:
- TAAS 최신 연도 조회 (화면 경로와 조회 날짜 메모)
- codil 보고서 원문에서 표 번호와 쪽수 확인
- law.go.kr에서 현행 조문 확인
- 확인이 끝나면 `docs/references.md` 1장 항목에 반영한다.
