# 인수인계 (2026-12-08 기준)

새 세션(다른 PC, 맥북, 새 Claude 대화)에서 이 파일을 먼저 읽는다. 자세한 실험 기록은 `PROGRESS.md`, 저장소 규칙은 `CLAUDE.md`.

## 1. 지금 어디까지 왔나 (한 문단)

논문 가제는 「생활도로 환경에서 주행가능영역 정보를 활용한 위험 보행자 탐지 모델」이다.
제안 모델은 YOLOv8s에 도로(주행가능영역) head를 붙인 단일 네트워크(`road_head`)다.
위험 등급은 도로 head 출력으로 만든 자차 통로 규칙으로 판정하며 위험/주의/안전 3단계다.
test 결과는 SegFormer 2단계 방식(상한)에 근접했다. 위험+주의 recall은 0.878 대 0.888로 유의차가 없다.
추가 연산은 +3%(56.2 → 58.0 GFLOPs)이고, YOLOP 도로를 쓸 때보다 위험 recall이 크게 높다(0.842 대 0.447).
학습형 위험도 head(분리 학습, 3-task 통합 학습)는 규칙을 이기지 못했다. 정답 등급 자체가 규칙으로 만들어졌기 때문이다.
그래서 **사람이 직접 단 라벨로 검증하는 것이 다음 핵심 작업**이다. P2(작은 객체 head)는 이득이 없어 제외했다.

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

전체 표와 해석은 `PROGRESS.md`의 2026-12-08 절에 있다.

## 3. 바로 다음 할 일 (우선순위 순)

1. **진행 중: YOLO11s 백본 일반화.** 노트북 7-1b 셀을 실행한다(baseline, road_head 각 50 epoch, L4 약 4~5시간).
   - 끝나면 결과 JSON 2개(`baseline_yolo11s_i896_e50_s0.json`, `road_head_yolo11s_i896_e50_s0.json`)를 확인한다.
   - 7-2 셀이 표에 자동으로 포함한다. 그다음 7-4b를 YOLO11s 가중치로 돌려 `:head` 대 `:seg`를 비교한다.
2. **사람 라벨 검증 (최우선 논문 과제).**
   - test 보행자 약 200명을 사용자가 직접 위험/주의/안전으로 라벨링한다.
   - 필요한 것은 라벨링 도구(로컬에서 이미지와 박스를 보여 주고 키 입력으로 등급 저장)와 일치도 계산 스크립트(정확도, Cohen's kappa)다. **아직 만들지 않았다.**
   - 규칙(`:head`, `:seg`)과 학습형(`:learned`, `:joint`)의 사람 일치도를 비교한다.
3. 7-4b 공정성 보완: `road_head_yolov8s_i896_e50_s0@896:seg`를 추가해 검출기는 같게 두고 도로 출처만 바꿔 비교한다.
4. 핵심 모델(896 baseline, 896 road_head) seed 2~3개 반복.
5. 블랙박스 영상 적용(노트북 7-5). 사용자 본인 영상만 쓰고, Drive `rapd/videos/`에 올린다.
6. 논문 초안: 5장 구성, 시스템 구성도, 서론 통계 표(TAAS 생활도로 보행자 사고), "기존 대비" 표.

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
| 7-5 | 블랙박스 영상: 추적 + TTC + 통로 진입 시간 |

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
  - 차별점: 그 논문은 도로를 bbox로 근사했다. 본 연구는 픽셀 단위로 분할하고 탐지와 한 네트워크로 통합했다.
- 커밋은 브랜치 `claude/colab-setup`에만 한다. 커밋 메시지 끝에는 Co-Authored-By 줄을 붙인다.
- PC방 같은 공용 PC를 썼다면 끝낼 때 GitHub 자격 증명을 삭제한다.

## 6. 코드 지도 (제안 모델 관련)

| 파일 | 역할 |
|---|---|
| `aihub/rga.py` | 모델 변형(`baseline`, `road_head`, `road_risk` 등), 4채널 로더, 위험도 head, 자차 통로 규칙(`geo_features_rule`, `RISK_RULE`) |
| `aihub/train_rga.py` | 모든 비교 실험의 학습 + test 평가 (`--variant`, `--model`, `--init`, `--resume`) |
| `aihub/eval_risk.py` | 위험 등급 평가, 소스별 비교와 bootstrap CI |
| `aihub/risk_head.py` | 위험도 head 분리 학습 (7-4a) |
| `aihub/video_risk.py` | 블랙박스 영상 추론 (추적, TTC) |
| `aihub/eval_failure_modes.py`, `eval_path_recall.py` | 실패 유형별 탐지율, 주행 경로 근처 거리별 탐지율 |

실험 이름 규칙은 `<variant>_<구조>_i<imgsz>_e<epochs>_s<seed>`다. 구조는 `--cfg`나 `--model` 파일 이름이다(예: `road_head_yolov8s-p2_i896_e50_s0`).
학습한 가중치는 `rga` 모듈을 pickle로 참조하므로 `python aihub/xxx.py` 형태로 실행한다.
