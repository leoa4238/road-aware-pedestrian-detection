# AC-RPD: 생활도로 적응형 자차 통로 기반 경량 위험 보행자 탐지

> 차선과 보도가 없는 생활도로에서, 운전자가 속도를 줄여야 할 보행자를 영상만으로 골라내는 경량 모델을 제안하고,
> 그 판단이 사람의 판단과 일치함을 검증한다.

석사 학위논문 연구 저장소다. 가제는 「생활도로 환경에서 적응형 자차 주행 통로 기반 경량 위험 보행자 탐지 모델」이다.
AC-RPD는 Adaptive Corridor-based Risk Pedestrian Detection의 줄임말이다.

## 문제

골목길에서 한 사람은 담장에 붙어 길 가장자리를 걷고, 다른 한 사람은 주차된 차를 피해 길 한가운데로 걸어 나온다고 하자.
두 사람 모두 차도 위에 있지만, 운전자가 속도를 줄여야 하는 상대는 두 번째 사람이다.
생활도로에는 보도와 차선이 없어서 "차도 위인가"만으로는 둘을 구분할 수 없다.
그래서 본 연구는 영상 속 도로 모양에서 **내 차가 지나갈 길(자차 주행 통로)**을 추정하고, 그 길 위의 보행자만 운전자에게 알린다.
여기서 경보(알림)는 차량 장치가 운전자에게 보내는 경고음이나 화면 표시다.

## 방법

```text
입력 영상 ─ YOLOv8s ─┬─ 탐지 head ─ 보행자 상자
                     └─ 도로 head ─ 도로 확률 지도        한 번의 추론, 도로 head 파라미터 73,921개
                                        │
          적응형 자차 통로 (학습 없음)
            - 도로 확률 ≥ 0.5 → 화면 아래 가운데(내 차 앞)와 이어진 도로 성분 C* 선택
            - C*의 가운데 선 c(y)를 행마다 다시 계산 → 굽은 길, 주정차 차량으로 치우친 길을 따라감
                                        │
          판정: 보행자 발 위치가 C* 위이고 c(y)에서 근사 거리 2 m 이내 → 경보
                (거리는 보행자 키 1.7 m로 환산한 근사값)
                + 위험 / 주의 / 안전 3단계 공간 위험 등급
```

- 도로 head는 neck의 P3 특징에 붙인 3×3 Conv(64ch, BN, SiLU) + 1×1 Conv다.
- AI-Hub 카메라 라벨에는 도로 클래스가 없어서, 학습용 도로 정답은 SegFormer(Cityscapes)로 만든 의사 라벨을 쓴다.
  추론 때는 SegFormer가 필요 없다.

## 주요 결과

평가 세트는 809장, 보행자 1,348명, 촬영 구간 80개다. 모든 차이는 촬영 구간 단위 bootstrap 95% 구간으로 판단했다.

**경보 기준 비교: 사람의 "속도를 줄여야 하는가" 판단과의 일치도 (κ, 도로 head 지도)**

| 경보 기준 | 평가 세트 경보 비율 | 2차 표본 (연구자, n = 99) | 새 표본 (독립 평가자, n = 50) |
|---|---|---|---|
| 도로 위 전체 | 70.3% | 0.51 | 0.41 |
| 고정 중심선 ± 2 m | 28.8% | 0.48 | 0.41 |
| **적응형 통로 (제안)** | **28.7%** | **0.70** | **0.71** |

- 경보 비율이 같은 고정 중심선과의 κ 차이: 2차 +0.21 [0.01, 0.41], 새 표본 +0.30 [0.04, 0.56].
  경보 영역을 좁힌 효과가 아니라 통로의 위치를 도로에 맞춘 효과다.
- 새 표본은 경보 기준을 고정한 뒤 뽑았고, 이전 표본과 이미지까지 겹치지 않으며, 규칙을 모르는 평가자가 판단했다.
  판정 규칙은 결과를 보기 전에 정했다.

**2단계 방식(YOLOv8s + SegFormer-B2) 대비 (NVIDIA L4, batch 1)**

| 항목 | 2단계 | 제안 |
|---|---|---|
| GFLOPs | 326.9 | 32.9 (0.10배) |
| 전체 처리 시간 (fp32) | 86.6 ms | 20.7 ms |
| mAP50 (seed 3회 평균) | 0.7764 (탐지만) | 0.7705 (−0.59%p, 유의하지 않음) |
| 위험 recall (규칙 정답, seed 3회 평균) | 기준 | −5.3%p |

## 한계

- 사람 평가는 평가자 2명이 서로 다른 표본(100명, 51명)을 판단한 결과다.
- 데이터셋은 AI-Hub 생활도로 한 지역 구간이며, 야간과 블랙박스 영상은 검증하지 않았다.
- 판정 거리 2 m는 도로 폭과 관계없이 고정이고, 거리는 보행자 키 가정에 따른 근사값이다.
- 위치만 쓴다. 자차 속도, 보행자의 이동 방향, 경로(내비게이션) 정보는 쓰지 않는다.
- 도로 정답은 해외 데이터(Cityscapes)로 학습한 SegFormer의 의사 라벨이다.

## 데이터

AI-Hub `058. 생활도로 객체인식 자율주행 데이터`의 전방 카메라(image_F) 5,501장을 쓴다.
촬영 구간(clip) 단위로 학습 3,894장, 검증 798장, 평가 809장으로 나눴다.

**AI-Hub 이용약관상 이미지, 라벨, 이를 학습한 가중치는 재배포할 수 없어서 이 저장소에 넣지 않는다.**

## 코드 구성

| 단계 | 파일 | 내용 |
|---|---|---|
| 데이터 | `aihub/prepare_dataset.py` | AI-Hub 라벨을 YOLO 형식으로 변환, clip 단위 split |
| | `aihub/make_road_masks.py` | SegFormer 도로/보도 마스크(학습용 의사 라벨), 한글 경로용 imread/imwrite |
| 모델 | `aihub/rga.py` | 도로 head 통합 모델(`road_head`)과 비교 변형(RGA, CBAM, 3-task 등) |
| | `aihub/train_rga.py` | 모든 변형을 같은 증강과 설정으로 학습 |
| 판정·평가 | `aihub/eval_risk.py` | 자차 통로 추출과 위험 등급 판정, 규칙 정답 대비 평가 |
| | `aihub/eval_corridor_baselines.py` | 경보 기준 비교 (도로 전체 / 고정 중심선 / 적응형 통로) |
| | `aihub/risk_sensitivity.py` | 임계값 민감도 |
| | `aihub/bench_pipeline.py` | 2단계 방식과의 계산량·속도 비교 |
| 사람 평가 | `aihub/human_label2.py` | 라벨링 도구(Q1 진행 경로 위, Q2 감속 필요), 표본 추출, 일치도 계산 |
| 정성 분석 | `aihub/fig_corridor_cases.py` | 고정 중심선과 적응형 통로의 판정이 갈린 사례 집계와 그림 |
| 영상 | `aihub/video_risk.py` | 영상 프레임 단위 판정, 보행자 추적, 알림 유지 |
| 논문 | `aihub/build_thesis_docx.py`, `aihub/compose_case_figure.py` | 장별 Markdown을 Word로 변환, 사례 그림 조립 |
| 비교 실험 | `aihub/risk_head.py`, `aihub/roi_zoom.py` | 학습형 위험도 head, 도로 기반 관심영역 확대 (채택하지 않음) |
| 기타 분석 | `aihub/analyze_misses.py`, `aihub/eval_failure_modes.py`, `aihub/eval_path_recall.py`, `aihub/eval_obstacle.py`, `aihub/eval_zeroshot.py`, `aihub/compare_risk_definitions.py` | 미탐 원인, 실패 유형, 경로 근처 탐지율, 차량-보행자 관계 분석 등 |

## 실행

주 실험 환경은 Colab이다. `notebooks/colab_baseline_analysis.ipynb`를 셀 순서대로 실행한다.
데이터는 Google Drive의 가공 데이터 백업 zip을 매 세션 `/content`에 풀어 쓰고, 학습 결과와 분석 결과는 Drive에 저장한다.

```bash
pip install -r aihub/requirements.txt

# 도로 head 통합 모델 학습
python aihub/train_rga.py --data <DATA>/dataset.yaml --variant road_head --model yolov8s.pt \
    --imgsz 896 --epochs 50 --seed 0 --project <RUNS> --results-dir <RESULTS>

# 위험 판정 평가: 같은 탐지기에서 도로 출처를 SegFormer(:seg)와 도로 head(:head)로 비교
python aihub/eval_risk.py --data <DATA> --models <RH>@896:seg <RH>@896:head --out <RESULTS>/risk_eval

# 영상 적용 (프레임 단위 판정)
python aihub/video_risk.py --weights <RH> --imgsz 896 --source <영상 또는 이미지 폴더> --out <OUT> --static-only
```

- 학습한 가중치는 `rga` 모듈을 pickle로 참조하므로, 불러올 때 `aihub/`가 `sys.path`에 있어야 한다.
  `python aihub/xxx.py`로 실행하면 자동으로 된다.
- Windows(PC방) 환경은 `aihub/setup_pcbang.ps1`로 매번 재설치한다.

## 기록

- `HANDOFF.md`: 현재 상태 요약, 다음 할 일, 작업 원칙
- `PROGRESS.md`: 실험별 상세 기록 (설정, 수치, 해석, 사전에 정한 판정 규칙)
- `docs/references.md`: 참고문헌 정리

## 관련 작업

- 예비 연구: [leoa4238/Researchai](https://github.com/leoa4238/Researchai). JAAD에서 보행자 자세 특징에 SegFormer 기반
  도로 관계 특징을 더해 횡단 행동 인식 F1을 0.7108에서 0.7545로 높였다.
  본 연구는 "보행자가 무엇을 하려는가"에서 "운전자가 어느 보행자에 반응해야 하는가"로 질문을 바꿨다.
