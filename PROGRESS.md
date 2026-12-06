# 진행 상황

## 2026-12-06 (12/3~12/4 다른 세션 작업 정리)

12/3~12/4에 다른 세션이 PROGRESS.md를 고치지 않고 커밋 9개를 올렸다. 커밋 메시지와 노트북으로 정리한 내용이다.

방향 전환: 6장(RGA 640)과 도로 기반 확대(ROI zoom) 실험 결과, 생활도로 미탐의 주원인은 "보행자가 작게 찍힘"이었다.
그래서 탐지는 해상도(896)와 P2 head로 강화하고, 도로 head는 **위험 판별**에 쓰는 구조로 바꿨다(노트북 7장).
RGA 640의 최종 test 수치는 저장소에 기록되지 않았다. Drive `rapd/results`에서 확인할 것.

| 실험 (896, 50 epoch) | test mAP50 | 보행자 AP50 | GFLOPs | 상태 |
|---|---|---|---|---|
| baseline_yolov8s_e50_s0 (640, 참고) | 0.738 | 0.807 | 28.7 | 완료 |
| baseline_yolov8s_i896 | 0.782 | 0.863 | 56 | 완료 |
| road_head_yolov8s-p2_i896 (P2 + 도로 head) | 0.770 | 0.851 | 76 | 완료. 기준선보다 낮고 무거움 |
| baseline_yolov8s-p2_i896 | ? | ? | | 기록 없음 |
| road_head_yolov8s_i896 (도로 head, P2 없음) | ? | ? | | **최종 후보**. 결과 미기록 |

새로 추가된 코드:
- `roi_zoom.py`: 도로 마스크 먼 끝을 확대해 한 번 더 추론하고 NMS로 합친다.
- `eval_failure_modes.py`: 실패 유형별(경로 근처 거리, 차량 가림, 도로 경계, 보도) 보행자 recall을 계산한다. 같은 오탐 수 기준과 bootstrap CI를 쓴다. 노트북 7-3.
- `eval_risk.py`: 주행가능영역에서 자차 통로를 뽑아 위험/주의/안전 등급을 매기고 경보 recall/precision/AP50을 계산한다.
  비교 방식은 `:seg`, `:head`, `:learned`, `:joint`, `:yolop`(YOLOP 주행가능영역). 노트북 7-4b.
- `risk_head.py`: 탐지기를 고정하고 학습형 위험도 head를 단다. 입력은 외형, 발 주변 도로 문맥, 통로 기하이며 4종 ablation을 한다. 노트북 7-4a.
- `rga.py` `road_risk` 변형 + `train_rga.py --init`: 탐지, 도로, 위험도를 함께 학습한다(15 epoch 미세조정). 제안 최종 모델 후보. 노트북 7-4c.
- `video_risk.py`: 블랙박스 영상을 추적하고 looming TTC와 통로 진입 시간으로 경보를 낸다. 노트북 7-5. 본인 영상만 사용한다.
- `docs/references.md`: 장별 참고문헌. 교수님 추천 골목길 논문(이가은, 2023)을 포함한다.

다음:
1. Colab 7-0 셀로 896 실험 4개의 epoch를 확인한다. 7-1로 남은 학습을 이어 돌리고, 7-2 결과 표를 확인한다.
2. road_head_yolov8s_i896가 baseline_yolov8s_i896보다 보행자 AP와 7-3 실패 유형 recall에서 나은지 본다. 이게 핵심 판정이다.
3. 그 뒤 7-4a(위험도 head 4종) → 7-4c(통합 학습) → 7-4b(위험 등급 평가)를 돌린다.
4. 결과 숫자는 이 파일에 기록한다. 다른 세션도 기록을 남길 것.

## 2026-12-01 (Colab, 6번 본 실험 진행 상황)

| 실행 (Drive `rapd/runs`) | 상태 | test 결과 |
|---|---|---|
| `baseline_yolov8s_e50_s0` (train_rga.py baseline) | 50/50 완료 | mAP50 0.738, mAP50-95 0.516, 보행자 0.807, 11.1M / 28.7 GFLOPs |
| `rga_yolov8s_e50_s0` | **35/50에서 중단** (런타임 만료), `last.pt` 있음, road_loss 평균 0.062 (도로 head 학습됨) | 아직 없음 |
| `yolov8s_e50_s0` | 4번 셀이 실수로 1 epoch만 돈 흔적. 무시 | - |

- val mAP50 35 epoch 시점: baseline 0.7499, rga 0.7462 (전체 클래스라 핵심 지표 아님).
- `rapd_runs/`는 10월 1차 RGA(road_yolo.py, session_v1 split) 결과: rga 보행자 0.773 vs baseline 0.777, 효과 없음. split이 달라 2차와 숫자 비교 금지.
- 노트북 수정: Drive 미연결 시 중단, 6번 앞 진행 상황 셀, 스크립트 셀마다 저장소로 `%cd`.
- 다음: 새 런타임(GPU)에서 1~3번 셀 → 데이터 개수 확인 → 6번 `VARIANTS = ["rga"]` 이어서 학습(36→50, 약 1시간)
  → 결과 표 + 6-2 `eval_path_recall.py` (5-10% 크기 path zone recall이 핵심). 데이터 풀기 중 중단하면 반쯤 풀린 데이터가 남으니 주의.

## 2026-11-30 (실데이터 분석, 사용자 PC GTX 1650 SUPER)

데이터: Validation K 5,501장 (test 809장, 보행자 1,348명). 결과 파일은 사용자 PC `D:
onmoon\work
esults\`.

1. 일반 모델 vs 생활도로 학습 (test, AP50): 보행자 YOLOv8s-COCO 0.662 / YOLO11s-COCO 0.686 / 베이스라인 0.785.
   공통 4클래스 평균 0.544 / 0.561 / 0.741. → 일반 모델은 생활도로에서 약하다는 근거.
2. 베이스라인 미탐 21.6%. bbox 높이 <5% 미탐률 76.5%, 5-10% 27.9%(전체 미탐의 52%), 10% 이상 8~10%.
   비 38.5% vs 맑음 19.2%, 퇴근 시간대 38.0%. 야간·안개 test 보행자는 각 15명뿐 → 전체 데이터 필요.
3. 위험 정의: on_road 67.9%로 구분력 없음(B10 보도 통행 시나리오에서도 89.8%, 단 59명).
   path_or_edge(경로+근거리) 11.7%, 횡단/차도 시나리오 17.0% vs 그 외 7.2%.
   그러나 path_or_edge 보행자는 베이스라인이 이미 95.7% 탐지(115명 중 5명 미탐) → 개선 여지 없음.
4. **방향 조정**: 미탐은 원거리 보행자에 몰려 있으므로 "주행 경로 근처 원거리 보행자 조기 탐지"를 핵심 평가로 한다.
   사다리꼴 경로는 원근 때문에 원거리 보행자를 거의 포함 못 함(<10% 크기 18명뿐) → 보행자 키(1.7m)로
   차량 중심선과의 가로 거리를 미터로 환산해 ±2m 이내를 path zone으로 정의 (`eval_path_recall.py`).
   베이스라인 path zone(451명) recall: 전체 0.869, <5% 0.333(18명), 5-10% 0.827(191명), 10-20% 0.963, >=20% 0.915.
   → 제안 모델 개선 목표는 5-10% 구간. <5% 구간은 표본이 작아 전체 데이터에서 다시 본다.
5. 로컬 학습 속도: GTX 1650 SUPER에서 epoch당 약 22분(변형 1개 약 18시간). 본 실험은 Colab/4060 Ti 권장.
   rga.py의 `_FormatRGB`가 Windows 데이터 로더 작업 프로세스에서 무한 재귀 → 수정 (합성 테스트가 workers=0이라 놓쳤음).

## 2026-11-30

- 제안 모델 구현: `aihub/rga.py`, `aihub/train_rga.py`, 노트북 6번 섹션.
  - 학습 때 도로 마스크를 이미지 4번째 채널로 읽어서 mosaic·회전·뒤집기가 마스크에 똑같이 적용되게 함.
    색 증강은 이미지 3채널에만 적용. 합성 데이터에서 증강 후 마스크-이미지 일치율 99.8%.
  - 변형 6종을 같은 학습 코드로: baseline / road_input / road_head / cbam / rga / rga_boundary.
  - RGA: CBAM과 같은 구조에서 공간 attention 입력에 도로 head의 예측 도로 확률(detach)을 추가.
    잔차형 F' = F * (1 + gamma * (Mc*Ms - 1)), gamma=0 시작 → 학습 시작 시 기준선과 같음.
    도로 head는 P3에서 도로 logits 예측, 보조 BCE 손실(가중치 --road-loss-weight, 기본 1.0).
  - 추론은 RGB만 사용 (road_input만 예외). 기존 분석 스크립트(analyze_misses 등)에 rga 가중치를 그대로 쓸 수 있다.
  - yolov8n 기준 추가 비용: rga +0.05M 파라미터, +0.5 GFLOPs(640) (3.01M/8.2 → 3.06M/8.7).
  - CPU에서 합성 데이터로 6종 모두 학습→test 평가→json 저장, 이어서 학습(끊긴 경우/끝난 경우) 확인. 실데이터 성능은 아직 없음.
- 다음: Colab에서 FRACTION 0.1, 5 epoch로 점검 → 본 실험 (baseline, rga 먼저). 위험 보행자 정의 확정 후 위험 보행자 recall 평가 추가.
- 주의: 도로 head 정답은 SegFormer 의사 라벨이라 벽돌 보행로를 도로로 학습한다. 논문 한계에 명시하거나 LiDAR 투영으로 보강.

## 2026-10-25

- 교수님 주제 승인 (생활도로 환경 보행자).
- 실험 환경을 Colab으로 전환. `notebooks/colab_baseline_analysis.ipynb` 추가, `train_baseline.py`에 `--project`, `--results-dir` 추가
  (결과를 Drive에 저장, 끝난 학습에 `--resume`을 다시 걸면 test 평가만 수행).
- 다음 할 일 3~5번용 스크립트 추가 (실데이터 실행은 Colab에서 할 것):
  - `eval_zeroshot.py`: COCO 사전학습 YOLO(학습 없음) vs 베이스라인 (다음 할 일 5)
  - `analyze_misses.py`: 놓친 보행자 분석 (다음 할 일 3, 4)
  - `compare_risk_definitions.py`: 위험 보행자 정의 후보 on_road / ego_path / ego_path_near / path_or_edge 비교 (다음 할 일 2).
    주행 경로 사다리꼴(소실선 0.45, 하단 반폭 0.30)은 가정값이므로 예시 이미지로 확인 후 조정.
  - AP 계산은 합성 데이터에서 pycocotools COCOeval AP50과 소수점 일치 확인.

## 2026-10-10 (PC방, RTX 4060 Ti 8GB)

### 한 일

1. AI-Hub 058 생활도로 전방(F) 라벨 분석: 이미지 90,035장, 보행자 포함 60,659장, 보행자 약 17.5만 명.
2. 파이프라인 작성 및 실데이터 검증 (`aihub/`).
   - 라벨 1만 장 처리 7초, clip 1,106개 기준 split, train/test clip 겹침 0.
   - Windows 한글 경로에서 cv2.imread/imwrite가 실패하는 문제 수정.
   - 보행자 발 픽셀을 SegFormer가 person으로 칠해 도로 판정이 틀리는 문제 수정 (발 주변 바닥 창으로 판정).
3. Validation K 이미지만 사용(5,501장: train 3,894 / val 798 / test 809)해 YOLOv8s 베이스라인 학습.
   - 50 epoch 완료. test mAP50 0.734, mAP50-95 0.524, 보행자 mAP50 0.789 (`outputs/aihub/results/yolov8s_e50_s0.json`).
   - 가중치와 예시 그림은 Drive의 `rapd_weights_20261010.zip`.

### 발견

| 보행자 위치(K, 10,340명) | 비율 |
|---|---:|
| 도로 위 | 68% |
| 보도 위 | 18% |
| 기타(차량 탑승자, 건물 앞 등) | 14% |

- 생활도로는 연석이 없어 보행자 대부분이 차도 위에 있다 → 도로/보도 이분법으로는 위험 보행자를 정의할 수 없다.
- Cityscapes로 학습한 SegFormer는 **흰 선으로만 구분된 벽돌 보행로를 차도로 판정**한다.
  → 해외 데이터 기반 분할 모델은 한국 생활도로 보행 공간을 구분하지 못한다는 연구 필요성 근거.
- AI-Hub LiDAR 라벨에는 Road/Sidewalk 클래스가 있으므로, 카메라로 투영해 한국 도로용 도로·보도 분할 정답을 만들 수 있다 (검토 필요).

### 베이스라인 분석 (confusion matrix)

- 보행자의 21%를 놓침(background) → 제안 모델의 개선 목표. 멀리 있거나 가려진 작은 보행자로 추정, 확인 필요.
- 이륜차/PM은 25~28% 놓침 → 데이터 부족. 전체 데이터에서 재확인.
- 오탐의 62%가 승용차 → 라벨이 없는 먼 주차 차량 가능성, 라벨링 기준 확인.
- test(0.734)와 val(0.744)이 비슷하고 30 epoch 이후 수렴 → 누수/과적합 없음.
- 선배 논문 수치와는 데이터·클래스·평가 방식이 달라 직접 비교 불가.

## 결정 사항 (2026-10-10 논의)

### 문제 제기 (3단계)

1. 사회적 문제: 생활도로는 보도·차도 미분리로 보행자 사고 위험이 높다.
   → TAAS(도로교통공단) 도로 폭/유형별 보행자 사고 통계를 직접 찾아 출처와 함께 인용. AI-Hub 데이터 구축 목적 문구 인용.
2. 기술의 한계: 보행자 **존재** 탐지만으로는 위험 보행자를 구분할 수 없다 (보행자 68%가 차도 위).
   해외 데이터 기반 분할 모델은 벽돌 보행로를 차도로 오인.
3. 연구 공백: YOLOP, HybridNets는 도로 영역을 별도 출력만 하고 탐지에 활용하지 않는다.

주의: "생활도로에서 보행자 탐지 자체가 어렵다"는 아직 근거 없음. 주장하려면 아래 실험 필요.

### 생활도로 정의

법적 정의가 명확하지 않으므로 "AI-Hub 058 데이터의 도로 유형 분류(R01~R06)를 따른다"고 정의.
보차도로(R03)가 41.5%로 가장 많음. 경찰청 생활도로구역, 안전속도 5030 자료로 보강(직접 확인).

### 모델 기여 (추천 구성)

| 모델 | 구성 |
|---|---|
| Baseline | YOLOv8s (완료) |
| + Road input | 도로 마스크를 입력 채널로 추가 |
| + RGA | Road-Guided Attention (핵심 제안 모듈) |
| + RGA + Boundary | 도로 경계·진입 구간 강조 prior (distance transform) — 생활도로 차별점 |
| Full | + 위험도 head (보행자별 위험 여부 출력) |

- CBAM vs RGA를 같은 조건에서 직접 비교 (선배 논문에 없는 실험).
- 위험도 head 입력에 **관절(pose)** 추가 검토: 몸 방향, 발목 위치, 고개 방향.
  JAAD 선행 연구(bbox 0.656 → pose 0.711 → pose+road 0.755)를 근거로 확장.
  탐지 단계에는 관절을 넣지 않는다(작은 보행자는 관절도 불안정). 일정이 밀리면 ablation 하나로 축소.
  AI-Hub 서브라벨 keypoint 1만 장(COCO 17점) + 나머지는 YOLOv8-pose로 자동 추출.
- 평가 지표: 보행자 mAP50, **위험 보행자 recall(핵심)**, 위험 판정 precision(오경보), 조건별(야간/우천/R03), GFLOPs/FPS.

### 확장 (여유 있을 때)

- GPS 위험 지점 지도: Other.zip(69MB)에 GPS가 있는지 확인. 실시간 전송(V2X)은 향후 연구.
- 블랙박스 외부 검증: 사용자가 생활도로 블랙박스 영상 촬영 → 200~300 프레임 라벨링(CVAT/Label Studio)
  → 베이스라인/제안 모델 일반화 성능 + 시연 영상. 얼굴·번호판 모자이크, 원본 비공개, IRB 필요 여부 교수님께 확인.
- 영상 기반 추적·이동 방향(접근 속도)은 향후 연구 (JAAD approach_rate와 연결).

### 일정 (약 3개월, 2026-10 ~ 2027-01)

| 기간 | 내용 |
|---|---|
| 1~2주 | 위험 보행자 정의 확정, 전체 데이터 구축, 베이스라인 확정, 교수님 보고 |
| 3~5주 | RGA + 경계 prior + 위험도 head 구현 |
| 6~8주 | 비교 실험, 블랙박스 외부 검증 |
| 9~12주 | 논문 작성 (선배 논문 형식, 5장) |

## 다음 할 일 (우선순위 순)

1. **교수님 보고**: `docs/advisor_brief.md` + Drive `rapd_weights_20261010.zip`의 `figures/zone_2.jpg`(벽돌 보행로 오인식).
   여쭐 것: 주제 적절성, 위험 보행자 정의 기준, GPU 서버, 블랙박스 촬영 IRB.
2. **위험 보행자 정의 확정**: 주행 경로(이미지 하단 중앙)까지 거리 vs 도로 가장자리 기준. 여러 정의를 숫자와 이미지로 비교.
3. **베이스라인이 놓친 보행자 분석**: 도로 위/보도/거리(bbox 크기)별로 놓친 비율.
4. **도로 유형별 보행자 위치 분포**: 특히 보차도로(R03)만 따로 → 문제 제기 근거 강화.
5. **일반 도로 모델 적용 실험**: COCO 사전학습 YOLO를 학습 없이 생활도로 test에 적용 → 성능이 떨어지면
   "일반 도로 모델은 생활도로에서 약하다" 근거 추가. 평가만이라 10분.
6. V 이미지(VS_calib_V_가시광이미지_image_F.zip, 10GB) 추가 후 데이터셋 재생성.
7. RGA 구현 시작.
8. (선택) Other.zip의 GPS·정합 파일 확인, LiDAR Road/Sidewalk 투영 가능성 검토.

## 준비된 환경(Python/PyTorch 있는 PC나 서버)에서 시작하는 법

```bash
git clone https://github.com/leoa4238/road-aware-pedestrian-detection.git && cd road-aware-pedestrian-detection
pip install -r aihub/requirements.txt        # PyTorch는 CUDA 버전에 맞게 별도 설치
# Drive의 rapd_backup_YYYYMMDD.zip을 원하는 곳에 풀기 -> <DATA>/aihub_f
python aihub/train_baseline.py --data <DATA>/aihub_f/dataset.yaml --model yolov8s.pt --epochs 50
```

dataset.yaml 경로는 학습 시작 때 자동으로 실제 위치로 고쳐진다.

## PC방에서 다시 시작하는 법

1. 환경 설치 (15~20분): `aihub/setup_pcbang.ps1` 실행.
2. Google Drive의 `rapd_backup_YYYYMMDD.zip`을 받아 `C:\work\data\`에 압축 해제 → `C:\work\data\aihub_f`.
   - 이미지, YOLO 라벨, 도로 마스크, `objects_road.csv`, 학습 가중치 포함.
   - `dataset.yaml`이 `C:/work/data/aihub_f` 경로를 가리키므로 같은 위치에 풀 것.
3. AI-Hub 원본 zip은 데이터셋을 새로 만들 때만 필요.
4. 끝낼 때: 결과 push → 백업 zip을 Drive에 업로드 → `cmdkey /list`로 GitHub 자격 증명 삭제, 브라우저 로그아웃.
