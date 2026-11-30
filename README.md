# Road-Aware Pedestrian Detection

생활도로 환경에서 주행가능영역(도로) 정보를 활용해 도로 위·도로 경계의 위험 보행자를 더 잘 탐지하는 모델 연구.

## 연구 질문

일반 객체 탐지 모델은 보도 위 보행자와 차도에 진입한 보행자를 같은 클래스로 취급한다.
자율주행 차량에 실제로 위험한 것은 도로 위·도로 경계의 보행자이므로, 도로 영역 정보를 탐지 특징에 직접 반영하면
위험 보행자 탐지 성능이 향상되는가?

## 데이터

AI-Hub `058. 생활도로 객체인식 자율주행 데이터` 전방 카메라(image_F)

| split(AI-Hub) | 이미지 | 보행자 포함 이미지 | 보행자 수 |
|---|---:|---:|---:|
| Training | 80,001 | 53,923 | 155,492 |
| Validation | 10,034 | 6,736 | 19,506 |

- 이미지 라벨에 Road 클래스가 없으므로 SegFormer(Cityscapes)로 도로/보도 마스크를 생성한다.
- 데이터는 AI-Hub 이용약관상 재배포 불가이므로 이 저장소에 포함하지 않는다.

## 파이프라인

```text
aihub/prepare_dataset.py   AI-Hub COCO 라벨 -> YOLO 형식, clip 단위 split, 보행자 발 위치 기록
aihub/make_road_masks.py   SegFormer 도로/보도 마스크, 보행자별 도로 위 여부와 도로까지 거리
aihub/train_baseline.py    YOLO 베이스라인 학습, test split 클래스별 mAP 저장 (--project로 저장 위치 지정)
aihub/rga.py               제안 모델: Road-Guided Attention + 비교 변형 6종, 도로 마스크 4채널 데이터 로더
aihub/train_rga.py         변형별 학습(같은 증강·설정) + test mAP, 파라미터 수, GFLOPs 저장
aihub/eval_zeroshot.py     COCO 사전학습 모델 vs 생활도로 학습 모델, 같은 코드로 클래스별 AP50 비교
aihub/analyze_misses.py    놓친 보행자를 크기·발 위치·시간대·날씨·도로 유형·시나리오별로 분석
aihub/compare_risk_definitions.py  위험 보행자 정의 후보 비교 (비율, 시나리오별 구분력, 예시 이미지)
aihub/eval_path_recall.py  주행 경로 근처(차량 중심선 ±2m) 보행자의 거리별 탐지율, 모델 간 차이의 bootstrap 신뢰구간
aihub/eval_common.py       평가 공용 함수 (IoU 매칭, AP50; pycocotools와 수치 일치 확인)
aihub/setup_pcbang.ps1     초기화되는 PC에서 Python/CUDA 환경 재설치
notebooks/colab_baseline_analysis.ipynb  Colab: Drive 백업으로 학습·분석, 결과는 Drive에 저장
```

실행 순서:

```powershell
$py = "C:\work\venv\Scripts\python.exe"
$root = "<AI-Hub 다운로드 경로>\3.개방데이터\1.데이터\Validation"
& $py aihub\prepare_dataset.py --label-root "$root\02.라벨링데이터" --image-root "$root\01.원천데이터" --out C:\work\data\aihub_f
& $py aihub\make_road_masks.py --data C:\work\data\aihub_f
& $py aihub\train_baseline.py --data C:\work\data\aihub_f\dataset.yaml --model yolov8s.pt --epochs 50
```

## 관련 작업

- 예비 실험: [leoa4238/Researchai](https://github.com/leoa4238/Researchai) — JAAD에서 pose feature에 SegFormer 기반
  road relation feature를 결합했을 때 crossing 인식 F1이 0.7108 → 0.7545로 향상됨을 확인.
