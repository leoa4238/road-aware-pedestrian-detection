# CLAUDE.md

석사 졸업 논문 연구 저장소. 새 세션은 **`HANDOFF.md`(현재 상태 요약, 다음 할 일, 작업 원칙)**를 먼저 읽고,
자세한 실험 기록은 `PROGRESS.md`에서 찾는다.

## 연구

- 주제(가제): 생활도로 환경에서 주행가능영역 정보를 활용한 위험 보행자 탐지 모델
- 학위 요건: **새 모델 구조 제안** 필요. 현재 제안(12-08): YOLO + 도로 head 통합 네트워크 + 자차 통로 위험 규칙
  (초기 계획이던 Road-Guided Attention은 비교 변형으로 남아 있다).
- 연구실 선행 논문: 신상민(한양대 공학대학원, 2025.2) "도로 주행 환경에서의 객체 탐지 성능 향상을 위한 하이브리드 모델"
  (YOLOv5 + DETR + ASAM, AI-Hub 도로주행영상). 같은 형식(5장, 단계별 비교)을 따른다.
  그 논문의 약점(베이스라인 크기 불공정, 단독 ablation 없음, 수치 불일치)은 반복하지 않는다.
- 예비 실험: github.com/leoa4238/Researchai (JAAD, pose + SegFormer road relation, F1 0.7108 → 0.7545).
- 일정: 2026-10 기준 약 3개월. 실험 2개월 + 작성 1개월. LiDAR 기반 도로/보도 분할은 여유 있을 때만.

## 데이터

- AI-Hub 058 생활도로 객체인식 자율주행 데이터, 전방 카메라(image_F)만 사용.
- 카메라 라벨에 Road 클래스 없음 → SegFormer(Cityscapes)로 도로/보도 마스크 생성.
- 이용약관상 재배포 불가: 이미지, 라벨, 이를 학습한 가중치는 커밋하지 않는다(.gitignore 처리됨).
- 가공 데이터 백업은 사용자 Google Drive의 `rapd_backup_YYYYMMDD.zip` (풀면 `aihub_f/`).

## 실행 환경

세 가지 환경을 모두 지원해야 한다. 2026-10-25부터 주 실험 환경은 Colab.

0. Colab: `notebooks/colab_baseline_analysis.ipynb`. 데이터는 Drive 백업 zip을 매 세션 `/content`에 풀어 쓰고,
   학습 결과·분석 결과는 `--project`/`--out`으로 Drive에 저장한다(세션 종료 시 /content는 지워진다).

1. PC방 (Windows, 재부팅 시 C: 초기화, GPU RTX 4060 Ti 8GB): `aihub/setup_pcbang.ps1`로 매번 재설치.
   Python 미설치, winget/git 없음. 작업 위치 `C:\work`. 끝낼 때 GitHub 자격 증명 삭제를 꼭 안내.
2. 준비된 환경 (Python/PyTorch가 있는 PC나 서버): `pip install -r aihub/requirements.txt` 후 동일 스크립트 사용.

경로는 하드코딩하지 않고 인자로 받는다. `train_baseline.py`는 dataset.yaml의 path를 실제 위치로 자동 수정한다.

## 주의

- 제안 모델 코드는 `aihub/rga.py`. 학습한 가중치는 `rga` 모듈을 pickle로 참조하므로 불러올 때 `aihub/`가 sys.path에 있어야 한다
  (`python aihub/xxx.py`로 실행하면 자동). 비교 실험은 모두 `train_rga.py`로 돌려 증강·설정을 똑같이 맞춘다.

- Windows 한글 경로: cv2.imread/imwrite 대신 `make_road_masks.imread/imwrite`(imdecode/imencode) 사용.
- SegFormer는 보행자 발 픽셀을 person으로 칠한다 → 도로 판정은 발 주변 바닥 창으로 한다.
- split은 clip(촬영 구간) 단위. 프레임 단위로 섞으면 성능이 부풀려진다.
- 사용자는 한국어로 소통한다.
