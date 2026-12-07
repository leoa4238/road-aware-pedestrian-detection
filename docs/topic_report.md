# 논문 주제 보고서 및 참고 논문 목록

| 학번 | (작성) | 성명 | (작성) | 기수 | (작성) |
|---|---|---|---|---|---|
| 논문 제목 | 생활도로 환경에서 주행가능영역 정보를 활용한 위험 보행자 탐지 모델 | | | 작성일 | 2026-12-07 |

## 1. 논문 주제

"생활도로 환경에서 주행가능영역 정보를 활용한 위험 보행자 탐지 모델"

- **해결하려는 문제**: 폭 9m 미만, 보도와 차도가 나뉘지 않은 생활도로에서는 보행자가 차도 위에 있는 경우가 많다(사용 데이터에서 보행자의 68%).
  그래서 "차도 위 보행자 = 위험"이라는 기존 기준으로는 위험 보행자를 가려낼 수 없다.
  또 일반 도로로 학습한 탐지 모델은 생활도로의 멀리 있는 보행자, 차량에 가려진 보행자, 도로 가장자리 보행자를 많이 놓친다.
- **연구 목적**: 영상 하나로 보행자 탐지, 주행가능영역 분할, 위험 등급(위험/주의/안전) 판정을 함께 하는 단일 네트워크를 제안한다.
  주행가능영역에서 자차가 지나갈 통로를 추출하고, 보행자와 통로의 상대 위치와 보행자 특징을 결합해 위험 등급을 추론한다.
- **사용할 자료**: AI-Hub 「생활도로 객체인식 자율주행 데이터」의 전방 카메라 영상(학습 3,893장, 검증 798장, 시험 809장, 시험 보행자 1,348명).
  촬영 구간(clip) 단위로 분할했다. 데이터에 도로 라벨이 없어서 SegFormer로 도로 마스크를 만들어 학습 정답으로 쓴다.
- **연구 방법**: YOLOv8 기반 탐지기에 주행가능영역 head와 위험도 head를 추가하고, 세 작업을 함께 학습한다.
  비교 대상은 기준 탐지기(640/896 해상도), 작은 객체 head(P2), 도로 attention(RGA, CBAM), 별도 분할 모델(SegFormer)을 쓰는 2단계 방식, 기존 다중작업 모델(YOLOP)이다.
  구성 요소별 ablation도 함께 수행한다.
- **결과를 확인할 기준**:
  1. 탐지: 보행자 AP50, 생활도로 실패 유형별 보행자 recall(주행 경로 근처 거리별, 차량 가림, 도로 경계, 보도)
  2. 위험 판정: 위험/주의 경보의 recall·precision·AP50, 등급 판정 정확도, 주행가능영역 IoU
  3. 효율: 연산량(GFLOPs)과 처리 속도

  모든 비교는 이미지 단위 paired bootstrap 95% 신뢰구간으로 유의성을 확인한다.

## 2. 참고 논문 목록

1. **YOLOP: You Only Look Once for Panoptic Driving Perception**
   - 저자: D. Wu, M. Liao, W. Zhang, X. Wang 외
   - 출처 및 연도: arXiv:2108.11250, 2021
   - Keywords: multi-task learning, drivable area segmentation, object detection, autonomous driving

2. **Are All Objects Equal? Deep Spatio-Temporal Importance Prediction in Driving Videos**
   - 저자: E. Ohn-Bar, M. M. Trivedi
   - 출처 및 연도: Pattern Recognition, vol. 64, pp. 425–436, 2017
   - Keywords: object importance, risk assessment, driving video, deep learning

3. **딥러닝 기반 불법 주정차 탐지 결과에 따른 골목길 소방차 진입 가능성 예측**
   - 저자: 이가은
   - 출처 및 연도: 한양대학교 공학대학원 석사학위논문, 2023
   - Keywords: 골목길, 도로 영역 탐지, YOLOv5, 투시 변환, 통행 가능 폭

(추가로 넣을 수 있는 문헌)

4. **Illuminating Pedestrians via Simultaneous Detection & Segmentation**
   - 저자: G. Brazil, X. Yin, X. Liu
   - 출처 및 연도: ICCV, 2017
   - Keywords: pedestrian detection, semantic segmentation, multi-task learning

5. **SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers**
   - 저자: E. Xie, W. Wang, Z. Yu, A. Anandkumar, J. M. Alvarez, P. Luo
   - 출처 및 연도: NeurIPS, 2021
   - Keywords: semantic segmentation, transformer, road segmentation
