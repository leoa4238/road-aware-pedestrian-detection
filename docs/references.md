# 참고문헌 정리

논문 「생활도로 환경에서 주행가능영역 정보를 활용한 위험 보행자 탐지 모델」에 인용할 문헌.
논문의 장과 주장별로 묶고, 각 문헌을 **무엇의 근거로 쓰는지**를 함께 적는다.

서지 상태:
- ✅ 검색으로 저자·제목·학회/저널·연도를 확인함 (쪽수가 있으면 쪽수까지)
- ⚠ 일부 정보(저자, 권호, 쪽수)를 확인해야 함. 최종본 전에 원문 또는 DBLP/Google Scholar로 확인할 것
- 수치를 인용하는 문헌은 **원문 표·본문에서 수치를 다시 확인**한 뒤 쓴다 (지금은 초록·요약 기준)

마지막 정리: 2026-12-04

---

## 1장. 서론: 생활도로 보행자 안전의 필요성

| # | 문헌 | 인용 목적 | 상태 |
|---|---|---|---|
| 1 | 한국교통연구원(KOTI), 「보행자 최우선 교통환경 조성방안: 생활밀착형 도로를 중심으로」 | 폭 9m 미만 도로 사망사고 비율 54.0% (2019). 보차 미분리 74.9%는 조사 기간·도로 분류가 초안 설명과 달라 쓰지 않는다 (12-10) | ⚠ 발행연도·보고서 번호, 54.0% 표 번호·쪽수 확인 |
| 2 | 국토연구원, KRIHS Policy Brief No.463, 2014 | 9m 미만 도로 사망자 비율 57.4% (2012) | ⚠ 제목·저자 확인 |
| 3 | 국가통계포털 e-나라지표 「교통사고 현황」(idx_cd=1614); 도로교통공단 TAAS 「보행자 교통사고」 통계 | 2025년 교통사고 사망자 2,549명 중 보행자 926명(36.3%). 2024년은 36.5% | ✅ 원문 확인(12-10). 참고문헌에 조회 날짜 기재 |
| 4 | B. Rosén, U. Sander, "Pedestrian fatality risk as a function of car impact speed," *Accident Analysis & Prevention*, vol. 41, no. 3, pp. 536–542, 2009. | 충돌 속도 50km/h는 30km/h보다 사망 위험 5배 이상 → 조기 탐지·감속의 필요성 | ⚠ 쪽수 확인 |
| 5 | AI-Hub, 「058. 생활도로 객체인식 자율주행 데이터」, 한국지능정보사회진흥원(NIA) | 사용 데이터셋. **이용약관상 출처 표기 의무**. 도로유형별 분포: 가시광 이미지 40만 장 중 보차도로(R03) 165,980장(41.50%), 이미지 수 기준 (dataSetSn=71784) | R03 비율 ✅ 원문 확인(12-10). ⚠ 공개 연도, 구축 기관 확인 |

## 2장. 관련 연구

### 2.1 원거리·소형 보행자 탐지의 어려움

| # | 문헌 | 인용 목적 | 상태 |
|---|---|---|---|
| 6 | P. Dollár, C. Wojek, B. Schiele, P. Perona, "Pedestrian Detection: An Evaluation of the State of the Art," *IEEE TPAMI*, vol. 34, no. 4, pp. 743–761, 2012. | 원거리(저해상도) 보행자에서 탐지 성능이 크게 떨어짐 | ✅ (쪽수 ⚠) |
| 7 | "Too Far to See? Not Really! — Pedestrian Detection with Scale-aware Localization Policy," arXiv:1709.00235, 2017. | 원거리 보행자를 별도 문제로 다룬 연구 | ⚠ 저자·게재처 확인 |
| 8 | T.-Y. Lin, P. Dollár, R. Girshick, K. He, B. Hariharan, S. Belongie, "Feature Pyramid Networks for Object Detection," *CVPR*, 2017. | 다중 스케일 특징 피라미드. **P2(1/4 스케일) 검출 분기 도입의 근거** | ✅ |

### 2.2 장면 맥락·분할 정보를 이용한 탐지 (도로 정보로 탐지를 강화하려는 접근)

| # | 문헌 | 인용 목적 | 상태 |
|---|---|---|---|
| 9 | A. Torralba, "Contextual Priming for Object Detection," *IJCV*, vol. 53, no. 2, 2003. | 장면 맥락이 탐지를 돕는다는 고전 근거 | ✅ (쪽수 ⚠) |
| 10 | A. Shrivastava, A. Gupta, "Contextual Priming and Feedback for Faster R-CNN," *ECCV*, 2016. | 분할 결과로 탐지기를 priming | ✅ |
| 11 | G. Brazil, X. Yin, X. Liu, "Illuminating Pedestrians via Simultaneous Detection & Segmentation," *ICCV*, 2017. (SDS-RCNN) | 분할 branch 공동 학습으로 보행자 탐지 향상 (Caltech 오류 23% 감소, 원문 확인) | ✅ |
| 12 | "SSA-CNN: Semantic Self-Attention CNN for Pedestrian Detection," arXiv:1902.09080, 2019. | 분할을 attention으로 사용 (본 연구 RGA 실험과 가장 가까운 구조) | ⚠ 저자 확인 |
| 13 | S. Woo, J. Park, J.-Y. Lee, I. S. Kweon, "CBAM: Convolutional Block Attention Module," *ECCV*, 2018. | RGA 실험의 attention 비교 대상 | ✅ |

→ 본 연구의 결론: 도로 정보를 attention(RGA)이나 관심영역 확대로 탐지에 쓰는 방식은 **같은 연산량의 해상도 증가보다 효과가 없었다** (부정적 결과로 보고).

### 2.3 주행가능영역과 객체 탐지를 함께 하는 다중작업 모델

| # | 문헌 | 인용 목적 | 상태 |
|---|---|---|---|
| 14 | D. Wu, M. Liao, W. Zhang, X. Wang 외, "YOLOP: You Only Look Once for Panoptic Driving Perception," arXiv:2108.11250, 2021. | 탐지·주행가능영역·차선을 한 네트워크로. **세 출력이 서로 연결되지 않음** → 본 연구는 주행가능영역을 위험 판단에 연결 | ✅ (저널판 *Machine Intelligence Research* 2022 게재 여부·권호 ⚠) |
| 15 | C. Han 외, "YOLOPv2: Better, Faster, Stronger for Panoptic Driving Perception," arXiv:2208.11434, 2022. | YOLOP 후속 | ✅ |
| 16 | J. Wang, Q. M. J. Wu, N. Zhang, "You Only Look at Once for Real-time and Generic Multi-Task (A-YOLOM)," arXiv:2310.01641, 2023 (v4 2024). | YOLOv8 기반 탐지·주행가능영역·차선 다중작업 | ✅ 저자 확인(12-08), 게재지 ⚠ |
| 17 | F. Yu 외, "BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning," *CVPR*, 2020. | 주행가능영역(직접/대체 주행 가능) 정의 | ✅ |
| 18 | E. Xie 외, "SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers," *NeurIPS*, 2021. | 도로 마스크(학습용 도로 정답, 위험 등급 정답) 생성에 사용 | ✅ |

### 2.4 위험·중요 객체 추정

| # | 문헌 | 인용 목적 | 상태 |
|---|---|---|---|
| 19 | E. Ohn-Bar, M. M. Trivedi, "Are All Objects Equal? Deep Spatio-Temporal Importance Prediction in Driving Videos," *Pattern Recognition*, vol. 64, pp. 425–436, 2017. | 운전에 중요한 객체는 따로 있다는 문제 정의 | ✅ |
| 20 | M. Gao, A. Tawari, S. Martin, "Goal-oriented Object Importance Estimation in On-road Driving Videos," *ICRA*, 2019. | 계획 경로(goal)를 이용한 중요도 추정. **경로를 차량 정보로 받음** → 본 연구는 영상의 주행가능영역에서 통로를 직접 추출 | ✅ |
| 21 | S. Malla, C. Choi, I. Dwivedi, J. H. Choi, J. Li, "DRAMA: Joint Risk Localization and Captioning in Driving," *WACV*, pp. 1043–1052, 2023. | 위험 객체 위치 + 설명. 영상·대규모 주석 필요, 일반 도로 | ✅ (공저자 ⚠) |
| 35 | C. Li, S. H. Chan, Y.-T. Chen, "Who Make Drivers Stop? Towards Driver-centric Risk Assessment: Risk Object Identification via Causal Inference," *IROS*, 2020. arXiv:2003.02425 | 위험을 "운전자 행동(정지)에 영향을 주는 객체"로 정의. 자차(운전자) 관점 위험 정의의 근거. 영상과 운전 행동 라벨 필요 | ✅ (12-08 확인) |
| 22 | "A system of vision sensor based deep neural networks for complex driving scene analysis in support of crash risk assessment and prevention," arXiv:2106.10319, 2021. | DeepLab 차로 분할 + 보행자 박스 겹침 규칙으로 위험 판단 (다중 모델, 차선 필요) | ⚠ 저자 확인 |
| 23 | arXiv:2405.07698, 2024 (2D 탐지기를 확장해 객체별 time-to-contact 예측) | 탐지기에 위험(충돌 시간) 출력을 붙인 단일 네트워크. 도로 정보는 쓰지 않음 | ⚠ 제목·저자 확인 |

### 2.5 보행자 횡단 의도 예측

| # | 문헌 | 인용 목적 | 상태 |
|---|---|---|---|
| 24 | A. Rasouli, I. Kotseruba, J. K. Tsotsos, "Are They Going to Cross? A Benchmark Dataset and Baseline for Pedestrian Crosswalk Behavior," *ICCV Workshops*, 2017. (JAAD) | 보행자 의도 데이터셋 | ✅ |
| 25 | A. Rasouli, I. Kotseruba, T. Kunic, J. K. Tsotsos, "PIE: A Large-Scale Dataset and Models for Pedestrian Intention Estimation and Trajectory Prediction," *ICCV*, 2019. | 보행자 의도 데이터셋 | ✅ |
| 26 | "Context-Ped," *Machine Vision and Applications*, doi:10.1007/s00138-025-01751-3, 2025. | 보도·차도 분할로 도로 근접도를 사용. **보도·차도 구분이 전제** → 생활도로는 보행자 68%가 차도 위라서 근접도만으로는 구분 불가 | ⚠ 저자·권호 확인 |
| 27 | "Feature Importance in Pedestrian Intention Prediction: A Context-Aware Review," arXiv:2409.07645, 2024. | 의도 예측에서 맥락 특징의 기여 분석 | ⚠ 저자 확인 |

### 2.6 국내 생활도로 연구

| # | 문헌 | 인용 목적 | 상태 |
|---|---|---|---|
| 28 | 「생활도로 충돌사고 예방을 위한 객체 충돌 감지 알고리즘」, *Journal of Drive and Control*, 2022. (koreascience JAKO202225948475510) | 국내에서 주제가 가장 가까운 연구 (기존 탐지기 + 충돌 판단) | ⚠ 저자·권호 확인 |
| 29 | 생활도로의 정의와 정비 필요성 (scienceon JAKO201207339091546) | 생활도로 정의 | ⚠ 제목·저자 확인 |
| 32 | 이가은, 「딥러닝 기반 불법 주정차 탐지 결과에 따른 골목길 소방차 진입 가능성 예측」, 석사학위논문, 한양대학교 공학대학원 컴퓨터공학 전공, 2023년 8월. (지도교수 조인휘) | **교수님 추천 문헌. 12-08 원문 확인.** 성남시 비정형도로 **고정 CCTV** 영상. YOLOv5s로 골목 도로 영역을 **bbox 1개**로 탐지(900장, test 89장) → 그 영역을 잘라 투시 변환 → 주정차 차량 바퀴 탐지(90장, test 9장, mAP0.5 약 0.84) → GIS 도로 폭(알려진 실제 폭)과의 비례식으로 통행 가능 폭(m) 계산 → pgRouting Dijkstra 간선 비용에 반영, 6개 경로로 평가. 공통점: 알려진 실제 크기로 픽셀을 m로 환산(그 논문은 GIS 도로 폭, 본 연구는 보행자 키 1.7m). 차이: 본 연구는 **차량 전방 카메라(자차 시점)**, 도로를 **픽셀 단위 분할**로 얻고 탐지와 **한 네트워크**로 통합, 대상은 **보행자 위험**, test 1,348명과 bootstrap 신뢰구간으로 평가 | ✅ (CC BY-NC-ND: 인용만, 본문·그림 복제 금지) |

## 3~4장. 방법·실험

| # | 문헌 | 인용 목적 | 상태 |
|---|---|---|---|
| 30 | G. Jocher, A. Chaurasia, J. Qiu, *Ultralytics YOLOv8*, 2023. https://github.com/ultralytics/ultralytics | 기준 탐지기 (소프트웨어 인용) | ✅ |
| 31 | B. Efron, R. J. Tibshirani, *An Introduction to the Bootstrap*, Chapman & Hall, 1993. | 이미지 단위 paired bootstrap 95% 신뢰구간 | ✅ |
| 33 | K. He, G. Gkioxari, P. Dollár, R. Girshick, "Mask R-CNN," *ICCV*, 2017. | 위험도 head의 RoIAlign 특징 추출 | ✅ |
| 34 | G. Hinton, O. Vinyals, J. Dean, "Distilling the Knowledge in a Neural Network," arXiv:1503.02531, 2015. | 큰 분할 모델(SegFormer) 기반 위험 등급을 단일 네트워크의 위험도 head로 옮기는 학습 방식의 근거 | ✅ |

---

## 관련 연구 대비 본 연구의 위치 (2장 결론에 쓸 요약)

> 기존 다중작업 인지 모델[14, 15]은 주행가능영역과 객체를 독립적으로 출력하고, 위험·중요 객체 추정 연구[19–23]와 보행자 의도 예측 연구[24–27]는 차선, 계획 경로, 보도·차도 구분처럼 생활도로에 없는 구조를 전제한다.
> 본 연구는 생활도로 보행자 미탐의 원인이 해상도임을 보이고(분할·attention 기반 탐지 강화[10–13]는 효과 없음), **주행가능영역에서 자차 통로를 직접 추출해 보행자 특징과 결합하여 위험 등급을 추론하는 단일 네트워크**를 제안한다.

## 12-10 추가 후보 (서지 미확인, 인용 전 원문 확인)

자차 통로·장애물·가림 관련. 본 연구의 "자차 통로", "장애물 인지형 판정"과 겹치는 선행 연구라 2장에서 반드시 다룬다.

| 후보 | 내용 | 본 연구와의 관계 | 상태 |
|---|---|---|---|
| T. Michalke, D. Feng, C. Gläser, F. Timm, "Where can I drive? A System Approach: Deep Ego Corridor Estimation for Robust Automated Driving," arXiv:2004.07639 (v1 2020-04, v2 2021-06), IEEE ITSC 2021 채택 | 차선이 불확실할 때 자차 차로의 주행 통로를 픽셀 단위로 직접 학습·분할, 0.66M 파라미터, 고속도로·도시 간 도로, 차선 기반 방식의 보조 수단 | **"ego corridor" 개념 자체는 선행 연구가 있다.** 본 연구는 통로를 별도 라벨로 학습하지 않고 주행가능영역에서 기하적으로 뽑아 보행자 경보 판정에 쓴다 | 저자·arXiv·채택 확인(12-10 검색), ⚠ ITSC 쪽수와 정답 생성 방식은 원문 확인 |
| J. Ruthardt, T. Michalke, "A System-driven Automatic Ground Truth Generation Method for DL Inner-City Driving Corridor Detectors," arXiv:2207.11234, 2022, IEEE ITSC 2022 | 도심 주행 통로 분할 모델의 학습 정답을 레벨 3 자율주행 시스템과 결합해 자동 생성, 수작업 라벨링 150배 이상 절감 | 통로 정답을 시험 차량 시스템으로 만든다. 본 연구는 통로 정답 없이 공개 데이터와 의사 라벨만 쓴다 | 저자·arXiv·게재처 확인(12-10 검색), ⚠ "차선 없는 도심" 여부와 정답 신호는 원문 확인 |
| T. Michalke, Y. Kaddar, T. Nürnberg, L. Kästner, J. Lambrecht, "Mono Video-Based AI Corridor for Model-Free Detection of Collision-Relevant Obstacles," arXiv:2304.12219, 2023 (Crossref DOI 10.1109/IV55152.2023.10186607) | 단안 영상 학습 통로로 자차 차로 끝을 찾아 분실 화물 등 미지의 장애물을 종류 인식 없이 충돌 관련 장애물로 검출, 최대 300 m·검출률 95% | 통로를 충돌 관련 대상 판단에 쓰는 발상은 선행 연구가 있다. 본 연구의 대상은 생활도로 보행자, 검증은 사람 판단 | 저자·arXiv 확인(12-10 검색), ⚠ IEEE IV 2023 게재 여부·쪽수 확인 |
| arXiv:2507.18763 (Diffusion-FS), 2025 | 단안 영상에서 미래 주행 궤적으로 자기 지도 학습한 자유 공간·통로 예측 | 통로 추정 방식 비교 | ⚠ |
| arXiv:1610.01238, "Find Your Own Way," 2016 | 운전자 주행 기록으로 약지도 학습한 경로 후보 분할, 차선 없는 도로 | 차선 없는 도로의 통로 추정 | ⚠ |
| Koc, Yurtsever, Redmill, Özgüner, "Pedestrian Emergence Estimation and Occlusion-Aware Risk Assessment for Urban Autonomous Driving," IEEE ITSC 2021, arXiv:2107.02326 | 주차 차량 밀도, 주차 차량까지 거리 등으로 가려진 영역에서 보행자 출현 확률 추정 → 위험·종방향 제어 (시뮬레이션) | 주차 차량 = 가림 위험 관점의 선행 연구. 본 연구는 보이는 보행자와 차량의 관계를 실제 영상에서 분석 | ⚠ |
| Yu, Vasudevan, Johnson-Roberson, "Occlusion-Aware Risk Assessment for Autonomous Driving in Urban Environments," arXiv:1809.04629 | 도로 배치를 알 때 가려진 영역의 위험 예측 | 지도(도로 배치) 필요 | ⚠ |
| Park 외, "Occlusion-aware Risk Assessment and Driving Strategy ... Simplified Reachability Quantification," IEEE RA-L 2023, arXiv:2306.07004 | 주차 차량 뒤 가상 보행자(phantom agent)의 도달 가능성으로 속도 제한 | "도달 가능성(reachability)" 개념이 본 연구의 "접근 가능성"과 가깝다 | ⚠ |
| Kozuka 외, ICCV 2017 워크숍 | 물체 뒤에서 튀어나올 수 있는 영역의 위험 추정 (보행자가 보이기 전) | 가림 위험 | ⚠ |
| arXiv:2402.02986, 2024 | 위험 보행자에 가중한 손실(safety-adapted focal loss), 거리·위협 지표 사용 | 위험 보행자 중심 학습 | ⚠ |
| 생활도로 객체 충돌 감지, 드라이브·컨트롤 2022 (koreascience JAKO202225948475510) | 생활도로 교차로 객체 인식 + 보행자 이동 모델로 충돌 위험 | 국내 생활도로 | ⚠ |
| YOLO 기반 차선·보행자 인식 경고, 한국통신학회 2020 | YOLOv2-tiny + 깊이 카메라, 차도 진입 보행자 경고 | 깊이 카메라·차선 필요 | ⚠ |

## 12-12 유사 연구 검색 후보 (서지·내용 원문 확인 전, 인용 전 확인)
- Selmoune et al., "Development of a Residential Road Collision Warning Service Based on Risk Assessment," *Journal of Advanced Transportation*, 2023, doi:10.1155/2023/7496377.
  국내 생활도로(대학 캠퍼스 도로 3곳), CCTV·레이더 + YOLOv5, LED 전광판으로 운전자·보행자 경고. 인프라 기반이며 주행가능영역·자차 통로 없음 → 2.6 국내 생활도로 연구 후보.
- YOLO-ODL (Sensors, 2023): YOLOv5s 기반 객체·주행가능영역·차선 다중 작업. 위험 판단 없음 → 2.3 다중 작업 모델 후보.
- YOLO-Mg (Sensors 24(17):5552, 2024): 객체·차선·주행가능영역 다중 작업 → 2.3 후보.
- YOLO-Deeplab (비정형 도로, 객체 탐지 + 도로 분할 다중 작업, ResearchGate) → 2.3 후보, 서지 확인 필요.
- 검색 범위(웹)에서 "국내 생활도로 + YOLO 통합 도로 head + 자차 통로 기반 보행자 경보"를 함께 다룬 연구는 찾지 못함. KCI·DBpia·RISS·Scholar 확인 필요.

## 추가로 찾을 것
- TAAS 최신 연도 도로 폭별·보차 분리 여부별 보행자 사고 통계 (1장, 74.9% 대체 후보. 없으면 문장 자체를 뺀다)
- 생활도로 법적·행정적 정의 1차 출처 (국토교통부 지침 등)
- 블랙박스 적용 시 도메인 차이 관련 문헌

## 12-27 최신 영문 문헌 (2025~2026, arXiv API로 제목·저자·날짜·게재처 확인)
교수님 안내(최신 2025~2026, 영문 위주, 최소 2편 분석)에 맞춘 후보. 게재처가 없는 것은 arXiv 프리프린트(심사 전).

| 문헌 | 본 연구와의 관계 |
|---|---|
| K. Gupta, T. S. Stanley, P. Paul, A. K. Singh, K. M. Krishna, "Diffusion-FS: Multimodal Free-Space Prediction via Diffusion for Autonomous Driving," IROS 2025, arXiv:2507.18763 | 단안 영상에서 주행 통로(도로 전체가 아닌 진행 가능한 부분)를 추정. 미래 자차 궤적으로 자기 지도 학습. 본 연구는 궤적 없이 주행가능영역에서 기하적으로 통로를 뽑고 보행자 경보에 쓴다 → **분석 1순위** |
| Q.-H. Che, D.-K. Lam, "TriLiteNet: Lightweight Model for Multi-Task Visual Perception," IEEE Access 13 (2025) 50152-50166, arXiv:2509.04092 | 경량 다중 작업(차량 탐지·주행가능영역·차선, BDD100K). 출력을 위험 판단에 연결하지 않음 → **분석 2순위** |
| N. Agarwal, Y.-T. Chen, B. Dariush, "Towards Driver Behavior Understanding: Weakly-Supervised Risk Perception in Driving Scenes," IV 2026, arXiv:2603.05926 | RAID 데이터셋(4,691 클립), 운전자 의도·반응으로 위험 객체 약지도 식별, 보행자 주의 분석 |
| K.-Y. Fu, Y.-T. Chen, "Uncertainty-Aware Vision-based Risk Object Identification via Conformal Risk Tube Prediction," ICRA 2026, arXiv:2603.23919 | 위험 객체 식별의 불확실성. 고정 임계값의 한계 지적 |
| S. Zhang 외, "From Camera-Based Sensing to Reasoning: A Comprehensive Review Toward Proactive Vulnerable Road User Safety," IEEE T-ITS 2026, arXiv:2510.03314 | 보행자 안전을 탐지→움직임→행동 이해로 정리한 리뷰. 1·2장 배경 |
| R. Bokkasam, S. Gangisetty, A. H. A. Hafez, C. V. Jawahar, "Pedestrian Intention and Trajectory Prediction in Unstructured Traffic Using IDD-PeD," arXiv:2506.22111, 2025 | 인도 비정형 도로, 자차가 주의해야 할 보행자 주석 |
| J. Pan 외, "Corridor-Based Monitoring and Emergency Braking Decision for Automated Vehicle Safety," arXiv:2611.06287, 2026 (VEHITS 확장판, 심사 중) | 계획 경로와 차체 형상으로 만든 통로 안의 LiDAR 객체로 비상 제동 판단, 임베디드. 계획 경로·LiDAR 필요 |
| J. Li 외, "RiskWorld: Object-Centric Latent World Modeling for Autonomous Driving Risk Identification," arXiv:2608.21414, 2026 | 자차-객체 관계 기반 위험 객체 식별, RiskBench |
| S. Liu 외, "Controllable and Photorealistic Pedestrian Risky Motion Generation for End-to-End Driving Safety Evaluation," arXiv:2610.06171, 2026 | E2E 주행 모델의 보행자 위험 상황 평가 |

미확인: LM-YOLO (ICIC 2025, Springer, doi 10.1007/978-981-96-9961-2_10) 페이지 접속 실패로 서지 확인 못함.
