"""주행가능영역 기반 위험 등급(위험/주의/안전)을 정의하고, 모델이 위험 보행자를 얼마나 찾고 맞게 판정하는지 평가한다.

생활도로에서는 보행자의 약 68%가 차도 위에 있어 "도로 위 = 위험"으로는 구분력이 없다 (compare_risk_definitions.py).
그래서 주행가능영역에서 자차가 지나갈 통로(ego corridor)를 뽑고, 통로 중심선까지의 가로 거리(m)와
보행자 크기(거리)를 함께 써서 3단계로 나눈다. 고정 사다리꼴 대신 도로 형태를 따르므로 굽은 길·카메라가 달라도 쓸 수 있다.

ego corridor:
    도로 마스크(1=도로)를 열림 연산으로 다듬고, 이미지 하단 가운데(아래 15%, 가운데 50% 폭)에 가장 많이 걸친 연결 영역.
    각 행의 corridor 픽셀 평균 x를 그 행의 통로 중심선으로 쓴다 (도로가 끝나는 위쪽은 가장 위 행의 값).

보행자별 판정 (발 = bbox 하단 중앙, 거리 단위 m = 픽셀 / bbox 높이 * 보행자 키 1.7m):
    path   발 주변 바닥 창이 corridor 위 (창의 20% 이상)이고, 통로 중심선에서 가로 거리 <= --lat-m (기본 2m)
    edge   path가 아니면서 발이 도로 위이거나 도로에서 --edge-m (기본 1m) 이내 (도로 가장자리, 골목 입구, 주차 공간)
    near   bbox 높이 / 이미지 높이 >= --near-h (기본 0.10, 약 15m 이내)

    위험(2)  path & near                         지금 경로 위, 가까움 -> 즉시 대응
    주의(1)  (path & ~near) | (edge & near)      경로 위지만 멀거나, 가까운 도로 가장자리 -> 조기 경보 대상
    안전(0)  그 외
    판단불가(-1)  도로 지도가 없거나 자차 통로를 찾지 못한 이미지의 보행자. 안전으로 세지 않고 따로 센다.
              경보 지표에서는 경보를 내지 않은 것으로, 등급 정확도에서는 제외하고 비율을 따로 보고한다.

위험의 정의: 실제 충돌 위험이 아니라 "자차가 현재 도로를 따라 진행한다고 할 때" 통로 위치와 거리로 본
공간적 잠재 위험이다. 자차 속도, 정차 여부, 보행자 이동 방향, 주변 차량 상태는 쓰지 않는다.

정답 위험 등급 = 정답 박스 + SegFormer 도로 마스크(road_masks/). 모델 판정 = 예측 박스 + 도로 지도.
도로 지도 출처 (모델 지정 뒤 :head 또는 :seg):
    head     모델 자신의 도로 head 예측 + 규칙 판정 (road_head 계열, 영상만으로 동작)
    learned  모델 자신의 도로 head 예측 + 학습형 위험도 head 판정 (risk_head.py, 제안 방식, --risk-heads 필요)
    joint    road_risk 통합 학습 모델(탐지·도로·위험도 3-task) 안의 위험도 head 판정 (rga.py road_risk)
    seg   SegFormer 마스크 (별도 분할 모델이 필요한 2단계 방식. 정답과 같은 마스크라 도로 부분은 상한값)
    yolop YOLOP(BDD100K 학습, MIT)의 주행가능영역을 재학습 없이 적용 (기존 다중작업 모델 비교용, torch.hub 'hustvl/yolop',
          pip install yacs prefetch_generator 필요). 박스는 지정한 모델의 것이라 도로 정보 출처만 바뀐다

평가 (--conf 기준, 예측-정답 IoU >= 0.5 greedy 매칭):
    recall_by_level   정답 등급별 보행자 탐지율 (등급 판정과 무관하게 찾았는지)
    warn_k            경보 성능. k=2: 위험만, k=1: 위험+주의
                      recall    = 정답 등급 >= k 인 보행자 중, 매칭된 예측도 등급 >= k 로 판정된 비율
                      precision = 등급 >= k 로 판정한 예측 중, 매칭된 정답 등급도 >= k 인 비율 (나머지는 오경보)
                      AP50      = 등급 >= k 판정 예측을 신뢰도 순으로 정렬한 AP (기준값에 무관한 요약)
    confusion         매칭된 보행자의 정답 등급 x 판정 등급, 판정 정확도
    road_IoU          head 도로 예측과 SegFormer 마스크의 이미지 평균 IoU
    bootstrap         첫 번째 모델 대비 경보 recall 차이의 95% 구간 (이미지 단위 재표본)
    validity          시나리오 그룹별 정답 등급 분포 (횡단/차도 시나리오에서 위험·주의 비율이 높아야 함)

예시:
    python aihub/eval_risk.py --data D:/nonmoon/work/data/aihub_f --out D:/nonmoon/work/results/risk_eval \\
        --models runs/baseline_yolov8s_e50_s0/weights/best.pt@640 \\
                 runs/baseline_yolov8s_i896_e50_s0/weights/best.pt@896 \\
                 runs/road_head_yolov8s-p2_i896_e50_s0/weights/best.pt@896:seg \\
                 runs/road_head_yolov8s-p2_i896_e50_s0/weights/best.pt@896:head
    정의만 확인 (모델 없이 정답 등급 분포와 예시 그림):
    python aihub/eval_risk.py --data D:/nonmoon/work/data/aihub_f --examples 30
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from compare_risk_definitions import scenario_code, scenario_group
from eval_common import average_precision, iou_matrix, load_gt, split_images
from eval_path_recall import paired_bootstrap
from roi_zoom import mask_path, predict_zoom

LEVELS = {0: "안전", 1: "주의", 2: "위험"}
UNKNOWN = -1  # 도로 또는 자차 통로를 찾지 못해 판정할 수 없음 (안전으로 세지 않는다)
LEVEL_NAMES = {**LEVELS, UNKNOWN: "판단불가"}


# ----------------------------------------------------------------------------- 위험 등급 정의
def ego_corridor(road: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """road: (H, W) bool. 반환: (corridor bool, 행별 중심 x 픽셀 또는 None)."""
    h, w = road.shape
    r = cv2.morphologyEx(road.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab = cv2.connectedComponents(r)
    if n <= 1:
        return np.zeros_like(road), None
    band = lab[int(0.85 * h):, w // 4: 3 * w // 4]
    counts = np.bincount(band.ravel(), minlength=n)
    counts[0] = 0
    if counts.max() == 0:
        return np.zeros_like(road), None
    comp = lab == int(counts.argmax())
    cnt = comp.sum(1)
    rows = np.where(cnt > 0)[0]
    center = np.full(h, np.nan)
    center[rows] = (comp[rows] * np.arange(w)).sum(1) / cnt[rows]
    # 중간에 빈 행은 위아래로 보간, 도로가 끝난 위쪽은 가장 위 행 값, 아래쪽은 가장 아래 행 값
    center = np.interp(np.arange(h), rows, center[rows])
    return comp, center


def risk_levels(boxes: np.ndarray, road: np.ndarray, args: argparse.Namespace) -> pd.DataFrame:
    """boxes: (N, 4) 정규화 xyxy. road: (H, W) bool 도로 지도. 보행자별 판정 요소와 등급."""
    h, w = road.shape
    comp, center = ego_corridor(road)
    dt = cv2.distanceTransform((~road).astype(np.uint8), cv2.DIST_L2, 3) if road.any() else None
    rows = []
    for x1, y1, x2, y2 in boxes:
        fx, fy = (x1 + x2) / 2 * w, y2 * h
        hp, wp = max((y2 - y1) * h, 1.0), max((x2 - x1) * w, 1.0)
        # SegFormer는 발 픽셀 자체를 person으로 칠하므로 발 주변 바닥 창으로 판단 (make_road_masks.py와 같은 창)
        r0, r1 = int(np.clip(fy - 0.05 * hp, 0, h - 1)), int(np.clip(fy + 0.10 * hp, 0, h - 1)) + 1
        c0, c1 = int(np.clip(fx - 0.40 * wp, 0, w - 1)), int(np.clip(fx + 0.40 * wp, 0, w - 1)) + 1
        on_road = bool(road[r0:r1, c0:c1].mean() >= 0.2)
        on_ego = bool(comp[r0:r1, c0:c1].mean() >= 0.2)
        # 부호 있는 가로 거리: + 는 통로 중심선의 오른쪽 (영상 추적에서 통로로 다가오는지 판단할 때 쓴다)
        lat_signed = (fx - center[int(np.clip(fy, 0, h - 1))]) / hp * args.ped_height if center is not None else np.inf
        lateral = abs(lat_signed)
        edge_dist = float(dt[r0:r1, c0:c1].min()) / hp * args.ped_height if dt is not None else np.inf
        path = on_ego and lateral <= args.lat_m
        edge = (not path) and (on_road or edge_dist <= args.edge_m)
        near = (y2 - y1) >= args.near_h
        level = 2 if (path and near) else 1 if ((path and not near) or (edge and near)) else 0
        if center is None:  # 도로·통로 추출 실패: 안전이 아니라 판단불가
            level = UNKNOWN
        rows.append({"corridor": center is not None, "on_road": on_road, "on_ego": on_ego, "lateral_m": round(float(lateral), 3),
                     "lateral_signed_m": round(float(lat_signed), 3), "edge_dist_m": round(edge_dist, 3),
                     "path": path, "edge": edge, "near": near, "level": level})
    return pd.DataFrame(rows, columns=["corridor", "on_road", "on_ego", "lateral_m", "lateral_signed_m", "edge_dist_m",
                                       "path", "edge", "near", "level"])


def seg_road(img_path: Path) -> np.ndarray | None:
    m = cv2.imread(str(mask_path(img_path)), cv2.IMREAD_GRAYSCALE)
    return None if m is None else m.reshape(m.shape[:2]) == 1  # ultralytics imread는 흑백도 (H, W, 1)


# ----------------------------------------------------------------------------- 모델 도로 head
def resolve_device(device: str | None) -> torch.device:
    if device in (None, ""):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(f"cuda:{device}" if str(device).isdigit() else device)


def has_road_head(net) -> bool:
    return getattr(getattr(net, "neck_attn", None), "road_head", None) is not None


def letterbox_batch(imgs: list[np.ndarray], imgsz: int, dev: torch.device) -> tuple[torch.Tensor, int]:
    """학습 때와 같이 가로를 imgsz로 맞추고 아래를 114로 채운 RGB 텐서와 유효 높이 nh. 이미지 크기는 모두 같아야 한다."""
    h0, w0 = imgs[0].shape[:2]
    nh = int(round(h0 * imgsz / w0))
    ph = int(math.ceil(nh / 32) * 32)
    x = np.full((len(imgs), ph, imgsz, 3), 114, np.uint8)
    for k, im in enumerate(imgs):
        x[k, :nh] = cv2.resize(im, (imgsz, nh), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(np.ascontiguousarray(x[..., ::-1])).permute(0, 3, 1, 2).to(dev).float() / 255, nh


def prob_to_mask_size(prob: torch.Tensor, t_hw: tuple[int, int], nh: int, out_hw: tuple[int, int]) -> list[np.ndarray]:
    """도로 확률 (B, 1, h, w) -> 패딩을 뺀 원본 비율의 out_hw 크기 float32 지도들."""
    prob = F.interpolate(prob.float(), size=t_hw, mode="bilinear", align_corners=False)[:, 0, :nh]
    return [cv2.resize(pr, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_LINEAR) for pr in prob.cpu().numpy()]


@torch.no_grad()
def head_road_maps(yolo, images: list[Path], imgsz: int, out_hw: tuple[int, int], batch: int,
                   device: str | None) -> dict[str, np.ndarray]:
    """모델 도로 head의 도로 확률 (out_hw 크기, float32)."""
    net = yolo.model
    if not has_road_head(net):
        raise ValueError("이 모델에는 도로 head가 없습니다 (:seg 를 쓰세요)")
    dev = resolve_device(device)
    net.to(dev).eval()
    out = {}
    for i in range(0, len(images), batch):
        chunk = images[i:i + batch]
        t, nh = letterbox_batch([cv2.imread(str(p)) for p in chunk], imgsz, dev)
        for p, pr in zip(chunk, prob_to_mask_size(net.predict_road(t), t.shape[-2:], nh, out_hw)):
            out[p.stem] = pr
    return out


@torch.no_grad()
def yolop_road_maps(images: list[Path], out_hw: tuple[int, int], batch: int, device: str | None) -> dict[str, np.ndarray]:
    """YOLOP 주행가능영역 확률 (out_hw 크기, float32). YOLOP 학습과 같은 전처리: RGB, 가로 640, 위아래 대칭 114 패딩, ImageNet 정규화."""
    dev = resolve_device(device)
    m = torch.hub.load("hustvl/yolop", "yolop", pretrained=True, trust_repo=True).to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = {}
    for i in range(0, len(images), batch):
        chunk = images[i:i + batch]
        ims = [cv2.imread(str(p)) for p in chunk]
        h0, w0 = ims[0].shape[:2]
        nh = int(round(h0 * 640 / w0))
        ph = int(math.ceil(nh / 32) * 32)
        top = (ph - nh) // 2
        x = np.full((len(ims), ph, 640, 3), 114, np.uint8)
        for k, im in enumerate(ims):
            x[k, top:top + nh] = cv2.resize(im, (640, nh), interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(np.ascontiguousarray(x[..., ::-1])).permute(0, 3, 1, 2).to(dev).float() / 255
        da = m((t - mean) / std)[1]  # (B, 2, ph, 640) 채널별 sigmoid, 1 = 주행가능
        prob = (da[:, 1] / (da[:, 0] + da[:, 1] + 1e-6))[:, top:top + nh].cpu().numpy()
        for p, pr in zip(chunk, prob):
            out[p.stem] = cv2.resize(pr, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_LINEAR)
    return out


# ----------------------------------------------------------------------------- 정답 등급
def gt_levels(data: Path, split: str, images: list[Path], args) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """split의 정답 보행자 + 정답 위험 등급(정답 박스 + SegFormer 도로 마스크). 반환: (보행자 표, 이미지별 도로 지도)."""
    gt = load_gt(data, split)
    peds = gt[gt["cls"] == "pedestrian"].copy()
    by_stem = {p.stem: p for p in images}
    seg_maps, parts = {}, []
    for stem, g in peds.groupby("image"):
        road = seg_road(by_stem[stem]) if stem in by_stem else None
        if road is None:  # 도로 마스크가 없으면 정답 등급을 정할 수 없다: 빼지 않고 판단불가로 남긴다
            lv = pd.DataFrame({"corridor": False, "level": UNKNOWN}, index=g.index)
            parts.append(lv)
            continue
        seg_maps[stem] = road
        lv = risk_levels(g[["x1", "y1", "x2", "y2"]].to_numpy(), road, args)
        lv.index = g.index
        parts.append(lv)
    return peds.join(pd.concat(parts), how="inner"), seg_maps


# ----------------------------------------------------------------------------- 매칭과 지표
def match_pairs(preds: pd.DataFrame, gt: pd.DataFrame, iou_thr: float = 0.5) -> np.ndarray:
    """preds(conf 내림차순 정렬된 상태)의 각 행에 매칭된 gt 인덱스 라벨, 없으면 -1. 이미지별 greedy."""
    pair = np.full(len(preds), -1, dtype=np.int64)
    pos = {k: np.asarray(v) for k, v in preds.groupby("image").indices.items()}
    for image, g in gt.groupby("image"):
        p_pos = pos.get(image)
        if p_pos is None:
            continue
        ious = iou_matrix(preds.iloc[p_pos][["x1", "y1", "x2", "y2"]].to_numpy(), g[["x1", "y1", "x2", "y2"]].to_numpy())
        taken = np.zeros(len(g), dtype=bool)
        for row, pi in enumerate(p_pos):  # p_pos는 conf 내림차순
            cand = np.where(~taken & (ious[row] >= iou_thr))[0]
            if len(cand):
                best = cand[np.argmax(ious[row, cand])]
                taken[best] = True
                pair[pi] = g.index[best]
    return pair


def warn_metrics(pp: pd.DataFrame, peds: pd.DataFrame, k: int, thr: float) -> tuple[dict, pd.Series]:
    """pp: 보행자 예측 (conf 내림차순, pred_level, gt_idx). 등급 >= k 경보의 recall/precision/AP50.
    판단불가(-1)는 경보가 아니다. 정답이 판단불가인 보행자에 낸 경보는 맞다/틀리다를 정할 수 없어 precision에서 뺀다."""
    gt_level = peds["level"]
    target = gt_level >= k
    alarm = pp[pp["pred_level"] >= k]
    alarm = alarm[~alarm["gt_idx"].map(lambda g: g >= 0 and gt_level.get(g, 0) == UNKNOWN).to_numpy(dtype=bool)]
    hit = alarm["gt_idx"].map(lambda g: g >= 0 and gt_level.get(g, -1) >= k).to_numpy(dtype=bool)
    ap = average_precision(hit, int(target.sum()))
    at = alarm["conf"].to_numpy() >= thr
    warned = pd.Series(False, index=peds.index)
    warned[alarm.loc[at & hit, "gt_idx"].to_numpy()] = True
    return {"n_target": int(target.sum()), "recall": float(warned[target].mean()) if target.any() else np.nan,
            "precision": float(hit[at].mean()) if at.any() else np.nan, "false_alarms": int((~hit[at]).sum()),
            "AP50": ap}, warned


# ----------------------------------------------------------------------------- 예시 그림
def draw_examples(peds: pd.DataFrame, images: list[Path], out: Path, n: int, seed: int) -> None:
    """정답 등급과 ego corridor를 그린 예시 (정의가 눈으로 보기에 타당한지 확인용, 로컬에서만 볼 것)."""
    out.mkdir(parents=True, exist_ok=True)
    by_stem = {p.stem: p for p in images}
    stems = [s for s in peds["image"].unique() if s in by_stem]
    rng = np.random.default_rng(seed)
    colors = {0: (0, 200, 0), 1: (0, 200, 255), 2: (0, 0, 255), UNKNOWN: (160, 160, 160)}
    for stem in rng.choice(stems, size=min(n, len(stems)), replace=False):
        img = cv2.imread(str(by_stem[stem]))
        road = seg_road(by_stem[stem])
        if img is None or road is None:
            continue
        h, w = img.shape[:2]
        comp, center = ego_corridor(road)
        overlay = img.copy()
        overlay[cv2.resize(comp.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0] = (255, 120, 0)
        img = cv2.addWeighted(overlay, 0.3, img, 0.7, 0)
        if center is not None:
            ys = np.arange(len(center))
            pts = np.stack([center * w / road.shape[1], ys * h / road.shape[0]], 1).astype(np.int32)
            cv2.polylines(img, [pts], False, (255, 255, 0), 2)
        for r in peds[peds["image"] == stem].itertuples():
            p1, p2 = (int(r.x1 * w), int(r.y1 * h)), (int(r.x2 * w), int(r.y2 * h))
            cv2.rectangle(img, p1, p2, colors[r.level], 2)
            cv2.putText(img, f"L{r.level} {r.lateral_m:.1f}m", (p1[0], max(p1[1] - 4, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[r.level], 1, cv2.LINE_AA)
        cv2.imwrite(str(out / f"{stem}.jpg"), img)


# ----------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--models", nargs="*", default=[],
                        help="가중치@추론크기[:head|:seg|:learned|:joint|:yolop] 여러 개, 첫 번째가 비교 기준. 생략하면 :head 가능 모델은 head")
    parser.add_argument("--risk-heads", nargs="*", default=[],
                        help=":learned 모델에 붙일 학습형 위험도 head 체크포인트들 (risk_head.py train 출력). 각각 한 줄씩 평가")
    parser.add_argument("--split", default="test")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--lat-m", type=float, default=2.0, help="통로 중심선에서 path로 보는 가로 거리 (m)")
    parser.add_argument("--edge-m", type=float, default=1.0, help="도로에서 이 거리(m) 이내면 가장자리")
    parser.add_argument("--near-h", type=float, default=0.10, help="가까움 기준: bbox 높이 / 이미지 높이")
    parser.add_argument("--ped-height", type=float, default=1.7)
    parser.add_argument("--road-thr", type=float, default=0.5, help="도로 head 확률 이진화 기준")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--boot-unit", choices=["clip", "image"], default="clip",
                        help="bootstrap 재표본 단위. clip(기본): 연속 프레임 상관을 반영한 보수적 구간")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--examples", type=int, default=0, help="정답 등급 예시 그림 수")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or args.data / "eval" / "risk_eval"
    out.mkdir(parents=True, exist_ok=True)

    images = split_images(args.data, args.split)
    peds, seg_maps = gt_levels(args.data, args.split, images, args)
    mask_hw = next(iter(seg_maps.values())).shape

    meta = pd.read_csv(args.data / "images.csv", usecols=["image", "scenario", "clip"])
    meta["image"] = meta["image"].astype(str)
    peds = peds.reset_index().merge(meta.drop_duplicates("image"), on="image", how="left").set_index("index")
    peds["scenario_group"] = peds["scenario"].map(scenario_code).map(scenario_group)

    dist = peds["level"].map(LEVEL_NAMES).value_counts().reindex(LEVEL_NAMES.values()).fillna(0).astype(int)
    print(f"[정답 등급] {args.split}: 보행자 {len(peds)}명  " + "  ".join(f"{k} {v} ({v / len(peds):.1%})" for k, v in dist.items()))
    validity = (pd.crosstab(peds["scenario_group"], peds["level"].map(LEVEL_NAMES), normalize="index")
                .reindex(columns=list(LEVEL_NAMES.values()), fill_value=0).round(3))
    validity["n"] = peds["scenario_group"].value_counts()
    print("\n== 시나리오 그룹별 정답 등급 비율 (crossing_or_in_road에서 위험·주의가 높아야 타당) ==")
    print(validity.to_string())
    validity.to_csv(out / "validity_by_scenario.csv", encoding="utf-8-sig")
    if args.examples:
        draw_examples(peds, images, out / "examples", args.examples, args.seed)
        print(f"[examples] {out / 'examples'}")

    if not args.models:
        peds.to_csv(out / "pedestrians_gt_level.csv", encoding="utf-8-sig")
        return

    from ultralytics import YOLO

    summary, rec_rows, conf_rows, boot = [], [], [], []
    warned_all = {}
    yolop_prob = None
    for spec in args.models:
        w, _, rest = spec.rpartition("@") if "@" in spec else (spec, "", "640")
        sz, _, src = rest.partition(":")
        imgsz = int(sz)
        yolo = YOLO(w)
        src = src or ("head" if has_road_head(yolo.model) else "seg")
        if src == "learned" and not args.risk_heads:
            parser.error(":learned 에는 --risk-heads 가 필요합니다")
        if src == "joint" and getattr(yolo.model, "risk_head", None) is None:
            parser.error(f":joint 는 road_risk 모델에만 쓸 수 있습니다: {w}")
        wp = Path(w)
        label = f"{wp.parent.parent.name if wp.parent.name == 'weights' else wp.stem}@{imgsz}:{src}"

        preds, _ = predict_zoom(yolo, images, "full", imgsz=imgsz, batch=args.batch, device=args.device)
        pp = preds[preds["cls"] == "pedestrian"].sort_values("conf", ascending=False).reset_index(drop=True)
        pp["gt_idx"] = match_pairs(pp, peds, 0.5)

        if src in ("head", "learned", "joint", "yolop"):
            if src == "yolop":
                if yolop_prob is None:  # 모델이 여러 개여도 한 번만 계산
                    yolop_prob = yolop_road_maps(images, mask_hw, args.batch, args.device)
                prob = yolop_prob
            else:
                prob = head_road_maps(yolo, images, imgsz, mask_hw, args.batch, args.device)
            road_maps = {k: v >= args.road_thr for k, v in prob.items()}
            ious = [(road_maps[k] & seg_maps[k]).sum() / max((road_maps[k] | seg_maps[k]).sum(), 1)
                    for k in seg_maps if k in road_maps]
            road_iou = float(np.mean(ious))
        else:
            road_maps = {p.stem: seg_road(p) for p in images}
            road_iou = np.nan

        lv = []
        for stem, g in pp.groupby("image"):
            road = road_maps.get(stem)
            if road is None:
                road = np.zeros(mask_hw, dtype=bool)
            r = risk_levels(g[["x1", "y1", "x2", "y2"]].to_numpy(), road, args)
            r.index = g.index
            lv.append(r["level"])
        rule_level = pd.concat(lv) if lv else pd.Series(dtype=int)

        # (이름, 판정 등급) 변형: 규칙 판정 1개, 또는 학습형 head마다 1개
        variants = [(label, rule_level)]
        if src == "learned":
            from risk_head import learned_levels
            variants = [(f"{label}-{Path(h).stem}",
                         learned_levels(yolo, h, images, pp, imgsz, mask_hw, prob, args, args.batch, args.device))
                        for h in args.risk_heads]
        elif src == "joint":
            from risk_head import learned_levels
            variants = [(label, learned_levels(yolo, None, images, pp, imgsz, mask_hw, prob, args, args.batch, args.device))]

        at = pp["conf"] >= args.conf
        detected = pd.Series(False, index=peds.index)
        detected[pp.loc[at & (pp["gt_idx"] >= 0), "gt_idx"].to_numpy()] = True
        for vlabel, levels in variants:
            # 학습형 판정도 같은 도로 지도에서 통로를 못 찾으면 판단불가로 둔다
            pp["pred_level"] = levels.where(rule_level.reindex(levels.index) != UNKNOWN, UNKNOWN)
            for lvl, name in LEVEL_NAMES.items():
                m = peds["level"] == lvl
                rec_rows.append({"model": vlabel, "gt_level": name, "n": int(m.sum()),
                                 "det_recall": round(float(detected[m].mean()), 4) if m.any() else np.nan})
            row = {"model": vlabel, "road_IoU": round(road_iou, 4) if road_iou == road_iou else np.nan}
            warned_all[vlabel] = {}
            for k, kname in [(2, "위험"), (1, "위험+주의")]:
                mtr, warned = warn_metrics(pp, peds, k, args.conf)
                warned_all[vlabel][k] = warned
                row.update({f"{kname}_n": mtr["n_target"], f"{kname}_recall": round(mtr["recall"], 4),
                            f"{kname}_precision": round(mtr["precision"], 4), f"{kname}_false_alarms": mtr["false_alarms"],
                            f"{kname}_AP50": round(mtr["AP50"], 4)})
            matched = pp[at & (pp["gt_idx"] >= 0)]
            cm = pd.crosstab(peds.loc[matched["gt_idx"], "level"].to_numpy(), matched["pred_level"].to_numpy())
            cm = cm.reindex(index=list(LEVEL_NAMES), columns=list(LEVEL_NAMES), fill_value=0)
            known = cm.loc[list(LEVELS), list(LEVELS)].to_numpy()  # 양쪽 모두 판정 가능한 보행자만
            row["level_accuracy"] = round(float(np.trace(known) / max(known.sum(), 1)), 4)
            # 판단불가: 정답 쪽(SegFormer 통로 실패)과 판정 쪽(도로 지도 통로 실패)을 따로 센다. 정확도에서는 제외된다
            known_gt = peds.loc[matched["gt_idx"], "level"].to_numpy() >= 0
            row["gt_unknown"] = int((peds["level"] == UNKNOWN).sum())
            row["pred_unknown"] = int((matched["pred_level"].to_numpy()[known_gt] == UNKNOWN).sum())
            row["pred_unknown_rate"] = round(row["pred_unknown"] / max(int(known_gt.sum()), 1), 4)
            for g_l in LEVEL_NAMES:
                for p_l in LEVEL_NAMES:
                    conf_rows.append({"model": vlabel, "gt": LEVEL_NAMES[g_l], "pred": LEVEL_NAMES[p_l],
                                      "n": int(cm.loc[g_l, p_l])})
            summary.append(row)
            print(f"[done] {vlabel}: " + ", ".join(f"{k}={v}" for k, v in row.items() if k != "model"))

    base = list(warned_all)[0]
    for s in list(warned_all)[1:]:
        for k, kname in [(2, "위험"), (1, "위험+주의")]:
            m = peds["level"] >= k
            pt, lo, hi = paired_bootstrap(peds, warned_all[base][k], warned_all[s][k], m, args.boot, args.seed,
                                          unit=args.boot_unit)
            boot.append({"vs": base, "model": s, "target": kname, "unit": args.boot_unit, "n": int(m.sum()),
                         "recall_diff": round(pt, 4),
                         "ci95_low": round(lo, 4), "ci95_high": round(hi, 4), "significant": bool(lo > 0 or hi < 0)})

    summ = pd.DataFrame(summary)
    rec = pd.DataFrame(rec_rows).pivot_table(index=["gt_level", "n"], columns="model", values="det_recall", sort=False)
    print(f"\n== 정답 등급별 보행자 탐지율 (conf >= {args.conf}) ==")
    print(rec[list(warned_all)].round(3).to_string())
    print(f"\n== 위험 보행자 경보 성능 (conf >= {args.conf}) ==")
    print(summ.set_index("model").T.to_string())
    cmat = pd.DataFrame(conf_rows)
    for m in warned_all:
        print(f"\n-- 등급 판정 혼동행렬 {m} (행: 정답, 열: 판정) --")
        print(cmat[cmat["model"] == m].pivot_table(index="gt", columns="pred", values="n", sort=False).to_string())
    if boot:
        print(f"\n-- {base} 대비 경보 recall 차이 (95% bootstrap, {args.boot_unit} 단위 재표본) --")
        print(pd.DataFrame(boot).drop(columns="vs").to_string(index=False))
        pd.DataFrame(boot).to_csv(out / "bootstrap.csv", index=False, encoding="utf-8-sig")
    summ.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    rec.to_csv(out / "recall_by_level.csv", encoding="utf-8-sig")
    cmat.to_csv(out / "confusion.csv", index=False, encoding="utf-8-sig")
    peds.to_csv(out / "pedestrians_gt_level.csv", encoding="utf-8-sig")
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
