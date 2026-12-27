"""주행가능영역 기반 관심영역 확대(Road-guided ROI zoom) 추론.

생활도로에서 놓치는 보행자의 다수는 주행 경로의 먼 쪽에 있어 640 입력에서 20px 안팎으로 작아진다.
도로 마스크로 "주행 경로가 먼 쪽에서 이어지는 곳"을 찾아 그 영역만 잘라 다시 탐지하고,
전체 이미지 탐지 결과와 합친다 (학습 없이 기존 탐지기에 붙는다).

방법:
    full        전체 이미지 1회 (imgsz)
    road_zoom   전체 이미지 + 도로 기반 확대 영역 1회 (제안)
    fixed_zoom  전체 이미지 + 이미지 중앙의 고정 확대 영역 1회 (같은 연산량의 대조군)
    전체 이미지를 더 큰 imgsz로 1회 추론하는 대조군은 predict_full(imgsz=...)로 만든다.

확대 영역(crop):
    도로 픽셀(mask==1) 중 이미지 가운데 절반 폭 안에서 가장 먼(위쪽) 행 y_far을 찾고,
    그 근처 도로 픽셀의 가로 중앙 x_far을 경로의 먼 끝으로 본다.
    crop 폭 = crop_frac * W, 높이는 이미지와 같은 가로세로비.
    y_far가 crop 높이의 far_pos(기본 0.6) 위치에 오도록 놓는다 (먼 끝 위로 서 있는 보행자 포함).
    도로를 찾지 못하면 fixed_zoom과 같은 위치를 쓴다.

합치기:
    crop의 탐지 박스를 원본 좌표로 옮기고, crop 경계에 걸린 박스(잘린 객체)는 버린다(원본 경계와 겹치면 유지).
    전체 이미지 결과와 합쳐 클래스별 NMS(IoU 0.6).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torchvision.ops import batched_nms

from eval_common import COCO_TO_OURS

COLUMNS = ["image", "cls", "conf", "x1", "y1", "x2", "y2"]


def mask_path(img_path: Path) -> Path:
    return img_path.parent.parent.parent / "road_masks" / img_path.parent.name / (img_path.stem + ".png")


def crop_box(mask: np.ndarray | None, crop_frac: float, far_pos: float, fixed_cy: float) -> tuple[float, float, float, float]:
    """정규화 좌표 (x1, y1, x2, y2). 이미지와 같은 가로세로비의 crop_frac 크기 창."""
    cw = ch = crop_frac
    cx, cy = 0.5, fixed_cy
    if mask is not None:
        h, w = mask.shape
        road = mask == 1
        band = road[:, w // 4: 3 * w // 4]
        rows = np.where(band.any(axis=1))[0]
        if len(rows):
            # 위쪽 잡음을 피하려고 도로 픽셀 수가 일정 이상인 첫 행
            counts = band.sum(axis=1)
            ok = np.where(counts >= max(3, int(0.01 * w)))[0]
            y_far = int(ok[0]) if len(ok) else int(rows[0])
            y_win = road[y_far: y_far + max(2, h // 20)]
            xs = np.where(y_win.any(axis=0))[0]
            cx = float(np.median(xs)) / w if len(xs) else 0.5
            cy = y_far / h + ch * (0.5 - far_pos)
    x1 = float(np.clip(cx - cw / 2, 0, 1 - cw))
    y1 = float(np.clip(cy - ch / 2, 0, 1 - ch))
    return x1, y1, x1 + cw, y1 + ch


def _to_rows(stem: str, res, names: dict, is_coco: bool, box: tuple[float, float, float, float] | None) -> list[dict]:
    rows = []
    if res.boxes is None or len(res.boxes) == 0:
        return rows
    xyxyn = res.boxes.xyxyn.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    clss = res.boxes.cls.cpu().numpy().astype(int)
    for (a, b, c, d), cf, k in zip(xyxyn, confs, clss):
        name = names[int(k)]
        ours = COCO_TO_OURS.get(name) if is_coco else name
        if ours is None:
            continue
        if box is not None:
            bx1, by1, bx2, by2 = box
            bw, bh = bx2 - bx1, by2 - by1
            eps = 2.0 / res.orig_shape[1]
            # crop 경계에 걸린 박스는 잘린 객체이므로 버린다 (원본 이미지 경계와 겹치는 쪽은 예외)
            cut = ((a < eps and bx1 > 0) or (c > 1 - eps and bx2 < 1) or
                   (b < eps and by1 > 0) or (d > 1 - eps and by2 < 1))
            if cut:
                continue
            a, c = bx1 + a * bw, bx1 + c * bw
            b, d = by1 + b * bh, by1 + d * bh
        rows.append({"image": stem, "cls": ours, "conf": float(cf),
                     "x1": float(a), "y1": float(b), "x2": float(c), "y2": float(d)})
    return rows


def merge_nms(df: pd.DataFrame, iou: float = 0.6) -> pd.DataFrame:
    if df.empty:
        return df
    out = []
    for stem, g in df.groupby("image", sort=False):
        boxes = torch.tensor(g[["x1", "y1", "x2", "y2"]].to_numpy(), dtype=torch.float32)
        scores = torch.tensor(g["conf"].to_numpy(), dtype=torch.float32)
        cls_ids = torch.tensor(pd.factorize(g["cls"])[0])
        keep = batched_nms(boxes, scores, cls_ids, iou).numpy()
        out.append(g.iloc[keep])
    return pd.concat(out, ignore_index=True)


def predict_zoom(model, images: list[Path], mode: str, imgsz: int = 640, crop_frac: float = 0.4,
                 far_pos: float = 0.6, fixed_cy: float = 0.45, conf: float = 0.001, batch: int = 8,
                 device=None, full_imgsz: int | None = None, max_h: float = 1.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """mode: full | road_zoom | fixed_zoom. 반환: (예측, 이미지별 crop 좌표)."""
    names = model.names
    is_coco = "person" in names.values()
    rows, crops = [], []
    for i in range(0, len(images), batch):
        chunk = images[i:i + batch]
        imgs = [cv2.imread(str(p)) for p in chunk]
        for p, res in zip(chunk, model.predict(imgs, imgsz=full_imgsz or imgsz, conf=conf, device=device, verbose=False)):
            rows += _to_rows(p.stem, res, names, is_coco, None)
        if mode == "full":
            continue
        tiles, boxes = [], []
        for p, im in zip(chunk, imgs):
            mask = None
            if mode == "road_zoom":
                m = cv2.imread(str(mask_path(p)), cv2.IMREAD_GRAYSCALE)
                # ultralytics가 cv2.imread를 바꿔 흑백도 (H, W, 1)로 돌려준다
                mask = m.reshape(m.shape[:2]) if m is not None else None
            box = crop_box(mask, crop_frac, far_pos, fixed_cy)
            h, w = im.shape[:2]
            x1, y1, x2, y2 = int(box[0] * w), int(box[1] * h), int(round(box[2] * w)), int(round(box[3] * h))
            tiles.append(np.ascontiguousarray(im[y1:y2, x1:x2]))
            boxes.append((x1 / w, y1 / h, x2 / w, y2 / h))
            crops.append({"image": p.stem, "cx1": x1 / w, "cy1": y1 / h, "cx2": x2 / w, "cy2": y2 / h})
        for p, res, box in zip(chunk, model.predict(tiles, imgsz=imgsz, conf=conf, device=device, verbose=False), boxes):
            # max_h: 먼(작은) 객체만 확대 결과에서 가져온다 (가까운 객체는 전체 이미지 결과로 충분)
            rows += [r for r in _to_rows(p.stem, res, names, is_coco, box) if r["y2"] - r["y1"] < max_h]
    preds = pd.DataFrame(rows, columns=COLUMNS)
    if mode != "full":
        preds = merge_nms(preds)
    return preds, pd.DataFrame(crops)
