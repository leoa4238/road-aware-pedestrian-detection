"""학습형 위험도 추론 head: 보행자 외형 + 주변 도로 문맥 + 주행 통로 기하 정보를 결합해 위험/주의/안전을 예측한다.

규칙 판정(eval_risk.py)은 통로 중심선까지 거리 같은 기하 정보만 보고, 도로 예측이 조금만 틀려도 등급이 바뀐다.
이 head는 같은 네트워크의 특징을 함께 써서 그런 오류에 강하게 만들고, 보행자 자세·방향 같은 외형 단서도 쓸 수 있게 한다.

입력 (보행자 박스 하나마다, 탐지기와 도로 head는 고정):
    app  외형     탐지기 neck의 stride 8 특징(P3)에서 보행자 박스를 RoIAlign 7x7          (C, 7, 7)
    ctx  도로 문맥 도로 head 확률에서 발 주변 창(폭 max(3w, h), 발 위아래 0.5h)을 RoIAlign 7x7 (1, 7, 7)
    geo  통로 기하 도로 head 예측으로 뽑은 ego corridor 기준 값 (eval_risk.risk_levels)          (8,)
         가로 거리(m), 도로 경계까지 거리(m), 도로 위, 통로 위, 크기, 발 높이, 중앙에서 떨어진 정도, 도로 비율
학습 정답: 정답 박스 + SegFormer 마스크로 만든 위험 등급 (eval_risk.gt_levels). 추론에는 SegFormer가 필요 없다
           (큰 분할 모델의 판단을 단일 네트워크로 옮기는 지식 증류 형태).
학습 표본: train split의 정답 박스 + 탐지기 예측 중 정답과 IoU 0.5 이상 매칭된 박스 (추론 때 박스 오차에도 익숙해지도록).
선택: val split의 macro F1이 가장 높은 epoch.

사용:
    # 학습 (모든 입력 사용 = 제안). --use 로 ablation: geo / app,geo / ctx,geo / app,ctx,geo
    python aihub/risk_head.py --data /content/data/aihub_f \\
        --weights RUNS/road_head_yolov8s-p2_i896_e50_s0/weights/best.pt --imgsz 896 \\
        --use app,ctx,geo --out RESULTS/risk_head/risk_head_full.pt
    # 평가는 eval_risk.py:  --models <weights>@896:learned --risk-heads RESULTS/risk_head/*.pt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

import rga
from eval_common import split_images
from eval_risk import (LEVELS, gt_levels, has_road_head, letterbox_batch, match_pairs, prob_to_mask_size,
                       resolve_device, risk_levels)
from roi_zoom import predict_zoom

GEO_NAMES = ["lateral_m", "edge_dist_m", "on_road", "on_ego", "h_norm", "foot_y", "center_offset", "image_road_ratio"]
INPUTS = ("app", "ctx", "geo")


# ----------------------------------------------------------------------------- 모델
class RiskHead(nn.Module):
    def __init__(self, c_app: int, n_geo: int = len(GEO_NAMES), use: tuple[str, ...] = INPUTS, n_cls: int = 3):
        super().__init__()
        self.use = tuple(use)
        dim = 0
        if "app" in self.use:
            self.app = nn.Sequential(nn.Conv2d(c_app, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(),
                                     nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(256, 128), nn.SiLU())
            dim += 128
        if "ctx" in self.use:
            self.ctx = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.SiLU(), nn.AdaptiveAvgPool2d(3), nn.Flatten(),
                                     nn.Linear(144, 32), nn.SiLU())
            dim += 32
        if "geo" in self.use:
            self.geo = nn.Sequential(nn.Linear(n_geo, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
            dim += 32
        self.cls = nn.Sequential(nn.Linear(dim, 128), nn.SiLU(), nn.Dropout(0.2), nn.Linear(128, n_cls))

    def forward(self, app, ctx, geo):
        parts = []
        if "app" in self.use:
            parts.append(self.app(app))
        if "ctx" in self.use:
            parts.append(self.ctx(ctx))
        if "geo" in self.use:
            parts.append(self.geo(geo))
        return self.cls(torch.cat(parts, 1))


# ----------------------------------------------------------------------------- 특징 추출
def geo_features(boxes: np.ndarray, road: np.ndarray, args) -> np.ndarray:
    lv = risk_levels(boxes, road, args)
    h = boxes[:, 3] - boxes[:, 1]
    return np.stack([
        np.minimum(lv["lateral_m"].to_numpy(dtype=float), 10) / 10,
        np.minimum(lv["edge_dist_m"].to_numpy(dtype=float), 5) / 5,
        lv["on_road"].to_numpy(dtype=float),
        lv["on_ego"].to_numpy(dtype=float),
        np.clip(h * 5, 0, 2),
        boxes[:, 3],
        np.abs((boxes[:, 0] + boxes[:, 2]) / 2 - 0.5) * 2,
        np.full(len(boxes), road.mean()),
    ], 1).astype(np.float32)


@torch.no_grad()
def roi_inputs(feat: torch.Tensor, prob: torch.Tensor, imgsz: int, nh: int, boxes: list[np.ndarray],
               roads: list[np.ndarray], args) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """한 batch의 head 입력. feat: P3 특징 (B, C, H/8, W/8), prob: 도로 확률 (B, 1, h, w),
    boxes[k]: 이미지 k의 정규화 xyxy, roads[k]: 이미지 k의 이진 도로 지도 (geo 계산용)."""
    dev = feat.device
    r_stride = imgsz / prob.shape[-1]
    rois, crois, geos = [], [], []
    for k, b in enumerate(boxes):
        b = b.astype(np.float32)
        x1, y1, x2, y2 = b[:, 0] * imgsz, b[:, 1] * nh, b[:, 2] * imgsz, b[:, 3] * nh
        rois.append(np.stack([np.full(len(b), k), x1, y1, x2, y2], 1))
        w, h, cx = x2 - x1, y2 - y1, (x1 + x2) / 2
        wc = np.maximum(3 * w, h)
        crois.append(np.stack([np.full(len(b), k), cx - wc / 2, y2 - 0.5 * h, cx + wc / 2, y2 + 0.5 * h], 1))
        geos.append(geo_features(b, roads[k], args))
    rois = torch.from_numpy(np.concatenate(rois)).float().to(dev)
    crois = torch.from_numpy(np.concatenate(crois)).float().to(dev)
    app = roi_align(feat, rois, 7, 1 / 8, 2, True).half().cpu().numpy()
    ctx = roi_align(prob, crois, 7, 1 / r_stride, 2, True).half().cpu().numpy()
    return app, ctx, np.concatenate(geos)


@torch.no_grad()
def extract(net, images: list[Path], boxes_by_stem: dict[str, np.ndarray], imgsz: int, mask_hw: tuple[int, int],
            args, batch: int, device) -> dict[str, np.ndarray]:
    """boxes_by_stem의 박스(정규화 xyxy)마다 app/ctx/geo 특징. 반환 배열은 stem 순서 → 박스 순서로 이어 붙인 것."""
    if not has_road_head(net):
        raise ValueError("위험도 head는 도로 head가 있는 모델에만 붙일 수 있습니다")
    dev = resolve_device(device)
    net.to(dev).eval()
    det = net.model[-1]
    level = [float(s) for s in det.stride].index(8.0)  # P3
    store = {}
    # Detect가 입력 리스트를 제자리에서 바꾸므로 복사해 둔다
    hook = det.register_forward_pre_hook(lambda m, inp: store.__setitem__("x", list(inp[0])))
    apps, ctxs, geos = [], [], []
    todo = [p for p in images if p.stem in boxes_by_stem and len(boxes_by_stem[p.stem])]
    try:
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            t, nh = letterbox_batch([cv2.imread(str(p)) for p in chunk], imgsz, dev)
            net(t)
            logits = rga._ROAD_LOGITS.pop(net, None)
            prob = torch.sigmoid(logits.float())
            feat = store["x"][level].float()
            maps = prob_to_mask_size(prob, t.shape[-2:], nh, mask_hw)
            a, c, g = roi_inputs(feat, prob, imgsz, nh, [boxes_by_stem[p.stem] for p in chunk],
                                 [m >= args.road_thr for m in maps], args)
            apps.append(a)
            ctxs.append(c)
            geos.append(g)
    finally:
        hook.remove()
    order = [(p.stem, j) for p in todo for j in range(len(boxes_by_stem[p.stem]))]
    return {"app": np.concatenate(apps), "ctx": np.concatenate(ctxs), "geo": np.concatenate(geos), "order": order}


def build_samples(yolo, data: Path, split: str, imgsz: int, args) -> dict[str, np.ndarray]:
    """정답 박스 + 정답과 매칭된 예측 박스, 라벨은 정답 위험 등급."""
    images = split_images(data, split)
    if args.limit:
        images = images[:args.limit]
    peds, seg_maps = gt_levels(data, split, images, args)
    mask_hw = next(iter(seg_maps.values())).shape
    preds, _ = predict_zoom(yolo, images, "full", imgsz=imgsz, conf=args.conf, batch=args.batch, device=args.device)
    pp = preds[preds["cls"] == "pedestrian"].sort_values("conf", ascending=False).reset_index(drop=True)
    pp["gt_idx"] = match_pairs(pp, peds, 0.5)
    pp = pp[pp["gt_idx"] >= 0]
    boxes, labels = {}, {}
    for stem, g in peds.groupby("image"):
        mp = pp[pp["image"] == stem]
        boxes[stem] = np.concatenate([g[["x1", "y1", "x2", "y2"]].to_numpy(), mp[["x1", "y1", "x2", "y2"]].to_numpy()])
        labels[stem] = np.concatenate([g["level"].to_numpy(), peds.loc[mp["gt_idx"], "level"].to_numpy()])
    feats = extract(yolo.model, images, boxes, imgsz, mask_hw, args, args.batch, args.device)
    feats["y"] = np.array([labels[s][j] for s, j in feats["order"]], dtype=np.int64)
    print(f"[samples] {split}: {len(feats['y'])}개 (정답 {len(peds)} + 매칭 예측 {len(pp)})  "
          + "  ".join(f"{LEVELS[k]} {int((feats['y'] == k).sum())}" for k in LEVELS))
    return feats


# ----------------------------------------------------------------------------- 학습
def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    f1 = []
    for k in LEVELS:
        tp = ((p == k) & (y == k)).sum()
        prec, rec = tp / max((p == k).sum(), 1), tp / max((y == k).sum(), 1)
        f1.append(0.0 if tp == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(f1))


def to_tensors(f: dict, dev) -> tuple[torch.Tensor, ...]:
    return (torch.from_numpy(f["app"]).float().to(dev), torch.from_numpy(f["ctx"]).float().to(dev),
            torch.from_numpy(f["geo"]).float().to(dev), torch.from_numpy(f["y"]).to(dev))


@torch.no_grad()
def predict(head: RiskHead, app, ctx, geo, bs: int = 1024) -> np.ndarray:
    head.eval()
    out = [head(app[i:i + bs], ctx[i:i + bs], geo[i:i + bs]).argmax(1).cpu() for i in range(0, len(geo), bs)]
    return torch.cat(out).numpy() if out else np.zeros(0, dtype=np.int64)


def train(args) -> None:
    from ultralytics import YOLO

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    yolo = YOLO(args.weights)
    t0 = time.time()
    tr = build_samples(yolo, args.data, "train", args.imgsz, args)
    va = build_samples(yolo, args.data, "val", args.imgsz, args)
    print(f"[extract] {time.time() - t0:.0f}s")
    dev = resolve_device(args.device)
    a_tr, c_tr, g_tr, y_tr = to_tensors(tr, dev)
    a_va, c_va, g_va, y_va = to_tensors(va, dev)
    use = tuple(u for u in args.use.split(",") if u)
    head = RiskHead(a_tr.shape[1], g_tr.shape[1], use).to(dev)
    counts = torch.bincount(y_tr, minlength=3).float()
    weight = (counts.sum() / (3 * counts.clamp(min=1))).to(dev)  # 클래스 비율 역수 가중치
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    best, best_state, log = -1.0, None, []
    n = len(y_tr)
    for ep in range(args.epochs):
        head.train()
        perm = torch.randperm(n, device=dev)
        total = 0.0
        for i in range(0, n, args.bs):
            idx = perm[i:i + args.bs]
            loss = F.cross_entropy(head(a_tr[idx], c_tr[idx], g_tr[idx]), y_tr[idx], weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        sched.step()
        pv = predict(head, a_va, c_va, g_va)
        f1, acc = macro_f1(va["y"], pv), float((pv == va["y"]).mean())
        log.append({"epoch": ep + 1, "loss": total / n, "val_macro_f1": f1, "val_acc": acc})
        if f1 > best:
            best, best_state = f1, {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  epoch {ep + 1:3d}  loss {total / n:.4f}  val macro-F1 {f1:.4f}  acc {acc:.4f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "c_app": a_tr.shape[1], "n_geo": g_tr.shape[1], "use": use,
                "geo_names": GEO_NAMES, "weights": str(args.weights), "imgsz": args.imgsz,
                "rule": {k: getattr(args, k) for k in ("lat_m", "edge_m", "near_h", "ped_height", "road_thr")},
                "val_macro_f1": best}, args.out)
    pd.DataFrame(log).to_csv(args.out.with_suffix(".csv"), index=False)
    print(f"[saved] {args.out}  (best val macro-F1 {best:.4f}, use={','.join(use)})")
    print(json.dumps({"use": use, "best_val_macro_f1": round(best, 4), "train_samples": n,
                      "params": sum(p.numel() for p in head.parameters())}, ensure_ascii=False))


# ----------------------------------------------------------------------------- eval_risk.py에서 쓰는 추론
def load_head(path: str | Path, dev) -> RiskHead:
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    head = RiskHead(ck["c_app"], ck["n_geo"], tuple(ck["use"]))
    head.load_state_dict(ck["state"])
    return head.to(dev).eval()


def learned_levels(yolo, head_path, images: list[Path], pp: pd.DataFrame, imgsz: int, mask_hw, prob, args,
                   batch: int, device) -> pd.Series:
    """pp(보행자 예측)의 각 행에 학습형 head의 판정 등급. prob는 쓰지 않고 head 입력은 네트워크에서 다시 뽑는다."""
    dev = resolve_device(device)
    head = load_head(head_path, dev)
    boxes = {stem: g[["x1", "y1", "x2", "y2"]].to_numpy() for stem, g in pp.groupby("image")}
    rows = {stem: g.index.to_numpy() for stem, g in pp.groupby("image")}
    f = extract(yolo.model, images, boxes, imgsz, mask_hw, args, batch, device)
    pred = predict(head, torch.from_numpy(f["app"]).float().to(dev), torch.from_numpy(f["ctx"]).float().to(dev),
                   torch.from_numpy(f["geo"]).float().to(dev))
    out = pd.Series(0, index=pp.index, dtype=int)
    out[[rows[s][j] for s, j in f["order"]]] = pred
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", required=True, help="도로 head가 있는 탐지 모델 (road_head 계열)")
    parser.add_argument("--imgsz", type=int, default=896)
    parser.add_argument("--use", default="app,ctx,geo", help="쉼표로 구분: app, ctx, geo (ablation)")
    parser.add_argument("--out", type=Path, required=True, help="체크포인트 경로 (.pt)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--bs", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--conf", type=float, default=0.25, help="학습 표본으로 쓸 예측 박스의 신뢰도 기준")
    parser.add_argument("--lat-m", type=float, default=2.0)
    parser.add_argument("--edge-m", type=float, default=1.0)
    parser.add_argument("--near-h", type=float, default=0.10)
    parser.add_argument("--ped-height", type=float, default=1.7)
    parser.add_argument("--road-thr", type=float, default=0.5)
    parser.add_argument("--batch", type=int, default=8, help="특징 추출 이미지 batch")
    parser.add_argument("--limit", type=int, default=0, help="split당 이미지 수 제한 (빠른 점검용)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    bad = set(args.use.split(",")) - set(INPUTS)
    if bad:
        parser.error(f"--use 에 알 수 없는 입력: {bad}")
    train(args)


if __name__ == "__main__":
    main()
