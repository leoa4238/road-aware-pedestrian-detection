"""블랙박스 영상에서 위험 보행자를 시간적으로 판정한다 (탐지 + 주행가능영역 + 추적 + 접근 위험).

한 프레임 판정(eval_risk.risk_levels 또는 학습형 위험도 head)에 시간 정보를 더한다.
네트워크는 한 번만 돌리고(박스 + 도로 지도 + P3 특징), 그 뒤는 가벼운 계산이라 영상에서 실시간으로 쓸 수 있다.

1. 추적       IoU 기반 tracking-by-detection (Bochinski et al., AVSS 2017) + 등속 박스 예측. 이미지 정보는 쓰지 않는다.
2. 충돌 예상 시간 (TTC)
              박스 높이 h의 팽창률로 계산한 looming TTC (Lee, 1976):  TTC = h / (dh/dt) = 1 / (d ln h / dt).
              최근 --window 초의 ln h를 직선 회귀해 기울기를 구한다. 자차 속도·카메라 정보가 필요 없다.
3. 통로 진입 시간
              ego corridor 중심선 기준 부호 있는 가로 거리(m)의 변화율 v_lat (같은 창에서 회귀).
              통로 쪽으로 다가오면 t_enter = (|가로 거리| - lat_m) / |v_lat|, 이미 통로 안이면 0.
4. 시간 위험 등급
              충돌 경로 = t_enter <= TTC  (자차가 도달하기 전에 보행자가 통로에 들어온다)
              위험(2)  충돌 경로 & TTC <= --ttc-danger (기본 2초)
              주의(1)  충돌 경로 & TTC <= --ttc-caution (기본 4초),  또는 도로 가장자리 & TTC <= --ttc-danger
              최종 등급 = max(한 프레임 등급, 시간 등급). 깜빡임을 막으려고 올라간 등급은 --hold 초 동안 유지한다.

출력 (--out 폴더):
    <이름>_risk.mp4     도로(파랑)·자차 통로(초록)·중심선과 등급별 박스 (초록 안전, 노랑 주의, 빨강 위험), TTC 표시
    <이름>_tracks.csv   프레임·추적 ID별 박스, 한 프레임 등급, TTC, 가로 거리, v_lat, t_enter, 최종 등급
    <이름>_summary.json 처리 속도(ms/프레임), 추적 수, 위험 경보 이벤트(추적별 처음 위험이 된 시각과 그때 TTC)

사용:
    python aihub/video_risk.py --weights RUNS/road_head_yolov8s_i896_e50_s0/weights/best.pt --imgsz 896 \\
        --source my_dashcam.mp4 --out results/video
    # 학습형 위험도 head로 한 프레임 판정
    python aihub/video_risk.py ... --risk-head RESULTS/risk_head/road_head_yolov8s_i896_e50_s0/risk_full.pt
    # 이미지 폴더(파일 이름의 숫자 순서)도 가능: --source frames_dir --fps 10
    # 동결한 AC-RPD 판정만 보기 (시간 정보로 등급을 바꾸지 않는다. 프레임 간격을 모르는 이미지 묶음은 이것만 의미가 있다)
    python aihub/video_risk.py ... --static-only
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

import rga
from eval_common import iou_matrix
from eval_risk import LEVELS, ego_corridor, has_road_head, letterbox_batch, prob_to_mask_size, resolve_device, risk_levels

NAMES = {0: "SAFE", 1: "CAUTION", 2: "DANGER", -1: "UNKNOWN"}  # cv2.putText는 한글을 못 그린다
COLORS = {0: (0, 200, 0), 1: (0, 215, 255), 2: (0, 0, 255), -1: (160, 160, 160)}  # BGR, 회색 = 통로 추출 실패
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# ----------------------------------------------------------------------------- 입력
def frames(source: Path, fps: float | None, stride: int, start: float, end: float | None):
    """(프레임 번호, 시각 초, BGR 이미지)와 영상 fps. 이미지 폴더면 --fps 기준 시각."""
    if source.is_dir():
        # 자연 정렬: x_F_2 가 x_F_11 보다 앞
        key = lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.stem)]
        files = sorted((p for p in source.iterdir() if p.suffix.lower() in IMG_EXT), key=key)
        rate = fps or 10.0

        def gen():
            for i, p in enumerate(files):
                t = i / rate
                if t < start or (end is not None and t > end) or i % stride:
                    continue
                yield i, t, cv2.imread(str(p))
        return gen(), rate
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(source)
    rate = fps or cap.get(cv2.CAP_PROP_FPS) or 30.0

    def gen():
        i = 0
        if start > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * rate))
            i = int(start * rate)
        try:
            while True:
                ok, im = cap.read()
                if not ok:
                    break
                t = i / rate
                if end is not None and t > end:
                    break
                if i % stride == 0:
                    yield i, t, im
                i += 1
        finally:
            cap.release()
    return gen(), rate


# ----------------------------------------------------------------------------- 네트워크 (한 번의 forward)
class FrameModel:
    """박스, 도로 확률, P3 특징을 한 번의 forward로 얻는다."""

    def __init__(self, weights: str, imgsz: int, device, half: bool, risk_head: str | None):
        from ultralytics import YOLO
        from ultralytics.utils import ops
        self.ops = ops
        self.dev = resolve_device(device)
        self.net = YOLO(weights).model.to(self.dev).eval()
        if not has_road_head(self.net):
            raise ValueError("도로 head가 있는 모델(road_head 계열)이 필요합니다")
        # road_risk 통합 학습 모델이면 네트워크 안의 위험도 head를 쓴다 (--risk-head가 우선). half 변환 전에 float로 복사
        joint = getattr(self.net, "risk_head", None)
        self.head = copy.deepcopy(joint).float().eval() if joint is not None else None
        self.half = half and self.dev.type == "cuda"
        if self.half:
            self.net.half()
        self.imgsz = imgsz
        names = self.net.names
        self.ped = [k for k, v in names.items() if v == "pedestrian"][0]
        det = self.net.model[-1]
        self.level = [float(s) for s in det.stride].index(8.0)
        self.store = {}
        det.register_forward_pre_hook(lambda m, inp: self.store.__setitem__("x", list(inp[0])))
        if risk_head:
            from risk_head import load_head
            self.head = load_head(risk_head, self.dev)

    @torch.no_grad()
    def __call__(self, im: np.ndarray, conf: float, iou: float, mask_hw):
        t, nh = letterbox_batch([im], self.imgsz, self.dev)
        if self.half:
            t = t.half()
        preds = self.net(t)
        logits = rga._ROAD_LOGITS.pop(self.net, None)
        prob = torch.sigmoid(logits.float())
        det = self.ops.non_max_suppression(preds, conf, iou, classes=[self.ped])[0].float().cpu().numpy()
        boxes = det[:, :4] / np.array([self.imgsz, nh, self.imgsz, nh], dtype=np.float32)
        road_prob = prob_to_mask_size(prob, t.shape[-2:], nh, mask_hw)[0]
        return np.clip(boxes, 0, 1), det[:, 4], road_prob, prob, nh

    @torch.no_grad()
    def learned(self, boxes: np.ndarray, prob: torch.Tensor, nh: int, road: np.ndarray, args) -> np.ndarray:
        from risk_head import predict, roi_inputs
        feat = self.store["x"][self.level].float()
        app, ctx, geo = roi_inputs(feat, prob, self.imgsz, nh, [boxes], [road], args)
        f = lambda a: torch.from_numpy(a).float().to(self.dev)
        return predict(self.head, f(app), f(ctx), f(geo))


# ----------------------------------------------------------------------------- 추적
@dataclass
class Track:
    tid: int
    box: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(4, np.float32))
    hits: int = 1
    lost: int = 0
    hist: deque = field(default_factory=lambda: deque(maxlen=300))  # (t, h, lat_signed)
    held: int = 0
    hold_until: float = -1.0
    first_danger: float | None = None

    def predicted(self) -> np.ndarray:
        return self.box + self.vel * (self.lost + 1)


class IoUTracker:
    def __init__(self, iou_thr: float, new_conf: float, max_lost: int, min_hits: int):
        self.iou_thr, self.new_conf, self.max_lost, self.min_hits = iou_thr, new_conf, max_lost, min_hits
        self.tracks: list[Track] = []
        self.next_id = 1

    def update(self, boxes: np.ndarray, confs: np.ndarray) -> list[tuple[Track, int]]:
        """반환: 이번 프레임에 박스가 붙은 (확정된 추적, 박스 번호)."""
        matched, used = [], set()
        if self.tracks and len(boxes):
            ious = iou_matrix(np.stack([tr.predicted() for tr in self.tracks]), boxes)
            rows, cols = linear_sum_assignment(-ious)
            for r, c in zip(rows, cols):
                if ious[r, c] >= self.iou_thr:
                    tr = self.tracks[r]
                    tr.vel = 0.7 * tr.vel + 0.3 * (boxes[c] - tr.box) / (tr.lost + 1)
                    tr.box, tr.hits, tr.lost = boxes[c].copy(), tr.hits + 1, 0
                    matched.append((tr, int(c)))
                    used.add(int(c))
        hit = {id(tr) for tr, _ in matched}
        for tr in self.tracks:
            if id(tr) not in hit:
                tr.lost += 1
        self.tracks = [tr for tr in self.tracks if tr.lost <= self.max_lost]
        for c in range(len(boxes)):
            if c not in used and confs[c] >= self.new_conf:
                tr = Track(self.next_id, boxes[c].copy())
                self.next_id += 1
                self.tracks.append(tr)
                matched.append((tr, c))
        return [(tr, c) for tr, c in matched if tr.hits >= self.min_hits]


# ----------------------------------------------------------------------------- 시간 위험
def slope(t: np.ndarray, y: np.ndarray) -> float:
    t = t - t.mean()
    d = (t * t).sum()
    return float((t * (y - y.mean())).sum() / d) if d > 0 else 0.0


def temporal_features(tr: Track, now: float, args) -> dict:
    """최근 --window 초의 기록으로 TTC, 가로 접근 속도, 통로 진입 시간."""
    pts = [p for p in tr.hist if now - p[0] <= args.window]
    out = {"ttc": np.inf, "v_lat": 0.0, "t_enter": np.inf}
    if len(pts) < args.min_points or pts[-1][0] - pts[0][0] < 0.5 * args.window:
        return out
    a = np.asarray(pts, dtype=np.float64)
    rate = slope(a[:, 0], np.log(np.maximum(a[:, 1], 1e-4)))  # d ln h / dt
    if rate > 1e-3:
        # 회귀 기울기는 창 가운데 시각의 TTC. 접근 속도가 일정하면 TTC는 1초에 1초씩 줄므로 현재 시각으로 옮긴다
        out["ttc"] = float(np.clip(1.0 / rate - (now - a[:, 0].mean()), 0.0, 99.0))
    lat = a[:, 2]
    ok = np.isfinite(lat)
    if ok.sum() >= args.min_points:
        v = slope(a[ok, 0], lat[ok])
        cur = lat[ok].mean() + v * (now - a[ok, 0].mean())  # 회귀선의 현재 값 (마지막 한 점보다 덜 흔들림)
        out["v_lat"] = v
        if abs(cur) <= args.lat_m:
            out["t_enter"] = 0.0
        elif cur * v < 0:  # 중심선 쪽으로 이동 중
            out["t_enter"] = (abs(cur) - args.lat_m) / abs(v)
    return out


def temporal_level(static: int, edge: bool, f: dict, args) -> int:
    if static < 0:  # 통로 추출 실패: 횡방향 거리가 없으니 시간 정보로도 판정하지 않는다
        return static
    collision = f["t_enter"] <= f["ttc"]
    if collision and f["ttc"] <= args.ttc_danger:
        lvl = 2
    elif (collision and f["ttc"] <= args.ttc_caution) or (edge and f["ttc"] <= args.ttc_danger):
        lvl = 1
    else:
        lvl = 0
    return max(static, lvl)


def apply_hold(tr: Track, level: int, now: float, hold: float) -> int:
    if now > tr.hold_until:
        tr.held = 0
    if level > 0 and level >= tr.held:
        tr.held, tr.hold_until = level, now + hold
    return max(level, tr.held) if tr.held > 0 else level  # 유지 중인 경보가 없으면 판단불가(-1)도 그대로


# ----------------------------------------------------------------------------- 그리기
def draw(im: np.ndarray, road: np.ndarray, rows: list[dict], info: str) -> np.ndarray:
    H, W = im.shape[:2]
    out = im.copy()
    road_big = cv2.resize(road.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    comp, center = ego_corridor(road)
    comp_big = cv2.resize(comp.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    tint = out.copy()
    tint[road_big] = (255, 120, 0)
    tint[comp_big] = (0, 180, 0)
    out = cv2.addWeighted(tint, 0.25, out, 0.75, 0)
    if center is not None:
        ys = np.where(comp.any(1))[0]
        if len(ys) > 1:
            sx, sy = W / road.shape[1], H / road.shape[0]
            pts = np.stack([center[ys] * sx, ys * sy], 1).astype(np.int32)
            cv2.polylines(out, [pts], False, (0, 255, 0), 2)
    for r in rows:
        x1, y1, x2, y2 = (np.array([r["x1"], r["y1"], r["x2"], r["y2"]]) * [W, H, W, H]).astype(int)
        c = COLORS[r["level"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 3 if r["level"] == 2 else 2)
        txt = f"#{r['track']} {NAMES[r['level']]}" + (" ALARM" if r.get("alarm") else "") \
            + (f" TTC {r['ttc']:.1f}s" if np.isfinite(r["ttc"]) else "")
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(out, (x1, max(y1 - th - 8, 0)), (x1 + tw + 4, max(y1, th + 8)), c, -1)
        cv2.putText(out, txt, (x1 + 2, max(y1 - 5, th + 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    n_d = sum(r["level"] == 2 for r in rows)
    cv2.rectangle(out, (0, 0), (W, 32), (0, 0, 255) if n_d else (40, 40, 40), -1)
    cv2.putText(out, info + (f"   DANGER x{n_d}" if n_d else ""), (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 255, 255), 2, cv2.LINE_AA)
    return out


# ----------------------------------------------------------------------------- 실행
def run(args) -> dict:
    model = FrameModel(args.weights, args.imgsz, args.device, args.half, args.risk_head)
    gen, rate = frames(args.source, args.fps, args.stride, args.start, args.end)
    tracker = IoUTracker(args.track_iou, args.conf, max(1, int(round(args.max_lost * rate / args.stride))), args.min_hits)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.source.stem
    writer, rows_all, ms = None, [], []
    n = 0
    for idx, now, im in gen:
        if im is None:
            continue
        if args.max_frames and n >= args.max_frames:
            break
        H, W = im.shape[:2]
        mask_hw = (int(round(640 * H / W)), 640)
        if model.dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        boxes, confs, road_prob, prob, nh = model(im, args.det_conf, args.nms_iou, mask_hw)
        road = road_prob >= args.road_thr
        static = risk_levels(boxes, road, args) if len(boxes) else None
        if len(boxes) and model.head is not None:
            static["level"] = model.learned(boxes, prob, nh, road, args)
            static.loc[~static["corridor"].astype(bool), "level"] = -1  # 통로 추출 실패는 판단불가
        if model.dev.type == "cuda":
            torch.cuda.synchronize()
        ms.append((time.perf_counter() - t0) * 1000)

        rows = []
        for tr, c in tracker.update(boxes, confs):
            s = static.iloc[c]
            tr.hist.append((now, float(boxes[c, 3] - boxes[c, 1]), float(s["lateral_signed_m"])))
            if args.static_only:  # AC-RPD 한 프레임 판정 그대로 (TTC·유지 시간 없음)
                f = {"ttc": np.inf, "v_lat": np.nan, "t_enter": np.inf}
                lvl = int(s["level"])
            else:
                f = temporal_features(tr, now, args)
                lvl = apply_hold(tr, temporal_level(int(s["level"]), bool(s["edge"]), f, args), now, args.hold)
            if lvl == 2 and tr.first_danger is None:
                tr.first_danger = now
            rows.append({"frame": idx, "t": round(now, 3), "track": tr.tid, "conf": round(float(confs[c]), 3),
                         "x1": boxes[c, 0], "y1": boxes[c, 1], "x2": boxes[c, 2], "y2": boxes[c, 3],
                         "static_level": int(s["level"]), "path": bool(s["path"]), "edge": bool(s["edge"]),
                         "alarm": bool(s["path"]) and int(s["level"]) >= 0,
                         "lateral_m": float(s["lateral_signed_m"]), "ttc": f["ttc"], "v_lat": f["v_lat"],
                         "t_enter": f["t_enter"], "level": lvl})
        rows_all += rows
        if not args.no_video:
            if writer is None:
                writer = cv2.VideoWriter(str(args.out / f"{stem}_risk.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         rate / args.stride, (W, H))
            writer.write(draw(im, road, rows, f"t={now:6.2f}s  {np.mean(ms[-30:]):.0f} ms/frame"))
        n += 1
        if n % 100 == 0:
            print(f"  {n} frames, {np.mean(ms):.1f} ms/frame")
    if writer is not None:
        writer.release()

    df = pd.DataFrame(rows_all)
    df.to_csv(args.out / f"{stem}_tracks.csv", index=False, encoding="utf-8-sig")
    events = []
    if len(df):
        for tid, g in df.groupby("track"):
            d = g[g["level"] == 2]
            if len(d):
                first = d.iloc[0]
                events.append({"track": int(tid), "first_danger_t": float(first["t"]),
                               "ttc_at_warning": None if not np.isfinite(first["ttc"]) else round(float(first["ttc"]), 2),
                               "static_was_danger": bool(first["static_level"] == 2),
                               "danger_frames": int(len(d))})
    summary = {"source": str(args.source), "weights": str(args.weights), "risk_head": args.risk_head,
               "mode": "static_only (AC-RPD)" if args.static_only else "static + temporal (TTC)",
               "frames": n, "video_fps": rate, "stride": args.stride,
               "alarm_detections": int(df["alarm"].sum()) if len(df) else 0,
               "ms_per_frame_mean": round(float(np.mean(ms)), 2) if ms else None,
               "ms_per_frame_p95": round(float(np.percentile(ms, 95)), 2) if ms else None,
               "tracks": int(df["track"].nunique()) if len(df) else 0,
               "level_frames": {LEVELS[k]: int((df["level"] == k).sum()) if len(df) else 0 for k in LEVELS},
               "unknown_frames": int((df["level"] == -1).sum()) if len(df) else 0,
               "upgraded_by_time": int((df["level"] > df["static_level"]).sum()) if len(df) else 0,
               "danger_events": events}
    (args.out / f"{stem}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True, help="도로 head가 있는 모델 (road_head 계열)")
    p.add_argument("--source", type=Path, required=True, help="영상 파일 또는 이미지 폴더")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--imgsz", type=int, default=896)
    p.add_argument("--risk-head", default=None,
                   help="학습형 위험도 head (없으면 road_risk 모델은 내장 head, 그 외는 규칙 판정)")
    p.add_argument("--fps", type=float, default=None, help="영상 fps 덮어쓰기 / 이미지 폴더의 fps")
    p.add_argument("--stride", type=int, default=1, help="N 프레임마다 처리")
    p.add_argument("--start", type=float, default=0.0, help="시작 시각 (초)")
    p.add_argument("--end", type=float, default=None, help="끝 시각 (초)")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--det-conf", type=float, default=0.1, help="추적에 넘길 박스의 최소 신뢰도")
    p.add_argument("--conf", type=float, default=0.25, help="새 추적을 시작할 신뢰도")
    p.add_argument("--nms-iou", type=float, default=0.7)
    p.add_argument("--track-iou", type=float, default=0.3)
    p.add_argument("--max-lost", type=float, default=0.5, help="이 시간(초) 동안 안 보이면 추적 종료")
    p.add_argument("--min-hits", type=int, default=2, help="이 횟수 이상 연속 탐지된 추적만 판정")
    p.add_argument("--window", type=float, default=1.0, help="TTC·접근 속도 회귀 창 (초)")
    p.add_argument("--min-points", type=int, default=4)
    p.add_argument("--ttc-danger", type=float, default=2.0)
    p.add_argument("--ttc-caution", type=float, default=4.0)
    p.add_argument("--hold", type=float, default=0.5, help="올라간 등급 유지 시간 (초)")
    p.add_argument("--lat-m", type=float, default=2.0)
    p.add_argument("--edge-m", type=float, default=1.0)
    p.add_argument("--near-h", type=float, default=0.10)
    p.add_argument("--ped-height", type=float, default=1.7)
    p.add_argument("--road-thr", type=float, default=0.5)
    p.add_argument("--device", default=None)
    p.add_argument("--half", action="store_true")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--static-only", action="store_true",
                   help="시간 등급을 끄고 AC-RPD 한 프레임 판정(경보 = path, 공간 위험 등급)만 표시")
    args = p.parse_args()
    s = run(args)
    print(json.dumps({k: v for k, v in s.items() if k != "danger_events"}, ensure_ascii=False, indent=2))
    print(f"위험 경보 이벤트 {len(s['danger_events'])}개, 저장: {args.out}")


if __name__ == "__main__":
    main()
