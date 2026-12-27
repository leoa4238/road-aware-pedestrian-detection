"""고정 중심선(M2)과 적응형 통로(M5)의 경보가 갈린 보행자를 세고, 그 장면을 그림으로 저장한다 (RQ1 정성 분석).

7-9(eval_corridor_baselines.py)와 같은 정의, 같은 도로 head 지도, 같은 사람 라벨을 쓴다. 새 학습·임계값 변경 없음.
골라 보여 주지 않도록, 판정이 갈린 보행자를 **전부** 세어 표로 내고(어느 쪽이 사람 Q2와 맞았는지),
그림은 갈린 사례 전부를 저장한다. 논문에는 두 방향(적응형만 맞음 / 고정만 맞음)에서 각각 대표 사례를 고르고 개수를 함께 적는다.

그림 (원본 해상도)
    파랑 = 도로 마스크 R, 초록 = 통로 성분 C*, 초록 실선 = 적응형 중심선 c(y), 흰 점선 = 고정 중심선 x = W/2
    분홍 상자 = 대상 보행자. 발 높이의 가로 막대 = 각 중심선 기준 ±2 m 근사 범위 (초록 = 적응형, 흰색 = 고정)
    위 띠: FIXED(M2) / ADAPTIVE(M5) 경보 여부와 사람 Q2 답
그림에는 AI-Hub 이미지가 들어 있으므로 Drive에만 두고 외부에 공유하지 않는다.

출력 (--out)
    discordant_summary.csv  두 방식 x 사람 답 교차표 (갈린 사례 수, 어느 쪽이 맞았는지)
    cases.csv               보행자별 M2, M5, Q2, 층, clip
    adaptive_right/*.jpg    M5만 사람과 맞은 사례
    fixed_right/*.jpg       M2만 사람과 맞은 사례

    python aihub/fig_corridor_cases.py --data /content/data/aihub_f --out {RESULTS}/corridor_cases \\
        --items {DRIVE_DIR}/human_labels_v2_agreement/agreement_v2_items.csv \\
        --model {RUNS}/road_head_yolov8s_i896_e50_s0/weights/best.pt@896 --device 0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from eval_common import split_images
from eval_corridor_baselines import factors
from eval_risk import ego_corridor, head_road_maps
from human_label import rule_args
from make_road_masks import imread, imwrite

ANS = {1: "YES", 0: "NO", -1: "UNSURE"}


def dashed_vline(im, x, y0, y1, color, seg=14, gap=10, th=2):
    for y in range(int(y0), int(y1), seg + gap):
        cv2.line(im, (int(x), y), (int(x), min(int(y1), y + seg)), color, th, cv2.LINE_AA)


def render(im: np.ndarray, road: np.ndarray, box, m2: float, m5: float, q2: int, lat_m: float, ped_h: float) -> np.ndarray:
    H, W = im.shape[:2]
    h, w = road.shape
    sx, sy = W / w, H / h
    comp, center = ego_corridor(road)
    out = im.copy()
    tint = out.copy()
    tint[cv2.resize(road.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)] = (255, 120, 0)
    tint[cv2.resize(comp.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)] = (0, 180, 0)
    out = cv2.addWeighted(tint, 0.3, out, 0.7, 0)
    rows = np.where(comp.any(1))[0]
    top = rows.min() * sy if len(rows) else H * 0.4
    dashed_vline(out, W / 2, top, H, (255, 255, 255))
    if center is not None and len(rows) > 1:
        pts = np.stack([center[rows] * sx, rows * sy], 1).astype(np.int32)
        cv2.polylines(out, [pts], False, (0, 255, 0), 3, cv2.LINE_AA)
    x1, y1, x2, y2 = box
    bx = np.array([x1 * W, y1 * H, x2 * W, y2 * H]).astype(int)
    cv2.rectangle(out, (bx[0], bx[1]), (bx[2], bx[3]), (255, 0, 255), 3)
    # 발 높이에서 ±lat_m 근사 범위 (보행자 키 ped_h 가정: 1 m = hp / ped_h 픽셀)
    hp = (y2 - y1) * H
    half = lat_m / ped_h * hp
    fy = int(y2 * H)
    cv2.line(out, (int(W / 2 - half), fy + 6), (int(W / 2 + half), fy + 6), (255, 255, 255), 3)
    if center is not None:
        cx = center[int(np.clip(y2 * h, 0, h - 1))] * sx
        cv2.line(out, (int(cx - half), fy - 6), (int(cx + half), fy - 6), (0, 255, 0), 3)
    yn = lambda v: "ALARM" if v == 1 else "no alarm"
    txt = f"FIXED(M2): {yn(m2)}   ADAPTIVE(M5): {yn(m5)}   HUMAN Q2: {ANS.get(int(q2), q2)}"
    cv2.rectangle(out, (0, 0), (W, 40), (30, 30, 30), -1)
    cv2.putText(out, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--items", type=Path, required=True, help="human_label2 agree 가 저장한 agreement_v2_items.csv")
    ap.add_argument("--model", required=True, help="도로 head 가중치@크기")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-images", action="store_true", help="표만 낸다")
    args = ap.parse_args()
    r = rule_args()

    items = pd.read_csv(args.items, dtype={"image": str, "ped_id": str, "clip": str}, encoding="utf-8-sig")
    by_stem = {p.stem: p for p in split_images(args.data, args.split)}
    stems = sorted(s for s in set(items["image"]) if s in by_stem)
    from ultralytics import YOLO
    w, _, sz = args.model.rpartition("@")
    prob = head_road_maps(YOLO(w), [by_stem[s] for s in stems], int(sz or 896), (360, 640), args.batch, args.device)
    maps = {s: p >= r.road_thr for s, p in prob.items()}

    parts = []
    for stem, g in items.groupby("image"):
        if stem not in maps:
            continue
        f = factors(g[["x1", "y1", "x2", "y2"]].to_numpy(), maps[stem], r)[["M2", "M5"]]
        f.index = g.index
        parts.append(f)
    df = pd.concat([items, pd.concat(parts)], axis=1)
    df = df[(df["q2"] >= 0) & df["M5"].notna() & df["M2"].notna()].copy()
    df["M2_right"] = df["M2"] == df["q2"]
    df["M5_right"] = df["M5"] == df["q2"]
    df["case"] = np.select([df["M2"] == df["M5"], df["M5_right"]], ["same", "adaptive_right"], "fixed_right")

    rows = []
    for name, g in (("판정 같음", df[df["case"] == "same"]),
                    ("M5만 맞음 (적응형만 사람과 일치)", df[df["case"] == "adaptive_right"]),
                    ("M2만 맞음 (고정만 사람과 일치)", df[df["case"] == "fixed_right"])):
        rows.append({"구분": name, "n": len(g),
                     "사람 Q2 예": int((g["q2"] == 1).sum()), "사람 Q2 아니오": int((g["q2"] == 0).sum()),
                     "M5 경보": int((g["M5"] == 1).sum()), "M2 경보": int((g["M2"] == 1).sum())})
    summ = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"== 고정 중심선(M2) vs 적응형(M5), 사람 Q2 기준 (n = {len(df)}) ==")
    print(summ.to_string(index=False))
    if "stratum" in df:
        print("\n== 갈린 사례의 층 ==")
        print(pd.crosstab(df.loc[df["case"] != "same", "case"], df.loc[df["case"] != "same", "stratum"]).to_string())
    summ.to_csv(args.out / "discordant_summary.csv", index=False, encoding="utf-8-sig")
    keep = [c for c in ("ped_id", "image", "clip", "stratum", "q1", "q2", "M2", "M5", "case") if c in df]
    df[keep].to_csv(args.out / "cases.csv", index=False, encoding="utf-8-sig")

    if not args.no_images:
        for case in ("adaptive_right", "fixed_right"):
            (args.out / case).mkdir(exist_ok=True)
            for row in df[df["case"] == case].itertuples():
                im = imread(by_stem[row.image])
                if im is None:
                    continue
                fig = render(im, maps[row.image], (row.x1, row.y1, row.x2, row.y2), row.M2, row.M5, row.q2,
                             r.lat_m, r.ped_height)
                imwrite(args.out / case / f"{row.ped_id.replace('#', '_p')}.jpg", fig)
    print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()
