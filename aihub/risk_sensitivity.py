"""자차 통로 위험 규칙의 임계값 민감도 (한 번에 하나씩, one-at-a-time).

기준값(rga.RISK_RULE: lat_m 2.0, edge_m 1.0, near_h 0.10, ped_height 1.7, road_thr 0.5)을 중심으로
한 변수만 바꾸고 나머지는 기준값에 고정해 다음을 본다.
  - 정답 등급 분포 (SegFormer 마스크 + 규칙): 안전/주의/위험/판단불가 비율, 기준값 대비 등급이 바뀐 보행자 비율
  - --model 을 주면 모델 도로 head 지도로 같은 규칙을 적용한 판정과 정답 등급의 일치도
    (등급 정확도, 2차 가중 kappa, 위험 recall/precision, 위험+주의 recall, 판정 쪽 판단불가 비율)
road_thr는 모델 도로 확률을 자르는 값이라 --model 이 있을 때만 의미가 있다 (SegFormer 마스크는 이미 0/1).
ped_height 1.2는 어린이 키를 가정한 값이다.

임계값을 고르는 데 쓰려면 --split val 로 돌려 Validation에서 정하고, test는 고른 값으로 최종 평가할 때만 쓴다.
이 스크립트는 값을 자동으로 고르지 않는다. 기준값은 사전에 정한 값이고, 여기서는 결과가 기준값 주변에서
얼마나 흔들리는지(강건성)를 보고한다.

    python aihub/risk_sensitivity.py --data /content/aihub_f --split val \\
        --model {RUNS}/road_head_yolov8s_i896_e50_s0/weights/best.pt@896 --device 0 --out {RESULTS}/risk_sensitivity
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eval_risk import LEVEL_NAMES, UNKNOWN, gt_levels, risk_levels, split_images

GRID = {"lat_m": [1.0, 1.5, 2.0, 2.5, 3.0],
        "edge_m": [0.5, 1.0, 1.5, 2.0],
        "near_h": [0.06, 0.08, 0.10, 0.12, 0.15],
        "ped_height": [1.2, 1.5, 1.7],
        "road_thr": [0.3, 0.4, 0.5, 0.6, 0.7]}


def levels_on(boxes_by_img: dict[str, np.ndarray], maps: dict[str, np.ndarray], idx_by_img: dict, rule) -> pd.Series:
    parts = []
    for stem, b in boxes_by_img.items():
        road = maps.get(stem)
        if road is None:
            parts.append(pd.Series(UNKNOWN, index=idx_by_img[stem]))
            continue
        lv = risk_levels(b, road, rule)["level"]
        lv.index = idx_by_img[stem]
        parts.append(lv)
    return pd.concat(parts).astype(int)


def compare(gt: pd.Series, pred: pd.Series) -> dict:
    from sklearn.metrics import cohen_kappa_score
    known = (gt >= 0) & (pred >= 0)
    g, p = gt[known].to_numpy(), pred[known].to_numpy()
    out = {"pred_unknown_rate": round(float((pred[gt >= 0] < 0).mean()), 4),
           "level_accuracy": round(float((g == p).mean()), 4) if len(g) else np.nan,
           "kappa_quadratic": round(float(cohen_kappa_score(g, p, labels=[0, 1, 2], weights="quadratic")), 4) if len(g) else np.nan}
    for k, name in [(2, "위험"), (1, "위험+주의")]:
        t, a = gt >= k, pred >= k  # 판정 쪽 판단불가는 경보 없음으로 센다
        out[f"{name}_recall"] = round(float(a[t].mean()), 4) if t.any() else np.nan
        tp, alarm = (a & t)[gt >= 0].sum(), a[gt >= 0].sum()
        out[f"{name}_precision"] = round(float(tp / alarm), 4) if alarm else np.nan
    return out


def main() -> None:
    from rga import RISK_RULE

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="val", help="임계값 결정은 val, test는 최종 보고용")
    ap.add_argument("--model", default=None, help="가중치@크기 (도로 head 모델). 정답 박스에 head 지도를 적용해 비교")
    ap.add_argument("--vars", nargs="*", default=list(GRID), help="바꿔 볼 변수")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.split == "test":
        print("[주의] test split: 결과는 최종 보고용입니다. 여기서 임계값을 고르지 마세요 (고를 때는 --split val).")
    out = args.out or args.data / "eval" / "risk_sensitivity"
    out.mkdir(parents=True, exist_ok=True)

    base = argparse.Namespace(**RISK_RULE)
    images = split_images(args.data, args.split)
    peds, seg_maps = gt_levels(args.data, args.split, images, base)
    boxes = {s: g[["x1", "y1", "x2", "y2"]].to_numpy() for s, g in peds.groupby("image")}
    index = {s: g.index for s, g in peds.groupby("image")}
    print(f"[sensitivity] {args.split}: 이미지 {len(images)}장, 보행자 {len(peds)}명, 기준값 {RISK_RULE}")

    prob = None
    if args.model:
        from ultralytics import YOLO

        from eval_risk import head_road_maps
        w, _, sz = args.model.rpartition("@") if "@" in args.model else (args.model, "", "640")
        mask_hw = next(iter(seg_maps.values())).shape
        prob = head_road_maps(YOLO(w), [p for p in images if p.stem in boxes], int(sz.partition(":")[0]), mask_hw,
                              args.batch, args.device)

    gt0 = levels_on(boxes, seg_maps, index, base)
    rows = []
    for var in args.vars:
        if var == "road_thr" and prob is None:
            print("[sensitivity] road_thr는 --model 이 있어야 의미가 있어 건너뜀")
            continue
        for v in GRID[var]:
            rule = argparse.Namespace(**{**RISK_RULE, var: v})
            gt = levels_on(boxes, seg_maps, index, rule) if var != "road_thr" else gt0
            row = {"var": var, "value": v, "is_default": v == RISK_RULE[var], "n": len(gt)}
            vc = gt.value_counts(normalize=True)
            row.update({f"gt_{LEVEL_NAMES[k]}": round(float(vc.get(k, 0)), 4) for k in (0, 1, 2, UNKNOWN)})
            row["gt_changed_vs_default"] = round(float((gt != gt0).mean()), 4)
            if prob is not None:
                pred = levels_on(boxes, {s: p >= rule.road_thr for s, p in prob.items()}, index, rule)
                row.update(compare(gt, pred))
            rows.append(row)
            print(f"[{var}={v}] " + ", ".join(f"{k}={x}" for k, x in row.items() if k not in ("var", "value")))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n== 임계값 민감도 (한 번에 하나씩, 나머지는 기준값) ==")
    print(df.to_string(index=False))
    df.to_csv(out / f"sensitivity_{args.split}.csv", index=False, encoding="utf-8-sig")
    print(f"\n[saved] {out / f'sensitivity_{args.split}.csv'}")


if __name__ == "__main__":
    main()
