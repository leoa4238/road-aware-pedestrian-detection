"""주행 경로 근처 보행자를 거리별로 얼마나 탐지하는지 모델끼리 비교한다 (조기 탐지 평가).

주행 경로 영역 (path zone):
    보행자 키를 자로 삼아 차량 중심선(이미지 가로 중앙)에서 발까지의 가로 거리를 미터로 추정한다.
        lateral_m = |foot_x - img_w / 2| / bbox_h * ped_height(1.7m)
    lateral_m <= --lat-m (기본 2.0m: 차폭 절반 약 1m + 여유 1m) 이면 주행 경로 영역 보행자.
    원근에 상관없이 같은 기준이 적용되므로 멀리 있는 보행자도 포함된다.
    가정: 카메라가 차량 중앙에 정면으로 달려 있고 도로가 곧다 (곡선 도로의 먼 보행자는 오차가 커진다).

거리 구간: bbox 높이 / 이미지 높이 (<5% 원거리, 5-10%, 10-20%, >=20% 근거리)

지표:
    recall      conf >= --conf 예측과 IoU 0.5 이상으로 매칭된 비율 (구간별)
    ped_AP50    보행자 전체 AP50 (탐지 수를 늘려 recall만 올리는 모델을 걸러내기 위해 함께 본다)
    ped_precision  conf >= --conf에서 보행자 예측 precision
    bootstrap   첫 번째 모델 대비 recall 차이의 95% 신뢰구간 (이미지 단위 paired bootstrap)

road_input 변형은 추론에 도로 마스크가 필요하므로 이 스크립트로 평가하지 않는다.

예시:
    python aihub/eval_path_recall.py --data /content/data/aihub_f \
        --models <RUNS>/baseline_yolov8s_e50_s0/weights/best.pt <RUNS>/rga_yolov8s_e50_s0/weights/best.pt \
        --out <RESULTS>/path_recall
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eval_common import CLASS_NAMES, ap50_per_class, load_gt, match, predict, split_images

SIZE_BINS = [0, 0.05, 0.10, 0.20, 1.01]
SIZE_LABELS = ["<5% (원거리)", "5-10%", "10-20%", ">=20% (근거리)"]


def pedestrian_table(gt: pd.DataFrame, lat_m: float, ped_height: float) -> pd.DataFrame:
    peds = gt[gt["cls"] == "pedestrian"].copy()
    # objects.csv의 발 위치(instance mask 최하단). 없으면 bbox 하단 중앙
    foot_x = peds["foot_x"].fillna(peds["x"] + peds["w"] / 2)
    peds["lateral_m"] = (foot_x - peds["img_w"] / 2).abs() / peds["h"].clip(lower=1) * ped_height
    peds["path_zone"] = peds["lateral_m"] <= lat_m
    peds["size_bin"] = pd.cut(peds["h_norm"], SIZE_BINS, labels=SIZE_LABELS, right=False)
    return peds


def recall_rows(peds: pd.DataFrame, detected: pd.Series, model: str) -> list[dict]:
    rows = []
    groups = [("all_pedestrians", "all", peds.index), ("path_zone", "all", peds.index[peds["path_zone"]])]
    for b in SIZE_LABELS:
        groups.append(("path_zone", b, peds.index[peds["path_zone"] & (peds["size_bin"] == b)]))
    for group, size, idx in groups:
        n = len(idx)
        rows.append({"model": model, "group": group, "size_bin": size, "n": n,
                     "detected": int(detected.loc[idx].sum()), "recall": round(float(detected.loc[idx].mean()), 4) if n else np.nan})
    return rows


def paired_bootstrap(peds: pd.DataFrame, det_a: pd.Series, det_b: pd.Series, mask: pd.Series,
                     n_boot: int, seed: int, unit: str = "image") -> tuple[float, float, float]:
    """unit(기본 image, clip이면 촬영 구간) 단위로 다시 뽑아 recall(b) - recall(a)의 점추정과 95% 구간을 낸다.
    같은 clip의 연속 프레임은 서로 비슷하므로 clip 단위가 더 보수적인(넓은) 구간을 준다."""
    sub = peds[mask]
    if sub.empty:
        return np.nan, np.nan, np.nan
    per_img = pd.DataFrame({"unit": sub[unit], "a": det_a[sub.index].astype(int), "b": det_b[sub.index].astype(int)})
    agg = per_img.groupby("unit").agg(n=("a", "size"), a=("a", "sum"), b=("b", "sum"))
    n, a, b = agg["n"].to_numpy(), agg["a"].to_numpy(), agg["b"].to_numpy()
    point = (b.sum() - a.sum()) / n.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(agg), size=(n_boot, len(agg)))
    diffs = (b[idx].sum(1) - a[idx].sum(1)) / n[idx].sum(1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True, help="첫 번째 모델이 비교 기준 (보통 baseline)")
    parser.add_argument("--split", default="test")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--lat-m", type=float, default=2.0, help="주행 경로 영역: 차량 중심선에서 가로 거리(m)")
    parser.add_argument("--ped-height", type=float, default=1.7, help="거리 환산에 쓰는 보행자 키(m)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="예: cpu, 0")
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None, help="결과 폴더 (기본: <data>/eval/path_recall)")
    args = parser.parse_args()
    out = args.out or args.data / "eval" / "path_recall"
    out.mkdir(parents=True, exist_ok=True)

    gt = load_gt(args.data, args.split)
    peds = pedestrian_table(gt, args.lat_m, args.ped_height)
    images = split_images(args.data, args.split)
    print(f"[data] {args.split}: images={len(images)} pedestrians={len(peds)} "
          f"path_zone(<= {args.lat_m}m)={int(peds['path_zone'].sum())}")

    recall_table, summary, detections = [], [], {}
    for weights in args.models:
        w = Path(weights)
        # runs/<이름>/weights/best.pt 이면 실행 이름, 아니면 파일 이름
        name = w.parent.parent.name if w.name in ("best.pt", "last.pt") and w.parent.name == "weights" else w.stem
        preds = predict(weights, images, imgsz=args.imgsz, batch=args.batch, device=args.device)
        ap = ap50_per_class(preds, gt, CLASS_NAMES)
        at_conf, matched_gt = match(preds[preds["conf"] >= args.conf].copy(), gt, 0.5)
        detected = matched_gt.loc[peds.index, "matched"].astype(bool)
        detections[name] = detected
        ped_preds = at_conf[at_conf["cls"] == "pedestrian"]
        recall_table += recall_rows(peds, detected, name)
        summary.append({"model": name, "ped_AP50": round(ap["pedestrian"], 4),
                        "ped_precision": round(float(ped_preds["tp"].mean()), 4) if len(ped_preds) else np.nan,
                        "mAP50_all": round(float(np.nanmean(list(ap.values()))), 4)})

    recall_df = pd.DataFrame(recall_table)
    summary_df = pd.DataFrame(summary)
    wide = recall_df.pivot_table(index=["group", "size_bin", "n"], columns="model", values="recall", sort=False)
    print("\n== 보행자 탐지율(recall), conf >= %.2f ==" % args.conf)
    print(wide.round(3).to_string())
    print("\n== 전체 ==\n" + summary_df.to_string(index=False))

    boot_rows = []
    names = list(detections)
    for other in names[1:]:
        masks = [("all_pedestrians", "all", pd.Series(True, index=peds.index)), ("path_zone", "all", peds["path_zone"])]
        masks += [("path_zone", b, peds["path_zone"] & (peds["size_bin"] == b)) for b in SIZE_LABELS]
        for group, size, mask in masks:
            point, lo, hi = paired_bootstrap(peds, detections[names[0]], detections[other], mask, args.boot, args.seed)
            boot_rows.append({"baseline": names[0], "model": other, "group": group, "size_bin": size,
                              "n": int(mask.sum()), "recall_diff": round(point, 4), "ci95_low": round(lo, 4),
                              "ci95_high": round(hi, 4), "significant": bool(lo > 0 or hi < 0)})
    if boot_rows:
        boot_df = pd.DataFrame(boot_rows)
        print("\n== %s 대비 recall 차이 (95%% bootstrap 구간, 0을 포함하지 않으면 유의) ==" % names[0])
        print(boot_df.drop(columns="baseline").to_string(index=False))
        boot_df.to_csv(out / "bootstrap.csv", index=False, encoding="utf-8-sig")

    recall_df.to_csv(out / "path_recall.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    peds.assign(**{f"detected_{k}": v for k, v in detections.items()}).to_csv(
        out / "pedestrians_path.csv", index=False, encoding="utf-8-sig")
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
