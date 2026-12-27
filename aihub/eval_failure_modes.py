"""생활도로 실패 유형별 보행자 탐지율로 추론 방법(또는 모델)을 비교한다.

생활도로 실패 유형 (test 보행자 기준, baseline 분석에서 미탐이 몰린 곳):
    path_zone x 거리   차량 중심선 ±2m 안 보행자 (eval_path_recall.py와 같은 정의), 거리 구간별
    vehicle_occluded   승용차·트럭/버스 정답 박스와 20% 이상 겹친 보행자 (노상주차·정차 차량 가림의 근사)
    road_boundary      발 위치가 차도도 보도도 아닌 곳 (건물 앞, 주차 공간, 골목 입구 등; objects_road.csv foot_zone=other)
    sidewalk           발 위치가 보도

방법 (--methods, 쉼표로 구분):
    full@640       전체 이미지 1회 (기준)
    full@896       전체 이미지를 크게 1회 (연산량 약 2배, 같은 연산량 대조군)
    full@1280      원본 해상도 1회 (연산량 약 4배)
    fixed_zoom@640 전체 + 이미지 중앙 고정 영역 확대 (연산량 2배)
    road_zoom@640  전체 + 도로 기반 영역 확대 (연산량 2배, 제안)

학습한 모델끼리 비교 (--models, 가중치@추론크기, 첫 번째가 기준):
    python aihub/eval_failure_modes.py --data D:/nonmoon/work/data/aihub_f         --models runs/baseline_yolov8s_e50_s0/weights/best.pt@640                  runs/road_head_yolov8s-p2_i896_e50_s0/weights/best.pt@896 --out results/failure_modes_models

예시:
    python aihub/eval_failure_modes.py --data D:/nonmoon/work/data/aihub_f \
        --weights D:/nonmoon/work/weights/yolov8s_baseline_best.pt --out D:/nonmoon/work/results/roi_zoom
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from eval_common import CLASS_NAMES, ap50_per_class, load_gt, match, split_images
from eval_path_recall import SIZE_LABELS, paired_bootstrap, pedestrian_table
from roi_zoom import predict_zoom


def add_failure_modes(peds: pd.DataFrame, gt: pd.DataFrame, data: Path) -> pd.DataFrame:
    veh = gt[gt["cls"].isin(["car", "truck_bus"])]
    by_img = {k: g[["x1", "y1", "x2", "y2"]].to_numpy() for k, g in veh.groupby("image")}
    overlap = []
    for r in peds.itertuples():
        v = by_img.get(r.image)
        if v is None:
            overlap.append(0.0)
            continue
        ix = np.clip(np.minimum(r.x2, v[:, 2]) - np.maximum(r.x1, v[:, 0]), 0, None)
        iy = np.clip(np.minimum(r.y2, v[:, 3]) - np.maximum(r.y1, v[:, 1]), 0, None)
        overlap.append(float((ix * iy).max() / max((r.x2 - r.x1) * (r.y2 - r.y1), 1e-9)))
    peds = peds.copy()
    peds["veh_overlap"] = overlap
    road_csv = data / "objects_road.csv"
    if road_csv.exists():
        road = pd.read_csv(road_csv, usecols=["image", "obj_idx", "foot_zone"])
        road["image"] = road["image"].astype(str)
        road = road.drop_duplicates(["image", "obj_idx"])
        peds = peds.reset_index().merge(road, on=["image", "obj_idx"], how="left").set_index("index")
    return peds


def groups(peds: pd.DataFrame) -> list[tuple[str, str, pd.Series]]:
    out = [("all_pedestrians", "all", pd.Series(True, index=peds.index)),
           ("path_zone", "all", peds["path_zone"])]
    out += [("path_zone", b, peds["path_zone"] & (peds["size_bin"] == b)) for b in SIZE_LABELS]
    out.append(("vehicle_occluded", "all", peds["veh_overlap"] >= 0.2))
    out.append(("vehicle_occluded", "5-10%", (peds["veh_overlap"] >= 0.2) & (peds["size_bin"] == "5-10%")))
    if "foot_zone" in peds:
        out.append(("road_boundary", "all", peds["foot_zone"] == "other"))
        out.append(("sidewalk", "all", peds["foot_zone"] == "sidewalk"))
    out.append(("size_only", "<5% (원거리)", peds["size_bin"] == SIZE_LABELS[0]))
    out.append(("size_only", "5-10%", peds["size_bin"] == "5-10%"))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", default=None, help="--methods 비교에 쓸 가중치 하나")
    parser.add_argument("--models", nargs="+", default=None,
                        help="학습한 모델끼리 비교: 가중치@추론크기 여러 개 (첫 번째가 기준). 주면 --methods 무시")
    parser.add_argument("--methods", default="full@640,full@896,full@1280,fixed_zoom@640,road_zoom@640")
    parser.add_argument("--split", default="test")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--crop-frac", type=float, default=0.4, help="확대 영역 폭 / 이미지 폭")
    parser.add_argument("--far-pos", type=float, default=0.6, help="경로 먼 끝이 crop 높이의 어디에 오게 할지 (0=위, 1=아래)")
    parser.add_argument("--fixed-cy", type=float, default=0.45, help="고정 확대 영역의 세로 중심")
    parser.add_argument("--zoom-max-h", type=float, default=1.0, help="확대 영역 결과 중 이 높이(이미지 비율) 미만만 사용")
    parser.add_argument("--lat-m", type=float, default=2.0)
    parser.add_argument("--ped-height", type=float, default=1.7)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or args.data / "eval" / "failure_modes"
    out.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    # (이름, 모델, 방법, crop 크기, 전체 크기)
    jobs = []
    if args.models:
        for spec in args.models:
            w, _, sz = spec.rpartition("@") if "@" in spec else (spec, "", "640")
            m = YOLO(w)
            wp = Path(w)  # runs/<실험 이름>/weights/best.pt 이면 실험 이름, 아니면 파일 이름
            label = f"{wp.parent.parent.name if wp.parent.name == 'weights' else wp.stem}@{sz}"
            jobs.append((label, m, "full", int(sz), int(sz)))
    else:
        if not args.weights:
            parser.error("--weights 또는 --models 중 하나가 필요합니다")
        model = YOLO(str(args.weights))
        for spec in args.methods.split(","):
            # 형식: 방법@crop_imgsz[:전체_imgsz]  예) road_zoom@640:896 = 전체 896 + 확대 영역 640
            mode, sizes = spec.split("@")
            imgsz, _, fsz = sizes.partition(":")
            jobs.append((spec, model, mode, int(imgsz), int(fsz) if fsz else int(imgsz)))

    gt = load_gt(args.data, args.split)
    peds = add_failure_modes(pedestrian_table(gt, args.lat_m, args.ped_height), gt, args.data)
    images = split_images(args.data, args.split)
    grp = groups(peds)
    print(f"[data] {args.split}: images={len(images)} pedestrians={len(peds)}")
    for g, s, m in grp:
        print(f"  {g:17s} {s:12s} n={int(m.sum())}")

    # 예측을 한 번만 매칭해 두면 어떤 신뢰도 기준에서도 탐지 여부를 바로 계산할 수 있다
    # (신뢰도 내림차순 greedy 매칭이므로, 기준 t 이상 예측만으로 매칭한 결과 = matched_conf >= t)
    runs = {}
    for spec, model, mode, imgsz, full_imgsz in jobs:
        t0 = time.time()
        preds, crops = predict_zoom(model, images, mode, imgsz=imgsz, crop_frac=args.crop_frac,
                                    far_pos=args.far_pos, fixed_cy=args.fixed_cy, batch=args.batch, device=args.device,
                                    full_imgsz=full_imgsz, max_h=args.zoom_max_h)
        sec = time.time() - t0
        if len(crops):
            crops.to_csv(out / f"crops_{mode}.csv", index=False)
        preds.to_csv(out / f"preds_{spec.replace('@', '_').replace(':', '-')}.csv", index=False)
        ap = ap50_per_class(preds, gt, CLASS_NAMES)
        mp, mg = match(preds.copy(), gt, 0.5)
        runs[spec] = {"ped_preds": mp[mp["cls"] == "pedestrian"][["conf", "tp"]],
                      "matched_conf": mg.loc[peds.index, "matched_conf"].fillna(-1.0),
                      "ap": ap, "sec": sec, "cost": (full_imgsz / 640) ** 2 + (0 if mode == "full" else (imgsz / 640) ** 2),
                      "gflops": round(get_flops(model.model, full_imgsz), 1) if mode == "full" else np.nan}
        print(f"[done] {spec}: {sec:.0f}s, ped_AP50={ap['pedestrian']:.4f}")

    base = list(runs)[0]
    bp = runs[base]["ped_preds"]
    base_fp = int(((bp["conf"] >= args.conf) & ~bp["tp"]).sum())

    def fp_matched_thr(pp: pd.DataFrame) -> float:
        """보행자 오탐 수가 기준 방법(conf=args.conf)의 오탐 수 이하가 되는 가장 낮은 신뢰도 기준."""
        pp = pp.sort_values("conf", ascending=False)
        fp = np.cumsum(~pp["tp"].to_numpy())
        ok = np.where(fp <= base_fp)[0]
        return float(pp["conf"].iloc[ok[-1]]) if len(ok) else 1.0

    points = {"conf%.2f" % args.conf: {s: args.conf for s in runs},
              "same_false_pos": {s: (args.conf if s == base else fp_matched_thr(r["ped_preds"])) for s, r in runs.items()}}
    summary, rec_rows, boot = [], [], []
    for point, thr in points.items():
        det = {s: runs[s]["matched_conf"] >= thr[s] for s in runs}
        for s, r in runs.items():
            pp = r["ped_preds"][r["ped_preds"]["conf"] >= thr[s]]
            summary.append({"point": point, "method": s, "conf_thr": round(thr[s], 4), "rel_cost": round(r["cost"], 2), "GFLOPs": r["gflops"],
                            "sec_per_img": round(r["sec"] / len(images), 4), "ped_AP50": round(r["ap"]["pedestrian"], 4),
                            "ped_precision": round(float(pp["tp"].mean()), 4) if len(pp) else np.nan,
                            "ped_false_pos": int((~pp["tp"]).sum()),
                            "mAP50_all": round(float(np.nanmean(list(r["ap"].values()))), 4)})
            for g, sz, m in grp:
                n = int(m.sum())
                rec_rows.append({"point": point, "method": s, "group": g, "size_bin": sz, "n": n,
                                 "recall": round(float(det[s][m].mean()), 4) if n else np.nan})
        for s in list(runs)[1:]:
            for g, sz, m in grp:
                pt, lo, hi = paired_bootstrap(peds, det[base], det[s], m, args.boot, args.seed)
                boot.append({"point": point, "vs": base, "method": s, "group": g, "size_bin": sz, "n": int(m.sum()),
                             "recall_diff": round(pt, 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4),
                             "significant": bool(lo > 0 or hi < 0)})
        peds[[f"det_{point}_{s}" for s in runs]] = np.column_stack([det[s].to_numpy() for s in runs])

    rec = pd.DataFrame(rec_rows)
    summ = pd.DataFrame(summary)
    bdf = pd.DataFrame(boot)
    for point in points:
        wide = rec[rec["point"] == point].pivot_table(index=["group", "size_bin", "n"], columns="method",
                                                       values="recall", sort=False)[list(runs)]
        title = (f"conf >= {args.conf:.2f}" if point != "same_false_pos"
                 else f"보행자 오탐 수를 {base}와 같게({base_fp}개) 맞춘 기준")
        print(f"\n== 생활도로 실패 유형별 보행자 탐지율, {title} ==")
        print(wide.round(3).to_string())
        print(summ[summ["point"] == point].drop(columns="point").to_string(index=False))
        if len(bdf):
            print(f"\n-- {base} 대비 차이 (95% bootstrap) --")
            print(bdf[bdf["point"] == point].drop(columns=["point", "vs"]).to_string(index=False))
    if len(bdf):
        bdf.to_csv(out / "bootstrap.csv", index=False, encoding="utf-8-sig")
    rec.to_csv(out / "recall.csv", index=False, encoding="utf-8-sig")
    summ.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    peds.to_csv(out / "pedestrians.csv", index=False, encoding="utf-8-sig")
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
