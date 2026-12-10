"""경보 기준 비교 (RQ1): 도로 전체 / 고정형 통로 / 적응형 통로. 적응형의 효과와 "경보 영역을 좁힌 효과"를 나눈다.

이 스크립트는 새 모델을 학습하지 않고, 등급 규칙이나 임계값도 바꾸지 않는다. 같은 정답 박스, 같은 도로 지도,
같은 사람 라벨(2차 본 평가 Q1, Q2) 위에서 경보 기준만 바꿔 비교한다.

비교 방식 (결과를 보기 전에 정한 정의, 2026-12-10. 임계값은 모두 기존 RISK_RULE 그대로: 창 점유율 0.2, lat_m 2.0, 키 1.7 m)
    M0 도로 전체         on_road: 발 주변 창의 20% 이상이 도로 (도로 마스크 R 전체)
    M1 고정 사다리꼴     발 위치가 영상 고정 사다리꼴 안 (compare_risk_definitions.py 초기값: 소실선 0.45, 하단 반폭 0.30,
                         소실선 반폭 0.03). 초기 탐색 때 정한 값이며 여기서 바꾸지 않는다. 픽셀 기준이라 거리 환산이 없다.
    M2 고정 중심선       on_road 이고, 영상 가운데 세로선(x = W/2)까지의 가로 근사 거리 <= 2 m
                         → 제안과 같은 거리 규칙, 같은 도로 마스크. 중심선만 고정. (주 비교 대상)
    M3 연결 성분만       on_ego: 발 주변 창의 20% 이상이 선택된 연결 성분 C (거리 조건 없음)
    M4 성분 + 고정 중심선 on_ego 이고, x = W/2 까지의 가로 근사 거리 <= 2 m
    M5 적응형 통로 (제안) path: on_ego 이고, 행별 중심선 c(y)까지의 가로 근사 거리 <= 2 m

읽는 법 (사전에 정한 해석)
    주 비교 M5 − M2: 같은 거리 규칙과 같은 마스크에서 "도로를 따르는 통로(성분 + 행별 중심선)"가 "직선 고정 중심선"보다
        사람 판단에 더 맞는가. 경보 비율(alarm_rate)을 같이 보아 단순히 경보를 덜 낸 효과인지 구분한다.
    분해: M3(성분만 쓰면?), M4(성분 + 고정 중심선), M5(성분 + 적응 중심선). M5 − M4가 행별 중심선의 몫이다.
    M1은 참고용이다. 초기 가정값이라 강한 기준선이 아니다(test 보행자의 약 4%만 포함).
    사람 라벨 표본은 규칙 판정 요소로 층화되어 있고, 경보 기준을 고를 때 본 표본이다. 따라서 이 비교는 상대 비교이며
    독립 검증은 새 표본 라벨로 한다. 층 역확률 가중값(*_weighted)도 함께 낸다.

출력 (--out)
    baseline_vs_human.csv   출처(seg/head) x 질문(q2, q1) x 방식: n, 경보 비율, precision, recall, FPR, kappa, clip 95% 구간, 가중값
    baseline_diff.csv       짝지은 clip bootstrap 차이 (M5 − 각 방식): kappa, recall, FPR
    baseline_test_rates.csv test 정답 보행자 전체(인스턴스)에서 방식별 경보 비율 (경보 영역이 얼마나 좁아지는지)

    python aihub/eval_corridor_baselines.py --data /content/data/aihub_f --out {RESULTS}/corridor_baselines \\
        --items {DRIVE_DIR}/human_labels_v2_agreement/agreement_v2_items.csv \\
        --model {RUNS}/road_head_yolov8s_i896_e50_s0/weights/best.pt@896 --device 0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eval_common import split_images
from eval_obstacle import fixed_path
from eval_risk import ego_corridor, gt_levels, head_road_maps, seg_road
from human_label import rule_args
from human_label2 import binary_metrics, clip_boot

METHODS = {
    "M0": "도로 전체 (on_road)",
    "M1": "고정 사다리꼴 (초기 가정값)",
    "M2": "고정 중심선 + 2 m",
    "M3": "연결 성분만",
    "M4": "연결 성분 + 고정 중심선 + 2 m",
    "M5": "적응형 통로 (제안 path)",
}


def factors(boxes: np.ndarray, road: np.ndarray, r) -> pd.DataFrame:
    """boxes: (N, 4) 정규화 xyxy. 방식 M0~M5의 경보 여부 (통로 추출 실패면 M3~M5는 NaN = 판단불가)."""
    h, w = road.shape
    comp, center = ego_corridor(road)
    rows = []
    for x1, y1, x2, y2 in boxes:
        fx, fy = (x1 + x2) / 2 * w, y2 * h
        hp, wp = max((y2 - y1) * h, 1.0), max((x2 - x1) * w, 1.0)
        r0, r1 = int(np.clip(fy - 0.05 * hp, 0, h - 1)), int(np.clip(fy + 0.10 * hp, 0, h - 1)) + 1
        c0, c1 = int(np.clip(fx - 0.40 * wp, 0, w - 1)), int(np.clip(fx + 0.40 * wp, 0, w - 1)) + 1
        on_road = road[r0:r1, c0:c1].mean() >= 0.2
        lat_fixed = abs(fx - w / 2) / hp * r.ped_height
        row = {"M0": float(on_road), "M1": float(fixed_path((x1 + x2) / 2, y2)),
               "M2": float(on_road and lat_fixed <= r.lat_m)}
        if center is None:
            row.update(M3=np.nan, M4=np.nan, M5=np.nan)
        else:
            on_ego = comp[r0:r1, c0:c1].mean() >= 0.2
            lat = abs(fx - center[int(np.clip(fy, 0, h - 1))]) / hp * r.ped_height
            row.update(M3=float(on_ego), M4=float(on_ego and lat_fixed <= r.lat_m), M5=float(on_ego and lat <= r.lat_m))
        rows.append(row)
    return pd.DataFrame(rows, columns=list(METHODS))


def apply(df: pd.DataFrame, maps: dict[str, np.ndarray], r) -> pd.DataFrame:
    parts = []
    for stem, g in df.groupby("image"):
        if stem not in maps or maps[stem] is None:
            parts.append(pd.DataFrame(np.nan, index=g.index, columns=list(METHODS)))
            continue
        f = factors(g[["x1", "y1", "x2", "y2"]].to_numpy(), maps[stem], r)
        f.index = g.index
        parts.append(f)
    return pd.concat(parts).reindex(df.index)


def paired_diff(df: pd.DataFrame, q: str, a: str, b: str, n_boot: int, seed: int) -> dict:
    """같은 보행자에서 방식 a − b 의 차이, clip 단위 짝지은 bootstrap 95% 구간."""
    sub = df[(df[q] >= 0) & df[a].notna() & df[b].notna()].reset_index(drop=True)
    groups = [g.index.to_numpy() for _, g in sub.groupby("clip")]
    rng = np.random.default_rng(seed)

    def stat(s):
        ma, mb = binary_metrics(s[q].to_numpy(), s[a].to_numpy()), binary_metrics(s[q].to_numpy(), s[b].to_numpy())
        return {k: ma[k] - mb[k] for k in ("kappa", "recall", "fpr")}

    point = stat(sub)
    boots = {k: [] for k in point}
    for _ in range(n_boot):
        s = sub.loc[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])]
        for k, v in stat(s).items():
            boots[k].append(v)
    out = {"n": len(sub)}
    for k, v in point.items():
        lo, hi = np.nanpercentile(boots[k], [2.5, 97.5])
        out[f"d_{k}"] = round(float(v), 4)
        out[f"d_{k}_ci"] = f"[{lo:.3f}, {hi:.3f}]"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--items", type=Path, required=True, help="human_label2 agree 가 저장한 agreement_v2_items.csv")
    ap.add_argument("--model", default=None, help="도로 head 가중치@크기 (없으면 SegFormer 마스크만)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    r = rule_args()
    args.out.mkdir(parents=True, exist_ok=True)

    items = pd.read_csv(args.items, dtype={"image": str, "ped_id": str, "clip": str}, encoding="utf-8-sig")
    images = split_images(args.data, args.split)
    peds, _ = gt_levels(args.data, args.split, images, r)
    peds = peds.reset_index(drop=True)
    stems = sorted(set(peds["image"]) | set(items["image"]))
    by_stem = {p.stem: p for p in images}
    srcs = {"seg": {s: seg_road(by_stem[s]) for s in stems if s in by_stem}}
    if args.model:
        from ultralytics import YOLO
        w, _, sz = args.model.rpartition("@")
        some = next(m for m in srcs["seg"].values() if m is not None)
        prob = head_road_maps(YOLO(w), [by_stem[s] for s in stems if s in by_stem], int(sz or 896), some.shape,
                              args.batch, args.device)
        srcs["head"] = {s: p >= r.road_thr for s, p in prob.items()}

    rows, diffs, rates = [], [], []
    for sname, maps in srcs.items():
        t = apply(peds, maps, r)
        for m in METHODS:
            v = t[m].dropna()
            rates.append({"source": sname, "method": f"{m} {METHODS[m]}", "n": len(v), "alarm_rate": round(float(v.mean()), 4),
                          "unknown": int(t[m].isna().sum())})
        f = apply(items, maps, r)
        df = pd.concat([items, f], axis=1)
        for q in ("q2", "q1"):
            for m in METHODS:
                sub = df[(df[q] >= 0) & df[m].notna()].reset_index(drop=True)
                mt = binary_metrics(sub[q].to_numpy(), sub[m].to_numpy())
                mw = binary_metrics(sub[q].to_numpy(), sub[m].to_numpy(), sub["weight"].to_numpy())
                rows.append({"source": sname, "question": q, "method": f"{m} {METHODS[m]}", "n": mt["n"],
                             "alarm_rate": round(float(sub[m].mean()), 4),
                             **{k: round(v, 4) for k, v in mt.items() if k != "n"},
                             **{k: v for k, v in clip_boot(sub, q, m, args.boot, args.seed).items()
                                if k in ("recall_ci", "fpr_ci", "kappa_ci")},
                             "kappa_weighted": round(mw["kappa"], 4), "recall_weighted": round(mw["recall"], 4),
                             "fpr_weighted": round(mw["fpr"], 4)})
            for m in ("M0", "M1", "M2", "M3", "M4"):
                diffs.append({"source": sname, "question": q, "compare": f"M5 − {m} {METHODS[m]}",
                              **paired_diff(df, q, "M5", m, args.boot, args.seed)})

    res, dif, rat = pd.DataFrame(rows), pd.DataFrame(diffs), pd.DataFrame(rates)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    show = ["source", "question", "method", "n", "alarm_rate", "precision", "recall", "fpr", "kappa", "kappa_ci",
            "kappa_weighted"]
    print("== 사람 판단 대비 경보 기준 비교 (Q2 경보 필요가 주 질문, 95% 구간은 clip 단위) ==")
    print(res[res["question"] == "q2"][show].to_string(index=False))
    print("\n-- Q1 (진행 경로 위) --")
    print(res[res["question"] == "q1"][show].to_string(index=False))
    print("\n== 짝지은 차이: 제안(M5) − 비교 방식 (같은 보행자, clip 단위 bootstrap) ==")
    print(dif.to_string(index=False))
    print("\n== test 정답 보행자 인스턴스 전체의 경보 비율 (경보 영역이 얼마나 좁아지는가) ==")
    print(rat.to_string(index=False))
    res.to_csv(args.out / "baseline_vs_human.csv", index=False, encoding="utf-8-sig")
    dif.to_csv(args.out / "baseline_diff.csv", index=False, encoding="utf-8-sig")
    rat.to_csv(args.out / "baseline_test_rates.csv", index=False, encoding="utf-8-sig")
    print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()
