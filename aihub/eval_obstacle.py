"""차량과 보행자의 공간 관계 분석 (장애물 인지형 위험 판정 OA-ADC 검토용 1·2차 분석).

질문: "보행자가 자차 통로에 얼마나 가까운가"만 보는 현재 규칙이, 보행자와 통로 사이에 차량이 있는 경우처럼
"통로에 얼마나 쉽게 접근할 수 있는가"가 다른 상황을 충분히 구분하는가?

이 스크립트는 위험 등급을 바꾸지 않는다. 정답 박스 위에서 차량-보행자 관계 속성을 추정해 붙이고,
(1) 그룹별 현재 규칙 판정 분포, (2) 도로 head 대 SegFormer 판정 차이와 위험 판정이 갈린 원인,
(3) 2차 사람 라벨(Q1, Q2)과의 일치도를 그룹별로 낸다. 예시 그림은 Drive에 저장만 하고 본인이 직접 본다.

모든 관계는 2D 박스와 도로 마스크로 "추정"한 것이다. 실제 물리적 차단, 가림, 정차 여부를 확정하지 않는다.

차량 = car, truck_bus 정답 박스 (two_wheeler, personal_mobility는 사람이 타는 경우가 많아 장애물로 보지 않는다).
좌표는 도로 마스크 해상도(가로 640). 거리 m 환산은 위험 규칙과 같이 픽셀 / 보행자 박스 높이 * 1.7 m.

같은 깊이 (same_depth): 평지 가정에서 지면 접촉 행이 같으면 거리가 비슷하다. 차량의 지면 점유 영역을 박스 하단
    FOOT_FRAC(35%) 높이로 근사하고, 보행자 발 행이 그 범위(+- 보행자 키의 10%) 안이면 같은 깊이로 본다.
속성 (중복 가능, 보행자별 독립 열)
    blocked   B  같은 깊이의 차량이 발과 그 행의 통로 중심선 사이 가로 구간에 걸쳐 있음 (발이 차량 x 범위 밖)
                 blocked_roadside: 그 차량 중심이 통로 중심선에서 lat_m(2 m) 밖 (길가 차량 추정, 주차 여부는 모름)
                 blocked_inpath:   그 차량 중심이 통로 중심선 lat_m 이내 (앞차, 정차 차량 등 구분 불가)
    adjacent  C  같은 깊이 차량 박스와 가로 간격 <= 0.5 m (차량 경계)
    between   C  같은 깊이 차량이 왼쪽, 오른쪽 각각 1.5 m 이내 (차량 사이 개방 공간)
    occluded  D  보행자보다 가까운 차량(차량 하단이 발보다 아래) 박스가 보행자 박스의 15% 이상을 덮음 (부분 가림 추정)
    unclear   E  통로 추출 실패(판단불가), 박스가 이미지 경계에 잘림, 또는 박스 높이 < 4% (사람 라벨 표본 기준과 같음)
배타 그룹 (표 하나로 보기 위한 우선순위): E > B > D > C > A(위 관계 없음)

비교 판정 (모두 같은 정답 박스, 도로 출처만 다름)
    seg_*   SegFormer 마스크 + 현재 규칙 (정답 등급과 같음)
    head_*  --model 도로 head 지도 + 현재 규칙 (제안)
    fixed_path  고정 사다리꼴 통로 (compare_risk_definitions.py 기본값: 소실선 0.45, 하단 반폭 0.30, 소실선 반폭 0.03)
    on_road     발 주변이 도로 (전체 도로 기반)
    *_path_oa   [탐색용 가정] path 이면서 blocked_roadside가 아님. 사람 라벨이 test 표본이므로 여기서 효과가 보여도
                채택 근거가 아니다 (val 또는 새 표본 라벨 필요). 등급을 낮추는 규칙으로 쓰지 않는다.

    python aihub/eval_obstacle.py --data /content/data/aihub_f --out {RESULTS}/obstacle_analysis \\
        --model {RUNS}/road_head_yolov8s_i896_e50_s0/weights/best.pt@896 \\
        --human-items {DRIVE_DIR}/human_labels_v2_agreement/agreement_v2_items.csv --examples 12 --device 0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from eval_common import load_gt, split_images
from eval_risk import UNKNOWN, ego_corridor, risk_levels, seg_road

VEHICLES = ("car", "truck_bus")
FOOT_FRAC = 0.35      # 차량 박스 하단에서 지면 점유로 보는 높이 비율
DEPTH_TOL = 0.10      # 같은 깊이 허용 (보행자 박스 높이 비율)
ADJ_M, BETWEEN_M = 0.5, 1.5
OCC_FRAC = 0.15
CAR_WIDTH = 1.8     # 차량 박스 폭을 m로 환산할 때 (정면·후면 기준 근사, 측면이 보이면 과소 환산)
MIN_H = 0.04
GROUPS = {"A": "관계 없음", "B": "통로 사이 차량", "C": "차량 경계·사이", "D": "차량에 부분 가림(추정)", "E": "판단 어려움"}
FIXED = {"horizon": 0.45, "hw_bottom": 0.30, "hw_horizon": 0.03}


# ----------------------------------------------------------------------------- 관계 속성
def relations(peds: pd.DataFrame, vehs: pd.DataFrame, road: np.ndarray, rule) -> pd.DataFrame:
    """한 이미지의 보행자(정규화 xyxy)와 차량에 대한 관계 속성. 좌표는 도로 마스크 해상도."""
    H, W = road.shape
    comp, center = ego_corridor(road)
    v = vehs[["x1", "y1", "x2", "y2"]].to_numpy() * [W, H, W, H] if len(vehs) else np.zeros((0, 4))
    # 차량이 자차 통로 "안"인가: 차량 하단 중심과 그 행 통로 중심선의 가로 거리 <= lat_m (차 폭 1.8 m로 환산).
    # 길가 주차 차량도 바퀴 아래는 도로로 칠해지는 경우가 많아, 통로 마스크 포함 여부로는 구분되지 않는다.
    v_on_ego = []
    for vx1, vy1, vx2, vy2 in v:
        if center is None:
            v_on_ego.append(False)
            continue
        c_row = center[int(np.clip(vy2, 0, H - 1))]
        v_on_ego.append(bool(abs((vx1 + vx2) / 2 - c_row) * CAR_WIDTH / max(vx2 - vx1, 1.0) <= rule.lat_m))
    rows = []
    for x1, y1, x2, y2 in peds[["x1", "y1", "x2", "y2"]].to_numpy():
        px1, py1, px2, py2 = x1 * W, y1 * H, x2 * W, y2 * H
        fx, fy = (px1 + px2) / 2, py2
        hp, wp = max(py2 - py1, 1.0), max(px2 - px1, 1.0)
        m = rule.ped_height / hp  # 픽셀 -> m
        c = float(center[int(np.clip(fy, 0, H - 1))]) if center is not None else np.nan
        same = (fy >= v[:, 3] - FOOT_FRAC * (v[:, 3] - v[:, 1]) - DEPTH_TOL * hp) & (fy <= v[:, 3] + DEPTH_TOL * hp)
        blk_road = blk_path = adj = False
        left = right = False
        n_same = int(same.sum())
        for j in np.where(same)[0]:
            vx1, vx2 = v[j, 0], v[j, 2]
            gap = max(vx1 - px2, px1 - vx2, 0.0) * m
            adj |= gap <= ADJ_M
            if vx2 <= fx and gap <= BETWEEN_M:
                left = True
            if vx1 >= fx and gap <= BETWEEN_M:
                right = True
            if not np.isnan(c) and not (vx1 - 0.1 * wp <= fx <= vx2 + 0.1 * wp):
                lo, hi = sorted((fx, c))
                ov = max(0.0, min(hi, vx2) - max(lo, vx1))
                if hi - lo > 0.25 * wp and ov >= 0.5 * min(vx2 - vx1, hi - lo):
                    if v_on_ego[j]:
                        blk_path = True
                    else:
                        blk_road = True
        nearer = v[:, 3] > fy + DEPTH_TOL * hp
        iw = np.clip(np.minimum(px2, v[:, 2]) - np.maximum(px1, v[:, 0]), 0, None)
        ih = np.clip(np.minimum(py2, v[:, 3]) - np.maximum(py1, v[:, 1]), 0, None)
        occ = float((iw * ih / (wp * hp))[nearer].max()) if nearer.any() else 0.0
        cut = x1 < 0.005 or x2 > 0.995 or y2 > 0.995
        rows.append({"n_veh_same_depth": n_same, "blocked_roadside": blk_road, "blocked_inpath": blk_path,
                     "adjacent": adj, "between": left and right, "occ_frac": round(occ, 3), "occluded": occ >= OCC_FRAC,
                     "cut_border": cut, "fixed_path": fixed_path(fx / W, fy / H)})
    return pd.DataFrame(rows, index=peds.index)


def fixed_path(u: float, v: float) -> bool:
    t = np.clip((v - FIXED["horizon"]) / (1 - FIXED["horizon"]), 0, 1)
    hw = FIXED["hw_horizon"] + (FIXED["hw_bottom"] - FIXED["hw_horizon"]) * t
    return bool(v > FIXED["horizon"] and abs(u - 0.5) <= hw)


def assign_group(df: pd.DataFrame) -> pd.Series:
    blocked = df["blocked_roadside"] | df["blocked_inpath"]
    unclear = (df["seg_level"] == UNKNOWN) | df["cut_border"] | (df["h_norm"] < MIN_H)
    df["blocked"], df["unclear"] = blocked, unclear
    return pd.Series(np.select([unclear, blocked, df["occluded"], df["adjacent"] | df["between"]], ["E", "B", "D", "C"], "A"),
                     index=df.index)


# ----------------------------------------------------------------------------- 통계
def clip_boot_rate(df: pd.DataFrame, col: str, n_boot: int, rng) -> tuple[float, float]:
    """clip 단위 재표본 비율 95% 구간."""
    g = df.groupby("clip")[col].agg(["sum", "count"])
    if len(g) < 2:
        return (np.nan, np.nan)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    s, n = g["sum"].to_numpy()[idx].sum(1), g["count"].to_numpy()[idx].sum(1)
    r = s / np.maximum(n, 1)
    return (round(float(np.percentile(r, 2.5)), 3), round(float(np.percentile(r, 97.5)), 3))


def group_summary(df: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for gname, g in [("전체", df)] + [(f"{k} {GROUPS[k]}", df[df["group"] == k]) for k in GROUPS]:
        if not len(g):
            rows.append({"group": gname, "n": 0})
            continue
        known = g[g["seg_level"] >= 0]
        clip_n = g.groupby("clip").size()
        w = 1 / df.groupby("clip")["clip"].transform("size")  # clip 가중: clip마다 합이 1
        row = {"group": gname, "n": len(g), "share": round(len(g) / len(df), 4),
               "share_clip_weighted": round(float(w[g.index].sum() / w.sum()), 4),
               "n_images": g["image"].nunique(), "n_clips": len(clip_n), "top_clip_share": round(float(clip_n.max() / len(g)), 3)}
        for k, name in [(0, "안전"), (1, "주의"), (2, "위험")]:
            row[f"seg_{name}"] = round(float((known["seg_level"] == k).mean()), 3) if len(known) else np.nan
        row["seg_판단불가"] = round(float((g["seg_level"] == UNKNOWN).mean()), 3)
        row["seg_path"] = round(float(known["seg_path"].mean()), 3) if len(known) else np.nan
        row["seg_path_ci"] = clip_boot_rate(known.assign(p=known["seg_path"].astype(int)), "p", n_boot, rng) if len(known) else None
        row["near"] = round(float(g["seg_near"].mean()), 3)
        row["fixed_path"] = round(float(g["fixed_path"].mean()), 3)
        if "head_level" in g:
            both = g[(g["seg_level"] >= 0) & (g["head_level"] >= 0)]
            row["head_seg_level_agree"] = round(float((both["seg_level"] == both["head_level"]).mean()), 3) if len(both) else np.nan
            danger = g[g["seg_level"] == 2]
            row["head_위험_recall_vs_seg"] = round(float((danger["head_level"] == 2).mean()), 3) if len(danger) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def miss_causes(df: pd.DataFrame, lat_m: float) -> pd.DataFrame:
    """SegFormer 기준 위험(2)인데 head 판정이 위험이 아닌 보행자: 어디서 갈렸는지."""
    d = df[(df["seg_level"] == 2) & (df["head_level"] != 2)].copy()
    d["cause"] = np.select(
        [d["head_level"] == UNKNOWN, ~d["head_on_ego"], d["head_lateral_m"] > lat_m],
        ["head 통로 추출 실패", "발 주변이 head 통로 밖 (통로 모양·폭 차이)", f"통로 위지만 중심선 가로 거리 > {lat_m} m (중심선 위치 차이)"],
        "기타")
    t = d.groupby(["cause", "group"]).size().unstack(fill_value=0)
    t["합계"] = t.sum(1)
    return t.sort_values("합계", ascending=False)


def kappa(h: np.ndarray, p: np.ndarray) -> float:
    n = len(h)
    if not n:
        return np.nan
    po = (h == p).mean()
    pe = h.mean() * p.mean() + (1 - h.mean()) * (1 - p.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else np.nan


def human_tables(df: pd.DataFrame, items: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    lab = pd.read_csv(items, dtype={"ped_id": str, "image": str}, encoding="utf-8-sig")
    lab = lab[["ped_id", "q1", "q2", "stratum", "weight"]]
    m = df.merge(lab, on="ped_id", how="inner")
    print(f"[human] 사람 라벨 {len(lab)}명 중 {len(m)}명 매칭")
    methods = {"seg 자차 통로 path": "seg_path", "seg 주의 이상 (level>=1)": "seg_alarm1", "seg 위험 (level=2)": "seg_alarm2",
               "seg 도로 기반 on_road": "seg_on_road", "고정 사다리꼴 통로": "fixed_path",
               "[탐색] seg path, 통로 밖 차량에 막힘 제외": "seg_path_oa"}
    if "head_path" in m:
        methods.update({"head 자차 통로 path (제안)": "head_path", "head 주의 이상 (level>=1)": "head_alarm1",
                        "[탐색] head path, 통로 밖 차량에 막힘 제외": "head_path_oa"})
    rows, cases = [], []
    for q in ("q1", "q2"):
        for gname, g in [("전체", m)] + [(f"{k} {GROUPS[k]}", m[m["group"] == k]) for k in GROUPS] + \
                        [("B 중 통로 밖 차량", m[m["blocked_roadside"]]), ("C 차량 경계·사이(속성, 중복)", m[m["adjacent"] | m["between"]])]:
            g = g[g[q] >= 0]
            for mname, col in methods.items():
                gg = g[g[col].notna()]
                h, p = gg[q].to_numpy().astype(int), gg[col].to_numpy().astype(int)
                rows.append({"question": q, "group": gname, "method": mname, "n": len(gg),
                             "human_yes": round(float(h.mean()), 3) if len(h) else np.nan,
                             "rule_yes": round(float(p.mean()), 3) if len(p) else np.nan,
                             "accuracy": round(float((h == p).mean()), 3) if len(h) else np.nan,
                             "kappa": round(kappa(h, p), 3) if len(h) > 1 else np.nan,
                             "과대(규칙 예, 사람 아니오)": int(((p == 1) & (h == 0)).sum()),
                             "과소(규칙 아니오, 사람 예)": int(((p == 0) & (h == 1)).sum()),
                             "표본 부족": len(gg) < 15})
    for prefix in ("seg", "head"):
        if f"{prefix}_path" not in m:
            continue
        changed = m[(m[f"{prefix}_path"] == 1) & (m[f"{prefix}_path_oa"] == 0)]
        for r in changed.itertuples():
            cases.append({"source": prefix, "ped_id": r.ped_id, "group": r.group, "q1": r.q1, "q2": r.q2,
                          "결과": "오경보 제거" if r.q2 == 0 else "필요 경보 손실" if r.q2 == 1 else "사람 판단불가"})
    return pd.DataFrame(rows), pd.DataFrame(cases), m


# ----------------------------------------------------------------------------- 예시 그림
def draw(df: pd.DataFrame, gt: pd.DataFrame, by_stem: dict, maps: dict, out: Path, n: int, seed: int) -> None:
    """그룹별 예시와 사람-규칙 불일치 예시. Drive에 저장만 한다 (데이터 이미지는 외부로 보내지 않는다)."""
    from make_road_masks import imread, imwrite

    rng = np.random.default_rng(seed)
    pick = {f"group_{k}": df[df["group"] == k] for k in ("B", "C", "D")}
    if "q2" in df:
        pick["human_overalarm"] = df[(df["seg_path"] == 1) & (df["q2"] == 0)]
        pick["human_underalarm"] = df[(df["seg_path"] == 0) & (df["q2"] == 1)]
    for name, sel in pick.items():
        d = out / "examples" / name
        d.mkdir(parents=True, exist_ok=True)
        for r in sel.iloc[rng.permutation(len(sel))[:n]].itertuples():
            img = imread(by_stem[r.image])
            road = maps.get(r.image)
            if img is None or road is None:
                continue
            h, w = img.shape[:2]
            comp, center = ego_corridor(road)
            ov = img.copy()
            ov[cv2.resize(comp.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0] = (255, 120, 0)
            img = cv2.addWeighted(ov, 0.3, img, 0.7, 0)
            if center is not None:
                pts = np.stack([center * w / road.shape[1], np.arange(len(center)) * h / road.shape[0]], 1).astype(np.int32)
                cv2.polylines(img, [pts], False, (255, 255, 0), 2)
            for vv in gt[(gt["image"] == r.image) & gt["cls"].isin(VEHICLES)].itertuples():
                cv2.rectangle(img, (int(vv.x1 * w), int(vv.y1 * h)), (int(vv.x2 * w), int(vv.y2 * h)), (0, 165, 255), 2)
            p1, p2 = (int(r.x1 * w), int(r.y1 * h)), (int(r.x2 * w), int(r.y2 * h))
            cv2.rectangle(img, p1, p2, (255, 0, 255), 3)
            fy = p2[1]
            if center is not None:
                cx = int(center[int(np.clip(r.y2 * road.shape[0], 0, road.shape[0] - 1))] * w / road.shape[1])
                cv2.line(img, ((p1[0] + p2[0]) // 2, fy), (cx, fy), (0, 0, 255), 2)
            txt = f"{r.group} L{r.seg_level} path{int(r.seg_path)} lat{r.seg_lateral_m:.1f}m occ{r.occ_frac:.2f}"
            if "q2" in df and not pd.isna(getattr(r, "q2", np.nan)):
                txt += f" Q1={int(r.q1)} Q2={int(r.q2)}"
            cv2.putText(img, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            imwrite(d / f"{r.image}_{r.obj_idx}.jpg", img)
    print(f"[examples] {out / 'examples'} (주황 박스: 차량, 자홍 박스: 대상 보행자, 빨간 선: 발에서 통로 중심선까지)")


# ----------------------------------------------------------------------------- main
def main() -> None:
    from rga import RISK_RULE

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default=None, help="가중치@크기 (도로 head 모델). 없으면 SegFormer 판정만")
    ap.add_argument("--human-items", type=Path, default=None, help="human_labels_v2_agreement/agreement_v2_items.csv")
    ap.add_argument("--examples", type=int, default=12, help="그룹별 예시 그림 수 (0이면 안 그림)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rule = argparse.Namespace(**RISK_RULE)

    images = split_images(args.data, args.split)
    by_stem = {p.stem: p for p in images}
    gt = load_gt(args.data, args.split)
    meta = pd.read_csv(args.data / "images.csv", usecols=["image", "clip"], dtype={"image": str}, encoding="utf-8-sig")
    peds = gt[gt["cls"] == "pedestrian"].merge(meta.drop_duplicates("image"), on="image", how="left")
    peds["ped_id"] = peds["image"] + "#" + peds["obj_idx"].astype(str)
    print(f"[obstacle] {args.split}: 이미지 {len(images)}장, 보행자 {len(peds)}명, 차량 {int(gt['cls'].isin(VEHICLES).sum())}대")

    head = None
    if args.model:
        from ultralytics import YOLO

        from eval_risk import head_road_maps
        w, _, sz = args.model.rpartition("@") if "@" in args.model else (args.model, "", "640")
        first = next(s for s in peds["image"].unique() if s in by_stem and seg_road(by_stem[s]) is not None)
        head = head_road_maps(YOLO(w), [by_stem[s] for s in peds["image"].unique() if s in by_stem], int(sz.partition(":")[0]),
                              seg_road(by_stem[first]).shape, args.batch, args.device)

    parts, seg_maps = [], {}
    cols = ["corridor", "on_road", "on_ego", "lateral_m", "path", "edge", "near", "level"]
    for stem, g in peds.groupby("image"):
        road = seg_road(by_stem[stem]) if stem in by_stem else None
        if road is None:
            parts.append(pd.DataFrame({"seg_level": UNKNOWN}, index=g.index))
            continue
        seg_maps[stem] = road
        b = g[["x1", "y1", "x2", "y2"]].to_numpy()
        s = risk_levels(b, road, rule)[cols].add_prefix("seg_")
        s.index = g.index
        rel = relations(g, gt[(gt["image"] == stem) & gt["cls"].isin(VEHICLES)], road, rule)
        part = s.join(rel)
        if head is not None:
            hh = risk_levels(b, head[stem] >= rule.road_thr, rule)[cols].add_prefix("head_")
            hh.index = g.index
            part = part.join(hh)
        parts.append(part)
    df = peds.join(pd.concat(parts))
    for a in ("blocked_roadside", "blocked_inpath", "adjacent", "between", "occluded", "cut_border", "fixed_path"):
        df[a] = df[a].fillna(False).astype(bool)  # 도로 마스크가 없는 이미지의 보행자
    df["occ_frac"] = df["occ_frac"].fillna(0.0)
    for c in ("seg_on_ego", "head_on_ego"):
        if c in df:
            df[c] = df[c].fillna(False).astype(bool)
    df["group"] = assign_group(df)
    for p in ("seg", "head"):
        if f"{p}_level" not in df:
            continue
        unk = df[f"{p}_level"] == UNKNOWN
        df[f"{p}_alarm1"] = (df[f"{p}_level"] >= 1).astype(float).where(~unk)
        df[f"{p}_alarm2"] = (df[f"{p}_level"] == 2).astype(float).where(~unk)
        df[f"{p}_path"] = df[f"{p}_path"].astype(float).where(~unk)
        df[f"{p}_path_oa"] = df[f"{p}_path"] * (~df["blocked_roadside"]).astype(float)
    df["seg_on_road"] = df["seg_on_road"].astype(float)  # 마스크 없는 이미지는 NaN
    df["fixed_path"] = df["fixed_path"].astype(float)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print("\n== 속성별 보행자 수 (중복 가능) ==")
    attrs = ["blocked_roadside", "blocked_inpath", "adjacent", "between", "occluded", "unclear"]
    print(pd.Series({a: int(df[a].fillna(False).astype(bool).sum()) for a in attrs}).to_string())
    summ = group_summary(df, args.boot, args.seed)
    print("\n== 배타 그룹별 분포와 현재 판정 (seg = 정답 등급, clip 가중 비율은 clip마다 같은 무게) ==")
    print(summ.to_string(index=False))
    summ.to_csv(args.out / "group_summary.csv", index=False, encoding="utf-8-sig")
    lvl = pd.crosstab(df["group"].map(lambda k: f"{k} {GROUPS[k]}"), df["seg_level"], margins=True)
    print("\n== 그룹 x 정답 등급 (-1 판단불가, 0 안전, 1 주의, 2 위험) ==")
    print(lvl.to_string())
    lvl.to_csv(args.out / "group_level_crosstab.csv", encoding="utf-8-sig")

    if head is not None:
        mc = miss_causes(df, rule.lat_m)
        print("\n== SegFormer 기준 위험인데 head 판정이 위험이 아닌 보행자: 갈린 원인 x 그룹 (정답 박스 기준) ==")
        print(mc.to_string())
        mc.to_csv(args.out / "head_miss_causes.csv", encoding="utf-8-sig")

    if args.human_items:
        ht, cases, m = human_tables(df, args.human_items)
        print("\n== 사람 라벨 대비 그룹별 일치도 (n<15는 '표본 부족': 경향만 볼 것) ==")
        main_m = ht["method"].str.contains("path|주의 이상") & ~ht["method"].str.startswith("seg 주의")
        print(ht[(ht["question"] == "q2") & main_m].to_string(index=False))
        print("\n-- Q1 (자차 통로 위인가) --")
        print(ht[(ht["question"] == "q1") & ht["method"].str.contains("path")].to_string(index=False))
        print("(전체 방식: human_by_group.csv)")
        ht.to_csv(args.out / "human_by_group.csv", index=False, encoding="utf-8-sig")
        print("\n== [탐색] '통로 밖 차량에 막힘'을 경보에서 뺐다면 바뀌는 보행자 (test 표본, 채택 근거 아님) ==")
        print(cases.groupby(["source", "결과"]).size().to_string() if len(cases) else "바뀌는 보행자 없음")
        cases.to_csv(args.out / "human_whatif_cases.csv", index=False, encoding="utf-8-sig")
        df = df.merge(m[["ped_id", "q1", "q2"]], on="ped_id", how="left")

    df.to_csv(args.out / "obstacle_peds.csv", index=False, encoding="utf-8-sig")
    if args.examples:
        draw(df, gt, by_stem, seg_maps, args.out, args.examples, args.seed)
    print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()
