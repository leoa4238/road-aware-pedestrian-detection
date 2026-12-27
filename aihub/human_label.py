"""사람 위험 등급 라벨링 도구와 규칙·모델 판정과의 일치도 계산.

정답 위험 등급은 규칙(자차 통로 + SegFormer 마스크)으로 만들었으므로 "규칙으로 만든 정답을 규칙으로 맞혔다"는 비판을 피하려면
사람 판단과 얼마나 일치하는지 따로 확인해야 한다. 사람은 규칙을 보지 않고 장면만 보고 판단한다.

세 단계로 쓴다.

1) sample (Colab, 데이터가 있는 곳)
   test 정답 보행자에서 규칙 등급별로 층화 추출하고(같은 clip에서 너무 많이 뽑지 않음), 일부를 반복 문항으로 섞는다.
   라벨링 폴더(--out)에는 문항 순서(queue.csv)와 해당 이미지 사본만 들어가고, 규칙 등급은 따로 key 파일에 적는다.
   python aihub/human_label.py sample --data /content/aihub_f --out /content/drive/MyDrive/rapd/human_labels

2) label (맥, 화면이 있는 곳. opencv-python, numpy, pandas만 필요)
   라벨링 폴더만 내려받아 실행한다. key 파일은 내려받지 않는다(규칙 등급을 보면 판단이 흔들린다).
   python aihub/human_label.py label --dir ~/Downloads/human_labels
   키: 1 안전  2 주의  3 위험  0 판단 불가  b 이전 문항  q 저장 후 종료. 언제 꺼도 이어서 한다.

3) agree (Colab)
   labels.csv를 Drive 라벨링 폴더에 다시 올린 뒤 실행한다. 규칙(:seg) 등급과 비교하고, --models를 주면
   같은 정답 박스에 모델의 도로 지도(:head)나 학습형 head(:learned, :joint)를 적용한 판정도 비교한다.
   python aihub/human_label.py agree --data /content/aihub_f --dir /content/drive/MyDrive/rapd/human_labels \\
       --models {RUNS}/road_head_yolov8s_i896_e50_s0/weights/best.pt@896:head --device 0

지표: 정확도, Cohen's kappa(가중 없음, 2차 가중), 혼동행렬, 사람 기준 위험(및 위험+주의) recall/precision.
층화 추출이라 표본의 등급 비율이 test 전체와 다르므로, 추출 확률의 역수로 가중한 정확도·kappa도 함께 낸다.
95% 구간은 이미지 단위 bootstrap. 반복 문항으로 같은 사람의 판단 일관성(intra-rater kappa)도 낸다.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = {0: "안전", 1: "주의", 2: "위험"}
LEVELS_EN = {0: "SAFE", 1: "CAUTION", 2: "DANGER", -1: "UNSURE"}
KEY_NAME = "human_labels_key.csv"  # --out 폴더 옆(부모 폴더)에 둔다

GUIDE = """
판단 기준 (규칙과 무관하게, 운전자 입장에서 이 한 장면만 보고 판단)
  3 위험  : 지금 속도로 계속 가면 곧 감속하거나 멈춰야 한다 (진행 경로 위 또는 막 들어오려 함, 가까움)
  2 주의  : 당장은 아니지만 지켜봐야 한다 (경로 근처, 도로 가장자리, 멀리 경로 위, 움직임이 애매함)
  1 안전  : 신경 쓰지 않아도 된다 (보도·건물 앞·주차 차량 뒤 등 경로와 떨어져 있음)
  0 판단 불가 : 박스가 사람이 아니거나 가려져 판단할 수 없음
  b 이전 문항으로 (다시 누르면 덮어씀)   q 저장 후 종료
화면의 자홍색 박스가 판단할 보행자이고, 오른쪽은 확대 화면이다.
"""


# ----------------------------------------------------------------------------- 공용
def imread(path: Path):
    import cv2
    buf = np.fromfile(str(path), dtype=np.uint8)  # 한글 경로 대응
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None


def rule_args() -> argparse.Namespace:
    from rga import RISK_RULE
    return argparse.Namespace(**RISK_RULE)


# ----------------------------------------------------------------------------- 1) sample
def sample(args) -> None:
    import shutil

    from eval_common import split_images
    from eval_risk import gt_levels

    images = split_images(args.data, args.split)
    peds, _ = gt_levels(args.data, args.split, images, rule_args())
    meta = pd.read_csv(args.data / "images.csv", usecols=["image", "clip"], dtype={"image": str}, encoding="utf-8-sig")
    meta["image"] = meta["image"].astype(str)
    peds = peds.reset_index(drop=True).merge(meta.drop_duplicates("image"), on="image", how="left")
    peds["ped_id"] = peds["image"] + "#" + peds["obj_idx"].astype(str)
    # 너무 작은 박스는 사람도 판단하기 어렵다 (등급 분포는 필터 전후로 출력)
    keep = peds["h_norm"] >= args.min_h
    print(f"[sample] {args.split} 보행자 {len(peds)}명, 높이 >= {args.min_h} : {keep.sum()}명")
    unk = keep & (peds["level"] < 0)
    if unk.any():  # 통로 추출 실패(판단불가)는 규칙 등급이 없어 층화 표본에서 뺀다
        print(f"[sample] 판단불가(통로 추출 실패) {int(unk.sum())}명 제외")
    keep &= peds["level"] >= 0
    pool = peds[keep]

    rng = np.random.default_rng(args.seed)
    per_level = {k: args.n // 3 + (1 if k < args.n % 3 else 0) for k in (2, 1, 0)}
    picked = []
    for lvl, n in per_level.items():
        g = pool[pool["level"] == lvl]
        order = g.iloc[rng.permutation(len(g))]
        # 같은 clip에서 최대 --per-clip 명 (연속 프레임이라 거의 같은 장면이 반복되는 것을 막는다)
        taken = order[order.groupby("clip").cumcount() < args.per_clip].head(n)
        if len(taken) < n:
            print(f"[sample] {LEVELS[lvl]}: clip 제한으로 {len(taken)}/{n}명만 뽑힘 (--per-clip을 늘릴 수 있음)")
        picked.append(taken)
    smp = pd.concat(picked).reset_index(drop=True)
    # 역확률 가중치: 해당 등급의 전체 수 / 뽑힌 수 (test 전체 분포로 되돌릴 때 사용)
    pop = pool["level"].value_counts()
    got = smp["level"].value_counts()
    smp["weight"] = smp["level"].map(lambda k: pop[k] / got[k])

    # 문항: 표본 섞기 + 반복 문항은 뒤쪽 절반에 끼워 넣기 (바로 다음에 같은 문항이 나오지 않게)
    q = smp.iloc[rng.permutation(len(smp))].reset_index(drop=True)
    q["repeat"] = False
    rep = q.iloc[rng.choice(len(q) // 2, size=min(args.repeat, len(q) // 2), replace=False)].copy()
    rep["repeat"] = True
    tail = pd.concat([q.iloc[len(q) // 2:], rep])
    tail = tail.iloc[rng.permutation(len(tail))]
    q = pd.concat([q.iloc[:len(q) // 2], tail]).reset_index(drop=True)
    q.insert(0, "qid", np.arange(len(q)))

    out = args.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    if (out / "labels.csv").exists():
        sys.exit(f"{out / 'labels.csv'} 가 이미 있습니다. 라벨을 덮어쓰지 않도록 다른 --out 을 쓰세요")
    q[["qid", "ped_id", "image", "x1", "y1", "x2", "y2", "repeat"]].to_csv(out / "queue.csv", index=False, encoding="utf-8-sig")
    by_stem = {p.stem: p for p in images}
    for stem in q["image"].unique():
        shutil.copy2(by_stem[stem], out / "images" / by_stem[stem].name)
    # 규칙 등급과 판정 요소는 라벨링 폴더 밖에 둔다
    cols = ["ped_id", "image", "obj_idx", "clip", "x1", "y1", "x2", "y2", "h_norm", "level", "weight",
            "on_road", "on_ego", "lateral_m", "edge_dist_m", "path", "edge", "near"]
    smp[cols].rename(columns={"level": "rule_level"}).to_csv(out.parent / KEY_NAME, index=False, encoding="utf-8-sig")

    print(f"[sample] 표본 {len(smp)}명 (" + ", ".join(f"{LEVELS[k]} {got.get(k, 0)}" for k in (0, 1, 2)) +
          f"), 반복 {int(q['repeat'].sum())}문항, 총 {len(q)}문항, 이미지 {q['image'].nunique()}장, clip {smp['clip'].nunique()}개")
    print(f"[sample] 라벨링 폴더: {out}  (맥으로 이 폴더만 내려받기)")
    print(f"[sample] 규칙 등급 key: {out.parent / KEY_NAME}  (내려받지 말 것)")


# ----------------------------------------------------------------------------- 2) label
def render(img, row, idx: int, total: int, prev_label: int | None, disp_w: int, lines: list[str] | None = None):
    import cv2
    h, w = img.shape[:2]
    s = disp_w / w
    view = cv2.resize(img, (disp_w, int(round(h * s))), interpolation=cv2.INTER_AREA)
    vh = view.shape[0]
    x1, y1, x2, y2 = row.x1 * disp_w, row.y1 * vh, row.x2 * disp_w, row.y2 * vh
    pad = 4
    cv2.rectangle(view, (int(x1) - pad, int(y1) - pad), (int(x2) + pad, int(y2) + pad), (255, 0, 255), 2)
    # 박스 위에 작은 삼각형 표시 (작은 보행자도 찾기 쉽게)
    cx, ty = int((x1 + x2) / 2), max(int(y1) - pad - 4, 12)
    cv2.fillPoly(view, [np.array([[cx - 8, ty - 12], [cx + 8, ty - 12], [cx, ty]], np.int32)], (255, 0, 255))

    # 확대 패널: 박스 높이의 3배 정사각 영역 (원본 해상도에서 자름)
    bx1, by1, bx2, by2 = row.x1 * w, row.y1 * h, row.x2 * w, row.y2 * h
    side = max((by2 - by1) * 3.0, (bx2 - bx1) * 3.0, 64)
    cx0, cy0 = (bx1 + bx2) / 2, (by1 + by2) / 2
    c0, r0 = int(max(cx0 - side / 2, 0)), int(max(cy0 - side / 2, 0))
    c1, r1 = int(min(cx0 + side / 2, w)), int(min(cy0 + side / 2, h))
    crop = img[r0:r1, c0:c1].copy()
    cv2.rectangle(crop, (int(bx1 - c0), int(by1 - r0)), (int(bx2 - c0), int(by2 - r0)), (255, 0, 255), 2)
    pw = 420
    ch = int(round(crop.shape[0] * pw / max(crop.shape[1], 1)))
    cmax = vh - 220  # 아래 안내 글자 자리
    if ch > cmax:  # 세로로 길면 높이에 맞춘다
        pw_c, ch = int(round(crop.shape[1] * cmax / crop.shape[0])), cmax
    else:
        pw_c = pw
    crop = cv2.resize(crop, (pw_c, ch), interpolation=cv2.INTER_LINEAR)
    panel = np.full((vh, pw, 3), 30, np.uint8)
    panel[:crop.shape[0], :crop.shape[1]] = crop

    if lines is None:  # 1차(3단계) 라벨링 안내. 2차 도구는 자기 안내 줄을 넘긴다
        lines = [f"{idx + 1} / {total}", "",
                 "1 SAFE      2 CAUTION", "3 DANGER    0 UNSURE", "b back      q quit"]
        if prev_label is not None:
            lines += ["", f"current: {LEVELS_EN[prev_label]}"]
    y = crop.shape[0] + 32
    for t in lines:
        if y > vh - 10:
            break
        cv2.putText(panel, t, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2, cv2.LINE_AA)
        y += 30
    return np.hstack([view, panel])


def label(args) -> None:
    import cv2

    d = args.dir
    q = pd.read_csv(d / "queue.csv", dtype={"image": str, "ped_id": str}, encoding="utf-8-sig")
    lab_path = d / "labels.csv"
    done: dict[int, int] = {}
    if lab_path.exists():
        lab = pd.read_csv(lab_path, dtype={"ped_id": str}, encoding="utf-8-sig")
        done = dict(zip(lab["qid"], lab["label"]))  # 같은 qid가 여러 번이면 마지막 값
    else:
        lab_path.write_text("qid,ped_id,label,seconds,time\n", encoding="utf-8-sig")
    print(GUIDE)
    idx = first_undone(q, done)
    print(f"[label] {len(q)}문항 중 {len(done)}개 완료, {idx + 1}번부터 시작")
    win = "human risk label"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    keys = {ord("1"): 0, ord("2"): 1, ord("3"): 2, ord("0"): -1}
    cache: dict[str, np.ndarray] = {}
    while idx < len(q):
        row = q.iloc[idx]
        if row.image not in cache:
            p = next((d / "images").glob(f"{row.image}.*"), None)
            img = imread(p) if p is not None else None
            if img is None:
                sys.exit(f"이미지를 찾을 수 없습니다: {d / 'images' / row.image}")
            cache = {row.image: img}  # 한 장만 들고 있는다
        cv2.imshow(win, render(cache[row.image], row, idx, len(q), done.get(int(row.qid)), args.width))
        t0 = time.time()
        k = cv2.waitKey(0) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("b"):
            idx = max(idx - 1, 0)
            continue
        if k not in keys:
            continue
        done[int(row.qid)] = keys[k]
        with open(lab_path, "a", encoding="utf-8") as f:
            f.write(f"{int(row.qid)},{row.ped_id},{keys[k]},{time.time() - t0:.1f},{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        # 다음 미완료 문항으로 (b로 돌아가 고친 뒤에는 하던 곳으로 돌아간다)
        idx = first_undone(q, done)
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    n = len(done)
    print(f"[label] {n}/{len(q)} 완료. 결과: {lab_path}" + ("  (전부 완료, 이 파일을 Drive 라벨링 폴더에 올리세요)" if n == len(q) else ""))


def first_undone(q: pd.DataFrame, done: dict) -> int:
    return next((i for i in range(len(q)) if int(q.qid[i]) not in done), len(q))


# ----------------------------------------------------------------------------- 3) agree
def metrics(h: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> dict:
    from sklearn.metrics import cohen_kappa_score
    labels = [0, 1, 2]
    out = {"n": len(h), "accuracy": float(np.average(h == p, weights=w)),
           "kappa": float(cohen_kappa_score(h, p, labels=labels, sample_weight=w)),
           "kappa_quadratic": float(cohen_kappa_score(h, p, labels=labels, weights="quadratic", sample_weight=w))}
    for k, name in [(2, "위험"), (1, "위험+주의")]:
        t, a = h >= k, p >= k
        out[f"{name}_recall"] = float(np.average(a[t], weights=None if w is None else w[t])) if t.any() else np.nan
        out[f"{name}_precision"] = float(np.average(t[a], weights=None if w is None else w[a])) if a.any() else np.nan
    return out


def boot_ci(df: pd.DataFrame, col: str, n_boot: int, seed: int) -> dict:
    """이미지 단위 재표본 95% 구간 (정확도, 2차 가중 kappa, 위험 recall)."""
    rng = np.random.default_rng(seed)
    groups = [g.index.to_numpy() for _, g in df.groupby("image")]
    vals = {"accuracy": [], "kappa_quadratic": [], "위험_recall": []}
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        s = df.loc[idx]
        m = metrics(s["human"].to_numpy(), s[col].to_numpy())
        for k in vals:
            vals[k].append(m[k])
    return {f"{k}_ci": f"[{np.nanpercentile(v, 2.5):.3f}, {np.nanpercentile(v, 97.5):.3f}]" for k, v in vals.items()}


def model_levels(spec: str, key: pd.DataFrame, data: Path, split: str, args) -> list[tuple[str, pd.Series]]:
    """정답 박스에 모델의 도로 지도(:head) 또는 위험도 head(:learned, :joint)를 적용한 판정 등급."""
    from ultralytics import YOLO

    from eval_risk import head_road_maps, risk_levels, seg_road
    w, _, rest = spec.rpartition("@") if "@" in spec else (spec, "", "640")
    sz, _, src = rest.partition(":")
    imgsz, src = int(sz), src or "head"
    rargs = rule_args()
    img_dir = data / "images" / split
    images = sorted({img_dir / f"{s}.jpg" for s in key["image"]})
    mask_hw = seg_road(images[0]).shape
    yolo = YOLO(w)
    wp = Path(w)
    label_ = f"{wp.parent.parent.name if wp.parent.name == 'weights' else wp.stem}@{imgsz}:{src}"
    if src == "head":
        prob = head_road_maps(yolo, images, imgsz, mask_hw, args.batch, args.device)
        parts = []
        for stem, g in key.groupby("image"):
            r = risk_levels(g[["x1", "y1", "x2", "y2"]].to_numpy(), prob[stem] >= rargs.road_thr, rargs)
            r.index = g.index
            parts.append(r["level"])
        return [(label_, pd.concat(parts))]
    from risk_head import learned_levels
    if src == "learned":
        if not args.risk_heads:
            sys.exit(":learned 에는 --risk-heads 가 필요합니다")
        return [(f"{label_}-{Path(h).stem}", learned_levels(yolo, h, images, key, imgsz, mask_hw, None, rargs,
                                                             args.batch, args.device)) for h in args.risk_heads]
    if src == "joint":
        return [(label_, learned_levels(yolo, None, images, key, imgsz, mask_hw, None, rargs, args.batch, args.device))]
    sys.exit(f"지원하지 않는 소스: {src} (head, learned, joint)")


def agree(args) -> None:
    d = args.dir
    if not (d / "labels.csv").exists():
        sys.exit(f"{d / 'labels.csv'} 가 없습니다. 맥에서 라벨링한 labels.csv를 이 폴더에 올린 뒤 실행하세요")
    key = pd.read_csv(args.key or d.parent / KEY_NAME, dtype={"image": str, "ped_id": str}, encoding="utf-8-sig")
    key["image"] = key["image"].astype(str)
    q = pd.read_csv(d / "queue.csv", dtype={"image": str, "ped_id": str}, encoding="utf-8-sig")
    lab = pd.read_csv(d / "labels.csv", dtype={"ped_id": str}, encoding="utf-8-sig").drop_duplicates("qid", keep="last")
    lab = lab.merge(q[["qid", "repeat"]], on="qid", how="left")
    first = lab[~lab["repeat"]].set_index("ped_id")["label"]
    rep = lab[lab["repeat"]].set_index("ped_id")["label"]
    print(f"[agree] 라벨 {len(lab)}/{len(q)}문항, 본 문항 {len(first)}명, 판단 불가 {(first < 0).sum()}명")

    df = key.set_index("ped_id").join(first.rename("human"), how="inner")
    df = df[df["human"] >= 0].reset_index()
    df["human"] = df["human"].astype(int)
    out = args.out or d.parent / "human_agreement"
    out.mkdir(parents=True, exist_ok=True)

    sources = {"rule@seg (정답 등급)": df["rule_level"].astype(int)}
    for spec in args.models:
        for name, lv in model_levels(spec, df, args.data, args.split, args):
            sources[name] = lv.reindex(df.index).fillna(0).astype(int)

    rows, cms = [], []
    for name, pred in sources.items():
        col = f"pred_{len(rows)}"
        df[col] = pred.to_numpy()
        m = metrics(df["human"].to_numpy(), df[col].to_numpy())
        mw = metrics(df["human"].to_numpy(), df[col].to_numpy(), df["weight"].to_numpy())
        row = {"source": name, **{k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()},
               **boot_ci(df, col, args.boot, args.seed),
               "accuracy_weighted": round(mw["accuracy"], 4), "kappa_quadratic_weighted": round(mw["kappa_quadratic"], 4)}
        rows.append(row)
        cm = pd.crosstab(df["human"].map(LEVELS), df[col].map(LEVELS)).reindex(
            index=list(LEVELS.values()), columns=list(LEVELS.values()), fill_value=0)
        cm.index.name, cm.columns.name = "사람", name
        cms.append(cm)
    summ = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n== 사람 라벨 대비 일치도 (가중 = test 전체 등급 분포로 되돌린 값) ==")
    print(summ.to_string(index=False))
    for cm in cms:
        print(f"\n== 혼동행렬 (행: 사람, 열: {cm.columns.name}) ==")
        print(cm.to_string())

    # 사람 등급별 규칙 판정 요소 (어떤 요소에서 어긋나는지)
    fac = df.groupby("human")[["path", "edge", "near", "on_road", "lateral_m"]].mean().round(3)
    fac.index = fac.index.map(LEVELS)
    print("\n== 사람 등급별 규칙 판정 요소 평균 ==")
    print(fac.to_string())

    # 같은 사람의 반복 판단 일관성
    pair = pd.concat([first.rename("a"), rep.rename("b")], axis=1, join="inner")
    pair = pair[(pair["a"] >= 0) & (pair["b"] >= 0)]
    intra = {}
    if len(pair):
        from sklearn.metrics import cohen_kappa_score
        intra = {"n": len(pair), "agree": round(float((pair["a"] == pair["b"]).mean()), 4),
                 "kappa_quadratic": round(float(cohen_kappa_score(pair["a"], pair["b"], labels=[0, 1, 2], weights="quadratic")), 4)}
        print(f"\n== 반복 문항 일관성 (intra-rater) == {intra}")

    summ.to_csv(out / "agreement_summary.csv", index=False, encoding="utf-8-sig")
    pd.concat(cms, keys=[c.columns.name for c in cms]).to_csv(out / "agreement_confusion.csv", encoding="utf-8-sig")
    df.to_csv(out / "agreement_items.csv", index=False, encoding="utf-8-sig")
    pd.Series(intra, dtype=object).to_csv(out / "intra_rater.csv", encoding="utf-8-sig")
    print(f"\n[agree] 저장: {out}")


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample", help="표본 추출 (Colab)")
    s.add_argument("--data", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True, help="라벨링 폴더 (queue.csv, images/)")
    s.add_argument("--split", default="test")
    s.add_argument("--n", type=int, default=200, help="표본 보행자 수 (등급별 1/3씩)")
    s.add_argument("--repeat", type=int, default=20, help="일관성 확인용 반복 문항 수")
    s.add_argument("--per-clip", type=int, default=3, help="등급별로 같은 clip에서 뽑는 최대 인원")
    s.add_argument("--min-h", type=float, default=0.04, help="박스 높이 / 이미지 높이 최소값")
    s.add_argument("--seed", type=int, default=0)

    lb = sub.add_parser("label", help="라벨링 (맥)")
    lb.add_argument("--dir", type=Path, required=True)
    lb.add_argument("--width", type=int, default=1000, help="왼쪽 장면 표시 폭 (픽셀). 화면이 크면 1280")

    a = sub.add_parser("agree", help="일치도 계산 (Colab)")
    a.add_argument("--dir", type=Path, required=True)
    a.add_argument("--key", type=Path, default=None, help=f"기본: --dir 의 부모 폴더/{KEY_NAME}")
    a.add_argument("--data", type=Path, default=None, help="--models 를 쓸 때 필요")
    a.add_argument("--split", default="test")
    a.add_argument("--models", nargs="*", default=[], help="가중치@크기:head|:learned|:joint (정답 박스에 적용)")
    a.add_argument("--risk-heads", nargs="*", default=[])
    a.add_argument("--batch", type=int, default=8)
    a.add_argument("--device", default=None)
    a.add_argument("--boot", type=int, default=2000)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "sample":
        sample(args)
    elif args.cmd == "label":
        label(args)
    else:
        if args.models and args.data is None:
            ap.error("--models 에는 --data 가 필요합니다")
        agree(args)


if __name__ == "__main__":
    main()
