"""사람 라벨 2차: 두 질문(Q1 자차 통로 포함, Q2 감속·정지 필요)으로 규칙의 구성 요소와 경보 필요성을 따로 검증한다.

1차(human_label.py, 3단계 등급 직접 판단)는 같은 사람 반복 판단 일치도가 낮아(intra-rater 2차 가중 kappa 0.10)
결론을 낼 수 없었다. 2차는 판단을 두 개의 예/아니오 질문으로 나누고, 별도 표본 20문항으로 사전 검증해
판단 기준을 확정한 뒤 본 평가 100문항(+반복 15문항)을 한다. 1차 결과와 파일은 그대로 둔다.

질문 (GUIDE에 전문)
  Q1 자차 예상 주행 통로: 자차가 지금 도로를 따라 그대로 진행할 때 차체가 지나갈 폭 안에 보행자가 있는가 (거리 무관)
  Q2 감속·정지 필요: 자차가 이 위치에서 생활도로 저속으로 진행 중이라고 가정할 때(실제로 서 있어도 같은 가정),
     이 보행자 때문에 감속하거나 정지를 준비해야 하는가
  Q2는 실제 충돌 위험이나 3단계 위험 등급 전체의 검증이 아니라 "경보가 필요한가"의 검증이다.

단계
  1) sample (Colab)  규칙 판정 요소로 4개 층(통로·가까움 / 통로·멀리 / 가장자리 / 도로 밖)을 나눠 같은 수씩 뽑는다.
     사전 검증: --n 20 --repeat 0,  본 평가: --n 100 --repeat 15 --exclude (사전 검증 key, 1차 key)
     통로 추출 실패(판단불가) 보행자는 규칙 판정이 없으므로 표본에서 빼고 그 비율을 출력한다.
     python aihub/human_label2.py sample --data /content/aihub_f --out {RAPD}/human_labels_v2_pilot --n 20 --repeat 0
  2) label (맥)  python aihub/human_label2.py label --dir ~/Downloads/human_labels_v2_pilot
     로컬에 이미지를 받을 수 없으면 Colab 안에서 버튼으로: colab_label(f"{DRIVE_DIR}/human_labels_v2_pilot")
     문항마다 Q1, Q2 순서로 묻는다. 키: 1 예  2 아니오  0 판단 불가  b 이전 질문  q 저장 후 종료
  4) 3차 (독립 검증): 평가자 간 일치도와 새 표본
     subset  이미 라벨링한 본 평가 100명에서 층별 같은 수(기본 30)를 뽑아 동료 평가자용 폴더를 만든다.
     sample  --n 60 --repeat 0 --exclude (이전 key 전부): 경보 기준을 고를 때 쓰지 않은 새 표본. clone 으로 두 번째 평가자용 복제.
     inter   두 평가자 폴더의 같은 보행자 Q1, Q2 일치도 (Cohen's kappa, clip 단위 구간).
     평가자에게는 key(규칙 판정)와 모델 결과를 주지 않는다. 화면에는 대상 보행자 박스만 나온다. GUIDE는 2차와 같다.
  3) agree (Colab)
     Q1 ↔ 규칙의 path, Q2 ↔ 세 방식(도로 기반 on_road / 자차 통로 기반 path / 통로+거리 기반 위험(2), 주의 이상(>=1)).
     지표: Accuracy, Precision, Recall, F1, FPR, Cohen's kappa + clip 단위 bootstrap 95% 구간 + 층 역확률 가중값.
     판단 불가(사람)와 판단불가(규칙: 통로 추출 실패)는 지표에서 빼고 비율을 따로 적는다.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from human_label import first_undone, imread, render, rule_args

STRATA = {"A": "통로·가까움", "B": "통로·멀리", "C": "가장자리(통로 밖, 도로 위·근처)", "D": "도로 밖"}
ANS = {1: "예", 0: "아니오", -1: "판단불가"}
ANS_EN = {1: "YES", 0: "NO", -1: "UNSURE"}
QTEXT_EN = {"q1": ["Q1  ON EGO CAR'S PATH?", "(where the car body", " will pass, any distance)", "NOT sidewalk/walkway"],
            "q2": ["Q2  SLOW DOWN / STOP?", "(assume ego drives", " slowly here)"]}

GUIDE = """
판단 기준 (규칙·모델과 무관하게, 이 한 장면만 보고 판단. 자차 = 이 영상을 찍은 차)
  Q1 자차가 그대로 가면 차체가 지나갈 자리(진행 경로) 위에 이 사람이 있는가?
     자차가 지금 도로를 따라 그대로 진행한다고 할 때, 자차 차체가 지나갈 폭(차 한 대 폭과 약간의 여유) 안에
     보행자의 몸이 일부라도 있으면 '예'. 멀리 있어도 그 자리 안이면 '예'. 교차로에서 어느 쪽으로 갈지 모르면 직진 가정.
     ※ 보행자가 다니는 길(보도, 보행 통로)에 있는지를 묻는 것이 아니다. 보도 위 사람은 대개 '아니오'.
  Q2 이 보행자 때문에 감속하거나 정지를 준비해야 하는가?
     자차가 이 위치에서 생활도로 저속(약 20~30 km/h)으로 진행 중이라고 가정한다. 실제로 서 있는 장면이어도 같은 가정.
     자차 입장만 본다(주변 차량·주차 차량에 대한 위험은 보지 않는다). 실제 충돌 여부가 아니라 '경보가 필요한가'이다.
  키: 1 예   2 아니오   0 판단 불가(사람이 아니거나 가려짐 등)   b 이전 질문   q 저장 후 종료
화면의 자홍색 박스가 판단할 보행자이고, 오른쪽은 확대 화면이다.
"""


def key_path(out: Path) -> Path:
    """규칙 판정 key는 라벨링 폴더 밖(부모 폴더)에 폴더 이름을 붙여 둔다 (1차 key를 덮어쓰지 않게)."""
    return out.parent / f"{out.name}_key.csv"


def stratum(df: pd.DataFrame) -> pd.Series:
    path, near, edge = df["path"].astype(bool), df["near"].astype(bool), df["edge"].astype(bool)
    return pd.Series(np.select([path & near, path & ~near, edge], ["A", "B", "C"], "D"), index=df.index)


# ----------------------------------------------------------------------------- 1) sample
def sample(args) -> None:
    import shutil

    from eval_common import split_images
    from eval_risk import gt_levels

    images = split_images(args.data, args.split)
    peds, _ = gt_levels(args.data, args.split, images, rule_args())
    meta = pd.read_csv(args.data / "images.csv", usecols=["image", "clip"], dtype={"image": str}, encoding="utf-8-sig")
    peds = peds.reset_index(drop=True).merge(meta.drop_duplicates("image"), on="image", how="left")
    peds["ped_id"] = peds["image"] + "#" + peds["obj_idx"].astype(str)

    n_all = len(peds)
    unk = peds["level"] < 0
    print(f"[sample] {args.split} 보행자 {n_all}명, 판단불가(통로 추출 실패) {int(unk.sum())}명 ({unk.mean():.1%}) -> 표본에서 제외")
    pool = peds[~unk & (peds["h_norm"] >= args.min_h)].copy()
    print(f"[sample] 높이 >= {args.min_h}: {len(pool)}명")
    ex_ids, ex_imgs = set(), set()
    for k in args.exclude:
        e = pd.read_csv(k, dtype={"image": str, "ped_id": str}, encoding="utf-8-sig")
        ex_ids |= set(e["ped_id"])
        ex_imgs |= set(e["image"])
    if args.exclude:  # 이전 표본의 보행자와 같은 이미지는 뺀다 (같은 장면을 두 번 판단하지 않게)
        before = len(pool)
        pool = pool[~pool["ped_id"].isin(ex_ids) & ~pool["image"].isin(ex_imgs)]
        print(f"[sample] 이전 표본 {len(args.exclude)}개 제외: {before} -> {len(pool)}명")
    pool["stratum"] = stratum(pool)

    rng = np.random.default_rng(args.seed)
    keys = list(STRATA)
    per = {k: args.n // len(keys) + (1 if i < args.n % len(keys) else 0) for i, k in enumerate(keys)}
    picked = []
    for s, n in per.items():
        g = pool[pool["stratum"] == s]
        order = g.iloc[rng.permutation(len(g))]
        taken = order[order.groupby("clip").cumcount() < args.per_clip].head(n)
        if len(taken) < n:
            print(f"[sample] {STRATA[s]}: {len(taken)}/{n}명만 뽑힘 (층 인원 {len(g)}, --per-clip 늘릴 수 있음)")
        picked.append(taken)
    smp = pd.concat(picked).reset_index(drop=True)
    pop, got = pool["stratum"].value_counts(), smp["stratum"].value_counts()
    smp["weight"] = smp["stratum"].map(lambda k: pop[k] / got[k])  # 역확률 가중치 (pool 분포로 되돌릴 때)

    q = smp.iloc[rng.permutation(len(smp))].reset_index(drop=True)
    q["repeat"] = False
    half = len(q) // 2
    if args.repeat and half:
        rep = q.iloc[rng.choice(half, size=min(args.repeat, half), replace=False)].copy()
        rep["repeat"] = True
        tail = pd.concat([q.iloc[half:], rep])
        q = pd.concat([q.iloc[:half], tail.iloc[rng.permutation(len(tail))]]).reset_index(drop=True)
    q.insert(0, "qid", np.arange(len(q)))

    out = args.out
    if (out / "labels.csv").exists():
        sys.exit(f"{out / 'labels.csv'} 가 이미 있습니다. 라벨을 덮어쓰지 않도록 다른 --out 을 쓰세요")
    (out / "images").mkdir(parents=True, exist_ok=True)
    q[["qid", "ped_id", "image", "x1", "y1", "x2", "y2", "repeat"]].to_csv(out / "queue.csv", index=False, encoding="utf-8-sig")
    by_stem = {p.stem: p for p in images}
    for stem in q["image"].unique():
        shutil.copy2(by_stem[stem], out / "images" / by_stem[stem].name)
    cols = ["ped_id", "image", "obj_idx", "clip", "x1", "y1", "x2", "y2", "h_norm", "stratum", "weight", "level",
            "on_road", "on_ego", "lateral_m", "edge_dist_m", "path", "edge", "near"]
    smp[cols].rename(columns={"level": "rule_level"}).to_csv(key_path(out), index=False, encoding="utf-8-sig")
    pd.DataFrame([{"split": args.split, "n_peds": n_all, "n_unknown": int(unk.sum()), "unknown_rate": round(float(unk.mean()), 4),
                   **{f"pool_{s}": int(pop.get(s, 0)) for s in keys}}]).to_csv(
        out.parent / f"{out.name}_pool.csv", index=False, encoding="utf-8-sig")

    print(f"[sample] 표본 {len(smp)}명 (" + ", ".join(f"{STRATA[s]} {got.get(s, 0)}" for s in keys) +
          f"), 반복 {int(q['repeat'].sum())}문항, 총 {len(q)}문항, 이미지 {q['image'].nunique()}장, clip {smp['clip'].nunique()}개")
    print(f"[sample] 라벨링 폴더: {out}  (맥으로 이 폴더만 내려받기)")
    print(f"[sample] 규칙 판정 key: {key_path(out)}  (내려받지 말 것)")


# ----------------------------------------------------------------------------- 2) label
def label(args) -> None:
    import cv2

    d = args.dir
    q = pd.read_csv(d / "queue.csv", dtype={"image": str, "ped_id": str}, encoding="utf-8-sig")
    lab_path = d / "labels.csv"
    done: dict[int, tuple[int, int]] = {}
    if lab_path.exists():
        lab = pd.read_csv(lab_path, dtype={"ped_id": str}, encoding="utf-8-sig")
        done = {int(r.qid): (int(r.q1), int(r.q2)) for r in lab.itertuples()}  # 같은 qid는 마지막 값
    else:
        lab_path.write_text("qid,ped_id,q1,q2,seconds,time\n", encoding="utf-8-sig")
    print(GUIDE)
    idx = first_undone(q, done)
    print(f"[label] {len(q)}문항 중 {len(done)}개 완료, {idx + 1}번부터 시작")
    win = "human label v2"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    keys = {ord("1"): 1, ord("2"): 0, ord("0"): -1}
    cache: dict[str, np.ndarray] = {}
    step, a1, t0 = "q1", None, time.time()
    while idx < len(q):
        row = q.iloc[idx]
        if row.image not in cache:
            p = next((d / "images").glob(f"{row.image}.*"), None)
            img = imread(p) if p is not None else None
            if img is None:
                sys.exit(f"이미지를 찾을 수 없습니다: {d / 'images' / row.image}")
            cache = {row.image: img}
        prev = done.get(int(row.qid))
        lines = [f"{idx + 1} / {len(q)}", ""] + QTEXT_EN[step] + ["", "1 YES   2 NO", "0 UNSURE", "b back  q quit"]
        if step == "q2":
            lines += ["", f"Q1: {ANS_EN[a1]}"]
        elif prev is not None:
            lines += ["", f"saved: {ANS_EN[prev[0]]} / {ANS_EN[prev[1]]}"]
        cv2.imshow(win, render(cache[row.image], row, idx, len(q), None, args.width, lines))
        if step == "q1":
            t0 = time.time()
        k = cv2.waitKey(0) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("b"):  # Q2에서는 같은 문항 Q1로, Q1에서는 이전 문항으로
            if step == "q2":
                step = "q1"
            else:
                idx = max(idx - 1, 0)
            continue
        if k not in keys:
            continue
        if step == "q1":
            a1, step = keys[k], "q2"
            continue
        done[int(row.qid)] = (a1, keys[k])
        with open(lab_path, "a", encoding="utf-8") as f:
            f.write(f"{int(row.qid)},{row.ped_id},{a1},{keys[k]},{time.time() - t0:.1f},{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        step = "q1"
        idx = first_undone(q, done)
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    print(f"[label] {len(done)}/{len(q)} 완료. 결과: {lab_path}" + ("  (전부 완료, Drive 라벨링 폴더에 올리세요)" if len(done) == len(q) else ""))


# ----------------------------------------------------------------------------- 2b) label (Colab, 버튼)
def colab_label(d, width: int = 1000) -> None:
    """Colab 노트북 안에서 버튼으로 라벨링한다 (로컬 PC에 이미지를 내려받을 수 없을 때).
    결과는 같은 형식의 labels.csv로 Drive 라벨링 폴더에 바로 저장된다. 언제 멈춰도 다시 실행하면 이어서 한다.
        from human_label2 import colab_label; colab_label(f"{DRIVE_DIR}/human_labels_v2_pilot")
    """
    import cv2
    import ipywidgets as w
    from IPython.display import display

    d = Path(d)
    q = pd.read_csv(d / "queue.csv", dtype={"image": str, "ped_id": str}, encoding="utf-8-sig")
    lab_path = d / "labels.csv"
    done: dict[int, tuple[int, int]] = {}
    if lab_path.exists():
        lab = pd.read_csv(lab_path, dtype={"ped_id": str}, encoding="utf-8-sig")
        done = {int(r.qid): (int(r.q1), int(r.q2)) for r in lab.itertuples()}
    else:
        lab_path.write_text("qid,ped_id,q1,q2,seconds,time\n", encoding="utf-8-sig")
    print(GUIDE.replace("  키: 1 예   2 아니오   0 판단 불가(사람이 아니거나 가려짐 등)   b 이전 질문   q 저장 후 종료\n",
                        "  버튼: 예 / 아니오 / 판단 불가 / 이전 질문. 언제 멈춰도 이 셀을 다시 실행하면 이어서 한다.\n"))
    st = {"idx": first_undone(q, done), "step": "q1", "a1": None, "t0": time.time(), "img": (None, None)}
    img_w = w.Image(format="jpeg")
    head = w.HTML()
    btns = {1: w.Button(description="예 (YES)", button_style="success"),
            0: w.Button(description="아니오 (NO)", button_style="danger"),
            -1: w.Button(description="판단 불가")}
    back = w.Button(description="이전 질문", button_style="warning")

    def show() -> None:
        if st["idx"] >= len(q):
            head.value = f"<b>{len(done)}/{len(q)} 완료.</b> labels.csv가 Drive에 저장됐다: {lab_path}"
            for b in list(btns.values()) + [back]:
                b.disabled = True
            return
        row = q.iloc[st["idx"]]
        if st["img"][0] != row.image:
            p = next((d / "images").glob(f"{row.image}.*"), None)
            img = imread(p) if p is not None else None
            if img is None:
                head.value = f"이미지를 찾을 수 없다: {row.image}"
                return
            st["img"] = (row.image, img)
        step = st["step"]
        lines = [f"{st['idx'] + 1} / {len(q)}", ""] + QTEXT_EN[step]
        if step == "q2":
            lines += ["", f"Q1: {ANS_EN[st['a1']]}"]
        view = render(st["img"][1], row, st["idx"], len(q), None, width, lines)
        img_w.value = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
        qtxt = ("Q1. 자차가 그대로 가면 <u>차체가 지나갈 자리(진행 경로)</u> 위에 이 사람이 있는가? (거리 무관, 보도 여부가 아님)"
                if step == "q1" else
                "Q2. 저속 주행을 가정할 때 이 보행자 때문에 감속하거나 정지를 준비해야 하는가?")
        prev = done.get(int(row.qid))
        saved = f" &nbsp; (저장된 답: Q1 {ANS[prev[0]]}, Q2 {ANS[prev[1]]})" if prev and step == "q1" else ""
        head.value = f"<b>{st['idx'] + 1} / {len(q)}</b> &nbsp; {qtxt}{saved}"
        if step == "q1":
            st["t0"] = time.time()

    def answer(v: int) -> None:
        if st["idx"] >= len(q):
            return
        if st["step"] == "q1":
            st["a1"], st["step"] = v, "q2"
        else:
            row = q.iloc[st["idx"]]
            done[int(row.qid)] = (st["a1"], v)
            with open(lab_path, "a", encoding="utf-8") as f:
                f.write(f"{int(row.qid)},{row.ped_id},{st['a1']},{v},{time.time() - st['t0']:.1f},"
                        f"{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            st["step"], st["idx"] = "q1", first_undone(q, done)
        show()

    def go_back(_) -> None:
        if st["step"] == "q2":
            st["step"] = "q1"
        else:
            st["idx"] = max(st["idx"] - 1, 0)
        show()

    for v, b in btns.items():
        b.on_click(lambda _, v=v: answer(v))
    back.on_click(go_back)
    display(w.VBox([head, w.HBox(list(btns.values()) + [back]), img_w]))
    show()


# ----------------------------------------------------------------------------- 3) agree
def binary_metrics(h: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> dict:
    """h, p: 0/1. Accuracy, Precision, Recall, F1, FPR, Cohen's kappa (w: 표본 가중치)."""
    w = np.ones(len(h)) if w is None else np.asarray(w, float)
    h, p = np.asarray(h, bool), np.asarray(p, bool)
    tp, fp = w[h & p].sum(), w[~h & p].sum()
    fn, tn = w[h & ~p].sum(), w[~h & ~p].sum()
    n = tp + fp + fn + tn
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if (prec == prec and rec == rec and prec + rec) else np.nan
    po = (tp + tn) / n if n else np.nan
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2 if n else np.nan
    kappa = (po - pe) / (1 - pe) if n and pe < 1 else np.nan
    return {"n": int(len(h)), "accuracy": po, "precision": prec, "recall": rec, "f1": f1,
            "fpr": fp / (fp + tn) if fp + tn else np.nan, "kappa": kappa}


METRICS = ["accuracy", "precision", "recall", "f1", "fpr", "kappa"]


def clip_boot(df: pd.DataFrame, hcol: str, pcol: str, n_boot: int, seed: int) -> dict:
    """clip 단위 재표본 95% 구간 (같은 clip의 연속 프레임은 독립이 아니다)."""
    rng = np.random.default_rng(seed)
    groups = [g.index.to_numpy() for _, g in df.groupby("clip")]
    vals = {k: [] for k in METRICS}
    for _ in range(n_boot):
        s = df.loc[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])]
        m = binary_metrics(s[hcol].to_numpy(), s[pcol].to_numpy())
        for k in vals:
            vals[k].append(m[k])
    return {f"{k}_ci": (f"[{np.nanpercentile(v, 2.5):.3f}, {np.nanpercentile(v, 97.5):.3f}]"
                        if np.isfinite(v).any() else "") for k, v in vals.items()}


def head_factors(spec: str, key: pd.DataFrame, data: Path, split: str, args) -> tuple[str, pd.DataFrame]:
    """정답 박스에 모델 도로 head의 지도를 적용한 규칙 판정 요소 (on_road, path, level, corridor)."""
    from ultralytics import YOLO

    from eval_risk import head_road_maps, risk_levels, seg_road
    w, _, rest = spec.rpartition("@") if "@" in spec else (spec, "", "640")
    sz, _, src = rest.partition(":")
    if src not in ("", "head"):
        sys.exit(f"2차 비교는 판정 요소가 있는 :head 만 지원합니다: {spec}")
    imgsz, rargs = int(sz), rule_args()
    img_dir = data / "images" / split
    images = sorted({next(img_dir.glob(f"{s}.*")) for s in key["image"]})
    mask_hw = seg_road(images[0]).shape
    yolo = YOLO(w)
    wp = Path(w)
    name = f"{wp.parent.parent.name if wp.parent.name == 'weights' else wp.stem}@{imgsz}:head"
    prob = head_road_maps(yolo, images, imgsz, mask_hw, args.batch, args.device)
    parts = []
    for stem, g in key.groupby("image"):
        r = risk_levels(g[["x1", "y1", "x2", "y2"]].to_numpy(), prob[stem] >= rargs.road_thr, rargs)
        r.index = g.index
        parts.append(r)
    return name, pd.concat(parts)


def methods(f: pd.DataFrame) -> dict[str, pd.Series]:
    """Q2와 비교할 세 방식(+주의 이상). 통로 추출 실패(corridor False)는 NaN = 판단불가."""
    unk = ~f["corridor"].astype(bool) if "corridor" in f else f["level"] < 0
    m = {"도로 기반 (on_road)": f["on_road"].astype(float),
         "자차 통로 기반 (path)": f["path"].astype(float),
         "통로+거리 기반 위험 (level=2)": (f["level"] == 2).astype(float),
         "통로+거리 기반 주의 이상 (level>=1)": (f["level"] >= 1).astype(float)}
    for k in m:
        if k != "도로 기반 (on_road)":  # 도로 판정은 통로가 없어도 가능
            m[k] = m[k].where(~unk)
    return m


def agree(args) -> None:
    d = args.dir
    if not (d / "labels.csv").exists():
        sys.exit(f"{d / 'labels.csv'} 가 없습니다. 맥에서 라벨링한 labels.csv를 이 폴더에 올린 뒤 실행하세요")
    key = pd.read_csv(args.key or key_path(d), dtype={"image": str, "ped_id": str, "clip": str}, encoding="utf-8-sig")
    q = pd.read_csv(d / "queue.csv", dtype={"image": str, "ped_id": str}, encoding="utf-8-sig")
    lab = pd.read_csv(d / "labels.csv", dtype={"ped_id": str}, encoding="utf-8-sig").drop_duplicates("qid", keep="last")
    lab = lab.merge(q[["qid", "repeat"]], on="qid", how="left")
    first = lab[~lab["repeat"]].set_index("ped_id")[["q1", "q2"]]
    rep = lab[lab["repeat"]].set_index("ped_id")[["q1", "q2"]]
    df = key.set_index("ped_id").join(first, how="inner").reset_index()
    print(f"[agree] 라벨 {len(lab)}/{len(q)}문항, 본 문항 {len(df)}명")
    out = args.out or d.parent / f"{d.name}_agreement"
    out.mkdir(parents=True, exist_ok=True)

    # 사람 답 분포와 판단 불가 비율
    dist = []
    for qq in ("q1", "q2"):
        vc = df[qq].map(ANS).value_counts()
        dist.append({"question": qq, **{v: int(vc.get(v, 0)) for v in ANS.values()},
                     "unsure_rate": round(float((df[qq] < 0).mean()), 4)})
    dist = pd.DataFrame(dist)
    print("\n== 사람 답 분포 ==")
    print(dist.to_string(index=False))
    both = df[(df["q1"] >= 0) & (df["q2"] >= 0)]
    if len(both):
        print("\n== Q1 x Q2 (사람) ==")
        print(pd.crosstab(both["q1"].map(ANS), both["q2"].map(ANS)).to_string())

    srcs = {"rule@seg (정답 마스크)": df.assign(corridor=df["rule_level"] >= 0, level=df["rule_level"])}
    for spec in args.models:
        name, f = head_factors(spec, df, args.data, args.split, args)
        srcs[name] = f.reindex(df.index)

    rows = []
    for sname, f in srcs.items():
        comps = [("q1", "자차 통로 기반 (path)", methods(f)["자차 통로 기반 (path)"])]
        comps += [("q2", mname, s) for mname, s in methods(f).items()]
        for qq, mname, pred in comps:
            sub = df.assign(h=df[qq], p=pred.to_numpy())
            n_h_unsure = int((sub["h"] < 0).sum())
            sub = sub[sub["h"] >= 0]
            n_rule_unk = int(sub["p"].isna().sum())
            sub = sub[sub["p"].notna()]
            m = binary_metrics(sub["h"].to_numpy(), sub["p"].to_numpy())
            mw = binary_metrics(sub["h"].to_numpy(), sub["p"].to_numpy(), sub["weight"].to_numpy())
            rows.append({"source": sname, "question": qq, "method": mname, **{k: (round(v, 4) if isinstance(v, float) else v)
                         for k, v in m.items()},
                         **clip_boot(sub.reset_index(drop=True), "h", "p", args.boot, args.seed),
                         **{f"{k}_weighted": round(mw[k], 4) for k in ("accuracy", "f1", "kappa")},
                         "human_unsure": n_h_unsure, "rule_unknown": n_rule_unk,
                         "rule_unknown_rate": round(n_rule_unk / max(n_rule_unk + len(sub), 1), 4)})
    summ = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    show = ["source", "question", "method", "n"] + METRICS + ["f1_ci", "kappa_ci", "rule_unknown"]
    print("\n== 사람 답 대비 규칙 방식 (95% 구간은 clip 단위 bootstrap, 표본이 작으면 넓다) ==")
    print(summ[show].to_string(index=False))

    # 같은 사람의 반복 판단 일관성
    intra = []
    pair = first.join(rep, how="inner", lsuffix="_a", rsuffix="_b")
    for qq in ("q1", "q2"):
        p = pair[(pair[f"{qq}_a"] >= 0) & (pair[f"{qq}_b"] >= 0)]
        if len(p):
            m = binary_metrics(p[f"{qq}_a"].to_numpy(), p[f"{qq}_b"].to_numpy())
            intra.append({"question": qq, "n": len(p), "agree": round(m["accuracy"], 4), "kappa": round(m["kappa"], 4)})
    if intra:
        print("\n== 반복 문항 일관성 (intra-rater) ==")
        print(pd.DataFrame(intra).to_string(index=False))

    # 층별 사람 답 비율 (어느 층에서 규칙과 어긋나는지)
    by_s = df[df["q2"] >= 0].groupby("stratum").agg(n=("q2", "size"), q1_yes=("q1", lambda s: (s == 1).mean()),
                                                      q2_yes=("q2", "mean")).round(3)
    print("\n== 층별 사람 '예' 비율 (A 통로·가까움, B 통로·멀리, C 가장자리, D 도로 밖) ==")
    print(by_s.to_string())

    summ.to_csv(out / "agreement_v2_summary.csv", index=False, encoding="utf-8-sig")
    dist.to_csv(out / "answer_distribution.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(intra).to_csv(out / "intra_rater_v2.csv", index=False, encoding="utf-8-sig")
    by_s.to_csv(out / "by_stratum.csv", encoding="utf-8-sig")
    df.to_csv(out / "agreement_v2_items.csv", index=False, encoding="utf-8-sig")
    print(f"\n[agree] 저장: {out}")


# ----------------------------------------------------------------------------- 평가자 간 일치도 (3차)
def _copy_items(src: Path, out: Path, q: pd.DataFrame, key: pd.DataFrame) -> None:
    import shutil
    if (out / "labels.csv").exists():
        sys.exit(f"{out / 'labels.csv'} 가 이미 있습니다. 라벨을 덮어쓰지 않도록 다른 --out 을 쓰세요")
    (out / "images").mkdir(parents=True, exist_ok=True)
    q.to_csv(out / "queue.csv", index=False, encoding="utf-8-sig")
    for name in {p.name for p in (src / "images").iterdir() if p.stem in set(q["image"])}:
        shutil.copy2(src / "images" / name, out / "images" / name)
    key.to_csv(key_path(out), index=False, encoding="utf-8-sig")


def subset(args) -> None:
    """이미 라벨링한 표본에서 층별 같은 수를 뽑아 다른 평가자용 폴더를 만든다 (반복 문항 없음, 순서 새로 섞음)."""
    key = pd.read_csv(key_path(args.src), dtype={"image": str, "ped_id": str, "clip": str}, encoding="utf-8-sig")
    rng = np.random.default_rng(args.seed)
    keys = list(STRATA)
    per = {k: args.n // len(keys) + (1 if i < args.n % len(keys) else 0) for i, k in enumerate(keys)}
    picked = []
    for s_, n in per.items():
        g = key[key["stratum"] == s_]
        picked.append(g.iloc[rng.permutation(len(g))].head(n).assign(weight=lambda d, g=g, n=n: d["weight"] * len(g) / max(min(n, len(g)), 1)))
    k2 = pd.concat(picked)
    k2 = k2.iloc[rng.permutation(len(k2))].reset_index(drop=True)
    q = k2[["ped_id", "image", "x1", "y1", "x2", "y2"]].copy()
    q.insert(0, "qid", np.arange(len(q)))
    q["repeat"] = False
    _copy_items(args.src, args.out, q, k2)
    print(f"[subset] {args.src.name}에서 {len(q)}명 (" + ", ".join(f"{s_} {int((k2['stratum'] == s_).sum())}" for s_ in keys) +
          f") -> {args.out}  (평가자에게는 이 폴더만 준다. key는 주지 않는다)")


def clone(args) -> None:
    """같은 표본을 다른 평가자가 따로 라벨링하도록 폴더를 복제한다 (labels.csv는 복사하지 않는다)."""
    q = pd.read_csv(args.src / "queue.csv", dtype={"image": str, "ped_id": str}, encoding="utf-8-sig")
    key = pd.read_csv(key_path(args.src), dtype={"image": str, "ped_id": str, "clip": str}, encoding="utf-8-sig")
    _copy_items(args.src, args.out, q, key)
    print(f"[clone] {args.src.name} -> {args.out} ({len(q)}문항)")


def inter(args) -> None:
    """두 평가자의 같은 보행자 판단 일치도 (반복 문항 제외, 판단 불가 제외). clip 단위 bootstrap 구간."""
    def first(d: Path) -> pd.DataFrame:
        q = pd.read_csv(d / "queue.csv", dtype={"ped_id": str}, encoding="utf-8-sig")
        lab = pd.read_csv(d / "labels.csv", dtype={"ped_id": str}, encoding="utf-8-sig").drop_duplicates("qid", keep="last")
        lab = lab.merge(q[["qid", "repeat"]], on="qid", how="left")
        return lab[~lab["repeat"].astype(bool)].drop_duplicates("ped_id").set_index("ped_id")[["q1", "q2"]]
    a, b = first(args.a), first(args.b)
    key = pd.read_csv(key_path(args.a), dtype={"ped_id": str, "clip": str}, encoding="utf-8-sig").set_index("ped_id")
    pair = a.join(b, how="inner", lsuffix="_a", rsuffix="_b").join(key[["clip", "stratum"]], how="left")
    print(f"[inter] 공통 보행자 {len(pair)}명 ({args.a.name} x {args.b.name})")
    rows = []
    for qq in ("q1", "q2"):
        p = pair[(pair[f"{qq}_a"] >= 0) & (pair[f"{qq}_b"] >= 0)].reset_index()
        m = binary_metrics(p[f"{qq}_a"].to_numpy(), p[f"{qq}_b"].to_numpy())
        ci = clip_boot(p, f"{qq}_a", f"{qq}_b", args.boot, args.seed)
        rows.append({"question": qq, "n": len(p), "agree": round(m["accuracy"], 4), "kappa": round(m["kappa"], 4),
                     "kappa_ci": ci["kappa_ci"], "yes_a": round(float(p[f"{qq}_a"].mean()), 3),
                     "yes_b": round(float(p[f"{qq}_b"].mean()), 3),
                     "unsure_excluded": int(len(pair) - len(p))})
    res = pd.DataFrame(rows)
    print("\n== 평가자 간 일치도 (inter-rater) ==")
    print(res.to_string(index=False))
    out = args.out or args.b.parent / f"inter_{args.a.name}_x_{args.b.name}.csv"
    res.to_csv(out, index=False, encoding="utf-8-sig")
    pair.to_csv(str(out).replace(".csv", "_items.csv"), encoding="utf-8-sig")
    print(f"[inter] 저장: {out}")



# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample", help="표본 추출 (Colab)")
    s.add_argument("--data", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True, help="라벨링 폴더 (queue.csv, images/)")
    s.add_argument("--split", default="test")
    s.add_argument("--n", type=int, default=100, help="표본 보행자 수 (4개 층에 같은 수씩). 사전 검증은 20")
    s.add_argument("--repeat", type=int, default=15, help="일관성 확인용 반복 문항 수. 사전 검증은 0")
    s.add_argument("--per-clip", type=int, default=2, help="층별로 같은 clip에서 뽑는 최대 인원")
    s.add_argument("--min-h", type=float, default=0.04)
    s.add_argument("--exclude", nargs="*", type=Path, default=[], help="이전 표본 key csv (보행자·이미지 제외)")
    s.add_argument("--seed", type=int, default=1)

    lb = sub.add_parser("label", help="라벨링 (맥)")
    lb.add_argument("--dir", type=Path, required=True)
    lb.add_argument("--width", type=int, default=1000)

    a = sub.add_parser("agree", help="일치도 계산 (Colab)")
    a.add_argument("--dir", type=Path, required=True)
    a.add_argument("--key", type=Path, default=None, help="기본: --dir 부모 폴더/<폴더 이름>_key.csv")
    a.add_argument("--data", type=Path, default=None, help="--models 를 쓸 때 필요")
    a.add_argument("--split", default="test")
    a.add_argument("--models", nargs="*", default=[], help="가중치@크기:head (정답 박스에 모델 도로 지도 적용)")
    a.add_argument("--batch", type=int, default=8)
    a.add_argument("--device", default=None)
    a.add_argument("--boot", type=int, default=2000)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", type=Path, default=None)

    su = sub.add_parser("subset", help="라벨링한 표본에서 층별 같은 수를 뽑아 다른 평가자용 폴더 만들기")
    su.add_argument("--src", type=Path, required=True)
    su.add_argument("--out", type=Path, required=True)
    su.add_argument("--n", type=int, default=30)
    su.add_argument("--seed", type=int, default=7)

    cl = sub.add_parser("clone", help="같은 표본을 다른 평가자가 라벨링하도록 폴더 복제")
    cl.add_argument("--src", type=Path, required=True)
    cl.add_argument("--out", type=Path, required=True)

    it = sub.add_parser("inter", help="두 평가자 일치도")
    it.add_argument("--a", type=Path, required=True, help="평가자 1 폴더 (key는 이 폴더 기준)")
    it.add_argument("--b", type=Path, required=True, help="평가자 2 폴더")
    it.add_argument("--boot", type=int, default=2000)
    it.add_argument("--seed", type=int, default=0)
    it.add_argument("--out", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "sample":
        sample(args)
    elif args.cmd == "label":
        label(args)
    elif args.cmd == "subset":
        subset(args)
    elif args.cmd == "clone":
        clone(args)
    elif args.cmd == "inter":
        inter(args)
    else:
        if args.models and args.data is None:
            ap.error("--models 에는 --data 가 필요합니다")
        agree(args)


if __name__ == "__main__":
    main()
