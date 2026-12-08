"""제안 방식(탐지 + 도로 head 한 네트워크)과 SegFormer 2단계 방식(탐지기 + 별도 분할 모델)의 계산량과 속도 비교.

같은 GPU, 같은 입력 크기, batch 1에서 네트워크 forward만 잰다 (전처리, NMS, 위험 규칙은 두 방식에 공통이라 제외).
    탐지만         baseline YOLOv8s (도로 정보 없음, 참고값)
    2단계          baseline YOLOv8s + SegFormer-B2 (정답 마스크를 만든 설정: 1024x576 입력)
    2단계(같은 해상도) baseline YOLOv8s + SegFormer-B2 (탐지기와 같은 896 폭 입력, 가벼운 쪽으로 맞춘 경우)
    제안           road_head YOLOv8s (forward 한 번에 탐지와 도로 확률)

계산량(GFLOPs)은 torch.utils.flop_counter로 실제 입력 크기(직사각형)에서 센다. 곱셈과 덧셈을 각각 1로 센다(=2 x MAC).
Ultralytics가 출력하는 GFLOPs(정사각형 imgsz 기준)와는 입력 크기가 달라 값이 다르다. 표 안에서는 모두 같은 방식으로 센다.
지연 시간은 warmup 뒤 --runs 번 반복의 중앙값과 90분위 (ms). YOLO는 배포 때처럼 Conv+BN을 합친(fuse) 뒤 잰다.

예시 (Colab):
    python aihub/bench_pipeline.py --baseline RUNS/baseline_yolov8s_i896_e50_s0/weights/best.pt \\
        --proposed RUNS/road_head_yolov8s_i896_e50_s0/weights/best.pt --data /content/data/aihub_f \\
        --out RESULTS/bench_pipeline.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch

SEG_MODEL_ID = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"  # make_road_masks.py와 같은 모델


def sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()


def flops_g(fn, *inputs) -> float:
    from torch.utils.flop_counter import FlopCounterMode
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        fn(*inputs)
    return fc.get_total_flops() / 1e9


@torch.no_grad()
def latency_ms(fns: list, inputs: list, dev: torch.device, warmup: int, runs: int) -> tuple[float, float]:
    """fns를 차례로 실행하는 한 번의 처리 시간 (2단계는 두 모델을 순서대로)."""
    for _ in range(warmup):
        for f, x in zip(fns, inputs):
            f(x)
    sync(dev)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        for f, x in zip(fns, inputs):
            f(x)
        sync(dev)
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return statistics.median(ts), ts[int(0.9 * (len(ts) - 1))]


def load_yolo(path: str, dev: torch.device):
    from ultralytics import YOLO
    net = YOLO(path).model.float().to(dev).eval()
    net.fuse(verbose=False)
    return net


def load_segformer(dev: torch.device):
    from transformers import SegformerForSemanticSegmentation
    m = SegformerForSemanticSegmentation.from_pretrained(SEG_MODEL_ID, use_safetensors=True).float().to(dev).eval()
    return lambda x: m(pixel_values=x).logits, m


def params_m(*mods) -> float:
    return sum(p.numel() for m in mods for p in m.parameters()) / 1e6


def image_hw(data: Path | None, split: str) -> tuple[int, int]:
    if data is not None:
        imgs = sorted((data / "images" / split).glob("*.jpg"))
        if imgs:
            import cv2
            im = cv2.imread(str(imgs[0]))
            if im is not None:
                return im.shape[:2]
    return 1080, 1920


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True, help="도로 head 없는 탐지기 가중치 (2단계 방식의 탐지기)")
    ap.add_argument("--proposed", required=True, help="road_head 가중치")
    ap.add_argument("--imgsz", type=int, default=896, help="탐지기 입력 폭")
    ap.add_argument("--seg-size", type=int, nargs=2, default=(1024, 576), help="SegFormer 입력 (W H), 정답 마스크 생성 설정")
    ap.add_argument("--data", type=Path, default=None, help="원본 이미지 비율을 읽을 데이터 폴더 (없으면 1920x1080)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default=None)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--no-half", action="store_true", help="FP16 측정 생략 (CPU에서는 자동 생략)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.device in (None, ""):
        dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        dev = torch.device(f"cuda:{args.device}" if str(args.device).isdigit() else args.device)
    h0, w0 = image_hw(args.data, args.split)
    nh = int(round(h0 * args.imgsz / w0))
    det_shape = (1, 3, int(math.ceil(nh / 32) * 32), args.imgsz)  # 평가 때와 같은 letterbox (eval_risk.letterbox_batch)
    seg_full = (1, 3, args.seg_size[1], args.seg_size[0])
    seg_same = (1, 3, det_shape[2], det_shape[3])
    print(f"[bench] device={dev} ({torch.cuda.get_device_name(dev) if dev.type == 'cuda' else dev.type}), "
          f"원본 {w0}x{h0}, 탐지 입력 {det_shape[3]}x{det_shape[2]}, SegFormer 입력 {seg_full[3]}x{seg_full[2]}")

    base = load_yolo(args.baseline, dev)
    prop = load_yolo(args.proposed, dev)
    if getattr(getattr(prop, "neck_attn", None), "road_head", None) is None:
        raise SystemExit(f"--proposed 에 도로 head가 없습니다: {args.proposed}")
    seg_fn, seg_mod = load_segformer(dev)

    x_det = torch.rand(det_shape, device=dev)
    x_seg = torch.rand(seg_full, device=dev)
    x_seg2 = torch.rand(seg_same, device=dev)

    g_base, g_prop = flops_g(base, x_det), flops_g(prop, x_det)
    g_seg, g_seg2 = flops_g(seg_fn, x_seg), flops_g(seg_fn, x_seg2)
    p_base, p_prop, p_seg = params_m(base), params_m(prop), params_m(seg_mod)

    rows = [
        {"method": "탐지만 (baseline)", "params_M": p_base, "GFLOPs": g_base, "fns": [base], "xs": [x_det]},
        {"method": f"2단계: baseline + SegFormer-B2 {seg_full[3]}x{seg_full[2]}", "params_M": p_base + p_seg,
         "GFLOPs": g_base + g_seg, "fns": [base, seg_fn], "xs": [x_det, x_seg]},
        {"method": f"2단계: baseline + SegFormer-B2 {seg_same[3]}x{seg_same[2]} (같은 해상도)", "params_M": p_base + p_seg,
         "GFLOPs": g_base + g_seg2, "fns": [base, seg_fn], "xs": [x_det, x_seg2]},
        {"method": "제안: road_head (한 네트워크)", "params_M": p_prop, "GFLOPs": g_prop, "fns": [prop], "xs": [x_det]},
    ]
    precisions = [("fp32", torch.float32)]
    if dev.type == "cuda" and not args.no_half:
        precisions.append(("fp16", torch.float16))
    for name, dtype in precisions:
        for m in (base, prop, seg_mod):
            m.to(dtype)
        for r in rows:
            xs = [x.to(dtype) for x in r["xs"]]
            med, p90 = latency_ms(r["fns"], xs, dev, args.warmup, args.runs)
            r[f"ms_{name}"], r[f"ms_{name}_p90"], r[f"FPS_{name}"] = med, p90, 1000 / med
        for m in (base, prop, seg_mod):
            m.float()

    ref = rows[1]  # 정답 마스크와 같은 설정의 2단계 방식
    out_rows = []
    for r in rows:
        o = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ("fns", "xs")}
        o["GFLOPs_vs_2stage"] = round(r["GFLOPs"] / ref["GFLOPs"], 3)
        o["params_vs_2stage"] = round(r["params_M"] / ref["params_M"], 3)
        for name, _ in precisions:
            o[f"ms_{name}_vs_2stage"] = round(r[f"ms_{name}"] / ref[f"ms_{name}"], 3)
        out_rows.append(o)

    cols = ["params_M", "GFLOPs"] + [c for name, _ in precisions for c in (f"ms_{name}", f"FPS_{name}")]
    print(f"\n== 계산량·속도 (batch 1, 네트워크 forward, 중앙값, {args.runs}회) ==")
    print(f"{'방식':<58}" + "".join(f"{c:>12}" for c in cols))
    for o in out_rows:
        print(f"{o['method']:<58}" + "".join(f"{o[c]:>12.2f}" for c in cols))
    prop_row, base_row = out_rows[3], out_rows[0]
    print(f"\n제안 대비: 도로 head 추가 비용 = +{prop_row['GFLOPs'] - base_row['GFLOPs']:.2f} GFLOPs "
          f"(+{(prop_row['GFLOPs'] / base_row['GFLOPs'] - 1) * 100:.1f}%), "
          f"2단계({ref['method'].split(': ')[1]}) 대비 GFLOPs {prop_row['GFLOPs_vs_2stage']:.2f}배, "
          + ", ".join(f"{n} 지연 {prop_row[f'ms_{n}_vs_2stage']:.2f}배" for n, _ in precisions))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        meta = {"device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else dev.type,
                "torch": torch.__version__, "image_hw": [h0, w0], "det_input_hw": list(det_shape[2:]),
                "seg_input_hw": list(seg_full[2:]), "runs": args.runs, "warmup": args.warmup,
                "baseline": args.baseline, "proposed": args.proposed, "segformer": SEG_MODEL_ID}
        args.out.write_text(json.dumps({"meta": meta, "rows": out_rows}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[bench] 저장: {args.out}")


if __name__ == "__main__":
    main()
