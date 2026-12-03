"""도로 인식 탐지 모델(rga.py의 변형들)을 학습하고 test split 성능, 파라미터 수, GFLOPs를 저장한다.

모든 변형을 같은 데이터 로더·증강·학습 설정으로 학습하므로 서로 공정하게 비교할 수 있다.
make_road_masks.py로 <data>/road_masks/ 를 먼저 만들어 두어야 한다.

예시 (Colab):
    python aihub/train_rga.py --data /content/data/aihub_f/dataset.yaml --variant rga --epochs 50 \
        --project /content/drive/MyDrive/rapd/runs --results-dir /content/drive/MyDrive/rapd/results --resume

비교 실험 순서 (같은 seed):
    baseline -> road_input -> road_head -> cbam -> rga -> rga_boundary

작은 객체용 P2 head 구조 (--cfg로 모델 구조를 따로 주고, --model 가중치에서 맞는 층만 가져온다):
    python aihub/train_rga.py --data .../dataset.yaml --variant road_head --cfg yolov8s-p2.yaml         --model yolov8s.pt --imgsz 896 --batch 16 --resume
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics.nn.tasks import attempt_load_one_weight
from ultralytics.utils.torch_utils import get_flops

from rga import VARIANTS, RoadTrainer, RoadValidator

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="rga")
    parser.add_argument("--model", default="yolov8s.pt", help="사전학습 가중치 (베이스라인과 같은 크기로 맞출 것)")
    parser.add_argument("--cfg", default=None,
                        help="모델 구조 yaml (예: yolov8s-p2.yaml). 주면 --model은 사전학습 가중치로만 쓴다")
    parser.add_argument("--road-loss-weight", type=float, default=1.0, help="도로 분할 보조 손실 가중치")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fraction", type=float, default=1.0, help="학습 데이터 일부만 사용 (빠른 점검용)")
    parser.add_argument("--name", default=None)
    parser.add_argument("--resume", action="store_true", help="weights/last.pt가 있으면 이어서 학습")
    parser.add_argument("--project", type=Path, default=REPO / "outputs" / "aihub" / "runs")
    parser.add_argument("--results-dir", type=Path, default=REPO / "outputs" / "aihub" / "results")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    # 백업 zip을 다른 경로에 풀어도 동작하도록 dataset.yaml의 path를 실제 위치로 맞춘다
    lines = args.data.read_text(encoding="utf-8").splitlines()
    lines = [f"path: {args.data.resolve().parent.as_posix()}" if l.startswith("path:") else l for l in lines]
    args.data.write_text("\n".join(lines) + "\n", encoding="utf-8")

    arch = Path(args.cfg or args.model).stem
    size = "" if args.imgsz == 640 else f"_i{args.imgsz}"  # 640 실험의 기존 이름은 그대로 둔다
    name = args.name or f"{args.variant}_{arch}{size}_e{args.epochs}_s{args.seed}"
    last = args.project / name / "weights" / "last.pt"
    device = {"device": args.device} if args.device is not None else {}

    if args.resume and last.exists():
        trainer = RoadTrainer(overrides={"model": str(last), "data": str(args.data), "resume": str(last), **device})
    else:
        trainer = RoadTrainer(overrides={
            "model": args.cfg or args.model, **({"pretrained": args.model} if args.cfg else {}),
            "data": str(args.data), "epochs": args.epochs, "imgsz": args.imgsz,
            "batch": args.batch, "seed": args.seed, "deterministic": True, "workers": args.workers,
            "fraction": args.fraction, "project": str(args.project), "name": name, "exist_ok": True, **device,
        })
        trainer.road_variant = args.variant
        trainer.road_loss_weight = args.road_loss_weight
    try:
        trainer.train()
    except AssertionError as e:
        if "nothing to resume" not in str(e):
            raise
        print(f"[resume] {name} 학습은 이미 끝났으므로 test 평가만 진행합니다.")

    best = args.project / name / "weights" / "best.pt"
    validator = RoadValidator(args={
        "model": str(best), "data": str(args.data), "split": "test", "imgsz": args.imgsz, "batch": args.batch,
        "project": str(args.project), "name": f"{name}_test", "exist_ok": True, "plots": True, **device,
    })
    validator()
    box = validator.metrics.box

    model, _ = attempt_load_one_weight(str(best))
    result = {
        "name": name, "variant": model.road_variant, "road_loss_weight": model.road_loss_weight,
        "model": args.model, "cfg": args.cfg, "epochs": args.epochs, "imgsz": args.imgsz, "seed": args.seed,
        "mAP50": float(box.map50), "mAP50_95": float(box.map),
        "per_class_mAP50": {validator.names[int(c)]: float(ap) for c, ap in zip(box.ap_class_index, box.ap50)},
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        "GFLOPs": round(get_flops(model, args.imgsz), 2),
    }
    out = args.results_dir / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
