"""여러 장의 사례 그림을 가로로 이어 붙여 논문용 그림 한 장으로 만든다 (그림 4-x 등).

각 그림 아래에 (a), (b), ... 표시를 단다. 높이를 맞춰 크기를 조정하고, 사이에 흰 여백을 둔다.
입력이 AI-Hub 이미지라면 출력도 Drive에만 두고 외부에 공유하지 않는다.

    python aihub/compose_case_figure.py --out {RESULTS}/figures/fig4-x_cases.png \\
        {RESULTS}/corridor_cases/adaptive_right/CK_..._p3.jpg {RESULTS}/corridor_cases/fixed_right/CK_..._p0.jpg
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from make_road_masks import imread, imwrite


def compose(paths: list[str], height: int = 720, gap: int = 24, label_h: int = 64) -> np.ndarray:
    tiles = []
    for p in paths:
        img = imread(p)
        if img is None:
            raise FileNotFoundError(p)
        w = round(img.shape[1] * height / img.shape[0])
        tiles.append(cv2.resize(img, (w, height), interpolation=cv2.INTER_AREA))
    total_w = sum(t.shape[1] for t in tiles) + gap * (len(tiles) - 1)
    canvas = np.full((height + label_h, total_w, 3), 255, np.uint8)
    x = 0
    for i, t in enumerate(tiles):
        canvas[:height, x:x + t.shape[1]] = t
        label = f"({chr(ord('a') + i)})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)
        cv2.putText(canvas, label, (x + (t.shape[1] - tw) // 2, height + (label_h + th) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3, cv2.LINE_AA)
        x += t.shape[1] + gap
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="(a), (b), ... 순서의 그림 파일")
    ap.add_argument("--out", required=True)
    ap.add_argument("--height", type=int, default=720, help="각 그림을 맞출 높이(px)")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    img = compose(a.images, a.height)
    imwrite(str(out), img)
    print(f"saved {out} ({img.shape[1]}x{img.shape[0]})")


if __name__ == "__main__":
    main()
