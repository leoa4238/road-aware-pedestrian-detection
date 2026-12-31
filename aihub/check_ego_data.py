"""자차 궤적 기반 통로 학습이 가능한지 데이터를 점검한다 (이미지·라벨은 바꾸지 않고 읽기만 한다).

확인하는 것
1. 가공 데이터(aihub_f): clip마다 프레임이 몇 장이고, 파일 이름의 숫자로 본 프레임 간격이 얼마인지.
   연속 프레임으로 자차 움직임을 추정(visual odometry)하려면 같은 clip 안에 촘촘한 연속 프레임이 있어야 한다.
2. AI-Hub 원본(선택): zip 안의 파일 목록만 읽어 GPS, 시각, 카메라 보정(calibration), 자세(pose) 정보가 있는지.
   라벨 JSON의 키 이름과 값의 형태만 보고하고, 값 자체는 --show-values를 줄 때만 출력한다.

압축은 풀지 않는다. 중첩 zip(예: Other.zip)은 --max-nested-mb 이하일 때만 메모리에서 열어 목록을 본다.

예시 (Colab):
    python aihub/check_ego_data.py --data /content/aihub_f --out /content/drive/MyDrive/rapd/results/ego_check
    python aihub/check_ego_data.py --data /content/aihub_f --raw-root "/content/drive/MyDrive/AIHub058" \
        --out /content/drive/MyDrive/rapd/results/ego_check
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import statistics
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

# 궤적·카메라 정보와 관련 있을 만한 이름 (소문자 비교)
KEYWORDS = ["gps", "gnss", "lat", "lon", "imu", "pose", "odom", "speed", "velocity", "heading", "yaw",
            "calib", "intrinsic", "extrinsic", "camera", "lidar", "timestamp", "time", "ego", "other", "meta"]
TEXT_EXT = {".json", ".txt", ".csv", ".xml", ".yaml", ".yml", ".ini", ".cfg"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
POINT_EXT = {".pcd", ".bin", ".ply", ".las"}


def hits(name: str) -> list[str]:
    low = name.lower()
    return [k for k in KEYWORDS if k in low]


# ---------------------------------------------------------------- 1. 가공 데이터

def trailing_number(stem: str) -> int | None:
    m = re.search(r"(\d+)\D*$", stem)
    return int(m.group(1)) if m else None


def check_processed(data: Path, report: list[str], summary: dict) -> None:
    path = data / "images.csv"
    if not path.exists():
        report.append(f"[가공 데이터] {path} 없음 → 건너뜀")
        return
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    by_clip: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        by_clip[r["clip"]].append(r["image"])
    sizes = sorted(len(v) for v in by_clip.values())
    report.append("[가공 데이터] images.csv")
    report.append(f"  이미지 {len(rows)}장, clip {len(by_clip)}개, clip당 프레임 중앙값 {statistics.median(sizes)} "
                  f"(최소 {sizes[0]}, 최대 {sizes[-1]})")
    report.append("  파일 이름 예시: " + ", ".join(sorted(rows[i]["image"] for i in range(0, len(rows), max(1, len(rows) // 5)))[:5]))

    gaps: list[int] = []
    unparsed = 0
    for names in by_clip.values():
        nums = sorted(n for n in (trailing_number(s) for s in names) if n is not None)
        unparsed += len(names) - len(nums)
        gaps += [b - a for a, b in zip(nums, nums[1:])]
    if gaps:
        c = Counter(gaps)
        report.append(f"  같은 clip 안 연속 파일 번호 간격: 중앙값 {statistics.median(gaps)}, "
                      f"가장 흔한 간격 {c.most_common(5)} (번호 해석 실패 {unparsed}장)")
        report.append("  → 간격이 1이면 원본의 모든 프레임, 크면 원본에서 일정 간격으로 뽑은 프레임으로 보인다."
                      " 실제 시간 간격(초)은 원본의 시각 정보나 촬영 fps로 확인해야 한다.")
    summary["processed"] = {"images": len(rows), "clips": len(by_clip), "frames_per_clip_median": statistics.median(sizes),
                            "gap_median": statistics.median(gaps) if gaps else None,
                            "gap_top": Counter(gaps).most_common(5) if gaps else []}


# ---------------------------------------------------------------- 2. 원본 zip

def describe(value, depth: int = 0) -> str:
    """값 자체가 아니라 형태만 문자열로."""
    if isinstance(value, dict):
        return "dict{" + ", ".join(list(value)[:12]) + ("…" if len(value) > 12 else "") + "}"
    if isinstance(value, list):
        inner = describe(value[0], depth + 1) if value and depth < 1 else ""
        return f"list[{len(value)}]" + (f" of {inner}" if inner else "")
    if isinstance(value, str):
        return f"str(len {len(value)})"
    return type(value).__name__


def walk_keys(obj, prefix: str = "", out: dict | None = None, depth: int = 0) -> dict:
    """중첩 키 경로 → 값 형태. 리스트는 첫 원소만 본다."""
    out = {} if out is None else out
    if depth > 4:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            out[path] = describe(v)
            walk_keys(v, path, out, depth + 1)
    elif isinstance(obj, list) and obj:
        walk_keys(obj[0], prefix + "[0]", out, depth + 1)
    return out


def scan_zip(zf: zipfile.ZipFile, label: str, args, report: list[str], summary: dict, nested_ok: bool = True) -> None:
    names = zf.namelist()
    ext = Counter(PurePosixPath(n).suffix.lower() for n in names if not n.endswith("/"))
    report.append(f"  · {label}: 파일 {len(names)}개, 확장자 {dict(ext.most_common(8))}")
    entry = {"files": len(names), "ext": dict(ext), "keyword_files": [], "json_keys": {}, "text_heads": {}}

    kw = [n for n in names if hits(PurePosixPath(n).name) and PurePosixPath(n).suffix.lower() not in IMAGE_EXT]
    if kw:
        report.append(f"    이름에 궤적·카메라 관련 단어가 있는 파일 {len(kw)}개, 예: {kw[:5]}")
        entry["keyword_files"] = kw[:50]
    if ext.get(".pcd") or ext.get(".bin"):
        report.append("    점 구름(LiDAR) 파일 있음")

    # 라벨 JSON 하나의 키 구조
    jsons = [n for n in names if n.lower().endswith(".json")]
    if jsons:
        try:
            data = json.loads(zf.read(jsons[0]).decode("utf-8"))
            keys = walk_keys(data)
            entry["json_keys"] = keys
            flagged = {k: v for k, v in keys.items() if hits(k.split(".")[-1])}
            report.append(f"    JSON 예시 {jsons[0]} 최상위 키: {list(data)[:15] if isinstance(data, dict) else type(data).__name__}")
            if flagged:
                report.append(f"    관련 키: {flagged}")
                if args.show_values and isinstance(data, dict):
                    for k in list(flagged)[:10]:
                        v = data
                        try:
                            for part in k.replace("[0]", ".0").split("."):
                                v = v[int(part)] if part.isdigit() else v[part]
                            report.append(f"      {k} = {str(v)[:120]}")
                        except (KeyError, IndexError, TypeError):
                            pass
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            report.append(f"    JSON 읽기 실패: {e}")

    # 관련 텍스트 파일의 머리 (값은 --show-values일 때만)
    for n in [n for n in kw if PurePosixPath(n).suffix.lower() in TEXT_EXT and not n.lower().endswith(".json")][:3]:
        head = zf.read(n)[:600].decode("utf-8", errors="replace").splitlines()[:3]
        entry["text_heads"][n] = head if args.show_values else [f"(줄 {len(head)}개, 첫 줄 길이 {len(head[0]) if head else 0})"]
        report.append(f"    {n} 앞부분: {entry['text_heads'][n]}")

    summary.setdefault("raw", {})[label] = entry

    if nested_ok:
        for n in [n for n in names if n.lower().endswith(".zip")]:
            size_mb = zf.getinfo(n).file_size / 1e6
            if size_mb > args.max_nested_mb:
                report.append(f"    중첩 zip {n} ({size_mb:.0f} MB) → --max-nested-mb보다 커서 건너뜀")
                continue
            with zipfile.ZipFile(io.BytesIO(zf.read(n))) as inner:
                scan_zip(inner, f"{label} > {n}", args, report, summary, nested_ok=False)


def check_raw(root: Path, args, report: list[str], summary: dict) -> None:
    if not root.is_dir():
        report.append(f"[원본] 폴더가 없습니다: {root} → 경로를 확인하세요 (Drive라면 업로드 후 다시 마운트)")
        return
    zips = sorted(root.rglob("*.zip"))
    others = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() not in {".zip"} | IMAGE_EXT)
    report.append(f"[원본] {root}: zip {len(zips)}개, zip 밖 일반 파일 {len(others)}개")
    if not zips and not others:
        report.append("  → 폴더가 비어 있습니다. Other.zip과 image_F 라벨 zip을 이 폴더에 올린 뒤 다시 실행하세요.")
    for p in others[:20]:
        report.append(f"  zip 밖 파일: {p.relative_to(root)} ({p.stat().st_size / 1e6:.1f} MB) {hits(p.name)}")
    # 이미지 zip은 크므로 목록만 보고, 라벨·기타 zip을 우선 본다
    order = sorted(zips, key=lambda p: ("image_" in p.name and "라벨" not in str(p), p.stat().st_size))
    for p in order[: args.max_zips]:
        report.append(f"  zip {p.relative_to(root)} ({p.stat().st_size / 1e9:.2f} GB) {hits(p.name)}")
        try:
            with zipfile.ZipFile(p) as zf:
                scan_zip(zf, str(p.relative_to(root)), args, report, summary)
        except zipfile.BadZipFile:
            report.append("    zip을 열 수 없음 (분할 압축이거나 손상)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, help="가공 데이터 폴더 (images.csv가 있는 aihub_f)")
    ap.add_argument("--raw-root", type=Path, help="AI-Hub 원본 zip이 있는 폴더 (선택)")
    ap.add_argument("--out", type=Path, required=True, help="보고서 저장 폴더")
    ap.add_argument("--max-zips", type=int, default=40)
    ap.add_argument("--max-nested-mb", type=float, default=300)
    ap.add_argument("--show-values", action="store_true", help="관련 키·파일의 실제 값 일부를 출력 (기본은 형태만)")
    args = ap.parse_args()
    if not args.data and not args.raw_root:
        ap.error("--data 또는 --raw-root 중 하나는 필요합니다")

    report: list[str] = []
    summary: dict = {}
    if args.data:
        check_processed(args.data, report, summary)
    if args.raw_root:
        check_raw(args.raw_root, args, report, summary)

    report.append("")
    report.append("[판단 기준]")
    report.append("  - GPS·자세(pose)·속도가 프레임 시각과 함께 있으면: 미래 궤적을 바로 만들 수 있다 (Diffusion-FS 방식).")
    report.append("  - 카메라 내부·외부 보정값이 있으면: 궤적을 사진에 정확히 투영할 수 있다. 없으면 근사값(화각, 설치 높이) 필요.")
    report.append("  - 둘 다 없고 clip 안 프레임이 촘촘하면: 연속 프레임으로 자차 움직임을 추정(visual odometry)해야 한다.")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ego_check_report.txt").write_text("\n".join(report), encoding="utf-8")
    (args.out / "ego_check_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(report))
    print(f"\n[saved] {args.out / 'ego_check_report.txt'}")


if __name__ == "__main__":
    main()
