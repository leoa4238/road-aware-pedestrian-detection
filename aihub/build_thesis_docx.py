"""논문 초안(장별 Markdown)을 그림까지 넣은 Word 파일 하나로 만든다.

- 장 파일을 순서대로 합친다 (0_목차초안 제외). "4장_추가절"은 4장 바로 뒤에 붙인다.
- "> 사용 메모" 같은 인용 블록(초안 메모)은 기본으로 뺀다 (--keep-notes로 유지).
- "[그림 X-Y]" 캡션 줄 바로 위에 figures/ 의 해당 그림을 넣는다. 그림 파일 이름 규칙: fig3-1_*.png, fig4-x_*.png ...
  (캡션 안의 "그림 파일: `fig3-1_acrpd.svg`"가 있으면 같은 이름의 png를 우선 쓴다.)
- 캡션의 〔파일: ...〕 메모와 "〔그림 ... 위치 ...〕" 줄은 지운다. 다른 〔확인: ...〕 메모는 남긴다.
- --reference 로 대학원 양식 docx를 주면 그 스타일(글꼴, 제목, 여백)을 따른다.

    pip install pypandoc_binary   # pandoc이 없을 때
    python aihub/build_thesis_docx.py --src thesis_draft_20261212 --out 논문초안.docx [--reference 양식.docx]
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path

ORDER = ["1장", "2장", "3장", "4장_실험", "4장_추가절", "5장"]
FIG_RE = re.compile(r"^\[그림 (\d+-[\w]+)\]")


def pick_chapters(src: Path) -> list[Path]:
    files = sorted(src.glob("*.md"))
    out = []
    for key in ORDER:
        out += [f for f in files if f.name.startswith(key) and f not in out]
    return out


def find_figure(figdir: Path, num: str, caption: str) -> Path | None:
    m = re.search(r"`([^`]+)\.(svg|png)`", caption)
    if m and (figdir / f"{m.group(1)}.png").exists():
        return figdir / f"{m.group(1)}.png"
    hits = sorted(figdir.glob(f"fig{num}_*.png")) + sorted(figdir.glob(f"fig{num}.png"))
    return hits[0] if hits else None


def convert(text: str, figdir: Path, keep_notes: bool, used: list[str]) -> str:
    lines = text.splitlines()
    out: list[str] = []
    for i, ln in enumerate(lines):
        if not keep_notes and ln.startswith(">"):
            continue
        if re.match(r"^〔그림 [\w-]+ 위치", ln):
            continue
        m = FIG_RE.match(ln)
        if m:
            ln = re.sub(r"\s*〔파일:[^〕]*〕", "", ln)
            fig = find_figure(figdir, m.group(1), ln)
            if fig:
                used.append(fig.name)
                out += ["", f"![]({fig.as_posix()}){{width=100%}}", ""]
        out.append(ln)
        # 표 캡션 바로 뒤에 표가 오면 빈 줄을 넣어야 pandoc이 표로 읽는다
        if ln.startswith("[표") and i + 1 < len(lines) and lines[i + 1].startswith("|"):
            out.append("")
    return "\n".join(out)


def korean_reference(pandoc: list[str], out: Path, font: str) -> Path:
    """pandoc 기본 양식에서 한글(eastAsia) 글꼴만 지정한 reference docx를 만든다."""
    import zipfile
    base = out.with_name("_pandoc_default.docx")
    with open(base, "wb") as f:
        subprocess.run(pandoc + ["--print-default-data-file", "reference.docx"], check=True, stdout=f)
    with zipfile.ZipFile(base) as zin, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/styles.xml":
                xml = data.decode("utf-8")
                xml = re.sub(r'w:eastAsiaTheme="\w+"', f'w:eastAsia="{font}"', xml)
                xml = xml.replace('<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" />',
                                  f'<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:eastAsia="{font}" />')
                data = xml.encode("utf-8")
            zout.writestr(item, data)
    base.unlink()
    return out


def pandoc_cmd() -> list[str]:
    if shutil.which("pandoc"):
        return ["pandoc"]
    import pypandoc  # pip install pypandoc_binary
    return [pypandoc.get_pandoc_path()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="장별 .md와 figures/ 가 있는 폴더")
    ap.add_argument("--out", required=True)
    ap.add_argument("--figdir", help="그림 폴더 (기본: SRC/figures)")
    ap.add_argument("--reference", help="대학원 양식 docx (스타일만 가져온다)")
    ap.add_argument("--keep-notes", action="store_true")
    ap.add_argument("--font", default="바탕", help="양식이 없을 때 쓸 한글 글꼴")
    a = ap.parse_args()
    src = Path(a.src)
    figdir = Path(a.figdir) if a.figdir else src / "figures"
    chapters = pick_chapters(src)
    used: list[str] = []
    body = "\n\n".join(convert(p.read_text(encoding="utf-8"), figdir.resolve(), a.keep_notes, used)
                       for p in chapters)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    merged = Path(a.out).with_suffix(".md")
    merged.write_text(body, encoding="utf-8")
    pandoc = pandoc_cmd()
    ref = Path(a.reference) if a.reference else korean_reference(pandoc, merged.with_name("_reference.docx"), a.font)
    cmd = pandoc + [str(merged), "-f", "markdown+pipe_tables+tex_math_dollars", "-o", a.out, "--reference-doc", str(ref)]
    subprocess.run(cmd, check=True)
    print("chapters:", ", ".join(p.name for p in chapters))
    print("figures :", ", ".join(used) if used else "(없음)")
    print("saved   :", a.out)


if __name__ == "__main__":
    main()
