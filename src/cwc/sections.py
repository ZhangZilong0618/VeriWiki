"""Split OCR'd textbooks into sections (the compile units).

1. Collect every markdown heading line with its page and line number.
2. The teacher model cleans the noisy OCR headings into a section tree
   (drops running headers / misdetected lines, restores numbering, marks
   non-content parts such as 目录, 习题, 参考文献).
3. Cut the page text at the kept headings; long sections are split at their
   sub-headings, short neighbours are merged, so units are ~1.5k-9k chars.

    python -m cwc.sections.py mse_hu mech_shu phys_tian
Output: data/sections/<book>.json
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cwc import llm  # noqa: E402

BOOKS = {
    "mse_hu": "材料科学基础（胡庚祥 等）",
    "mech_shu": "工程材料力学性能（第3版，束德林）",
    "phys_tian": "材料物理性能（田莳）",
}
MIN_CHARS, MAX_CHARS = 1500, 9000
# Heading cleanup is data preparation, not the teacher's compile, so any strong model
# may do it; set CWC_SECTION_MODEL to override (used when the teacher quota was exhausted).
import os  # noqa: E402
SECTION_MODEL = os.environ.get("CWC_SECTION_MODEL") or None
SKIP_KINDS = {"front", "toc", "exercise", "summary", "references", "appendix", "index"}


def pages(book: str) -> dict[int, list[str]]:
    d = ROOT / "data" / "ocr" / book / "pages"
    return {int(f.stem[1:]): f.read_text(encoding="utf-8").splitlines() for f in sorted(d.glob("p*.md"))}


def headings(pg: dict[int, list[str]]) -> list[dict]:
    out = []
    for p, lines in pg.items():
        for i, line in enumerate(lines):
            if re.match(r"^#{1,6} ", line):
                out.append({"page": p, "line": i, "text": re.sub(r"^#+\s*", "", line).strip()[:60]})
    return out


PROMPT = """下面是教材《{title}》OCR 后识别出的全部标题行（格式：编号|页|行|文字）。OCR 有噪声：标题级别不可靠、编号中的点常丢失（“221”应为“2.2.1”）、页眉（如书名）和正文句子会被误识别为标题。

请输出这本书真实的章节结构，只保留真正的章、节、小节标题（最多三级），并为每条标出种类：
- content：正文章节
- front：前言、目录、出版信息
- exercise：习题、复习题、思考题
- summary：本章小结
- references：参考文献
- appendix：附录、索引
只输出 JSON 数组，每项 {{"i": 原编号, "level": 1|2|3, "number": "规范化编号（如 2.2.1 或 第四节/三、）", "title": "规范化标题", "kind": "..."}}，按原顺序，不要编造原文没有的标题。

{lines}"""


def clean_headings(book: str, hs: list[dict]) -> list[dict]:
    lines = "\n".join(f"{k}|{h['page']}|{h['line']}|{h['text']}" for k, h in enumerate(hs))
    out = llm.chat([{"role": "user", "content": PROMPT.format(title=BOOKS[book], lines=lines)}],
                   model=SECTION_MODEL, thinking=True, max_tokens=60000)
    items = json.loads(re.search(r"\[.*\]", out, re.S).group(0))
    keep = []
    for it in items:
        k = int(it["i"])
        if 0 <= k < len(hs):
            keep.append({**hs[k], **{f: it.get(f) for f in ("level", "number", "title", "kind")}})
    keep.sort(key=lambda h: (h["page"], h["line"]))
    return keep


def cut(pg: dict[int, list[str]], heads: list[dict]) -> list[dict]:
    """Text of each heading up to the next kept heading."""
    order = sorted(pg)
    units = []
    for j, h in enumerate(heads):
        end = heads[j + 1] if j + 1 < len(heads) else {"page": order[-1] + 1, "line": 0}
        buf, pages_used = [], []
        for p in order:
            if p < h["page"] or p > end["page"]:
                continue
            lines = pg[p]
            a = h["line"] if p == h["page"] else 0
            b = end["line"] if p == end["page"] else len(lines)
            if b > a:
                buf.append(f"【第{p}页】\n" + "\n".join(lines[a:b]))
                pages_used.append(p)
        units.append({**h, "text": "\n".join(buf), "pages": pages_used})
    return units


def group(units: list[dict]) -> list[dict]:
    """Build compile units: level<=2 sections; split oversize ones at level 3; merge tiny neighbours."""
    chapters, cur = [], None
    for u in units:
        if u["kind"] != "content":
            cur = None
            continue
        if u["level"] == 1:
            cur = {"chapter": f"{u['number']} {u['title']}".strip(), "parts": []}
            chapters.append(cur)
        if cur is None:
            cur = {"chapter": "（无章标题）", "parts": []}
            chapters.append(cur)
        cur["parts"].append(u)
    out = []
    for ci, ch in enumerate(chapters):
        secs, s = [], None
        for u in ch["parts"]:
            if u["level"] <= 2 or s is None:
                s = {"heads": [u], "subs": []}
                secs.append(s)
            else:
                s["subs"].append(u)
        units_c = []
        for s in secs:
            whole = s["heads"] + s["subs"]
            size = sum(len(x["text"]) for x in whole)
            if size <= MAX_CHARS or not s["subs"]:
                units_c.append(whole)
            else:  # split at level-3 headings, keeping the section intro with the first subsection
                buf = [s["heads"][0]]
                for x in s["subs"]:
                    if sum(len(y["text"]) for y in buf) + len(x["text"]) > MAX_CHARS and len(buf) > 1:
                        units_c.append(buf)
                        buf = []
                    buf.append(x)
                units_c.append(buf)
        merged = []
        for u in units_c:
            if merged and sum(len(x["text"]) for x in merged[-1]) < MIN_CHARS:
                merged[-1] += u
            else:
                merged.append(u)
        pieces = []
        for u in merged:  # still too long (no usable sub-headings): split at page boundaries
            text = "\n".join(x["text"] for x in u)
            if len(text) <= MAX_CHARS * 1.3:
                pieces.append((u, text))
                continue
            chunks, buf = [], ""
            for part in re.split(r"(?=【第\d+页】)", text):
                if buf and len(buf) + len(part) > MAX_CHARS:
                    chunks.append(buf)
                    buf = ""
                buf += part
            if buf:
                chunks.append(buf)
            for t in chunks:
                pieces.append((u, t))
        for k, (u, text) in enumerate(pieces):
            out.append({"id": f"c{ci + 1:02d}-s{k + 1:02d}", "chapter": ch["chapter"], "chapter_index": ci + 1,
                        "title": " / ".join(f"{x['number'] or ''} {x['title']}".strip() for x in u if x["level"] <= 2)
                                 or f"{u[0]['number'] or ''} {u[0]['title']}".strip(),
                        "headings": [f"{x['number'] or ''} {x['title']}".strip() for x in u],
                        "pages": sorted(int(p) for p in set(re.findall(r"【第(\d+)页】", text))),
                        "chars": len(text), "text": text})
    return out


def main(books):
    outdir = ROOT / "data" / "sections"
    outdir.mkdir(parents=True, exist_ok=True)
    for book in books:
        pg = pages(book)
        heads = clean_headings(book, headings(pg))
        units = cut(pg, heads)
        secs = group(units)
        skipped = sorted({h["kind"] for h in heads} - {"content"})
        (outdir / f"{book}.json").write_text(json.dumps({"book": book, "title": BOOKS[book], "headings": heads,
                                                         "sections": secs}, ensure_ascii=False, indent=1), encoding="utf-8")
        chs = sorted({s["chapter"] for s in secs}, key=lambda c: [s["chapter"] for s in secs].index(c))
        print(f"{book}: {len(heads)} headings kept, {len(chs)} chapters, {len(secs)} sections, "
              f"chars {sum(s['chars'] for s in secs)}, min {min(s['chars'] for s in secs)}, "
              f"max {max(s['chars'] for s in secs)}; skipped kinds {skipped}", flush=True)
        for c in chs:
            print("   ", c, sum(1 for s in secs if s["chapter"] == c))


if __name__ == "__main__":
    main(sys.argv[1:] or list(BOOKS))
