"""A2 completeness inventory (evaluation plan v1, A2): knowledge items extracted from sources
that no system under test produced. Output: data/inventory/<book>.jsonl, one item per line:
  {id, book, kind, text, page?, section?, chapter?}

kinds
  heading   lowest-level headings inside each section (generic ones like 习题/小结 dropped)
  formula   display equations ($$...$$) from the OCR pages, de-duplicated; a separate step
            (inventory_filter.py) keeps the key formulas with an independent judge
  term      the author's own bilingual key-word tables (mse_hu, pp. 472-482)
  teacher   numbered items of the course's teacher-made summaries (phys_tian only)

    python -m cwc.inventory.py
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "inventory"
GENERIC = re.compile(r"^(习题|思考题|复习题|小结|本章小结|参考文献|练习|作业|附录|前言|目录|思考与练习|拓展阅读)")
TEACHER = {"phys_tian": ["材料物理性能/总结/材料物理性能基础知识点.pdf", "材料物理性能/总结/材料物理性能考试重点、复习题.pdf"]}
GLOSSARY = {"mse_hu": range(472, 483)}


def _id(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:10]


def headings(book: str) -> list[dict]:
    secs = json.loads((ROOT / "data" / "sections" / f"{book}.json").read_text(encoding="utf-8"))["sections"]
    out, seen = [], set()
    for s in secs:
        hs = re.findall(r"^(#{1,6})\s*(.+?)\s*$", s["text"], re.M)
        if not hs:
            continue
        depth = max(len(h[0]) for h in hs)
        levels = {len(h[0]) for h in hs}
        for lv, title in hs:
            title = re.sub(r"\s+", " ", title).strip()
            # keep headings at the section's deepest level (or all if the section has one level)
            if (len(levels) > 1 and len(lv) < depth) or GENERIC.match(title) or len(title) < 2:
                continue
            if re.fullmatch(r"第?\s*[0-9一二三四五六七八九十]+\s*[章节]?", title):
                continue
            key = (s["id"], title)
            if key in seen:
                continue
            seen.add(key)
            out.append({"id": _id(book, "h", *key), "book": book, "kind": "heading", "text": title,
                        "section": s["id"], "chapter": s["chapter_index"]})
    return out


def formulas(book: str) -> list[dict]:
    secs = json.loads((ROOT / "data" / "sections" / f"{book}.json").read_text(encoding="utf-8"))["sections"]
    out, seen = [], set()
    for s in secs:
        for part in re.split(r"(?=【第\d+页】)", s["text"]):
            m = re.match(r"【第(\d+)页】", part)
            page = int(m.group(1)) if m else None
            for eq in re.findall(r"\$\$(.+?)\$\$", part, re.S):
                eq = re.sub(r"\s+", " ", eq).strip()
                norm = re.sub(r"[\s{}\\]", "", eq)
                if len(norm) < 6 or not re.search(r"[=<>≈∝]|\\approx|\\propto|\\le|\\ge", eq) or norm in seen:
                    continue
                seen.add(norm)
                out.append({"id": _id(book, "f", norm), "book": book, "kind": "formula", "text": eq,
                            "page": page, "section": s["id"], "chapter": s["chapter_index"]})
    return out


def terms(book: str) -> list[dict]:
    if book not in GLOSSARY:
        return []
    out, seen = [], set()
    for p in GLOSSARY[book]:
        f = ROOT / "data" / "ocr" / book / "pages" / f"p{p:04d}.md"
        cells = re.findall(r"<td[^>]*>(.*?)</td>", f.read_text(encoding="utf-8"), re.S)
        for zh, en in zip(cells[0::2], cells[1::2], strict=False):
            zh, en = re.sub(r"<[^>]+>|\s+", " ", zh).strip(), re.sub(r"<[^>]+>|\s+", " ", en).strip()
            if not re.search(r"[一-鿿]", zh) or zh in seen:
                continue
            seen.add(zh)
            out.append({"id": _id(book, "t", zh), "book": book, "kind": "term", "text": zh, "en": en, "page": p})
    return out


def teacher(book: str) -> list[dict]:
    import pymupdf
    out, seen = [], set()
    for rel in TEACHER.get(book, []):
        path = ROOT / "raw" / "courses" / rel
        with pymupdf.open(path) as d:
            text = "\n".join(p.get_text() for p in d)
        text = re.sub(r"[ \t]+", " ", text)
        # numbered entries: "12. 术语：定义 ..." up to the next number
        for m in re.finditer(r"(?:^|\n)\s*(\d{1,3})\s*[.．、]\s*\n?(.+?)(?=\n\s*\d{1,3}\s*[.．、]|\Z)", text, re.S):
            item = re.sub(r"\s*\n\s*", "", m.group(2)).strip()
            if len(item) < 6 or item[:40] in seen:
                continue
            seen.add(item[:40])
            out.append({"id": _id(book, "T", item[:60]), "book": book, "kind": "teacher", "text": item[:400],
                        "source": Path(rel).name})
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for book in ("mech_shu", "phys_tian", "mse_hu"):
        items = headings(book) + formulas(book) + terms(book) + teacher(book)
        with open(OUT / f"{book}.jsonl", "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        kinds = {}
        for it in items:
            kinds[it["kind"]] = kinds.get(it["kind"], 0) + 1
        print(book, kinds)


if __name__ == "__main__":
    main()
