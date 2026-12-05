"""A3 grounding task (2026-10-26): give the section (a page marker before every paragraph) and one card without its
sources; the model writes the sources. Scored by the ontology's grounding checks (P1, C3) plus a support check.

Output format (YAML list):
    - doc: mse_hu
      page: 212
      quote: 原文逐字复制的句子
Per source (at most 3 count):
    1.0  quote 8-150 characters, found on the cited page (fuzzy >= 90, the validator's P1 rule)
    0.2  found in the section but not on the cited page (the page is wrong)
    0.0  not found / too short / bad page format
reward = mean over counted sources, x 0.3 if no source supports the card (support below the teacher's 5th percentile)
         0 if there is no parseable source
"""
from __future__ import annotations

import re

import yaml
from rapidfuzz import fuzz

from cwc import compile as comp
from cwc import prompt_v2 as P
from cwc.tasks import common as C

N = C.validate._norm
CONTENT = ("label", "definition", "statement", "problem", "answer", "correct_understanding", "latex")
MAX_SOURCES = 3
SUPPORT_MIN = 0.25  # replaced by calibrate() with the teacher's 5th percentile

SYSTEM = """你是课程知识编译器的溯源模块。给定教材一节的原文（每段前标有【第N页】）和一张已经写好的知识卡片（缺少 sources），
请为这张卡片找出原文依据：从原文逐字复制能支撑这张卡片的最短完整句子或短语（8–150 字，不改写、不抄页码标记），
并写出引文开头所在的页（引文前面最近的那个【第N页】；跨过段内页码标记时写成范围，如 41-42）。
最多 3 条。只输出 YAML 列表，每项 {doc, page, quote}，不要输出其他内容。"""


def _bigrams(s: str) -> set[str]:
    s = N(s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def _strings(v):
    if isinstance(v, dict):
        return [x for k, y in v.items() if k not in ("quantity",) for x in _strings(y)]
    if isinstance(v, list):
        return [x for y in v for x in _strings(y)]
    return [str(v)] if v is not None else []


def support(meta: dict, quote: str) -> float:
    """Share of the quote's character pairs that also occur in the card's own text (every field except ids, links,
    sources: label, definition, statement, variables' meanings, steps, values, conditions, ...)."""
    q = _bigrams(quote)
    c = set().union(*[_bigrams(x) for x in _strings(meta)]) if meta else set()
    return len(q & c) / max(1, len(q))


SKIP = {"id", "type", "topic", "sources", "key_point", "bloom", "difficulty", *C.LINKS}


def make(book: str, title: str, sec: dict, piece: str) -> dict | None:
    """One task instance from a valid reference card (None if the card has no sources)."""
    try:
        lines, body = C.split_card(piece)
    except ValueError:
        return None
    kept, removed = C.drop_fields(lines, ["sources"])
    meta = C.meta_of(piece)
    srcs = [s for s in C.as_list(meta.get("sources")) if isinstance(s, dict) and s.get("quote")]
    if not srcs or not removed:
        return None
    if any(not 8 <= len(re.sub(r"\s", "", str(x["quote"]))) <= 150 for x in srcs):
        return None  # reference quotes must obey the current rule (old teacher quotes could be up to 300 characters)
    text = P.dense_pages(comp.clean(sec["text"]), sec["pages"][0])
    user = (f"资料 doc={book}（{title}）。本节：{sec['chapter']} / {' / '.join(sec['headings'])}\n\n# 原文\n{text}\n\n"
            f"# 卡片（缺少 sources）\n{C.join_card(kept, body)}")
    ref = yaml.safe_dump([{"doc": s.get("doc"), "page": s.get("page"), "quote": s.get("quote")} for s in srcs],
                         allow_unicode=True, sort_keys=False).strip()
    return {"task": "A3-grounding", "book": book, "section": sec["id"], "card": str(meta.get("id")),
            "type": str(meta.get("type")), "system": SYSTEM, "user": user, "reference": ref,
            "meta_card": {k: v for k, v in meta.items() if k not in SKIP and v is not None}}


def parse(output: str) -> list[dict]:
    txt = re.sub(r"^```\w*\n|```\s*$", "", output.strip(), flags=re.M)
    try:
        d = yaml.safe_load(txt)
    except yaml.YAMLError:
        return []
    if isinstance(d, dict):
        d = d.get("sources", [d])
    return [x for x in C.as_list(d) if isinstance(x, dict)]


def score(inst: dict, output: str, sec: dict) -> dict:
    srcs = parse(output)[:MAX_SOURCES]
    if not srcs:
        return {"reward": 0.0, "sources": 0, "found_on_page": 0, "wrong_page": 0, "not_found": 0, "supported": False}
    doc = C.page_doc(inst["book"])
    section = N(comp.clean(sec["text"]))
    per, on, wrong, nf, sup = [], 0, 0, 0, 0.0
    for s in srcs:
        q = str(s.get("quote", ""))
        nq = N(q)
        pages = C.validate.cards.page_list(s.get("page"))
        ok_len = 8 <= len(re.sub(r"\s", "", q)) <= 150 and "【第" not in q
        page_txt = C.validate._page_text(doc, s.get("page"), None, C.ROOT) if pages else None
        if ok_len and page_txt and fuzz.partial_ratio(nq, N(page_txt)) >= 90:
            per.append(1.0)
            on += 1
            sup = max(sup, support(inst["meta_card"], q))
        elif ok_len and len(nq) >= 8 and fuzz.partial_ratio(nq, section) >= 90:
            per.append(0.2)
            wrong += 1
            sup = max(sup, support(inst["meta_card"], q))
        else:
            per.append(0.0)
            nf += 1
    r = sum(per) / len(per)
    supported = sup >= SUPPORT_MIN
    return {"reward": round(r * (1 if supported else 0.3), 4), "sources": len(srcs), "found_on_page": on,
            "wrong_page": wrong, "not_found": nf, "support": round(sup, 3), "supported": supported}


def calibrate(instances: list[dict]) -> float:
    """SUPPORT_MIN = 5th percentile of the reference quotes' support (teacher cards)."""
    global SUPPORT_MIN
    vals = sorted(max(support(i["meta_card"], str(s.get("quote", ""))) for s in parse(i["reference"])) for i in instances
                  if parse(i["reference"]))
    SUPPORT_MIN = round(vals[int(0.05 * len(vals))], 3)
    return SUPPORT_MIN
