"""Demo: ask a course question, get an answer from the compiled wiki with clickable
sources (card -> textbook page image) and the cards' link graph; optionally side by side
with the plain "search the raw textbook" answer. Local use only (textbook pages are not public).

    python -m cwc.demo --wiki runs/teacher --port 8200
    (on the laptop)  ssh -N -L 8200:127.0.0.1:8200 <gpu-host>   then open http://localhost:8200
"""

from __future__ import annotations

import argparse
import functools
import json
import re
import sys
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ontology"))
import cards as ek_cards  # noqa: E402
from cwc import reader  # noqa: E402

COURSE_OF = {v: k for k, v in reader.BOOK_OF.items()}
REL_ZH = {"prerequisites": "前置知识", "kind_of": "是一种", "part_of": "属于", "contrasts_with": "对比",
          "related_to": "相关", "explains": "解释", "applies_to": "用于", "formalizes": "公式化",
          "defines": "定义", "derived_from": "推导自", "approximates": "近似", "based_on": "依据",
          "measured_by": "测量方法", "property_of": "性质", "indicates": "表明", "observed_in": "见于",
          "exemplifies": "例题", "about": "关于", "distorts": "误解", "corrected_by": "纠正",
          "quantity": "变量"}
WIKI = ROOT / "runs" / "teacher"
app = FastAPI()


class Ask(BaseModel):
    q: str
    book: str
    compare_raw: bool = False


@functools.lru_cache(maxsize=None)
def book_wiki(book: str):
    """Cards of one book in reader.wiki_graph order, with typed edges for the graph view."""
    root = WIKI / book
    passages, nb = reader.wiki_graph(root)
    meta, index, edges = [], {}, []
    for d in sorted(root.rglob("_course.yaml")):
        w = ek_cards.load(d.parent)
        for cid, m in w.cards.items():
            index[(d.parent, cid)] = len(meta)
            meta.append({"key": f"{d.parent.name}/{cid}", "id": cid, "chapter": d.parent.name,
                         "type": m.get("type"), "label": m.get("label") or cid,
                         "front": json.loads(json.dumps(m, ensure_ascii=False, default=str)),
                         "body": w.bodies.get(cid, ""), "_dir": d.parent})
    for i, m in enumerate(meta):
        fm = m["front"]
        rels = [(f, t) for f in ek_cards.LINKS for t in ek_cards._as_list(fm.get(f))]
        rels += [("quantity", v.get("quantity")) for v in fm.get("variables") or [] if isinstance(v, dict)]
        for f, t in rels:
            j = index.get((m["_dir"], str(t))) if t else None
            if j is not None and j != i:
                edges.append((i, j, f))
    for m in meta:
        m["links"] = []
    for i, j, f in edges:  # readable link list per card (both directions)
        meta[i]["links"].append({"rel": REL_ZH.get(f, f), "dir": "out", "i": j, "label": meta[j]["label"], "type": meta[j]["type"]})
        meta[j]["links"].append({"rel": REL_ZH.get(f, f), "dir": "in", "i": i, "label": meta[i]["label"], "type": meta[i]["type"]})
    retr = reader.GraphRetriever(passages, nb)
    return meta, edges, retr


@functools.lru_cache(maxsize=None)
def raw_retriever(book: str):
    return reader.Retriever(reader.raw_passages(book))


def search_idx(retr: reader.GraphRetriever, query: str) -> list[int]:
    """reader.GraphRetriever.search, returning card indices instead of texts."""
    with retr._lock:
        q = retr.model.encode([query], prompt_name="query", normalize_embeddings=True)[0]
    sims = retr.emb @ q
    order = [int(i) for i in np.argsort(-sims)]
    seeds = order[:retr.SEEDS]
    linked = sorted({j for i in seeds for j in retr.nb[i]} - set(seeds), key=lambda j: -sims[j])
    out, used, seen = [], 0, set()
    for i in seeds + linked + order[retr.SEEDS:reader.TOP_K * 3]:
        if i in seen:
            continue
        seen.add(i)
        n = len(retr.passages[i])
        if used + n > reader.BUDGET_CHARS and out:
            break
        out.append(i)
        used += n
        if len(out) >= reader.TOP_K:
            break
    return out


SYS = "你是材料科学与工程专业课程的助教。"
PROMPT_WIKI = """# 课程知识卡片
{ctx}

# 学生的问题
{q}

请依据上面的知识卡片回答（不超过 300 字）。每句话后用 [编号] 标出依据的卡片，例如 [2]；卡片里没有的内容不要编造，资料不够时直接说明。"""
PROMPT_RAW = """# 教材片段
{ctx}

# 学生的问题
{q}

请依据上面的教材片段回答（不超过 300 字）；片段里没有的内容不要编造，资料不够时直接说明。"""


@app.post("/api/ask")
def ask(a: Ask):
    if a.book not in books():
        raise HTTPException(404, "unknown book")
    meta, edges, retr = book_wiki(a.book)
    hits = search_idx(retr, a.q)
    ctx = "\n\n".join(f"[{k}] {retr.passages[i]}" for k, i in enumerate(hits, 1))
    ans = reader.chat(reader.READERS["qwen3-8b"], [{"role": "system", "content": SYS},
                      {"role": "user", "content": PROMPT_WIKI.format(ctx=ctx, q=a.q)}], max_tokens=800)
    shown = set(hits) | {j for i in hits[:3] for j in retr.nb[i]}
    nodes = [{"i": i, "key": meta[i]["key"], "type": meta[i]["type"], "label": meta[i]["label"],
              "n": hits.index(i) + 1 if i in hits else None} for i in sorted(shown)]
    links = [{"from": s, "to": t, "rel": REL_ZH.get(f, f)} for s, t, f in edges if s in shown and t in shown]
    out = {"answer": ans, "cards": [card_json(meta[i], k) | {"i": i} for k, i in enumerate(hits, 1)],
           "graph": {"nodes": nodes, "edges": links}}
    if a.compare_raw:
        ps = raw_retriever(a.book).search(a.q)
        raw_ans = reader.chat(reader.READERS["qwen3-8b"], [{"role": "system", "content": SYS},
                              {"role": "user", "content": PROMPT_RAW.format(ctx="\n\n---\n".join(ps), q=a.q)}], max_tokens=800)
        out["raw"] = {"answer": raw_ans, "passages": ps}
    return out


def card_json(m: dict, n: int | None = None) -> dict:
    return {k: v for k, v in m.items() if not k.startswith("_")} | {"n": n}


@app.get("/api/card/{book}/{i}")
def card(book: str, i: int):
    meta, _, _ = book_wiki(book)
    if not 0 <= i < len(meta):
        raise HTTPException(404)
    return card_json(meta[i]) | {"i": i}


@functools.lru_cache(maxsize=None)
def pdf_of(book: str) -> str:
    return json.loads((ROOT / "data" / "ocr" / book / "meta.json").read_text(encoding="utf-8"))["source"]


@functools.lru_cache(maxsize=256)
def page_png(book: str, page: int) -> bytes:
    import pymupdf
    with pymupdf.open(pdf_of(book)) as doc:
        if not 1 <= page <= doc.page_count:
            raise HTTPException(404)
        return doc[page - 1].get_pixmap(dpi=110).tobytes("png")


@app.get("/api/page/{book}/{page}")
def page(book: str, page: int):
    if book not in books():
        raise HTTPException(404)
    return Response(page_png(book, page), media_type="image/png")


@functools.lru_cache(maxsize=None)
def books() -> dict:
    out = {}
    for d in sorted(WIKI.iterdir()):
        f = ROOT / "data" / "sections" / f"{d.name}.json"
        if d.is_dir() and f.exists() and any(d.rglob("_course.yaml")):
            title = json.loads(f.read_text(encoding="utf-8"))["title"]
            ex = []
            course = COURSE_OF.get(d.name)
            if course:
                items = [json.loads(x) for x in (ROOT / "data" / "exams" / f"{course}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
                ex = [it["stem"] for it in items if it["qtype"] not in reader.OBJECTIVE and len(it["stem"]) < 80][:8]
            out[d.name] = {"title": title, "examples": ex}
    return out


@app.get("/api/books")
def api_books():
    return {"wiki": str(WIKI.relative_to(ROOT)), "books": books()}


@app.get("/", response_class=HTMLResponse)
def index():
    return (Path(__file__).with_name("demo_index.html")).read_text(encoding="utf-8")


def main():
    global WIKI
    ap = argparse.ArgumentParser()
    ap.add_argument("--wiki", default="runs/teacher")
    ap.add_argument("--port", type=int, default=8200)
    a = ap.parse_args()
    WIKI = ROOT / a.wiki
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
