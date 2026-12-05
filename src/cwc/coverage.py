"""A2 completeness: share of independent inventory items (inventory.py + inventory_filter.py)
that a compiled knowledge source actually contains. Judge: kimi-k3 (different family from all
compilers), shown the item and the 6 most similar units of the source from the same chapter
(whole book for items without a chapter). Same procedure for cards and notes.

    python -m cwc.coverage.py --source wiki:runs/teacher --books mech_shu,phys_tian,mse_hu --name teacher
Output: runs/coverage/<name>.json  {summary: {book: {kind: recall}}, rows: [...]}
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ontology"))
import cards as ek_cards  # noqa: E402
from cwc import llm, reader  # noqa: E402

JUDGE = "kimi-k3"
K = 6
WHAT = {
    "formula": "这个公式（同一个物理关系即可，符号写法可以不同）",
    "heading": "这个小节主题的实质内容（不能只是提到名称，要有定义、规律、方法或数据等具体讲解）",
    "term": "这个术语的含义（有定义或解释，不能只是出现这个词）",
    "teacher": "这个知识点（意思相同即可）",
}
PROMPT = """下面是某门课程知识库中检索到的几段材料，以及一个应当掌握的知识点。

# 材料
{ctx}

# 知识点（{kind_zh}）
{item}

材料中是否包含{what}？只输出 1（包含）或 0（不包含）。"""
KIND_ZH = {"formula": "公式", "heading": "教材小节标题", "term": "术语", "teacher": "教师复习要点"}


def units(source: str, book: str) -> list[tuple[str, str]]:
    """(chapter dir name, text) for every unit of the source."""
    kind, root = source.split(":", 1)
    root = ROOT / root / book
    out = []
    if kind == "wiki":
        for d in sorted(root.rglob("_course.yaml")):
            w = ek_cards.load(d.parent)
            out += [(d.parent.name, reader.card_text(m, w.bodies.get(cid, ""))) for cid, m in w.cards.items()]
    elif kind == "notes":
        for f in sorted(root.rglob("*.md")):
            blocks = []
            for ln in f.read_text(encoding="utf-8").splitlines():
                if ln.startswith("## ") or not blocks:
                    blocks.append([])
                blocks[-1].append(ln)
            out += [(f.parent.name, "\n".join(b).strip()) for b in blocks if "\n".join(b).strip()]
    else:
        raise SystemExit(f"unknown source {source}")
    return out


def item_text(it: dict) -> str:
    if it["kind"] == "formula":
        return f"{it.get('name', '')}：$ {it['text']} $"
    if it["kind"] == "teacher":
        return it.get("point") or it["text"]
    if it["kind"] == "term":
        return f"{it['text']}（{it.get('en', '')}）"
    return it["text"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--books", default="mech_shu,phys_tian,mse_hu")
    ap.add_argument("--name", required=True)
    ap.add_argument("--kinds", default="heading,formula,term,teacher")
    a = ap.parse_args()
    rows, summary = [], {}
    for book in a.books.split(","):
        secs = json.loads((ROOT / "data" / "sections" / f"{book}.json").read_text(encoding="utf-8"))["sections"]
        ch_dir = {s["chapter_index"]: re.sub(r"[\\/\s]+", "_", s["chapter"]) for s in secs}
        items = [json.loads(x) for x in (ROOT / "data" / "inventory" / f"{book}.final.jsonl").read_text(encoding="utf-8").splitlines()]
        items = [it for it in items if it["kind"] in a.kinds.split(",")]
        us = units(a.source, book)
        retr = reader.Retriever([t for _, t in us])
        chap = np.array([c for c, _ in us])

        def judge(it):
            q = item_text(it)
            with retr._lock:
                v = retr.model.encode([q], prompt_name="query", normalize_embeddings=True)[0]
            sims = retr.emb @ v
            if it.get("chapter") in ch_dir and (chap == ch_dir[it["chapter"]]).any():
                sims = np.where(chap == ch_dir[it["chapter"]], sims, -9)
            top = [int(i) for i in np.argsort(-sims)[:K]]
            ctx = "\n\n---\n".join(us[i][1][:1500] for i in top)
            p = PROMPT.format(ctx=ctx, kind_zh=KIND_ZH[it["kind"]], item=q, what=WHAT[it["kind"]])
            err, m = None, []
            for mt in (3000, 12000):  # long reasoning or a failed call: one more try with more room
                try:
                    out, err = llm.chat([{"role": "user", "content": p}], model=JUDGE, max_tokens=mt), None
                except llm.TruncatedError:
                    out = ""
                except RuntimeError as e:  # request refused by the API: excluded from the denominator, counted
                    out, err = "", str(e)[:200]
                m = re.findall(r"[01]", out)
                if m:
                    break
            return {"id": it["id"], "book": book, "kind": it["kind"], "covered": int(m[-1]) if m else 0,
                    "parsed": bool(m), "error": err}

        with ThreadPoolExecutor(16) as ex:
            r = list(ex.map(judge, items))
        rows += r
        ok = [x for x in r if not x["error"]]
        summary[book] = {k: [sum(x["covered"] for x in ok if x["kind"] == k), sum(1 for x in ok if x["kind"] == k)]
                         for k in sorted({x["kind"] for x in ok})}
        summary[book] = {k: {"covered": c, "n": n, "recall": round(c / n, 4)} for k, (c, n) in summary[book].items()}
        print(a.name, book, json.dumps(summary[book], ensure_ascii=False), flush=True)
    out = ROOT / "runs" / "coverage" / f"{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"source": a.source, "summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("unparsed", sum(not x["parsed"] for x in rows), "api_errors", sum(bool(x["error"]) for x in rows),
          [x["error"] for x in rows if x["error"]][:3], "usage", llm.USAGE)


if __name__ == "__main__":
    main()
