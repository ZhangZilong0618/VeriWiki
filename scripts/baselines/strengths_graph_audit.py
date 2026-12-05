#!/usr/bin/env python3
"""Checkability audit of knowledge stores on the held-out mechanics book (2026-10-31; Table 3 made numeric).

Stores: ontology cards (runs/wiki_v2/<tag>/mech_shu, one card = one item) and graph indexes
(LightRAG working dir or Microsoft GraphRAG output dir; one entity or relation = one item).
Every item is reduced to (statement text, evidence text the item points to), then:

  provenance      share of items that point to any source; median evidence chars a checker must read
                  (cards: verbatim quote; graphs: the source text chunks)
  quote_check     cards only: share of quotes found (fuzzy >= 90) on the cited page (validator P1);
                  graphs have no quote field -> not applicable
  number_trace    deterministic, same rule for all stores: share of numbers in the statement that occur in the
                  evidence text (cards: text of the cited pages; graphs: text of the source chunks)
  judge_support   fixed-seed sample of N items; two judges (glm-5.3, kimi-k3; vendors other than the builder)
                  each answer 1 if every claim of the statement is supported by the evidence, else 0

    python3 scripts/graph_audit.py --store cards:runs/wiki_v2/deepseek_v2 --name cards_deepseek
    python3 scripts/graph_audit.py --store lightrag:runs/graphrag/lightrag_deepseek --name lightrag_deepseek
    python3 scripts/graph_audit.py --store msgraphrag:runs/graphrag/msgraphrag_deepseek --name msgraphrag_deepseek
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics as stx
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cwc import llm  # noqa: E402

BOOK = "mech_shu"
JUDGES = ["glm-5.3", "kimi-k3"]
EVIDENCE_CAP = 12000
SEED = 20261031
NUM = re.compile(r"\d+(?:\.\d+)?")


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def pages() -> dict[int, str]:
    secs = json.loads((ROOT / "data" / "sections" / f"{BOOK}.json").read_text(encoding="utf-8"))["sections"]
    out: dict[int, str] = {}
    for s in secs:
        cur = None
        for part in re.split(r"(【第\d+页】)", s["text"]):
            m = re.fullmatch(r"【第(\d+)页】", part)
            if m:
                cur = int(m.group(1))
            elif cur is not None:
                out[cur] = out.get(cur, "") + part
    return out


def numbers(text: str) -> list[str]:
    """Numbers worth tracing: decimals or >= 2 digits (single digits are mostly list markers)."""
    return [n for n in NUM.findall(text or "") if "." in n or len(n) >= 2]


# ---------------------------------------------------------------- stores -> items
CARD_FIELDS = ("definition", "statement", "latex", "symbol", "unit", "value", "values", "wrong_statement",
               "correct_understanding", "problem", "answer", "solution", "steps", "variables", "conditions")


def card_items(root: Path) -> list[dict]:
    pg = pages()
    items = []
    for f in sorted((root / BOOK).rglob("*.md")):
        txt = f.read_text(encoding="utf-8")
        m = re.match(r"^---\n(.*?)\n---", txt, re.S)
        if not m:
            continue
        try:
            meta = yaml.safe_load(m.group(1)) or {}
        except yaml.YAMLError:
            continue
        parts = [str(meta.get("label", ""))]
        for k in CARD_FIELDS:
            if meta.get(k) not in (None, "", []):
                v = meta[k]
                parts.append(f"{k}: " + (json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v))
        srcs = [s for s in (meta.get("sources") or []) if isinstance(s, dict)]
        quotes = [str(s.get("quote", "")) for s in srcs if s.get("quote")]
        cited = sorted({int(s["page"]) for s in srcs if str(s.get("page", "")).isdigit()})
        page_text = "\n".join(pg.get(p, "") for p in cited)
        qok = [fuzz.partial_ratio(norm(q), norm(pg.get(int(s["page"]), ""))) >= 90
               for s in srcs if s.get("quote") and str(s.get("page", "")).isdigit() for q in [str(s["quote"])]]
        items.append({"kind": meta.get("type", "?"), "id": meta.get("id", f.stem), "statement": "\n".join(parts),
                      "evidence": page_text, "pointer_chars": sum(len(q) for q in quotes) if quotes else None,
                      "has_source": bool(srcs), "quote_ok": qok})
    return items


def lightrag_items(root: Path) -> list[dict]:
    import networkx as nx
    wd = root / BOOK
    chunks = json.loads((wd / "kv_store_text_chunks.json").read_text(encoding="utf-8"))
    g = nx.read_graphml(wd / "graph_chunk_entity_relation.graphml")

    def ev(source_id: str) -> tuple[str, int]:
        ids = [x for x in str(source_id or "").split("<SEP>") if x]
        texts = [chunks[i]["content"] for i in ids if i in chunks]
        return "\n".join(texts), sum(len(t) for t in texts)
    items = []
    for n, d in g.nodes(data=True):
        e, ln = ev(d.get("source_id"))
        items.append({"kind": "entity", "id": n, "statement": f"{n}（{d.get('entity_type', '')}）：{d.get('description', '')}",
                      "evidence": e, "pointer_chars": ln or None, "has_source": bool(ln), "quote_ok": []})
    for u, v, d in g.edges(data=True):
        e, ln = ev(d.get("source_id"))
        items.append({"kind": "relation", "id": f"{u}->{v}", "statement": f"{u} — {v}（{d.get('keywords', '')}）：{d.get('description', '')}",
                      "evidence": e, "pointer_chars": ln or None, "has_source": bool(ln), "quote_ok": []})
    return items


def msgraphrag_items(root: Path) -> list[dict]:
    import pandas as pd
    out = root / BOOK / "output"
    tu = pd.read_parquet(out / "text_units.parquet")
    text_of = dict(zip(tu["id"], tu["text"]))

    def ev(ids) -> tuple[str, int]:
        texts = [text_of[i] for i in (list(ids) if ids is not None else []) if i in text_of]
        return "\n".join(texts), sum(len(t) for t in texts)
    items = []
    ents = pd.read_parquet(out / "entities.parquet")
    for _, r in ents.iterrows():
        e, ln = ev(r.get("text_unit_ids"))
        items.append({"kind": "entity", "id": r["title"], "statement": f"{r['title']}（{r.get('type', '')}）：{r.get('description', '')}",
                      "evidence": e, "pointer_chars": ln or None, "has_source": bool(ln), "quote_ok": []})
    rels = pd.read_parquet(out / "relationships.parquet")
    for _, r in rels.iterrows():
        e, ln = ev(r.get("text_unit_ids"))
        items.append({"kind": "relation", "id": f"{r['source']}->{r['target']}",
                      "statement": f"{r['source']} — {r['target']}：{r.get('description', '')}",
                      "evidence": e, "pointer_chars": ln or None, "has_source": bool(ln), "quote_ok": []})
    return items


# ---------------------------------------------------------------- judge
PROMPT = """下面是从一本教材中整理出的一条知识，以及它所指向的教材原文。

【知识】
{statement}

【原文】
{evidence}

请判断：这条知识中的每一项内容（定义、数值、公式、条件、因果关系等）是否都能由上面的原文直接支持？
有任何一处原文没有提到、与原文不符或被夸大，都算不支持。只输出一个数字：1（全部支持）或 0（不支持）。"""


def judge(model: str, it: dict) -> int | None:
    ev = it["evidence"][:EVIDENCE_CAP]
    if not ev.strip():
        return 0
    try:
        r = llm.chat([{"role": "user", "content": PROMPT.format(statement=it["statement"], evidence=ev)}],
                     model=model, max_tokens=4096, require_complete=False)
    except Exception:  # noqa: BLE001
        return None
    m = re.findall(r"[01]", r.strip().splitlines()[-1] if r.strip() else "")
    return int(m[-1]) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True, help="cards:<dir> | lightrag:<dir> | msgraphrag:<dir>")
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--output", help="Optional output JSON path; relative paths are resolved from the project root")
    a = ap.parse_args()
    kind, path = a.store.split(":", 1)
    items = {"cards": card_items, "lightrag": lightrag_items, "msgraphrag": msgraphrag_items}[kind](ROOT / path)

    nums = [(n, it) for it in items for n in numbers(it["statement"])]
    traced = sum(norm(n) in norm(it["evidence"]) for n, it in nums)
    quotes = [q for it in items for q in it["quote_ok"]]
    ptr = [it["pointer_chars"] for it in items if it["pointer_chars"]]
    sample = random.Random(SEED).sample(items, min(a.n, len(items)))
    votes = {}
    with ThreadPoolExecutor(16) as ex:
        for j in JUDGES:
            votes[j] = list(ex.map(lambda it, j=j: judge(j, it), sample))
    both = [(x, y) for x, y in zip(votes[JUDGES[0]], votes[JUDGES[1]]) if x is not None and y is not None]
    summary = {
        "store": a.store, "items": len(items),
        "by_kind": {k: sum(it["kind"] == k for it in items) for k in sorted({it["kind"] for it in items})},
        "provenance_share": round(sum(it["has_source"] for it in items) / len(items), 4),
        "evidence_chars_median": stx.median(ptr) if ptr else None,
        "quote_check_rate": round(sum(quotes) / len(quotes), 4) if quotes else None,
        "quotes": len(quotes),
        "numbers": len(nums), "number_trace_rate": round(traced / len(nums), 4) if nums else None,
        "judge_n": len(sample),
        "judge_valid_n": {j: sum(v is not None for v in votes[j]) for j in JUDGES},
        "judge_missing_n": {j: sum(v is None for v in votes[j]) for j in JUDGES},
        "judge_support": {j: round(sum(v for v in votes[j] if v is not None) / max(1, sum(v is not None for v in votes[j])), 4)
                          if any(v is not None for v in votes[j]) else None for j in JUDGES},
        "judge_both_support": round(sum(x and y for x, y in both) / len(both), 4) if both else None,
        "judge_agreement": round(sum(x == y for x, y in both) / len(both), 4) if both else None,
    }
    out = (ROOT / a.output) if a.output else ROOT / "runs" / "graphrag" / "audit" / f"{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "sample": [
        {"kind": it["kind"], "id": it["id"], "statement": it["statement"][:600], **{j: votes[j][i] for j in JUDGES}}
        for i, it in enumerate(sample)]}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
