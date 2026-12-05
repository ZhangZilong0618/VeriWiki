#!/usr/bin/env python3
"""Microsoft GraphRAG 3.3.0 baseline for Table 8 (2026-10-31): for every exam question dump the context that
GraphRAG's own local-search context builder (LocalSearchMixedContext, default proportions and community level 2)
hands to its answer model, sized to the shared 5000-character budget, so the frozen reader answers from it.

Budget matching: GraphRAG budgets in tokens; per question we binary-search `max_context_tokens` for the largest
native context whose text is <= 5000 characters (GraphRAG's own table format is kept as is).
Variants:  local = native local search (reports + entities + relationships + source text units, default props)
           kg    = entities + relationships only (text_unit_prop = 0, community_prop = 0)

    ${MSGRAPHRAG_BIN:-$HOME/.venvs/msgraphrag/bin}/python scripts/graph_msgraphrag.py --course mech
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from graphrag.cli.query import _resolve_output_files
from graphrag.config.embeddings import entity_description_embedding
from graphrag.config.load_config import load_config
from graphrag.query.factory import get_local_search_engine
from graphrag.query.indexer_adapters import (read_indexer_entities, read_indexer_relationships, read_indexer_reports,
                                             read_indexer_text_units)
from graphrag.utils.api import get_embedding_store, load_search_prompt

ROOT = Path(__file__).resolve().parents[1]
BOOK_OF = {"mech": "mech_shu", "phys": "phys_tian", "mse": "mse_hu"}
BUDGET = 5000
COMMUNITY_LEVEL = 2  # graphrag CLI default


def engine_for(book: str):
    root = ROOT / "runs" / "graphrag" / "msgraphrag_deepseek" / book
    config = load_config(root_dir=root)
    d = _resolve_output_files(config=config, output_list=["communities", "community_reports", "text_units",
                                                          "relationships", "entities"])
    store = get_embedding_store(config=config.vector_store, embedding_name=entity_description_embedding)
    eng = get_local_search_engine(
        config=config,
        reports=read_indexer_reports(d["community_reports"], d["communities"], COMMUNITY_LEVEL),
        text_units=read_indexer_text_units(d["text_units"]),
        entities=read_indexer_entities(d["entities"], d["communities"], COMMUNITY_LEVEL),
        relationships=read_indexer_relationships(d["relationships"]),
        covariates={"claims": []}, description_embedding_store=store, response_type="Multiple Paragraphs",
        system_prompt=load_search_prompt(config.local_search.prompt))
    return eng


def context(eng, q: str, variant: str) -> tuple[str, int]:
    params = dict(eng.context_builder_params)
    if variant == "kg":
        params.update(text_unit_prop=0.0, community_prop=0.0)

    def build(tokens: int) -> str:
        r = eng.context_builder.build_context(query=q, **{**params, "max_context_tokens": tokens})
        c = r.context_chunks
        return c if isinstance(c, str) else "\n\n".join(c)
    lo, hi, best, best_t = 200, 12000, "", 0
    while lo <= hi:  # largest native context that fits the character budget
        mid = (lo + hi) // 2
        c = build(mid)
        if len(c) <= BUDGET:
            best, best_t, lo = c, mid, mid + 1
        else:
            hi = mid - 1
    return best, best_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--course", required=True, choices=list(BOOK_OF))
    a = ap.parse_args()
    eng = engine_for(BOOK_OF[a.course])
    items = [json.loads(x) for x in (ROOT / "data" / "exams" / f"{a.course}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    t = time.time()
    rows = []
    for it in items:
        row = {"id": it["id"], "stem": it["stem"]}
        for v in ("local", "kg"):
            c, tok = context(eng, it["stem"], v)
            row[v] = [c] if c else []
            row[f"{v}_tokens"] = tok
        rows.append(row)
    out = ROOT / "runs" / "graphrag" / "ctx" / f"{a.course}__msgraphrag_deepseek.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    stats = {"course": a.course, "n": len(rows), "seconds": round(time.time() - t, 1),
             "mean_chars_local": round(sum(len("".join(r["local"])) for r in rows) / len(rows), 1),
             "mean_chars_kg": round(sum(len("".join(r["kg"])) for r in rows) / len(rows), 1),
             "empty_local": sum(not r["local"] for r in rows)}
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
