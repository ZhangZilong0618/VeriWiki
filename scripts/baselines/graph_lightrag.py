#!/usr/bin/env python3
"""LightRAG baseline for Table 8 (2026-10-31): build a LightRAG index per textbook and dump, for every exam
question, the context LightRAG would hand to its answer model, cut to the shared 5000-character budget.
The frozen reader (src/cwc/reader.py --source ctx:<file>) then answers from that context exactly like the
other knowledge sources.

Fairness choices (stated in the paper):
  * builder LLM = the pinned teacher deepseek-v4.1-flash-1017 (same model that wrote the teacher cards and
    the free-form notes), thinking off, temperature 0, every request cached (cwc.llm); optional local
    Qwen3-8B builder (--builder qwen8b, vLLM :8110) for the "same local model" variant;
  * LightRAG 1.5.7 defaults (chunking, entity types, prompts, top_k), only summary language set to Chinese;
  * embeddings = Qwen3-Embedding-0.6B, the same model the dense-RAG / notes / card retrievers use;
  * input = the same OCR'd sections as every other source (exercise/review material never included);
  * context: LightRAG's default "mix" mode; its own token budget ratios (entities 6000 : relations 8000 :
    total 30000) scaled to 5000 characters -> entities <= 1000, relations <= 1333, chunks fill the rest.
    Variant "kg": entities + relations only (no raw chunks), 2500 + 2500.

    ${PYTHON:-python} scripts/graph_lightrag.py build --book mech_shu --builder deepseek
    ${PYTHON:-python} scripts/graph_lightrag.py ctx --course mech --builder deepseek
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("SUMMARY_LANGUAGE", "Chinese")

from lightrag import LightRAG, QueryParam  # noqa: E402
from lightrag.kg.shared_storage import initialize_pipeline_status  # noqa: E402
from lightrag.utils import EmbeddingFunc  # noqa: E402

BOOK_OF = {"mech": "mech_shu", "phys": "phys_tian", "mse": "mse_hu"}
EMBED_MODEL = os.environ.get("CWC_EMBED_MODEL", str(Path.home() / "models/Qwen3-Embedding-0.6B"))
BUDGET = 5000
OUT = ROOT / "runs" / "graphrag"
USAGE = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}
_ulock = __import__("threading").Lock()

# ---------------------------------------------------------------- models
_ST = None


def _st():
    global _ST
    if _ST is None:
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(int(os.environ.get("CWC_EMBED_THREADS", "48")))
        _ST = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _ST


async def embed(texts: list[str], context: str = "document", **_) -> np.ndarray:
    def run():
        kw = {"prompt_name": "query"} if context == "query" else {}
        return _st().encode(list(texts), batch_size=32, normalize_embeddings=True, show_progress_bar=False, **kw)
    return await asyncio.to_thread(run)


def make_llm(builder: str):
    if builder == "deepseek":
        from cwc import llm

        def call(messages, json_mode):
            t = time.time()
            out = llm.chat(messages, max_tokens=8192, json_mode=json_mode, require_complete=False)
            u = llm.last_usage()  # per-thread; includes cache hits, so totals = cost of a build from scratch
            with _ulock:
                USAGE["calls"] += 1
                USAGE["prompt_tokens"] += u.get("prompt_tokens", 0)
                USAGE["completion_tokens"] += u.get("completion_tokens", 0)
                USAGE["seconds"] += time.time() - t
            return out
    else:
        url = os.environ.get("CWC_BUILDER_URL", "http://127.0.0.1:8110/v1/chat/completions")

        def call(messages, json_mode):
            t = time.time()
            body = {"model": "qwen3-8b-builder", "messages": messages, "temperature": 0, "max_tokens": 8192,
                    "chat_template_kwargs": {"enable_thinking": False}}
            if json_mode:
                body["response_format"] = {"type": "json_object"}
            r = requests.post(url, json=body, timeout=1800)
            r.raise_for_status()
            d = r.json()
            u = d.get("usage", {})
            with _ulock:
                USAGE["calls"] += 1
                USAGE["prompt_tokens"] += u.get("prompt_tokens", 0)
                USAGE["completion_tokens"] += u.get("completion_tokens", 0)
                USAGE["seconds"] += time.time() - t
            return d["choices"][0]["message"]["content"] or ""

    async def func(prompt, system_prompt=None, history_messages=None, **kwargs):
        msgs = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + list(history_messages or [])
        msgs.append({"role": "user", "content": prompt})
        json_mode = kwargs.get("response_format") is not None or bool(kwargs.get("keyword_extraction"))
        return await asyncio.to_thread(call, msgs, json_mode)
    return func


async def open_rag(book: str, builder: str) -> LightRAG:
    wd = OUT / (os.environ.get("CWC_GRAPH_DIR") or f"lightrag_{builder}") / book
    wd.mkdir(parents=True, exist_ok=True)
    rag = LightRAG(working_dir=str(wd), llm_model_func=make_llm(builder),
                   llm_model_max_async=int(os.environ.get("CWC_LLM_ASYNC", "16")),
                   embedding_func=EmbeddingFunc(embedding_dim=1024, max_token_size=8192, func=embed,
                                                model_name="Qwen3-Embedding-0.6B", supports_asymmetric=True),
                   embedding_func_max_async=1)
    await rag.initialize_storages()
    await initialize_pipeline_status()
    return rag


# ---------------------------------------------------------------- build
def section_docs(book: str) -> list[tuple[str, str, str]]:
    secs = json.loads((ROOT / "data" / "sections" / f"{book}.json").read_text(encoding="utf-8"))["sections"]
    out = []
    for s in secs:
        text = re.sub(r"<[^>]+>", " ", s["text"])  # same cleaning as the dense-RAG passages; page marks kept
        out.append((f"{book}:{s['id']}", f"{book}/{s['id']}", f"[{s['chapter']} / {s['title']}]\n{text}"))
    return out


async def build(a):
    rag = await open_rag(a.book, a.builder)
    docs = section_docs(a.book)
    if os.environ.get("CWC_GRAPH_LIMIT"):
        docs = docs[:int(os.environ["CWC_GRAPH_LIMIT"])]
    t = time.time()
    await rag.ainsert([d[2] for d in docs], ids=[d[0] for d in docs], file_paths=[d[1] for d in docs])
    stats = {"book": a.book, "builder": a.builder, "sections": len(docs), "chars": sum(len(d[2]) for d in docs),
             "wall_seconds": round(time.time() - t, 1), "llm": USAGE}
    wd = OUT / (os.environ.get("CWC_GRAPH_DIR") or f"lightrag_{a.builder}") / a.book
    (wd / "build_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    await rag.finalize_storages()
    print(json.dumps(stats, ensure_ascii=False))


# ---------------------------------------------------------------- contexts
def fmt_entity(e):
    return f"【实体】{e['entity_name']}（{e.get('entity_type', '')}）：{e.get('description', '')}"


def fmt_rel(r):
    return f"【关系】{r['src_id']} — {r['tgt_id']}（{r.get('keywords', '')}）：{r.get('description', '')}"


def fmt_chunk(c):
    return f"【原文片段】{c.get('content', '')}"


def fill(parts: list[str], cap: int, used: int, cut_last: bool = False) -> tuple[list[str], int]:
    """Take items in LightRAG's rank order while they fit. With cut_last (raw chunks, ~1200 tokens each),
    the first chunk that does not fit is cut to the remaining budget, so LightRAG uses the full 5000
    characters (its chunks are much longer than the 700-character dense-RAG passages)."""
    out = []
    for p in parts:
        if used + len(p) > cap:
            if cut_last or (not out and used == 0):
                rest = cap - used
                if rest > 50:
                    out.append(p[:rest])
                    used += rest
            break
        out.append(p)
        used += len(p)
    return out, used


def assemble(data: dict, variant: str) -> list[str]:
    ents = [fmt_entity(e) for e in data.get("entities", [])]
    rels = [fmt_rel(r) for r in data.get("relationships", [])]
    chunks = [fmt_chunk(c) for c in data.get("chunks", [])]
    if variant == "kg":
        e, ue = fill(ents, BUDGET // 2, 0)
        r, ur = fill(rels, BUDGET - ue, 0)
        return e + r
    e, ue = fill(ents, 1000, 0)
    r, ur = fill(rels, 1333, 0)
    c, _ = fill(chunks, BUDGET - ue - ur, 0, cut_last=True)
    return e + r + c


async def ctx(a):
    book = BOOK_OF[a.course]
    rag = await open_rag(book, a.builder)
    items = [json.loads(x) for x in (ROOT / "data" / "exams" / f"{a.course}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    sem = asyncio.Semaphore(8)

    async def one(it):
        async with sem:
            res = await rag.aquery_data(it["stem"], param=QueryParam(mode="mix", enable_rerank=False))
        data = res.get("data", {}) if res.get("status") == "success" else {}
        return {"id": it["id"], "stem": it["stem"],
                "mix": assemble(data, "mix"), "kg": assemble(data, "kg"),
                "n_entities": len(data.get("entities", [])), "n_relations": len(data.get("relationships", [])),
                "n_chunks": len(data.get("chunks", [])), "status": res.get("status")}
    t = time.time()
    rows = await asyncio.gather(*[one(it) for it in items])
    out = OUT / "ctx" / f"{a.course}__lightrag_{a.builder}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    stats = {"course": a.course, "builder": a.builder, "n": len(rows), "query_seconds": round(time.time() - t, 1),
             "query_llm": USAGE, "failed": sum(r["status"] != "success" for r in rows),
             "mean_chars_mix": round(float(np.mean([sum(map(len, r["mix"])) for r in rows])), 1),
             "mean_chars_kg": round(float(np.mean([sum(map(len, r["kg"])) for r in rows])), 1)}
    (OUT / "ctx" / f"{a.course}__lightrag_{a.builder}.stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    await rag.finalize_storages()
    print(json.dumps(stats, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--book", required=True, choices=list(BOOK_OF.values()))
    b.add_argument("--builder", default="deepseek", choices=["deepseek", "qwen8b"])
    c = sub.add_parser("ctx")
    c.add_argument("--course", required=True, choices=list(BOOK_OF))
    c.add_argument("--builder", default="deepseek", choices=["deepseek", "qwen8b"])
    a = ap.parse_args()
    asyncio.run(build(a) if a.cmd == "build" else ctx(a))


if __name__ == "__main__":
    main()
