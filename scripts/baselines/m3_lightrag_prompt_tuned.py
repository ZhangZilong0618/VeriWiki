#!/usr/bin/env python3
"""M3 Prompt-Tuned Concise-Evidence LightRAG build + dual-judge provenance audit on held-out mech_shu."""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
import statistics as stx
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import networkx as nx
import numpy as np
try:
    from rapidfuzz import fuzz
except ImportError:
    import difflib
    class _Fuzz:
        @staticmethod
        def partial_ratio(a: str, b: str) -> float:
            if not a or not b:
                return 0.0
            if a in b:
                return 100.0
            s, l = (a, b) if len(a) <= len(b) else (b, a)
            m = difflib.SequenceMatcher(None, s, l)
            blocks = m.get_matching_blocks()
            best = 0.0
            for bl in blocks:
                start = max(0, bl.b - bl.a)
                sub = l[start:start + len(s)]
                r = difflib.SequenceMatcher(None, s, sub).ratio() * 100.0
                if r > best:
                    best = r
            return best
    fuzz = _Fuzz()

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("SUMMARY_LANGUAGE", "Chinese")

# Patch LightRAG prompts BEFORE opening LightRAG
from lightrag.prompt import PROMPTS  # noqa: E402

CONCISE_EVIDENCE_INSTRUCTION = (
    "\n\n---Concise Verbatim Evidence Requirement---\n"
    "- Every `entity_description` and `relationship_description` MUST end with one short verbatim "
    "evidence sentence copied directly from `---Input Text---` (at most 90 characters), formatted "
    "strictly as `[Evidence: \"<verbatim quote>\"]`.\n"
    "- Keep descriptions concise and strictly faithful to the input text; never extrapolate or "
    "invent numbers, units, or conditions absent from the input text.\n"
)

for k in ("entity_extraction_system_prompt", "entity_extraction_json_system_prompt"):
    if k in PROMPTS and isinstance(PROMPTS[k], str):
        PROMPTS[k] = PROMPTS[k] + CONCISE_EVIDENCE_INSTRUCTION

if "summarize_entity_descriptions" in PROMPTS and isinstance(PROMPTS["summarize_entity_descriptions"], str):
    PROMPTS["summarize_entity_descriptions"] = (
        PROMPTS["summarize_entity_descriptions"]
        + "\nPreserve one short verbatim `[Evidence: \"...\"]` quote (<=90 chars) at the end of the merged description.\n"
    )

from lightrag import LightRAG  # noqa: E402
from lightrag.kg.shared_storage import initialize_pipeline_status  # noqa: E402
from lightrag.utils import EmbeddingFunc  # noqa: E402
from cwc import llm  # noqa: E402

BOOK = "mech_shu"
EMBED_MODEL = os.environ.get("CWC_EMBED_MODEL", str(Path.home() / "models/Qwen3-Embedding-0.6B"))
OUT_DIR = ROOT / "runs" / "graphrag" / "lightrag_deepseek_prompttuned" / BOOK
AUDIT_OUT = ROOT / "runs" / "graphrag" / "audit" / "lightrag_deepseek_prompttuned.json"
JUDGES = ["glm-5.3", "kimi-k3"]
SEED = 20261031
SAMPLE_N = 150
EVIDENCE_CAP = 12000
NUM_RE = re.compile(r"\d+(?:\.\d+)?")
EVID_RE = re.compile(r"\[Evidence:\s*[\"“”]?([^\]\"“”]{4,240})[\"“”]?\s*\]", re.I)

USAGE = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}
_ulock = __import__("threading").Lock()
_ST = None


def _st():
    global _ST
    if _ST is None:
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(int(os.environ.get("CWC_EMBED_THREADS", "32")))
        _ST = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _ST


async def embed(texts: list[str], context: str = "document", **_) -> np.ndarray:
    def run():
        kw = {"prompt_name": "query"} if context == "query" else {}
        return _st().encode(list(texts), batch_size=32, normalize_embeddings=True, show_progress_bar=False, **kw)
    return await asyncio.to_thread(run)


def make_deepseek_llm():
    def call(messages, json_mode):
        t = time.time()
        out = llm.chat(messages, max_tokens=8192, json_mode=json_mode, require_complete=False)
        u = llm.last_usage()
        with _ulock:
            USAGE["calls"] += 1
            USAGE["prompt_tokens"] += u.get("prompt_tokens", 0)
            USAGE["completion_tokens"] += u.get("completion_tokens", 0)
            USAGE["seconds"] += time.time() - t
        return out

    async def func(prompt, system_prompt=None, history_messages=None, **kwargs):
        msgs = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + list(history_messages or [])
        msgs.append({"role": "user", "content": prompt})
        json_mode = kwargs.get("response_format") is not None or bool(kwargs.get("keyword_extraction"))
        return await asyncio.to_thread(call, msgs, json_mode)
    return func


def section_docs() -> list[tuple[str, str, str]]:
    secs = json.loads((ROOT / "data" / "sections" / f"{BOOK}.json").read_text(encoding="utf-8"))["sections"]
    out = []
    for s in secs:
        text = re.sub(r"<[^>]+>", " ", s["text"])
        out.append((f"{BOOK}:{s['id']}", f"{BOOK}/{s['id']}", f"[{s['chapter']} / {s['title']}]\n{text}"))
    return out


async def build_index():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rag = LightRAG(
        working_dir=str(OUT_DIR),
        llm_model_func=make_deepseek_llm(),
        llm_model_max_async=int(os.environ.get("CWC_LLM_ASYNC", "16")),
        embedding_func=EmbeddingFunc(
            embedding_dim=1024, max_token_size=8192, func=embed,
            model_name="Qwen3-Embedding-0.6B", supports_asymmetric=True,
        ),
        embedding_func_max_async=1,
    )
    await rag.initialize_storages()
    await initialize_pipeline_status()
    docs = section_docs()
    t0 = time.time()
    print(f"[M3] Building prompt-tuned LightRAG on {BOOK} ({len(docs)} sections)...", flush=True)
    await rag.ainsert([d[2] for d in docs], ids=[d[0] for d in docs], file_paths=[d[1] for d in docs])
    wall = round(time.time() - t0, 1)
    stats = {"book": BOOK, "builder": "deepseek_prompttuned", "sections": len(docs), "wall_seconds": wall, "llm": USAGE}
    (OUT_DIR / "build_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    await rag.finalize_storages()
    print(f"[M3] Build complete in {wall}s: {json.dumps(USAGE)}", flush=True)


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def numbers(text: str) -> list[str]:
    return [n for n in NUM_RE.findall(text or "") if "." in n or len(n) >= 2]


def judge_one(model: str, statement: str, evidence: str) -> int | None:
    prompt = (
        "下面是一条从教材中提取的知识条目，以及它指向的教材原文片段。\n"
        f"【知识条目】：\n{statement}\n\n"
        f"【教材原文】：\n{evidence[:EVIDENCE_CAP]}\n\n"
        "请判断：这条知识条目中的每一项陈述（定义、数值、公式、条件、因果关系等）是否都得到上述教材原文的直接支持？"
        "只要有任何一处细节原文未提及、与原文矛盾或夸大，就判为不支持。只输出一个数字：1（完全支持）或 0（不支持）。"
    )
    try:
        out = llm.chat([{"role": "user", "content": prompt}], model=model, max_tokens=16, require_complete=False)
        m = re.search(r"[01]", (out or "").strip())
        return int(m.group(0)) if m else None
    except Exception:
        return None


def audit_index():
    chunks = json.loads((OUT_DIR / "kv_store_text_chunks.json").read_text(encoding="utf-8"))
    g = nx.read_graphml(OUT_DIR / "graph_chunk_entity_relation.graphml")

    def ev_chunks(source_id: str) -> tuple[str, int]:
        ids = [x for x in str(source_id or "").split("<SEP>") if x]
        texts = [chunks[i]["content"] for i in ids if i in chunks]
        return "\n".join(texts), sum(len(t) for t in texts)

    items = []
    for n, d in g.nodes(data=True):
        desc = str(d.get("description", ""))
        e, ln = ev_chunks(d.get("source_id"))
        m = EVID_RE.search(desc)
        q = m.group(1).strip() if m else ""
        q_ok = bool(q and e and fuzz.partial_ratio(norm(q), norm(e)) >= 90)
        items.append({
            "kind": "entity", "id": n,
            "statement": f"{n}（{d.get('entity_type', '')}）：{desc}",
            "chunk_evidence": e, "chunk_chars": ln,
            "extracted_quote": q, "has_quote": bool(q), "quote_ok": q_ok,
            "pointer_chars": len(q) if q else ln,
        })
    for u, v, d in g.edges(data=True):
        desc = str(d.get("description", ""))
        e, ln = ev_chunks(d.get("source_id"))
        m = EVID_RE.search(desc)
        q = m.group(1).strip() if m else ""
        q_ok = bool(q and e and fuzz.partial_ratio(norm(q), norm(e)) >= 90)
        items.append({
            "kind": "relation", "id": f"{u}->{v}",
            "statement": f"{u} — {v}（{d.get('keywords', '')}）：{desc}",
            "chunk_evidence": e, "chunk_chars": ln,
            "extracted_quote": q, "has_quote": bool(q), "quote_ok": q_ok,
            "pointer_chars": len(q) if q else ln,
        })

    n_items = len(items)
    n_quote = sum(it["has_quote"] for it in items)
    n_qok = sum(it["quote_ok"] for it in items)
    med_ptr = stx.median([it["pointer_chars"] for it in items if it["pointer_chars"]]) if items else 0
    med_quote = stx.median([len(it["extracted_quote"]) for it in items if it["has_quote"]]) if n_quote else 0
    med_chunk = stx.median([it["chunk_chars"] for it in items if it["chunk_chars"]]) if items else 0

    # Numeric traceability against chunk evidence
    num_tot = 0
    num_hit = 0
    for it in items:
        ev_n = norm(it["chunk_evidence"])
        for num in numbers(it["statement"]):
            num_tot += 1
            if num in ev_n:
                num_hit += 1

    # Fixed-seed 150-item sample for dual-judge faithfulness against full chunk evidence (same as Table 2)
    rng = random.Random(SEED)
    sample = rng.sample(items, min(SAMPLE_N, len(items)))
    print(f"[M3] Auditing {len(sample)}/{n_items} items with {JUDGES}...", flush=True)

    def run_judge(jmodel: str):
        with ThreadPoolExecutor(max_workers=12) as ex:
            return list(ex.map(lambda it: judge_one(jmodel, it["statement"], it["chunk_evidence"]), sample))

    res_glm = run_judge("glm-5.3")
    res_kimi = run_judge("kimi-k3")

    glm_valid = [x for x in res_glm if x is not None]
    kimi_valid = [x for x in res_kimi if x is not None]
    both_pairs = [(a, b) for a, b in zip(res_glm, res_kimi) if a is not None and b is not None]
    both_yes = sum(1 for a, b in both_pairs if a == 1 and b == 1)

    summary = {
        "name": "lightrag_deepseek_prompttuned",
        "total_items": n_items,
        "entities": sum(it["kind"] == "entity" for it in items),
        "relations": sum(it["kind"] == "relation" for it in items),
        "quote_compliance_rate": round(n_quote / n_items, 4) if n_items else 0.0,
        "exact_quote_match_rate": round(n_qok / n_items, 4) if n_items else 0.0,
        "exact_quote_match_among_quoted": round(n_qok / n_quote, 4) if n_quote else 0.0,
        "median_pointer_chars": med_ptr,
        "median_extracted_quote_chars": med_quote,
        "median_chunk_chars": med_chunk,
        "numeric_trace": round(num_hit / num_tot, 4) if num_tot else 0.0,
        "numeric_counts": [num_hit, num_tot],
        "sample_n": len(sample),
        "glm_support": round(sum(glm_valid) / len(glm_valid), 4) if glm_valid else None,
        "glm_valid_n": len(glm_valid),
        "kimi_support": round(sum(kimi_valid) / len(kimi_valid), 4) if kimi_valid else None,
        "kimi_valid_n": len(kimi_valid),
        "both_support": round(both_yes / len(both_pairs), 4) if both_pairs else None,
        "both_valid_n": len(both_pairs),
    }
    AUDIT_OUT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[M3] AUDIT SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(build_index())
    audit_index()
