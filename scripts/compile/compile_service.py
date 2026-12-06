#!/usr/bin/env python3
"""Live compile service for the EduOnto demo (2026-11-02): compile one textbook section with a local compiler
(the Qwen3-8B-OntoRL final adapter on GPU 0) and stream how the cards are
built: the prompt context, the raw output token by token, each card as soon as it is complete, then the ontology
check report (per card) and the section score A1-A7 exactly as in training (scorer.score, default weights).

Prompt and decoding = the single-pass evaluation (scripts/evaluation/eval_v2.py): slim system prompt, v2 user prompt with the
teacher's earlier cards of the chapter, Qwen3 non-thinking sampling, 16k new tokens, loop stop. Nothing is cached or
written to runs/; textbook text is served to the local tunnel only.

    CUDA_VISIBLE_DEVICES=0 vllm serve ${CWC_MODEL:-$HOME/models/Qwen3-8B} --served-model-name base --enable-lora \
        --max-lora-rank 32 --lora-modules ontorl=runs/grpo/rl_v2.2-dyn/final --port 8160 ...
    PYTHONPATH=src ${PYTHON:-python} scripts/compile/compile_service.py      # :8162
    (laptop)  ssh -N -L 8162:127.0.0.1:8162 <gpu-host>
"""
from __future__ import annotations

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
for _sd in ("scripts", "scripts/data", "scripts/evaluation", "scripts/compile", "scripts/baselines"):
    sys.path.insert(0, str(ROOT / _sd))
import data_v2_build as B  # noqa: E402
import data_v2_pilot as D  # noqa: E402
from cwc import compile as comp  # noqa: E402
from cwc import loopstop  # noqa: E402
from cwc import prompt_v2 as P  # noqa: E402
from cwc import rewards, scorer  # noqa: E402

VLLM = "http://127.0.0.1:8160"
MODELS = {"ontorl": "Qwen3-8B-OntoRL (adaptive GRPO, step 300)"}
BOOKS = ["mech_shu", "mse_hu", "phys_tian"]
RELATIONS = ["prerequisites", "kind_of", "part_of", "contrasts_with", "related_to", "explains", "applies_to",
             "formalizes", "defines", "derived_from", "approximates", "based_on", "measured_by", "property_of",
             "indicates", "observed_in", "exemplifies", "about", "distorts", "corrected_by"]
SLIM = P.build_system(slim=True)
POOL = ThreadPoolExecutor(4)
app = FastAPI(title="VeriWiki OntoRL live compile")

# ---------------------------------------------------------------- sections
_DEV = {tuple(x) for x in json.loads((ROOT / "runs/data_v2/dev_sections.json").read_text())}
_PROBE_F = ROOT / "runs/data_v2/probe_sections.json"
_PROBE = {tuple(x) if isinstance(x, list) else (x.get("book"), x.get("section")) for x in
          (json.loads(_PROBE_F.read_text()) if _PROBE_F.exists() else [])}
_BOOK = {}


def book(b: str) -> dict:
    if b not in _BOOK:
        if b not in BOOKS:
            raise HTTPException(404, b)
        d = json.loads((ROOT / "data/sections" / f"{b}.json").read_text(encoding="utf-8"))
        d["usable"] = [s for s in d["sections"] if D.chapter_dir(b, s["chapter"]).exists()]
        d["by_id"] = {s["id"]: s for s in d["usable"]}
        _BOOK[b] = d
    return _BOOK[b]


def split_of(b: str, sid: str) -> str:
    if b == "mech_shu":
        return "held-out book"
    if (b, sid) in _DEV:
        return "held-out section"
    if (b, sid) in _PROBE:
        return "probe (not trained on)"
    return "training section"


@app.get("/sections")
def sections(book_id: str):
    d = book(book_id)
    return [{"id": s["id"], "chapter": s["chapter"], "title": s["title"], "chars": s.get("chars") or len(s["text"]),
             "split": split_of(book_id, s["id"])} for s in d["usable"]]


@app.get("/models")
def models():
    return MODELS


# ---------------------------------------------------------------- cards
def front(piece: str) -> dict:
    m = re.match(r"^---\s*\n(.*?)\n---", piece, re.S)
    try:
        y = yaml.safe_load(m.group(1)) if m else None
        if isinstance(y, dict):
            return y
    except Exception:  # noqa: BLE001
        pass
    get = lambda k: (re.search(rf"^{k}:\s*(.+)$", piece, re.M) or [None, None])[1]  # noqa: E731
    return {"id": get("id"), "type": get("type"), "label": get("label"), "_unparsed": True}


def card_brief(piece: str, k: int) -> dict:
    f = front(piece)
    srcs = [s for s in (f.get("sources") or []) if isinstance(s, dict)] if isinstance(f.get("sources"), list) else []
    rels = []
    for key in RELATIONS:
        v = f.get(key)
        for x in (v if isinstance(v, list) else [v] if v else []):
            if isinstance(x, str):
                rels.append({"rel": key, "target": x})
    return {"k": k, "id": comp.card_id(piece, k), "type": str(f.get("type") or "?"), "label": str(f.get("label") or ""),
            "parsed": not f.get("_unparsed"), "relations": rels,
            "sources": [{"page": s.get("page"), "quote": str(s.get("quote") or "")} for s in srcs], "raw": piece}


def spans(quote: str, text: str) -> list[int] | None:
    """[start, end) of a quote in the section text, ignoring whitespace (as the P1 check and coverage do)."""
    keep = [i for i, ch in enumerate(text) if not ch.isspace()]
    n = "".join(text[i] for i in keep)
    q = re.sub(r"\s+", "", quote)
    if len(q) < 4:
        return None
    j = n.find(q)
    return [keep[j], keep[j + len(q) - 1] + 1] if j >= 0 else None


def report(b: str, sec: dict, text: str, truncated: bool) -> dict:
    """Ontology check report per card + the section score (the RL reward's own computation, default weights)."""
    sc = scorer.score(b, sec, text, truncated=truncated, w=dict(scorer.DEFAULT_W))
    if not sc["attempted"]:
        return {"score": sc, "cards": []}
    pieces, ids, rep, wiki = scorer._validate(b, sec, text)
    own = scorer.owner()
    out = []
    for k, (cid, p) in enumerate(zip(ids, pieces)):
        m = re.search(r"^id:\s*(.+)$", p, re.M)
        names = {cid, str(m.group(1)).strip().strip("'\"") if m else cid, f"{sec['id']}__{rewards.fname(cid)}"}
        iss = [{"id": i["id"], "severity": i["severity"], "msg": i["msg"], "cap": own.get(i["id"])}
               for i in rep["issues"] if i["card"].split("/")[0] in names]
        if cid not in wiki.cards and not any(i["id"].startswith("C0") for i in iss):
            iss.append({"id": "C0-unparsed", "severity": "Violation", "msg": "card could not be read", "cap": "A2-schema"})
        out.append({"k": k, "id": cid, "legal": not any(i["severity"] == "Violation" for i in iss), "issues": iss})
    return {"score": sc, "cards": out}


# ---------------------------------------------------------------- compile
class Req(BaseModel):
    book: str
    section: str
    model: str = "ontorl"
    seed: int = 7


def sse(ev: str, data) -> str:
    return f"event: {ev}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/compile")
def compile_section(r: Req):
    d = book(r.book)
    sec = d["by_id"].get(r.section)
    if not sec or r.model not in MODELS:
        raise HTTPException(404, "section or model")
    job = B.job_of(r.book, d["title"], sec, d["usable"])
    text_clean = rewards.section_text(r.book, sec["id"])
    teacher_out = comp.section_output(D.chapter_dir(r.book, sec["chapter"]), sec["id"])
    teacher = POOL.submit(report, r.book, sec, teacher_out, False)

    def run():
        t0 = time.time()
        yield sse("prompt", {"book": r.book, "section": sec["id"], "title": sec["title"], "chapter": sec["chapter"],
                             "split": split_of(r.book, sec["id"]), "model": r.model, "model_label": MODELS[r.model],
                             "text": text_clean, "chars": len(text_clean), "earlier_cards": job["index_kept"],
                             "earlier_total": job["index_full"], "system_chars": len(SLIM), "user_chars": len(job["user"]),
                             "decoding": {**comp.LOCAL_DECODING, "max_tokens": 16000, "seed": r.seed}})
        body = {"model": r.model, "messages": [{"role": "system", "content": SLIM}, {"role": "user", "content": job["user"]}],
                "max_tokens": 16000, "seed": r.seed, **comp.LOCAL_DECODING, "stream": True,
                "chat_template_kwargs": {"enable_thinking": False}}
        buf, done_cards, truncated, looped, ntok, checked = "", 0, False, False, 0, 0
        try:
            with requests.post(VLLM + "/v1/chat/completions", json=body, stream=True, timeout=3600) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    ch = json.loads(data)["choices"][0]
                    tok = ch.get("delta", {}).get("content") or ""
                    if tok:
                        buf += tok
                        ntok += 1
                        yield sse("token", tok)
                        pieces = comp.parse_cards(buf)
                        complete = len(pieces) - (0 if re.search(r"\n=====\s*\n\s*$", buf) else 1)
                        while done_cards < complete:
                            yield sse("card", card_brief(pieces[done_cards], done_cards))
                            done_cards += 1
                        if len(buf) - checked >= loopstop.CHECK_EVERY_CHARS:
                            checked = len(buf)
                            if loopstop.loop_period(buf):
                                truncated = looped = True
                                break
                    if ch.get("finish_reason"):
                        truncated = ch["finish_reason"] == "length"
                        break
        except Exception as e:  # noqa: BLE001
            yield sse("error", f"generation failed: {type(e).__name__}: {str(e)[:300]}")
            return
        pieces = comp.parse_cards(buf)
        while done_cards < len(pieces):
            yield sse("card", card_brief(pieces[done_cards], done_cards))
            done_cards += 1
        gen_s = round(time.time() - t0, 1)
        yield sse("generated", {"seconds": gen_s, "chunks": ntok, "chars": len(buf), "truncated": truncated,
                                "looped": looped, "cards": len(pieces)})
        rep = report(r.book, sec, buf, truncated)
        for c in rep["cards"]:
            c["spans"] = [spans(s["quote"], text_clean) for s in card_brief(pieces[c["k"]], c["k"])["sources"]]
        yield sse("check", rep)
        try:
            t = teacher.result(timeout=120)
            yield sse("teacher", {"score": t["score"], "legal": sum(c["legal"] for c in t["cards"]),
                                  "cards": len(t["cards"])})
        except Exception as e:  # noqa: BLE001
            yield sse("teacher", {"error": f"{type(e).__name__}"})
        yield sse("done", {"seconds": round(time.time() - t0, 1)})

    return StreamingResponse(run(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})


if __name__ == "__main__":
    rewards.rl_mode2()
    rewards.calibrate_v2(D.REF, D.BOOKS + ["mech_shu"])
    rewards.calibrate_cov(D.REF, D.BOOKS + ["mech_shu"])
    uvicorn.run(app, host="127.0.0.1", port=8162)
