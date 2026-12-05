#!/usr/bin/env python3
"""Local OpenAI-compatible proxy for third-party pipelines (Microsoft GraphRAG) — 2026-10-31.

  POST /v1/chat/completions -> cwc.llm.chat (pinned teacher deepseek-v4.1-flash-1017, thinking off,
                                on-disk request cache, usage appended to cache/llm/usage.jsonl)
  POST /v1/embeddings       -> Qwen3-Embedding-0.6B on CPU (same embedder as every other knowledge source)

The model name sent by the client is ignored for chat (always the pinned teacher), so a pipeline cannot
silently switch models. Per-tag usage is kept in runs/graphrag/proxy_usage_<tag>.json.

    ${PYTHON:-python} scripts/llm_proxy.py --port 8199 --tag msgraphrag_mech
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cwc import llm  # noqa: E402

EMBED_MODEL = os.environ.get("CWC_EMBED_MODEL", str(Path.home() / "models/Qwen3-Embedding-0.6B"))
_lock = threading.Lock()
_emb_lock = threading.Lock()
_ST = None
STATS = {"chat_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "embed_calls": 0, "embed_texts": 0,
         "chat_seconds": 0.0, "errors": 0}
TAG = "default"


def st():
    global _ST
    if _ST is None:
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(int(os.environ.get("CWC_EMBED_THREADS", "32")))
        _ST = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _ST


def save():
    p = ROOT / "runs" / "graphrag" / f"proxy_usage_{TAG}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(STATS, indent=1))


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send(200, {"object": "list", "data": [{"id": llm.TEACHER, "object": "model"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            if self.path.endswith("/embeddings"):
                inp = body["input"]
                texts = [inp] if isinstance(inp, str) else list(inp)
                with _emb_lock:
                    v = st().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
                with _lock:
                    STATS["embed_calls"] += 1
                    STATS["embed_texts"] += len(texts)
                self._send(200, {"object": "list", "model": "Qwen3-Embedding-0.6B",
                                 "data": [{"object": "embedding", "index": i, "embedding": e.tolist()} for i, e in enumerate(v)],
                                 "usage": {"prompt_tokens": 0, "total_tokens": 0}})
                return
            msgs = [{"role": m["role"], "content": m["content"] if isinstance(m["content"], str)
                     else "".join(c.get("text", "") for c in m["content"])} for m in body["messages"]]
            rf = body.get("response_format") or {}
            t = time.time()
            out = llm.chat(msgs, temperature=float(body.get("temperature") or 0.0),
                           max_tokens=int(body.get("max_tokens") or body.get("max_completion_tokens") or 8192),
                           json_mode=rf.get("type") in ("json_object", "json_schema"), require_complete=False)
            u = llm.last_usage()  # per-thread; includes cache hits
            with _lock:
                STATS["chat_calls"] += 1
                STATS["prompt_tokens"] += u.get("prompt_tokens", 0)
                STATS["completion_tokens"] += u.get("completion_tokens", 0)
                STATS["chat_seconds"] += time.time() - t
                if STATS["chat_calls"] % 20 == 0:
                    save()
            self._send(200, {"id": "cwc", "object": "chat.completion", "created": int(time.time()), "model": llm.TEACHER,
                             "choices": [{"index": 0, "finish_reason": "stop",
                                          "message": {"role": "assistant", "content": out}}],
                             "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})
        except Exception as e:  # noqa: BLE001
            with _lock:
                STATS["errors"] += 1
            self._send(500, {"error": {"message": f"{type(e).__name__}: {e}"[:500]}})


def main():
    global TAG
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--tag", default="default")
    a = ap.parse_args()
    TAG = a.tag
    st()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"proxy on :{a.port} teacher={llm.TEACHER}", flush=True)
    try:
        srv.serve_forever()
    finally:
        save()


if __name__ == "__main__":
    main()
