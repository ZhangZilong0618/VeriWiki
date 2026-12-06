"""OpenAI-compatible client for the teacher / judge APIs (OpenAI-compatible gateway).

* Config comes from $CWC_SECRETS (default ~/.veriwiki/llm.env) containing
  LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, JUDGE_MODEL, ... See .env.example.
  The key is never printed or written anywhere.
* Model ids are pinned to dated versions (e.g. deepseek-v4.1-flash-1017) so
  results stay reproducible; the model id the server reports is cached too.
* Every call is cached on disk by a hash of the full request, so re-running an
  experiment costs nothing. Token usage is appended to cache/llm/usage.jsonl.
* Thinking is disabled by default. Do not disable it for glm-5.3: that model
  then writes its reasoning into `content` (checked 2026-10-23).
"""

from __future__ import annotations

import hashlib
import json
import random
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
SECRETS = Path(os.environ.get("CWC_SECRETS", Path(os.environ.get("CWC_SECRETS", Path.home() / ".veriwiki/llm.env"))))
CACHE = PROJECT / "cache" / "llm"
USAGE = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0}
_lock = threading.Lock()
_tls = threading.local()  # usage of this thread's last chat() call (also for cache hits), see last_usage()


def _env() -> dict[str, str]:
    out = {}
    for line in SECRETS.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


_CFG = _env()
BASE = _CFG["LLM_BASE_URL"].rstrip("/") + "/v1"
TEACHER = _CFG["LLM_MODEL"]
JUDGE = _CFG.get("JUDGE_MODEL", "glm-5.3")
JUDGE_2 = _CFG.get("JUDGE_MODEL_2", "kimi-k3")
NO_THINKING_OFF = {"glm-5.3"}


def chat(messages: list[dict], *, model: str | None = None, temperature: float = 0.0,
         max_tokens: int = 2048, thinking: bool = False, json_mode: bool = False,
         seed: int | None = None, retries: int = 5, require_complete: bool = True) -> str:
    """Return the assistant message content; cached by request hash.

    With require_complete (default) a reply cut off by max_tokens raises
    TruncatedError instead of silently returning partial or empty text.
    """
    model = model or TEACHER
    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    if not thinking and model not in NO_THINKING_OFF:
        payload["thinking"] = {"type": "disabled"}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if seed is not None:
        payload["seed"] = seed
    key = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    path = CACHE / key[:2] / f"{key}.json"
    if path.exists():
        with _lock:
            USAGE["cached"] += 1
        hit = json.loads(path.read_text(encoding="utf-8"))
        _tls.last = dict(hit.get("usage") or {}, cached=True)
        if require_complete and hit.get("finish_reason") == "length":
            raise TruncatedError(f"{model}: reply truncated at max_tokens={max_tokens}")
        return hit["content"]

    req = urllib.request.Request(
        f"{BASE}/chat/completions", data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {_CFG['LLM_API_KEY']}", "Content-Type": "application/json"})
    last, last_detail = None, ""
    rate_waits, attempt = 0, -1
    while attempt + 1 < retries:
        attempt += 1
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                data = json.loads(resp.read())
            content = data["choices"][0]["message"]["content"] or ""
            u = data.get("usage", {})
            _tls.last = dict(u, cached=False)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"content": content, "model": data.get("model"), "usage": u,
                                        "finish_reason": data["choices"][0].get("finish_reason")},
                                       ensure_ascii=False), encoding="utf-8")
            with _lock:
                USAGE["calls"] += 1
                USAGE["prompt_tokens"] += u.get("prompt_tokens", 0)
                USAGE["completion_tokens"] += u.get("completion_tokens", 0)
                with open(CACHE / "usage.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"t": time.time(), "model": data.get("model"), **u}) + "\n")
            if require_complete and data["choices"][0].get("finish_reason") == "length":
                raise TruncatedError(f"{model}: reply truncated at max_tokens={max_tokens}")
            return content
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:300]
            last = e
            last_detail = f"HTTP {e.code}: {body}"
            if e.code in (400, 401, 403, 404, 422):  # not transient: the request itself is refused
                break
            if e.code == 429 and rate_waits < 30:  # per-minute quota shared by parallel jobs: wait, do not use up retries
                rate_waits += 1
                attempt -= 1
                time.sleep(15 + 30 * random.random())
                continue
            time.sleep(min(60, 2 ** attempt * 3))
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
            last = e
            last_detail = type(e).__name__
            time.sleep(min(60, 2 ** attempt * 3))
    raise LLMRequestError(f"LLM call failed ({model}): {last_detail}")


def last_usage() -> dict:
    """Token usage of the calling thread's most recent chat() (stored usage for cache hits); thread-safe,
    unlike differences of the global USAGE counters under concurrency."""
    return dict(getattr(_tls, "last", {}) or {})


class TruncatedError(RuntimeError):
    pass


class LLMRequestError(RuntimeError):
    pass


def batch(requests: list[dict], workers: int = 16) -> list[str]:
    """Run many chat() calls in parallel; each item holds chat() keyword arguments."""
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda r: chat(**r), requests))
