"""Stop a generation that has started to loop (2026-10-26).

Rule: the text (or token sequence) ends with the same passage written three times in a row. On the 2026-10-26 eval
outputs (chars, period 30-3000): caught 3 of 4 looping fine-tuned outputs and 79 of 93 base-model ones, and fired on
none of 305 finished outputs (fine-tuned, base, DeepSeek). Stopping only saves time: a stopped output is scored as
truncated (failed), never trimmed and scored on what is left (that would be post-processing).

  loop_period(text)            chars; used by the streaming clients (eval_v2, eval_tasks, the live viewer)
  token_loop_period(ids)       tokens; used inside the RL generation server (vllm_loopstop.py) and by the reward
  stream_chat(url, body)       OpenAI-compatible streaming call that aborts on a loop -> (text, truncated, looped)
"""
from __future__ import annotations

import json

import numpy as np
import requests

CHAR_MIN, CHAR_MAX = 30, 3000
TOK_MIN, TOK_MAX = 16, 1000  # 10 also fired on 3 base outputs that ended by themselves (an id listed 3 times)
CHECK_EVERY_CHARS = 100
CHECK_EVERY_TOKENS = 16


def loop_period(t: str, pmin: int = CHAR_MIN, pmax: int = CHAR_MAX) -> int | None:
    i = len(t)
    for p in range(pmin, min(pmax, i // 3) + 1):
        if t[i - p:i] == t[i - 2 * p:i - p] == t[i - 3 * p:i - 2 * p]:
            return p
    return None


def token_loop_period(ids, pmin: int = TOK_MIN, pmax: int = TOK_MAX) -> int | None:
    n = len(ids)
    if n < 3 * pmin:
        return None
    a = np.asarray(ids[-3 * pmax:] if n > 3 * pmax else ids)
    m = len(a)
    ps = np.arange(pmin, min(pmax, m // 3) + 1)
    # cheap filter: the last token must recur at distance p and 2p
    cand = ps[(a[m - 1 - ps] == a[-1]) & (a[m - 1 - 2 * ps] == a[-1])]
    for p in cand:
        p = int(p)
        if np.array_equal(a[m - p:], a[m - 2 * p:m - p]) and np.array_equal(a[m - p:], a[m - 3 * p:m - 2 * p]):
            return p
    return None


def ends_in_loop(ids, eos_ids=(151645, 151643)) -> bool:
    """For the reward: a completion the server stopped because of a loop ends with EOS right after the loop."""
    ids = list(ids)
    while ids and ids[-1] in eos_ids:
        ids.pop()
    return token_loop_period(ids) is not None


def stream_chat(url: str, body: dict, timeout: int = 7200) -> tuple[str, bool, bool]:
    """POST url/v1/chat/completions with stream=True; returns (text, truncated, looped). Closing the connection on a
    loop makes vLLM drop the request."""
    body = {**body, "stream": True}
    buf, checked = [], 0
    text = ""
    with requests.post(url.rstrip("/") + "/v1/chat/completions", json=body, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ch = json.loads(data)["choices"][0]
            buf.append(ch.get("delta", {}).get("content") or "")
            if ch.get("finish_reason"):
                text = "".join(buf)
                return text, ch["finish_reason"] == "length", False
            if sum(map(len, buf)) - checked >= CHECK_EVERY_CHARS:
                text = "".join(buf)
                buf = [text]
                checked = len(text)
                if loop_period(text):
                    return text, True, True
    return "".join(buf), False, False
