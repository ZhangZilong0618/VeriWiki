"""Exam engine: answer held-out questions with a fixed local reader under different
knowledge sources, and grade the answers. No API calls (all local models).

Knowledge sources (same retrieval budget for all retrieval-based ones):
  closed   : no material
  raw      : passages cut from the OCR'd textbook (classic RAG)
  wiki:<d> : compiled cards from wiki directory <d>, one card = one passage
  wikig:<d>: same cards, but the context also follows the ontology links of the best hits
             (prerequisites, formulas, misconceptions, ...) within the same budget
  notes:<d>: free-form notes without the ontology (notes.py), one "## " block = one passage

Reader : Qwen3-8B (vLLM on 127.0.0.1:8102), thinking off, temperature 0
Grader : objective items by exact match; open items by Qwen3-14B (127.0.0.1:8103)
         against the reference answer -> 0 / 0.5 / 1

    python -m cwc.reader.py --course mech --source raw --out runs/exam/mech_raw.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ontology"))

BOOK_OF = {"mech": "mech_shu", "phys": "phys_tian", "mse": "mse_hu"}
READERS = {
    "qwen3-8b": {"url": "http://127.0.0.1:8102/v1/chat/completions", "model": "qwen3-8b"},
    "qwen3-14b": {"url": "http://127.0.0.1:8103/v1/chat/completions", "model": "qwen3-14b"},
    "chatmat-32b": {"url": "http://127.0.0.1:8100/v1/chat/completions", "model": "chatmat-32b"},
    "qwen3-32b": {"url": "http://127.0.0.1:8104/v1/chat/completions", "model": "qwen3-32b"},
}
READER = READERS["qwen3-8b"]
GRADER = {"url": "http://127.0.0.1:8103/v1/chat/completions", "model": "qwen3-14b"}
EMBED_MODEL = os.environ.get("CWC_EMBED_MODEL", str(Path.home() / "models/Qwen3-Embedding-0.6B"))
# Equal-information protocol (2026-10-24): every source gets the same character budget; the
# passage count is not capped (TOP_K only bounds the candidate list). With a cap of 8, short
# cards got ~1k chars vs ~4.6k for raw passages, which is not a fair comparison.
TOP_K, PASSAGE_CHARS, BUDGET_CHARS = 60, 700, 5000
# Budget curves (plan B1): CWC_BUDGET_TOKENS=n measures the budget in reader (Qwen3) tokens instead of characters.
BUDGET_TOKENS = int(os.environ.get("CWC_BUDGET_TOKENS", "0"))
if BUDGET_TOKENS:
    TOP_K = 400
_TOK = None


def plen(p: str) -> int:
    global _TOK
    if not BUDGET_TOKENS:
        return len(p)
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(os.environ.get("CWC_MODEL", str(Path.home() / "models/Qwen3-8B")))
    return len(_TOK.encode(p, add_special_tokens=False))


BUDGET = BUDGET_TOKENS or BUDGET_CHARS
OBJECTIVE = {"choice", "multi", "tf"}


# Identical replicas of a server (same weights, same vLLM, greedy decoding); the ones that are up are
# used round-robin. Checked once per process.
REPLICAS = {"http://127.0.0.1:8102/v1/chat/completions": ["http://127.0.0.1:8107/v1/chat/completions"]}
_LIVE, _RR = {}, __import__("itertools").count()


def _url(server: dict) -> str:
    u = server["url"]
    if u not in _LIVE:
        live = [u]
        for x in REPLICAS.get(u, []):
            try:
                if requests.get(x.replace("/chat/completions", "/models"), timeout=3).ok:
                    live.append(x)
            except requests.RequestException:
                pass
        _LIVE[u] = live
    live = _LIVE[u]
    return live[next(_RR) % len(live)]


def chat(server: dict, messages: list[dict], max_tokens: int = 1024) -> str:
    r = requests.post(_url(server), json={"model": server["model"], "messages": messages, "temperature": 0,
                                           "max_tokens": max_tokens,
                                           "chat_template_kwargs": {"enable_thinking": False}}, timeout=600)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"] or ""


# ---------------------------------------------------------------- passages
def raw_passages(book: str) -> list[str]:
    secs = json.loads((ROOT / "data" / "sections" / f"{book}.json").read_text(encoding="utf-8"))["sections"]
    out = []
    for s in secs:
        text = re.sub(r"<[^>]+>", " ", s["text"])
        text = re.sub(r"【第\d+页】\n?", "", text)
        paras, buf = [p.strip() for p in text.split("\n") if p.strip()], ""
        for p in paras:
            if buf and len(buf) + len(p) > PASSAGE_CHARS:
                out.append(f"[{s['chapter']} / {s['title']}]\n{buf}")
                buf = ""
            buf += p + "\n"
        if buf:
            out.append(f"[{s['chapter']} / {s['title']}]\n{buf}")
    return out


def card_text(m: dict, body: str) -> str:
    parts = [f"【{m.get('type')}】{m.get('label')}"]
    for f in ("definition", "statement", "latex", "symbol", "unit", "correct_understanding", "problem", "answer"):
        if m.get(f):
            parts.append(f"{f}: {m[f]}")
    for v in m.get("variables") or []:
        if isinstance(v, dict):
            parts.append(f"  {v.get('symbol')}：{v.get('meaning')}（{v.get('unit', '')}）")
    for v in m.get("values") or []:
        if isinstance(v, dict):
            rng = v.get("value", f"{v.get('min', '')}~{v.get('max', '')}")
            parts.append(f"  {v.get('quantity')} = {rng} {v.get('unit', '')}（{v.get('condition', '')}）")
    for k, st in enumerate(m.get("steps") or [], 1):
        parts.append(f"  {k}. {st}")
    for f in ("conditions", "assumptions"):
        for c in m.get(f) or []:
            parts.append(f"  条件/假设：{c}")
    for e in m.get("effects") or []:
        if isinstance(e, dict):
            parts.append(f"  因果：{e.get('cause')} → {e.get('effect')}（{e.get('polarity')}）")
    if body.strip():
        parts.append(body.strip())
    return "\n".join(parts)


def wiki_passages(wiki_root: Path) -> list[str]:
    import cards as ek_cards
    out = []
    for d in sorted(p for p in wiki_root.rglob("_course.yaml")):
        w = ek_cards.load(d.parent)
        for cid, m in w.cards.items():
            out.append(card_text(m, w.bodies.get(cid, "")))
    return out


def wiki_graph(wiki_root: Path) -> tuple[list[str], list[set[int]]]:
    """Cards (same order as wiki_passages) and, per card, the cards linked to it by any
    ontology relation in either direction. Ids are unique within a chapter directory."""
    import cards as ek_cards
    out, links, index = [], [], {}
    for d in sorted(p for p in wiki_root.rglob("_course.yaml")):
        w = ek_cards.load(d.parent)
        for cid, m in w.cards.items():
            index[(d.parent, cid)] = len(out)
            out.append(card_text(m, w.bodies.get(cid, "")))
            targets = [t for f in ek_cards.LINKS for t in ek_cards._as_list(m.get(f))]
            targets += [v.get("quantity") for v in m.get("variables") or [] if isinstance(v, dict)]
            links.append((d.parent, [str(t) for t in targets if t]))
    nb = [set() for _ in out]
    for i, (d, targets) in enumerate(links):
        for t in targets:
            j = index.get((d, t))
            if j is not None and j != i:
                nb[i].add(j)
                nb[j].add(i)
    return out, nb


def notes_passages(notes_root: Path) -> list[str]:
    out = []
    for f in sorted(notes_root.rglob("*.md")):
        head, blocks = f"[{f.parent.name}]", []
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.startswith("## ") or not blocks:
                blocks.append([])
            blocks[-1].append(ln)
        out += [head + "\n" + "\n".join(b).strip() for b in blocks if "\n".join(b).strip()]
    return out


class Retriever:
    """Dense retrieval with Qwen3-Embedding-0.6B. Runs on CPU (all GPUs hold vLLM servers);
    passage embeddings are cached on disk by content hash."""

    def __init__(self, passages: list[str]):
        import hashlib
        import os
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(int(os.environ.get("CWC_EMBED_THREADS", "32")))
        self.passages = passages
        self.model = SentenceTransformer(EMBED_MODEL, device=os.environ.get("CWC_EMBED_DEVICE", "cpu"))
        key = hashlib.sha256("\n\x00".join(passages).encode()).hexdigest()[:16]
        cache = ROOT / "cache" / "emb" / f"{key}.npy"
        if cache.exists():
            self.emb = np.load(cache)
        else:
            self.emb = self.model.encode(passages, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, self.emb)
        self._lock = __import__("threading").Lock()
        self.lens = [plen(p) for p in passages]

    def search(self, query: str) -> list[str]:
        with self._lock:
            q = self.model.encode([query], prompt_name="query", normalize_embeddings=True)[0]
        order = np.argsort(-self.emb @ q)
        out, used = [], 0
        for i in order[:TOP_K * 3]:
            p = self.passages[i]
            if used + self.lens[i] > BUDGET and out:
                break
            out.append(p)
            used += self.lens[i]
            if len(out) >= TOP_K:
                break
        return out


class GraphRetriever(Retriever):
    """Same embedding search and budget; after the SEEDS best cards, their linked cards are
    added first (most similar first), then the remaining ranking."""
    SEEDS = 3

    def __init__(self, passages: list[str], neighbors: list[set[int]]):
        super().__init__(passages)
        self.nb = neighbors

    def search(self, query: str) -> list[str]:
        with self._lock:
            q = self.model.encode([query], prompt_name="query", normalize_embeddings=True)[0]
        sims = self.emb @ q
        order = [int(i) for i in np.argsort(-sims)]
        seeds = order[:self.SEEDS]
        linked = sorted({j for i in seeds for j in self.nb[i]} - set(seeds), key=lambda j: -sims[j])
        out, used, seen = [], 0, set()
        for i in seeds + linked + order[self.SEEDS:TOP_K * 3]:
            if i in seen:
                continue
            seen.add(i)
            p = self.passages[i]
            if used + self.lens[i] > BUDGET and out:
                break
            out.append(p)
            used += self.lens[i]
            if len(out) >= TOP_K:
                break
        return out


class PrecomputedRetriever:
    """Context fixed in advance per question (graph indexes: scripts/graph_lightrag.py, graph_msgraphrag.py);
    rows {"stem", <variant>: [passage, ...]} already cut to the same character budget as the other sources."""

    def __init__(self, path: Path, variant: str):
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        self.by_stem = {r["stem"]: r[variant] for r in rows}
        self.passages = [p for r in rows for p in r[variant]]

    def search(self, query: str) -> list[str]:
        return self.by_stem[query]


# ---------------------------------------------------------------- answer + grade
def question_text(it: dict) -> str:
    opts = "\n".join(it["options"]) if it.get("options") else ""
    hint = {"choice": "单项选择题，最后一行只写选项字母。", "multi": "多项选择题，最后一行只写所有正确选项字母。",
            "tf": "判断题，最后一行只写“对”或“错”。"}.get(
        it["qtype"], "请直接写出答案要点，不超过 200 字；计算题写出关键步骤和最终结果（不超过 300 字）。")
    return f"{it['stem']}\n{opts}\n（{hint}）".strip()


def answer(it: dict, retriever: Retriever | None) -> dict:
    q = question_text(it)
    ctx = retriever.search(it["stem"]) if retriever else []
    sys_msg = "你是材料科学与工程专业的学生，正在参加课程考试。" + (
        "下面给出可参考的课程资料，请依据资料作答；资料不足时可以运用自己的知识。" if ctx else "")
    user = (("# 参考资料\n" + "\n\n---\n".join(ctx) + "\n\n") if ctx else "") + "# 题目\n" + q
    out = chat(READER, [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}], max_tokens=600)
    return {"id": it["id"], "response": out, "context_chars": sum(len(c) for c in ctx)}


def letters(s: str) -> str:
    """Option letters written as standalone capitals ("B", "A、C", "BD", "答案：B. ...")."""
    s = re.sub(r"^\s*(?:答案|选|最终答案)?[:：]?\s*", "", str(s).strip())
    m = re.match(r"^[A-H](?:[\s、,，和及与/]*[A-H])*(?![A-Za-z])", s)
    if m:
        return "".join(sorted(set(re.findall(r"[A-H]", m.group(0)))))
    return "".join(sorted(set(re.findall(r"(?<![A-Za-z])([A-H])(?![A-Za-z])", s))))


SEP = r"[\s、,，和及与/]*"
ANS_RE = re.compile(r"(?:正确选项字母|正确选项|选项字母|正确答案|最终答案|答案|应选|选择|故选|选)\s*(?:是|为|应为)?\s*[:：]?\s*([A-H](?:" + SEP + r"[A-H])*)(?![A-Za-z])")


def extract_choice(resp: str, multi: bool = False) -> str:
    """Chosen option letters: an explicit "答案：X" statement anywhere (last one wins), else a
    line consisting only of letters (from the bottom), else the first line's leading letter."""
    t = re.sub(r"[*`#]", "", resp or "")
    hits = ANS_RE.findall(t)
    if hits:
        return "".join(sorted(set(re.findall(r"[A-H]", hits[-1]))))
    lines = [ln.strip() for ln in t.strip().splitlines() if ln.strip()]
    if multi and lines and all(re.match(r"^[A-H][.．、]", ln) for ln in lines):
        return "".join(sorted({ln[0] for ln in lines}))  # answered by listing the chosen options
    for ln in reversed(lines):
        if re.fullmatch(r"[A-H](?:" + SEP + r"[A-H])*[。.]?", ln):
            return "".join(sorted(set(re.findall(r"[A-H]", ln))))
    if lines:
        m = re.match(r"^([A-H](?:" + SEP + r"[A-H])*)(?:[.．、\s]|$)", lines[0])
        if m and len(lines) == 1:
            return "".join(sorted(set(re.findall(r"[A-H]", m.group(1)))))
    return letters(lines[-1]) if lines else ""


def grade(it: dict, resp: str) -> float:
    last = resp.strip().splitlines()[-1] if resp.strip() else ""
    if it["qtype"] in ("choice", "multi"):
        got = extract_choice(resp, multi=it["qtype"] == "multi")
        return float(got != "" and got == letters(str(it["answer"])))
    if it["qtype"] == "tf":
        truth = str(it["answer"]).strip()
        t = truth.startswith(("对", "正确", "√", "T", "t", "是", "Y", "y"))
        a = bool(re.search(r"对|正确|√|true", last, re.I)) and not re.search(r"错|不对|×|false", last, re.I)
        return float(a == t)
    marks = point_marks(it, resp)
    return sum(marks) / len(marks)


POINT_PROMPT = """题目：{stem}

学生作答：
{resp}

得分要点：{point}

学生作答是否明确、正确地答出了这一个得分要点？（意思相同即可，但必须具体；泛泛而谈、只提到相关词语、或与要点矛盾都算未答出。只看这一个要点，不管其他内容。）只输出一个数字：1（答出）或 0（未答出）。"""


def point_marks(it: dict, resp: str) -> list[int]:
    """Grader (2026-10-24): one call per key point. The earlier single call returning a JSON list
    gave the wrong number of marks for ~25% of open items, so marks could shift between points."""
    pts = KEYPOINTS.get(it["id"]) or [str(it["answer"])]
    out = []
    for p in pts:
        r = chat(GRADER, [{"role": "user", "content": POINT_PROMPT.format(stem=it["stem"], resp=resp, point=p)}], max_tokens=5)
        m = re.search(r"[01]", r)
        out.append(int(m.group(0)) if m else 0)
    return out


KEYPOINTS: dict = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--course", required=True, choices=list(BOOK_OF))
    ap.add_argument("--source", required=True, help="closed | raw | wiki:<dir> | wikig:<dir> | notes:<dir> | ctx:<file.jsonl>:<variant>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reader", default="qwen3-8b", choices=list(READERS))
    a = ap.parse_args()
    global READER
    READER = READERS[a.reader]
    items = [json.loads(line) for line in (ROOT / "data" / "exams" / f"{a.course}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    kp = ROOT / "data" / "exams" / f"{a.course}_keypoints.json"
    if kp.exists():
        KEYPOINTS.update(json.loads(kp.read_text(encoding="utf-8")))
    elif any(it["qtype"] not in OBJECTIVE for it in items):
        raise SystemExit(f"missing rubric {kp}; run keypoints.py first")
    if a.limit:
        items = items[:a.limit]
    retriever = None
    if a.source == "raw":
        retriever = Retriever(raw_passages(BOOK_OF[a.course]))
    elif a.source.startswith("wiki:"):
        retriever = Retriever(wiki_passages(ROOT / a.source[5:]))
    elif a.source.startswith("wikig:"):
        retriever = GraphRetriever(*wiki_graph(ROOT / a.source[6:]))
    elif a.source.startswith("notes:"):
        retriever = Retriever(notes_passages(ROOT / a.source[6:]))
    elif a.source.startswith("ctx:"):  # ctx:<file.jsonl>:<variant>
        f, variant = a.source[4:].rsplit(":", 1)
        retriever = PrecomputedRetriever(ROOT / f, variant)
    with ThreadPoolExecutor(16) as ex:
        answers = list(ex.map(lambda it: answer(it, retriever), items))
    with ThreadPoolExecutor(16) as ex:
        scores = list(ex.map(lambda p: grade(p[0], p[1]["response"]), zip(items, answers, strict=True)))
    rows = [{**ans, "qtype": it["qtype"], "seen_by_chatmat": it.get("seen_by_chatmat", False), "score": sc}
            for it, ans, sc in zip(items, answers, scores, strict=True)]
    by = {}
    for r in rows:
        by.setdefault(r["qtype"], []).append(r["score"])
    summary = {"course": a.course, "source": a.source, "reader": a.reader, "n": len(rows),
               "accuracy": round(float(np.mean([r["score"] for r in rows])), 4) if rows else None,
               "by_qtype": {k: [len(v), round(float(np.mean(v)), 4)] for k, v in by.items()},
               "passages": len(retriever.passages) if retriever else 0,
               "budget": f"{BUDGET_TOKENS} tokens" if BUDGET_TOKENS else f"{BUDGET_CHARS} chars"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
