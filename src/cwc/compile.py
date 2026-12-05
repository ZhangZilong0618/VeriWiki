"""Teacher compilation: textbook sections -> ontology cards (the reference wiki and SFT targets).

For every chapter, sections are compiled in order (so later sections can link to
earlier cards of the same chapter); chapters run in parallel. Each section's
cards are validated together with the chapter compiled so far; if they violate
the spec, the teacher gets the violation report and rewrites them (<= 2 rounds).
Cross-chapter linking and id merging are a separate pass (link.py).

    python -m cwc.compile.py mse_hu [--chapters 3,4] [--workers 12]
Output: runs/teacher/<book>/<chapter>/  (cards + _course.yaml + log.json)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ontology"))
import cards as ek_cards  # noqa: E402
import spec  # noqa: E402
import validate  # noqa: E402
from cwc import llm  # noqa: E402

GOLD = ROOT / "ontology" / "gold"
GOLD_EXAMPLE = "\n=====\n".join((GOLD / f"{c}.md").read_text(encoding="utf-8").strip()
                                for c in ("hall-petch", "f-hall-petch", "fine-grain-strengthening", "mc-dislocations-run-out"))

SYSTEM = f"""你是课程知识编译器：把教材原文编译成符合本体规范的知识卡片（Markdown + YAML 头）。
{spec.spec()}

# 编译要求
- 覆盖原文中所有可考查的知识：定义、规律、公式、重要数据、方法步骤、例题、易错点；不要只挑重点。
- 一个知识点一张卡；公式与它表达的规律分开建卡。
- 关系只能指向本节新建的卡片或“已有卡片”清单中的 id；不要发明不存在的 id。
- 例题与习题：教材中的例题编成 WorkedExample；章末习题不要编译。

# 输出格式
依次输出卡片，卡片之间用单独一行 ===== 分隔；每张卡片以 --- 开头的 YAML 头，后面可跟一两句面向学生的说明。不要输出其他内容。

# 示例（来自另一章节）
{GOLD_EXAMPLE}
"""

COVERAGE_MIN = 2.0  # valid cards per 1000 characters of source text; below this, ask to fill gaps
COVERAGE = ("[覆盖不足] 本节原文约 {chars} 字，只有 {n} 张合格卡片，很可能漏掉了可考查的知识点。"
            "请对照原文逐个小标题检查，补全遗漏的定义、规律、公式、数据、方法和易错点。")

REPAIR = """你上次为这一节编译的卡片未通过自动检查。问题清单：
{issues}

请改正所有问题后，重新完整输出这一节的全部卡片（格式同前；未出问题的卡片也要原样输出）。
提醒：quote 必须从原文逐字复制；数值必须能在原文中找到；关系只能指向存在的卡片 id。"""


LOCAL = {"qwen3-8b": "http://127.0.0.1:8102/v1/chat/completions",
         "qwen3-14b": "http://127.0.0.1:8103/v1/chat/completions",
         "qwen3-32b": "http://127.0.0.1:8104/v1/chat/completions",
         "sftA": "http://127.0.0.1:8105/v1/chat/completions",
         "sftA_ds": "http://127.0.0.1:8105/v1/chat/completions",
         "m": "http://127.0.0.1:8121/v1/chat/completions", "e6": "http://127.0.0.1:8131/v1/chat/completions"}  # generic adapter name used by the loop-test servers
MODEL = None      # None = pinned API teacher; "local:<name>" = local vLLM model (thinking off)
REPAIR_ROUNDS = 2


# Local models (2026-10-24): Qwen3's recommended non-thinking sampling. Greedy decoding made the
# trained 8B loop until max_tokens on 64/78 held-out sections (Qwen3 docs warn against greedy).
# A fixed seed per (section, attempt, retry) keeps runs reproducible.
LOCAL_DECODING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
TRUNC_RETRIES = int(os.environ.get("CWC_TRUNC_RETRIES", "0"))
# CWC_THINKING=1 (2026-10-24, baseline "local model with thinking on"): Qwen3's recommended thinking
# sampling, a larger length budget (thinking + cards), and the <think> block removed before parsing
THINKING = os.environ.get("CWC_THINKING") == "1"
if THINKING:
    LOCAL_DECODING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
LOCAL_MAX_TOKENS = 30000 if THINKING else 16000
# CWC_PRESENCE=<x> (2026-10-25): Qwen's official remedy for endless repetition (presence_penalty 0-2)
if os.environ.get("CWC_PRESENCE"):
    LOCAL_DECODING = {**LOCAL_DECODING, "presence_penalty": float(os.environ["CWC_PRESENCE"])}


def call(msgs: list[dict], retry: int = 0, seed: int = 0) -> str:
    if MODEL and MODEL.startswith("local:"):
        name = MODEL[6:]
        url = os.environ.get("CWC_LOCAL_URL") or LOCAL[name]  # override, e.g. a second server for the same adapter
        r = requests.post(url, json={"model": name, "messages": msgs, "max_tokens": LOCAL_MAX_TOKENS, "seed": seed + retry,
                                     **LOCAL_DECODING,
                                     "chat_template_kwargs": {"enable_thinking": THINKING}}, timeout=7200)
        r.raise_for_status()
        ch = r.json()["choices"][0]
        if ch.get("finish_reason") == "length":
            e = llm.TruncatedError(name)
            e.partial = ch["message"]["content"] or ""  # kept for diagnosis (2026-10-24); behaviour unchanged
            raise e
        out = ch["message"]["content"] or ""
        return re.sub(r"^.*?</think>", "", out, flags=re.S) if THINKING else out
    # retry > 0 only after an empty reply: a different seed gives a fresh request (and cache key)
    return llm.chat(msgs, model=MODEL, thinking=True, max_tokens=48000, seed=retry or None)


def clean(text: str) -> str:
    text = re.sub(r"<img[^>]*>", "[图]", text)
    text = re.sub(r"\s(style|border|colspan|rowspan)=(['\"]).*?\2", "", text)
    text = re.sub(r"<div[^>]*>|</div>", "", text)
    return re.sub(r"\n{3,}", "\n\n", text)


def parse_cards(out: str) -> list[str]:
    pieces = []
    for piece in re.split(r"\n=====\s*\n", out):
        piece = piece.strip().strip("`").strip()
        if piece.startswith("---"):
            pieces.append(piece)
    return pieces


def card_id(piece: str, k: int) -> str:
    m = re.search(r"^id:\s*['\"]?([^'\"\n]+)", piece, re.M)
    raw = (m.group(1) if m else f"card-{k}").strip().lower()
    return re.sub(r"[^a-z0-9-]+", "-", raw).strip("-") or f"card-{k}"


def section_output(cdir: Path, sid: str) -> str:
    """The section's final compiler output (final.txt, or rebuilt from its card files)."""
    final = cdir / "_sections" / sid / "final.txt"
    if final.exists():
        return final.read_text(encoding="utf-8")
    files = sorted(cdir.glob(f"{sid}__*.md"))
    return "\n=====\n".join(f.read_text(encoding="utf-8").strip() for f in files)


def index_lines(wdir: Path, before: set[str] | None = None) -> str:
    """Card index of the chapter; with `before`, only cards of those (earlier) sections."""
    w = ek_cards.load(wdir)
    keep = {f.stem.split("__", 1)[1] for f in wdir.glob("*__*.md") if before is None or f.name.split("__")[0] in before}
    return "\n".join(f"- {cid}: {m.get('label')}（{m.get('type')}）" for cid, m in w.cards.items() if cid in keep) or "（暂无）"


def write_attempt(cdir: Path, sid: str, pieces: list[str]) -> list[str]:
    for f in cdir.glob(f"{sid}__*.md"):
        f.unlink()
    ids = []
    for k, piece in enumerate(pieces):
        cid = card_id(piece, k)
        ids.append(cid)
        (cdir / f"{sid}__{cid}.md").write_text(piece + "\n", encoding="utf-8")
    return ids


def compile_chapter(book: str, title: str, chapter: str, secs: list[dict], out_root: Path) -> dict:
    cdir = out_root / re.sub(r"[\\/\s]+", "_", chapter)
    cdir.mkdir(parents=True, exist_ok=True)
    course = {"lang": "zh", "documents": [{"id": book, "title": title, "kind": "textbook",
                                           "pages_dir": f"data/ocr/{book}/pages"}],
              "topics": [{"id": s["id"], "label": f"{chapter} / {s['title']}", "order": k} for k, s in enumerate(secs)]}
    (cdir / "_course.yaml").write_text(yaml.safe_dump(course, allow_unicode=True), encoding="utf-8")
    log = {"chapter": chapter, "sections": []}
    order = [x["id"] for x in secs]
    for s in secs:
        sdir = cdir / "_sections" / s["id"]
        if (sdir / "done.json").exists():
            log["sections"].append(json.loads((sdir / "done.json").read_text()))
            continue
        sdir.mkdir(parents=True, exist_ok=True)
        before = set(order[:order.index(s["id"])])
        user = (f"资料 doc={book}（{title}）。引用时写 {{doc: {book}, page: 页码, quote: ...}}，页码按原文中的【第N页】标记填写。"
                f"本节所有卡片的 topic 写 {s['id']}。\n本节：{chapter} / {' / '.join(s['headings'])}\n\n"
                f"# 已有卡片（本章前面各节）\n{index_lines(cdir, before)}\n\n# 原文\n{clean(s['text'])}")
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        # 2026-10-24: (1) an empty / unparseable reply is retried and never replaces earlier cards;
        # (2) the attempt with the most valid cards is kept (a repair that deletes cards to pass
        # the checks no longer wins); (3) too few valid cards for the text length triggers a repair.
        rounds, best = [], None   # best = (valid cards, attempt, pieces)
        for attempt in range(REPAIR_ROUNDS + 1):
            pieces, out = [], ""
            for retry in range(3):
                try:
                    out = call(msgs, retry, seed=int(hashlib.sha1(s["id"].encode()).hexdigest()[:6], 16) + 100 * attempt)
                except (llm.TruncatedError, requests.HTTPError) as e:  # HTTPError: prompt longer than the local context
                    rounds.append({"attempt": attempt, "error": type(e).__name__})
                    if getattr(e, "partial", None):
                        sdir.mkdir(parents=True, exist_ok=True)
                        (sdir / f"truncated_a{attempt}_r{retry}.txt").write_text(e.partial, encoding="utf-8")
                    out = None
                    # CWC_TRUNC_RETRIES>0 (2026-10-24): a local reply that ran out of length is resampled with
                    # the next seed, up to that many times; default 0 keeps the original behaviour
                    if isinstance(e, llm.TruncatedError) and retry < TRUNC_RETRIES:
                        continue
                    break
                pieces = parse_cards(out)
                if pieces:
                    break
                rounds.append({"attempt": attempt, "error": "empty", "retry": retry})
            if not pieces:
                break
            ids = write_attempt(cdir, s["id"], pieces)
            rep = validate.run(cdir, ROOT)
            mine = [i for i in rep["issues"] if i["severity"] == "Violation" and i["card"].split("/")[0] in ids]
            valid = len(set(ids) - {i["card"].split("/")[0] for i in mine})
            rounds.append({"attempt": attempt, "cards": len(pieces), "violations": len(mine), "valid": valid,
                           "by": sorted({i["id"] for i in mine})})
            if best is None or valid > best[0]:
                best = (valid, attempt, pieces)
            thin = valid < COVERAGE_MIN * s["chars"] / 1000
            if (not mine and not thin) or attempt == REPAIR_ROUNDS:
                break
            issues = [f"- {i['card']}: [{i['id']}] {i['msg']}" for i in mine[:60]]
            if thin:
                issues.append("- " + COVERAGE.format(chars=s["chars"], n=valid))
            msgs = msgs + [{"role": "assistant", "content": out},
                           {"role": "user", "content": REPAIR.format(issues="\n".join(issues))}]
        if best is not None:
            write_attempt(cdir, s["id"], best[2])
            (sdir / "final.txt").write_text("\n=====\n".join(best[2]), encoding="utf-8")
        else:
            write_attempt(cdir, s["id"], [])
            (sdir / "final.txt").write_text("", encoding="utf-8")
        rec = {"section": s["id"], "title": s["title"], "pages": s["pages"], "chars": s["chars"], "rounds": rounds,
               "decoding": LOCAL_DECODING if MODEL and MODEL.startswith("local:") else "api-default", "trunc_retries": TRUNC_RETRIES, "thinking": THINKING,
               "chosen": best[1] if best else None, "valid": best[0] if best else 0}
        (sdir / "done.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        log["sections"].append(rec)
        print(f"{book} {chapter} {s['id']}: chosen {rec['chosen']} valid {rec['valid']} | {rounds[-1] if rounds else '-'}", flush=True)
    (cdir / "log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("book")
    ap.add_argument("--chapters", default="")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--model", default=None, help="API model id, or local:qwen3-8b")
    ap.add_argument("--repair", type=int, default=2)
    ap.add_argument("--tag", default="teacher")
    a = ap.parse_args()
    global MODEL, REPAIR_ROUNDS
    MODEL, REPAIR_ROUNDS = a.model, a.repair
    data = json.loads((ROOT / "data" / "sections" / f"{a.book}.json").read_text(encoding="utf-8"))
    chapters = {}
    for s in data["sections"]:
        chapters.setdefault((s["chapter_index"], s["chapter"]), []).append(s)
    want = {int(x) for x in a.chapters.split(",") if x}
    jobs = [(ci, ch, secs) for (ci, ch), secs in sorted(chapters.items()) if not want or ci in want]
    out_root = ROOT / "runs" / a.tag / a.book
    out_root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.workers) as ex:
        logs = list(ex.map(lambda j: compile_chapter(a.book, data["title"], j[1], j[2], out_root), jobs))
    total = sum(len(lg["sections"]) for lg in logs)
    clean_secs = sum(1 for lg in logs for s in lg["sections"] if s["rounds"] and s["rounds"][-1].get("violations") == 0)
    print(f"DONE {a.book}: {total} sections, {clean_secs} pass all checks; usage {llm.USAGE}", flush=True)


if __name__ == "__main__":
    main()
