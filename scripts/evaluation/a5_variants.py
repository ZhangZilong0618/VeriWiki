"""A5 follow-up (exploratory, added after the first A5 results; see README change log).

Why: the card "local" check gave the judge only the card's own quotes. Inspection of the clean
cards it flagged showed two causes: (1) the card says more than its short quote (explanations,
synonyms, inferences), so the judge reports "not found in the evidence"; (2) single judge calls
are noisy (about a third of the flags did not repeat on a second call). Some flags are real
errors in the cards (kept for the A1 audit).

Variants on the SAME units (runs/a5/units.jsonl), nothing re-sampled or re-mutated:
  card ctx    card + for each source, the passage around the quote on the cited page
              (+-CTX chars; if the quote is not on that page, the first 2*CTX chars of the page)
  vote3       majority of 3 judge calls (existing answer + 2 seeded repeats), for card local,
              card ctx and note local alike
Output: runs/a5/variants.json, runs/a5/units_variants.jsonl
"""

from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _sd in ("scripts", "scripts/data", "scripts/evaluation", "scripts/compile", "scripts/baselines"):
    sys.path.insert(0, str(ROOT / _sd))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ontology"))
import a5_inject as A  # noqa: E402
from cwc import llm  # noqa: E402

CTX = 400


def norm(t: str) -> str:
    return re.sub(r"\s+", "", t)


def page_raw(book, p):
    f = ROOT / "data/ocr" / book / "pages" / f"p{int(p):04d}.md"
    return f.read_text(encoding="utf-8") if f.exists() else ""


def ctx_evidence(u, text):
    meta, _ = A.split_card(text)
    out = []
    for s in meta.get("sources") or []:
        q, pg = str(s.get("quote") or ""), s.get("page")
        try:
            pages = A.ek_cards.page_list(pg)
        except Exception:  # noqa: BLE001
            pages = []
        raw = "".join(page_raw(u["book"], p) for p in pages[:2])
        n, nq = norm(raw), norm(q)
        i = n.find(nq[:15]) if len(nq) >= 15 else n.find(nq)
        if i >= 0:
            window = n[max(0, i - CTX): i + len(nq) + CTX]
        else:
            window = n[: 2 * CTX]
        out.append(f"（第{pg}页）引文：{q}\n该页原文片段：{window or '（无此页）'}")
    return "\n\n".join(out) or "（无）"


def ask(prompt, seed):
    try:
        out = llm.chat([{"role": "user", "content": prompt}], model=A.JUDGE, max_tokens=12000, seed=seed)
    except (llm.TruncatedError, RuntimeError):
        return None
    m = re.search(r'"error"\s*:\s*([01])', out)
    return int(m.group(1)) if m else None


def vote(xs):
    xs = [x for x in xs if x is not None]
    return None if not xs else int(sum(xs) * 2 > len(xs))


def run(x):
    if x["rep"] == "card":
        ev = ctx_evidence(x, x["mutated"])
        pc = A.LOCAL.format(unit=x["mutated"], evidence=ev)
        x["ctx"] = [ask(pc, s) for s in (11, 12, 13)]
        x["ctx_chars"] = len(x["mutated"]) + len(ev)
    pl = A.LOCAL.format(unit=x["mutated"], evidence=A.evidence(x, x["mutated"]))
    x["local3"] = [x.get("local")] + [ask(pl, s) for s in (21, 22)]
    return x


def table(units):
    res = {}
    for rep in ("card", "note"):
        xs = [x for x in units if x["rep"] == rep]
        checks = {"local(1 call)": lambda x: x.get("local") == 1,
                  "local vote3": lambda x: vote(x["local3"]) == 1}
        if rep == "card":
            checks |= {"ctx(1 call)": lambda x: x["ctx"][0] == 1,
                       "ctx vote3": lambda x: vote(x["ctx"]) == 1,
                       "rule+ctx vote3": lambda x: bool(x.get("rule")) or vote(x["ctx"]) == 1,
                       "rule+local vote3": lambda x: bool(x.get("rule")) or vote(x["local3"]) == 1}
        res[rep] = {}
        for name, f in checks.items():
            row = {c: [sum(f(x) for x in xs if x["class"] == c), sum(x["class"] == c for x in xs)] for c in A.CLASSES}
            hit = sum(v[0] for v in row.values())
            tot = sum(v[1] for v in row.values())
            clean = [x for x in xs if x["class"] == "clean"]
            row["detected_all"] = [hit, tot]
            row["flag_on_unmodified"] = [sum(f(x) for x in clean), len(clean)]
            res[rep][name] = row
        res[rep]["chars_read"] = {"local": round(sum(x["local_chars"] for x in xs) / len(xs))}
        if rep == "card":
            res[rep]["chars_read"]["ctx"] = round(sum(x["ctx_chars"] for x in xs) / len(xs))
        res[rep]["no_answer"] = sum(any(v is None for v in x["local3"] + x.get("ctx", [])) for x in xs)
    return res


def main():
    units = [json.loads(x) for x in (ROOT / "runs/a5/units.jsonl").read_text(encoding="utf-8").splitlines()]
    with ThreadPoolExecutor(8) as ex:
        units = list(ex.map(run, units))
    res = table(units)
    (ROOT / "runs/a5/variants.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(ROOT / "runs/a5/units_variants.jsonl", "w", encoding="utf-8") as f:
        for x in units:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("usage", llm.USAGE)


if __name__ == "__main__":
    main()
