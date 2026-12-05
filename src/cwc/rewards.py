"""Rewards for score-based training (and for evaluating any compiler output).

For one section, a completion (the cards the student wrote) gets
  r_valid : share of its cards with no hard violation (ontology + programmatic checks)
  r_ground: share of its source quotes found in the cited page text
  r_cov   : share of the section text covered by the cards' (found) quotes, divided by the
            teacher's median share and capped at 1 (programmatic coverage, 2026-10-24)
  r_exam  : share of the section quiz a frozen reader answers correctly
            when it may read ONLY these cards (v2 quiz: kept only if the reader fails it
            closed-book and passes it with the source)
  r_link  : links per card / teacher median, capped at 1
  total   = 0 if nothing parseable or the completion ran out of length, else
            0.4*r_valid + 0.2*r_ground + 0.25*r_cov + 0.1*r_exam + 0.05*r_link
  A card repeating an earlier card's label in the same completion counts as invalid.

2026-10-24 changes (before any RL run): coverage term added and exam weight lowered (the exam
is noisy and only ~3.5 items per section); v2 quiz; truncated completions score 0; duplicates.

The chapter's earlier cards (from the reference wiki) are placed next to the
section so that links to them resolve, exactly as at compile time.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ontology"))
import validate  # noqa: E402
from cwc import compile as comp  # noqa: E402
from cwc import reader  # noqa: E402

# Defaults = the evaluation measure used for every compiler so far (eval_compiler.py):
# 0.3 valid + 0.2 ground + 0.5 exam on the original quiz, no duplicate rule.
# rl_mode() switches to the training reward described above (grpo.py calls it).
W_VALID, W_GROUND, W_COV, W_EXAM = 0.3, 0.2, 0.0, 0.5
W_LINK = 0.0
LINK_REF = {}  # book -> teacher median links per card (filled by calibrate_cov)
QUIZ_VERSION = ""
DEDUP = False
GATE_BY_COV = False


def rl_mode():
    # 2026-10-25 (before any RL run): the held-out failures of the imitation-trained compiler are
    # checkable (links to missing cards, wrong page numbers, not stopping), so validity and grounding
    # get most of the weight; coverage and a small links term stop "valid by writing less / no links".
    global W_VALID, W_GROUND, W_COV, W_EXAM, W_LINK, QUIZ_VERSION, DEDUP
    W_VALID, W_GROUND, W_COV, W_EXAM, W_LINK = 0.4, 0.2, 0.25, 0.1, 0.05
    # 2026-10-25 pilot step 1: a single valid card scored 0.6-0.68, above most real outputs (0.27-0.76),
    # so validity/grounding/links are now multiplied by coverage (one card covering 0% -> ~0)
    # 2026-10-25 pilot step 2: all 16 samples ran out of length -> zero signal; looped samples now get 0.3 x the
    # score of their cards before the loop (finished samples still score up to 1)
    global GATE_BY_COV, TRUNC_CREDIT
    QUIZ_VERSION, DEDUP, GATE_BY_COV, TRUNC_CREDIT = "v2", True, True, TRUNC_CREDIT_RL
    # 2026-10-25 (before the formal run): the goal is a compiler that succeeds in ONE pass with no post-processing
    # (no loop cut, no page/link fix, no repair). Partial credit for looped samples lowered 0.3 -> 0.1 now that most
    # samples stop (pilot: 33/40), so stopping is worth clearly more.
    _QUIZ_CACHE.clear()

QUOTE_CAP = 120
COV_REF = {}  # book -> teacher median quote coverage, filled by calibrate_cov(); 0.0 -> use raw share
QUIZ_READER = {"url": "http://127.0.0.1:8102/v1/chat/completions", "model": "qwen3-8b"}

W_COMPLETE = 0.0
REWARD_V = 1
LINK2_REF = {}  # book -> teacher median of weighted resolved links per card (per section)
COMP_REF = {}  # "book/section" -> teacher's completeness on that section: the term is capped at the teacher's level, so
#                it never pays to add relations the textbook does not support (a root concept has no "kind of")
# link weights from the ontology: ek:relatedTo is defined as the weak fallback ("only when no other relation applies",
# ek-core.ttl), every other card relation carries a typed meaning
WEAK_LINKS = {"related_to": 0.5}


def _r_shapes() -> dict[str, set[str]]:
    """Recommended-content shapes (sh:Info, names R*) of the ontology -> the card types they apply to."""
    from rdflib.namespace import SH
    out = {}
    for shp, name in validate.SHAPE_NAMES.items():
        if str(name).startswith("R") and (shp, SH.severity, SH.Info) in validate.SHAPES:
            out[str(name)] = {str(t).rsplit("#", 1)[-1] for t in validate.SHAPES.objects(shp, SH.targetClass)}
    return out


R_SHAPES = _r_shapes()


def rl_mode2():
    # 2026-10-25, after 30 steps of the formal run (compared with the teacher on the same 22 sections, steps 10-19):
    # 34% of the student's cards invalid vs 3% (quotes not found on the cited page 14 per 100 cards vs 1; links to
    # missing cards 9 vs 1; wrong relation types 9 vs 0.4); half the teacher's links (0.94 vs 1.69 per card), almost
    # none beyond prerequisites/about; worked examples without the concept they exemplify, procedures without their
    # principle; quotes slowly getting longer (65 -> 76 chars vs 52). Every new term is read off the ontology:
    #   r_link     = links that resolve, on cards without a relation-type (C6) violation, related_to counted 0.5
    #                (the ontology's weak fallback) / teacher median, capped at 1
    #   r_complete = share of the ontology's recommended-content shapes (ek-shapes.ttl R1-R9, sh:Info) the card meets
    #   grounding up, coverage counted only up to the teacher's 90th-percentile quote length
    global W_VALID, W_GROUND, W_COV, W_EXAM, W_LINK, W_COMPLETE, REWARD_V
    rl_mode()
    W_VALID, W_GROUND, W_LINK, W_COMPLETE, W_COV, W_EXAM = 0.28, 0.22, 0.12, 0.08, 0.20, 0.10
    REWARD_V = 2


def weighted_links(w, ids, skip=()) -> float:
    n = 0.0
    for c in ids:
        m = w.cards.get(c)
        if not m or c in skip:
            continue
        for k, v in m.items():
            if k in validate.cards.LINKS and v:
                n += sum(1 for t in (v if isinstance(v, list) else [v]) if str(t) in w.cards) * WEAK_LINKS.get(k, 1.0)
    return n / max(1, len(ids))


def completeness(w, ids, issues) -> float:
    """Mean over cards of the share of applicable R shapes met (unparsed cards count 0)."""
    failed = {}
    for i in issues:
        if i["id"] in R_SHAPES:
            failed.setdefault(i["card"].split("/")[0], set()).add(i["id"])
    sc = []
    for c in ids:
        m = w.cards.get(c)
        if not m:
            sc.append(0.0)
            continue
        t = str(m.get("type"))
        types = {t, "KnowledgeUnit", *validate.cards.SUPER.get(t, [])}
        app = [r for r, tg in R_SHAPES.items() if tg & types]
        if app:
            sc.append(1 - len(failed.get(c, set()) & set(app)) / len(app))
    return sum(sc) / len(sc) if sc else 0.0


def _comp_chapter(bd):
    import collections
    b, d = bd
    rep = validate.run(Path(d), ROOT)
    w = validate.cards.load(Path(d))
    secs = collections.defaultdict(list)
    for f in Path(d).glob("*__*.md"):
        sid, cid = f.stem.split("__", 1)
        if cid in w.cards:
            secs[sid].append(cid)
    return {f"{b}/{sid}": completeness(w, ids, rep["issues"]) for sid, ids in secs.items()}


def calibrate_v2(teacher: str, books: list[str]) -> None:
    """LINK2_REF and QUOTE_CAP from the teacher's wiki of the training books."""
    import collections
    import statistics
    global QUOTE_CAP
    qlen = []
    for b in books:
        per = []
        for cdir in sorted(p for p in (ROOT / "runs" / teacher / b).iterdir() if (p / "_course.yaml").exists()):
            w = validate.cards.load(cdir)
            secs = collections.defaultdict(list)
            for f in cdir.glob("*__*.md"):
                sid, cid = f.stem.split("__", 1)
                if cid in w.cards:
                    secs[sid].append(cid)
            for sid, ids in secs.items():
                per.append(weighted_links(w, ids))
                qlen += [len(_norm(str(s.get("quote", "")))) for c in ids for s in (w.cards[c].get("sources") or [])
                         if isinstance(s, dict)]
        LINK2_REF[b] = statistics.median(per)
    cache = ROOT / "runs" / "grpo" / "_comp_ref_v32.json"  # delete when the R shapes change
    if not cache.exists():
        from concurrent.futures import ProcessPoolExecutor
        dirs = [(b, str(p)) for b in books for p in sorted((ROOT / "runs" / teacher / b).iterdir()) if (p / "_course.yaml").exists()]
        with ProcessPoolExecutor(len(dirs)) as ex:
            ref = {k: v for d in ex.map(_comp_chapter, dirs) for k, v in d.items()}
        cache.write_text(json.dumps(ref, ensure_ascii=False, indent=0), encoding="utf-8")
    COMP_REF.update(json.loads(cache.read_text(encoding="utf-8")))
    qlen.sort()
    QUOTE_CAP = qlen[int(0.9 * len(qlen))]
    print("v2 reward: weighted links per card (teacher median):", LINK2_REF, "quote cap:", QUOTE_CAP,
          "recommended-content shapes:", R_SHAPES, "teacher completeness (median over sections):",
          statistics.median(COMP_REF.values()), flush=True)


def _quiz(book: str) -> dict[str, list[dict]]:
    out = {}
    f = ROOT / "data" / "quiz" / (f"{book}.{QUIZ_VERSION}.jsonl" if QUIZ_VERSION else f"{book}.jsonl")
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            it = json.loads(line)
            out.setdefault(it["section"], []).append(it)
    return out


_QUIZ_CACHE: dict[str, dict] = {}


def quiz_for(book: str, section: str) -> list[dict]:
    if book not in _QUIZ_CACHE:
        _QUIZ_CACHE[book] = _quiz(book)
    return _QUIZ_CACHE[book].get(section, [])


def exam_score(card_texts: list[str], quiz: list[dict]) -> float:
    if not quiz:
        return 0.0
    if not card_texts:
        return 0.0
    ctx = "\n\n---\n".join(card_texts)[:12000]
    ok = 0
    for it in quiz:
        msgs = [{"role": "system", "content": "你只能依据给出的讲义卡片作答；讲义没有涉及时，选你认为最可能的选项。"},
                {"role": "user", "content": f"# 讲义卡片\n{ctx}\n\n# 题目\n{it['q']}\n" + "\n".join(it["options"]) + "\n只输出选项字母。"}]
        r = requests.post(QUIZ_READER["url"], json={"model": QUIZ_READER["model"], "messages": msgs, "temperature": 0,
                                                    "max_tokens": 8, "chat_template_kwargs": {"enable_thinking": False}},
                          timeout=600)
        r.raise_for_status()
        ans = reader.letters(r.json()["choices"][0]["message"]["content"] or "")
        ok += ans == it["answer"]
    return ok / len(quiz)


TRUNC_CREDIT = 0.0
TRUNC_CREDIT_RL = 0.1


def loop_prefix(pieces: list[str]) -> list[str]:
    """Cards before the first one that repeats an earlier card: same id, same label, or the same text apart
    from numbers (loops typically copy a card and change a counter: steel2, steel3, ...)."""
    seen = set()
    for k, p in enumerate(pieces):
        cid = re.search(r"^id:\s*(\S+)", p, re.M)
        lab = re.search(r"^label:\s*(.+)$", p, re.M)
        body = re.sub(r"\d+", "", _norm(re.sub(r"^(id|label):.*$", "", p, flags=re.M)))[:300]
        keys = {("id", cid.group(1)) if cid else None, ("label", _norm(lab.group(1)).lower()) if lab else None, ("body", body)}
        keys.discard(None)
        if keys & seen:
            return pieces[:k]
        seen |= keys
    return pieces


_SEC_CACHE: dict[str, dict] = {}


def section_text(book: str, section_id: str) -> str:
    if book not in _SEC_CACHE:
        d = json.loads((ROOT / "data" / "sections" / f"{book}.json").read_text(encoding="utf-8"))
        _SEC_CACHE[book] = {x["id"]: comp.clean(x["text"]) for x in d["sections"]}
    return _SEC_CACHE[book][section_id]


def _norm(t: str) -> str:
    return re.sub(r"\s+", "", t)


def quote_coverage(quotes: list[str], source: str) -> float:
    """Share of the (whitespace-free) section text inside at least one quote found verbatim."""
    n = _norm(source)
    if not n:
        return 0.0
    hit = bytearray(len(n))
    for q in quotes:
        q = _norm(str(q))[:QUOTE_CAP]  # long quotes do not buy coverage beyond QUOTE_CAP characters
        if len(q) < 4:
            continue
        i = n.find(q)
        while i >= 0:
            hit[i:i + len(q)] = b"\x01" * len(q)
            i = n.find(q, i + 1)
    return sum(hit) / len(n)


def teacher_coverage(teacher: str, book: str) -> dict[str, float]:
    """Quote coverage of every section of the reference wiki (runs/<teacher>/<book>)."""
    out = {}
    for cdir in sorted(p for p in (ROOT / "runs" / teacher / book).iterdir() if (p / "_course.yaml").exists()):
        w = validate.cards.load(cdir)
        by_sec: dict[str, list[str]] = {}
        for f in cdir.glob("*__*.md"):
            sid, cid = f.stem.split("__", 1)
            by_sec.setdefault(sid, []).extend(s.get("quote", "") for s in (w.cards.get(cid, {}).get("sources") or [])
                                              if isinstance(s, dict))
        for sid, qs in by_sec.items():
            out[sid] = quote_coverage(qs, section_text(book, sid))
    return out


def n_links(meta: dict) -> int:
    return sum(len(v) if isinstance(v, list) else 1 for k, v in meta.items() if k in validate.cards.LINKS and v)


def teacher_links(teacher: str, book: str) -> list[float]:
    """Links per card, per section, in the reference wiki."""
    per = {}
    for cdir in sorted(p for p in (ROOT / "runs" / teacher / book).iterdir() if (p / "_course.yaml").exists()):
        w = validate.cards.load(cdir)
        for f in cdir.glob("*__*.md"):
            sid, cid = f.stem.split("__", 1)
            if cid in w.cards:
                per.setdefault(sid, []).append(n_links(w.cards[cid]))
    return [sum(v) / len(v) for v in per.values() if v]


def calibrate_cov(teacher: str, books: list[str]) -> dict[str, float]:
    import statistics
    for b in books:
        COV_REF[b] = statistics.median(teacher_coverage(teacher, b).values())
        LINK_REF[b] = statistics.median(teacher_links(teacher, b))
    print("coverage reference (teacher median):", COV_REF, "links per card:", LINK_REF, flush=True)
    return COV_REF


def fname(cid: str) -> str:
    """File-name part for a card id (2026-10-26: a looping model wrote a 300-character id -> OSError, name too long)."""
    import hashlib
    return cid if len(cid) <= 100 else cid[:80] + "-" + hashlib.sha1(cid.encode()).hexdigest()[:10]


def score(book: str, chapter_dir: Path, section_id: str, completion: str, with_exam: bool = True,
          truncated: bool = False) -> dict:
    """chapter_dir: reference wiki chapter (for _course.yaml and earlier cards)."""
    pieces = comp.parse_cards(completion)
    zero = {"total": 0.0, "cards": len(pieces), "r_valid": 0.0, "r_ground": 0.0, "r_cov": 0.0, "r_exam": 0.0,
            "truncated": truncated}
    scale = 1.0
    if truncated:
        # TRUNC_CREDIT > 0: a completion that ran out of length is scored on its cards before the first
        # repeated card (the loop) and scaled down, so groups in which every sample loops still carry a signal
        if not TRUNC_CREDIT:
            return zero
        pieces = loop_prefix(pieces)[:-1]  # the last card before the cut-off may be incomplete
        scale = TRUNC_CREDIT
    if not pieces:
        return zero
    tmp = Path(tempfile.mkdtemp(prefix="cwc_r_"))
    try:
        shutil.copy(chapter_dir / "_course.yaml", tmp / "_course.yaml")
        order = [t["id"] for t in yaml.safe_load((chapter_dir / "_course.yaml").read_text(encoding="utf-8"))["topics"]]
        k = order.index(section_id) if section_id in order else 0
        for f in chapter_dir.glob("*__*.md"):  # earlier sections' reference cards
            if f.name.split("__")[0] in order[:k]:
                shutil.copy(f, tmp / f.name)
        ids = []
        for i, piece in enumerate(pieces):
            cid = comp.card_id(piece, i)
            ids.append(cid)
            (tmp / f"{section_id}__{fname(cid)}.md").write_text(piece + "\n", encoding="utf-8")
        rep = validate.run(tmp, ROOT)
        # 2026-10-26: also the ids as written (an id with capitals, e.g. fact-BC-groups, is reported under that id
        # and its violations, C2-id included, used to be missed)
        raw = {str(m.group(1)).strip().strip("'\"") for p in pieces if (m := re.search(r"^id:\s*(.+)$", p, re.M))}
        mine = [i for i in rep["issues"] if i["severity"] == "Violation" and i["card"].split("/")[0] in set(ids) | raw]
        bad = {comp.card_id(f"id: {i['card'].split('/')[0]}", 0) for i in mine}
        w_ = validate.cards.load(tmp)
        bad |= {c for c in ids if c not in w_.cards}  # 2026-10-26: unreadable cards (C0-parse, reported by file stem) were counted valid
        seen = set()
        w0 = validate.cards.load(tmp)
        for c in ids if DEDUP else []:  # a repeated label inside this completion = a copied card
            lab = _norm(str(w0.cards.get(c, {}).get("label", ""))).lower()
            if lab and lab in seen:
                bad.add(c)
            seen.add(lab)
        ground_bad = {i["card"].split("/")[0] for i in mine if i["id"] == "P1-grounding"}
        w = validate.cards.load(tmp)
        n_src = sum(len(w.cards.get(c, {}).get("sources") or []) for c in ids)
        r_valid = 1 - len(bad & set(ids)) / len(ids)
        r_ground = 1 - min(1.0, sum(1 for i in mine if i["id"] == "P1-grounding") / max(1, n_src))
        texts = [reader.card_text(w.cards[c], w.bodies.get(c, "")) for c in ids if c in w.cards]
        quotes = [s.get("quote", "") for c in ids for s in (w.cards.get(c, {}).get("sources") or []) if isinstance(s, dict)]
        cov = quote_coverage(quotes, section_text(book, section_id))
        ref = COV_REF.get(book, 0.0)
        r_cov = min(1.0, cov / ref) if ref else cov
        lpc = sum(n_links(w.cards[c]) for c in ids if c in w.cards) / len(ids)
        lref = LINK_REF.get(book, 0.0)
        r_link = min(1.0, lpc / lref) if lref else 0.0
        r_exam = exam_score(texts, quiz_for(book, section_id)) if with_exam else 0.0
        r_comp = comp_raw = 0.0
        if REWARD_V == 2:
            c6 = {i["card"].split("/")[0] for i in mine if i["id"].startswith("C6")}
            lpc = weighted_links(w, ids, skip=c6)
            r_link = min(1.0, lpc / LINK2_REF[book]) if LINK2_REF.get(book) else 0.0
            comp_raw = completeness(w, ids, rep["issues"])
            cref = COMP_REF.get(f"{book}/{section_id}", 0.0)
            r_comp = min(1.0, comp_raw / cref) if cref else comp_raw
        if GATE_BY_COV:  # quality terms only count in proportion to how much of the section is covered
            total = r_cov * (W_VALID * r_valid + W_GROUND * r_ground + W_LINK * r_link + W_COMPLETE * r_comp) \
                + W_COV * r_cov + W_EXAM * r_exam
        else:
            total = W_VALID * r_valid + W_GROUND * r_ground + W_COV * r_cov + W_EXAM * r_exam + W_LINK * r_link
        total *= scale
        return {"total": round(total, 4), "cards": len(ids), "r_valid": round(r_valid, 4), "r_ground": round(r_ground, 4),
                "r_cov": round(r_cov, 4), "cov_raw": round(cov, 4), "r_link": round(r_link, 4), "links_per_card": round(lpc, 2), "r_complete": round(r_comp, 4), "complete_raw": round(comp_raw, 4), "r_exam": round(r_exam, 4),
                "violations": len(mine), "ground_bad_cards": len(ground_bad), "truncated": truncated}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
