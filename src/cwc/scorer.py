"""Section scorer (2026-10-27): one overall score and one score per capability (ontology/capabilities.yaml), from a
single run of the ontology validator in the chapter's context. Used for RL rewards (overall, with fixed or dynamic
weights) and for progress tracking (per capability, independent of the weights).

Per capability, in [0, 1]:
  A1-A5 (checks that can fail)  s = exp(-(errors / attempted cards) / RHO)
        errors = violations of the capability's checks; for A2 also cards that cannot be read, duplicate ids and
        cards swallowed by a neighbour (wrong separators). Attempted cards = every `id:` the model wrote.
        RHO = 0.10: 10 errors per 100 cards -> 0.37, 1 per 100 -> 0.90, 0 -> 1. One extra error in a 28-card section
        costs ~30% of that capability's score (the share-of-valid-cards reward lost only ~1% of the total).
        A1, A3-A5 and A6 are multiplied by the share of attempted cards that could be read (nothing checked, no credit).
  A6 completeness   share of the ontology's recommended content (R1-R9, sh:Info) the cards meet
  A7 coverage       quote coverage of the section text, relative to the teacher median of the book, capped at 1
Overall = sum_k w_k * s_k / sum_k w_k; x TRUNC_CREDIT if cut off/loop; then reward = clip((overall - BASE)/SPAN, 0, 1) so a strong init (~0.8) starts mid-range (BASE=0.6, SPAN=0.4). Per-capability caps stay raw for logging / dynamic weights.
Weights: DEFAULT_W, or a JSON file {"A1-segment-type": w, ...} re-read when it changes (dynamic weighting).

    from cwc import scorer
    r = scorer.score(book, sec, text, truncated=False)   # {"overall", "caps", "errors", "attempted", ...}
    scorer.capability(book, sec, text, "A5-relations")   # one capability alone
"""
from __future__ import annotations

import collections
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path

import yaml

from cwc import compile as comp
from cwc import rewards
from cwc.tasks import common as C

ROOT = Path(__file__).resolve().parents[2]
CAPS = ["A1-segment-type", "A2-schema", "A3-grounding", "A4-fidelity", "A5-relations", "A6-completeness", "A7-coverage"]
ERROR_CAPS = CAPS[:5]
RHO = 0.10
TRUNC_CREDIT = 0.1
# 2026-10-28: map raw overall into RL reward so ~0.8 init is not already near the ceiling
REWARD_BASE = 0.6
REWARD_SPAN = 0.4  # reward = clip((overall - BASE) / SPAN, 0, 1)
DEFAULT_W = {"A1-segment-type": 0.10, "A2-schema": 0.15, "A3-grounding": 0.20, "A4-fidelity": 0.10,
             "A5-relations": 0.20, "A6-completeness": 0.10, "A7-coverage": 0.15}
_OWNER = None
_W = {"path": None, "mtime": None, "w": dict(DEFAULT_W)}


def owner():
    global _OWNER
    if _OWNER is None:
        _OWNER = C.registry()["owner"]
    return _OWNER


def weights(path: str | None = None) -> dict:
    """Fixed weights, or the dynamic weight file (re-read only when its modification time changes)."""
    path = path or os.environ.get("CWC_WEIGHTS")
    if not path:
        return dict(DEFAULT_W)
    m = os.path.getmtime(path)
    if _W["path"] != path or _W["mtime"] != m:
        w = json.loads(Path(path).read_text())
        _W.update(path=path, mtime=m, w={k: float(w.get(k, DEFAULT_W[k])) for k in CAPS})
    return dict(_W["w"])


def _validate(book: str, sec: dict, text: str):
    cdir = rewards_chapter(book, sec)
    order = [t["id"] for t in yaml.safe_load((cdir / "_course.yaml").read_text(encoding="utf-8"))["topics"]]
    k = order.index(sec["id"])
    pieces = comp.parse_cards(text)
    ids = [comp.card_id(p, i) for i, p in enumerate(pieces)]
    tmp = Path(tempfile.mkdtemp(prefix="cwc_sc_"))
    try:
        shutil.copy(cdir / "_course.yaml", tmp / "_course.yaml")
        for f in cdir.glob("*__*.md"):
            if f.name.split("__")[0] in order[:k]:
                shutil.copy(f, tmp / f.name)
        for cid, p in zip(ids, pieces):
            (tmp / f"{sec['id']}__{rewards.fname(cid)}.md").write_text(p + "\n", encoding="utf-8")
        rep = C.validate.run(tmp, ROOT)
        w = C.validate.cards.load(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return pieces, ids, rep, w


def rewards_chapter(book: str, sec: dict) -> Path:
    return C.chapter_dir(book, sec["chapter"])


def score(book: str, sec: dict, text: str, truncated: bool = False, w: dict | None = None) -> dict:
    attempted = max(len(re.findall(r"^id:\s*\S", text, re.M)), len(comp.parse_cards(text)))
    if not attempted:
        z = {k: 0.0 for k in CAPS}
        return {"overall": 0.0, "caps": z, "errors": {k: 0 for k in ERROR_CAPS}, "attempted": 0, "cards": 0,
                "valid": 0, "truncated": truncated}
    pieces, ids, rep, wiki = _validate(book, sec, text)
    names = []
    for cid, p in zip(ids, pieces):
        m = re.search(r"^id:\s*(.+)$", p, re.M)
        raw = str(m.group(1)).strip().strip("'\"") if m else cid
        names.append({cid, raw, f"{sec['id']}__{rewards.fname(cid)}"})
    allnames = set().union(*names) if names else set()
    by = collections.defaultdict(list)
    for i in rep["issues"]:
        if i["severity"] == "Violation" and i["card"].split("/")[0] in allnames:
            by[i["card"].split("/")[0]].append(i["id"])
    err = collections.Counter()
    seen, valid, quotes = set(), 0, []
    own = owner()
    for cid, nm in zip(ids, names):
        rules = [r for n in nm for r in by.get(n, [])]
        if cid not in wiki.cards and not any(r.startswith("C0") for r in rules):
            rules.append("C0-unparsed")
        if cid in seen:
            rules.append("C0-duplicate-id")
        seen.add(cid)
        for r in rules:
            cap = own.get(r)
            if cap in ERROR_CAPS:
                err[cap] += 1
        valid += not rules
        quotes += [s.get("quote", "") for s in ((wiki.cards.get(cid) or {}).get("sources") or []) if isinstance(s, dict)]
    err["A2-schema"] += attempted - len(pieces)  # cards swallowed by a neighbour
    # 2026-10-27 test: an output whose cards cannot be read had nothing to check for A1/A3-A5 and scored ~1 there
    # (base 8B: A1 0.95-0.99). Only the share of attempted cards that could be read can earn those capabilities.
    readable = sum(c in wiki.cards for c in ids) / attempted
    caps = {"A2-schema": math.exp(-(err["A2-schema"] / attempted) / RHO)}
    for k in ("A1-segment-type", "A3-grounding", "A4-fidelity", "A5-relations"):
        caps[k] = readable * math.exp(-(err[k] / attempted) / RHO)
    caps["A6-completeness"] = readable * rewards.completeness(wiki, ids, rep["issues"])
    cov = rewards.quote_coverage(quotes, rewards.section_text(book, sec["id"])) if quotes else 0.0
    ref = rewards.COV_REF.get(book) or 0.0
    caps["A7-coverage"] = min(1.0, cov / ref) if ref else cov
    w = w or weights()
    overall = sum(w[k] * caps[k] for k in CAPS) / sum(w.values())
    if truncated:
        overall *= TRUNC_CREDIT
    raw = overall
    # RL reward: shift+scale so common high raw scores leave headroom (caps stay untransformed)
    overall = max(0.0, min(1.0, (raw - REWARD_BASE) / REWARD_SPAN))
    return {"overall": round(overall, 4), "overall_raw": round(raw, 4),
            "caps": {k: round(v, 4) for k, v in caps.items()},
            "errors": {k: err[k] for k in ERROR_CAPS}, "attempted": attempted, "cards": len(pieces), "valid": valid,
            "coverage_raw": round(cov, 4), "truncated": truncated}


def capability(book: str, sec: dict, text: str, cap: str, truncated: bool = False) -> float:
    """One capability's score alone (the same single validation; A1-A7)."""
    return score(book, sec, text, truncated)["caps"][cap]
