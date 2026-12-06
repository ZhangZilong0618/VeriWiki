"""Card-level evaluation of single-pass outputs (2026-10-26), replacing the all-or-nothing "fully valid section" share.

Why: a section counted as "fully valid" only if every card passed, and the denominator was the cards the PARSER found.
An output whose separators are wrong collapses into one unreadable card and then shows "1 violation"; an output that
writes fewer cards fails less. Here the denominator is the cards the model ATTEMPTED (every `id:` header it wrote,
truncated outputs included), and the headline number joins correctness and amount:

  valid_card_rate      valid cards / attempted cards (a card is valid: read as its own card, unique id, no violation)
  valid_coverage       quote coverage of the section text by VALID cards only, relative to the teacher median of the book
  sections_90          share of sections with >= 90% of attempted cards valid (strict 100% kept as sections_100)
  per_capability       violations per 100 attempted cards, by capability (ontology/capabilities.yaml)

Reads runs/eval_v2/<tag>.raw.json (no regeneration)  ->  runs/eval_v2/<tag>.cards.json
    PYTHONPATH=src python scripts/eval_v2_metrics.py sft_v2 base_v2prompt deepseek_v2
"""
from __future__ import annotations

import collections
import json
import re
import shutil
import statistics
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
for _sd in ("scripts", "scripts/data", "scripts/evaluation", "scripts/compile", "scripts/baselines"):
    sys.path.insert(0, str(ROOT / _sd))
import data_v2_pilot as D  # noqa: E402
import eval_v2 as EV  # noqa: E402
from cwc import compile as comp  # noqa: E402
from cwc import rewards  # noqa: E402
from cwc.tasks import common as C  # noqa: E402

OWNER = C.registry()["owner"]
CAPS = ["A1-segment-type", "A2-schema", "A3-grounding", "A4-fidelity", "A5-relations"]


def jobs():
    out = []
    for split, book, title, s, al in EV.targets():
        for k in range(2 if split == "dev" else 1):
            out.append((split, book, s, k))
    return out


def card_eval(a):
    """Per-card validity of one output, in the chapter's context (same validator as evaluate())."""
    book, sec, text, trunc = a
    attempted_ids = re.findall(r"^id:\s*(\S.*)$", text, re.M)
    pieces = comp.parse_cards(text)
    attempted = max(len(attempted_ids), len(pieces))
    if not pieces:
        return {"attempted": attempted, "valid": 0, "pieces": 0, "truncated": trunc, "cap": {}, "valid_cov": 0.0}
    cdir = D.chapter_dir(book, sec["chapter"])
    order = [t["id"] for t in yaml.safe_load((cdir / "_course.yaml").read_text(encoding="utf-8"))["topics"]]
    k = order.index(sec["id"])
    tmp = Path(tempfile.mkdtemp(prefix="cwc_m2_"))
    try:
        shutil.copy(cdir / "_course.yaml", tmp / "_course.yaml")
        for f in cdir.glob("*__*.md"):
            if f.name.split("__")[0] in order[:k]:
                shutil.copy(f, tmp / f.name)
        ids = [comp.card_id(p, i) for i, p in enumerate(pieces)]
        for cid, p in zip(ids, pieces):
            (tmp / f"{sec['id']}__{rewards.fname(cid)}.md").write_text(p + "\n", encoding="utf-8")
        rep = D.validate.run(tmp, ROOT)
        w = D.validate.cards.load(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    names = []
    for cid, p in zip(ids, pieces):
        m = re.search(r"^id:\s*(.+)$", p, re.M)
        raw = str(m.group(1)).strip().strip("'\"") if m else cid
        names.append({cid, raw, f"{sec['id']}__{rewards.fname(cid)}"})
    allnames = set().union(*names)
    viol = [i for i in rep["issues"] if i["severity"] == "Violation" and i["card"].split("/")[0] in allnames]
    bad_by = collections.defaultdict(list)
    for i in viol:
        bad_by[i["card"].split("/")[0]].append(i["id"])
    cap = collections.Counter()
    seen, valid, quotes = set(), 0, []
    for cid, nm in zip(ids, names):
        rules = [r for n in nm for r in bad_by.get(n, [])]
        if cid not in w.cards and not any(r.startswith("C0") for r in rules):
            rules.append("C0-unparsed")
        if cid in seen:
            rules.append("C0-duplicate-id")
        seen.add(cid)
        for r in rules:
            cap[OWNER.get(r, "other")] += 1
        if not rules:
            valid += 1
            quotes += [s.get("quote", "") for s in (w.cards[cid].get("sources") or []) if isinstance(s, dict)]
    # cards the model wrote but that were swallowed by a neighbour (wrong separators) or cut off: schema failures
    cap["A2-schema"] += attempted - len(pieces)
    cov = rewards.quote_coverage(quotes, rewards.section_text(book, sec["id"])) if quotes else 0.0
    ref = rewards.COV_REF.get(book) or 1.0
    return {"attempted": attempted, "valid": valid, "pieces": len(pieces), "truncated": trunc,
            "cap": dict(cap), "valid_cov": round(min(1.5, cov / ref), 4)}


def summarise(recs):
    out = {}
    for split in ("dev", "test"):
        rs = [r for r in recs if r["split"] == split]
        att = sum(r["attempted"] for r in rs) or 1
        rate = [r["valid"] / r["attempted"] if r["attempted"] else 0.0 for r in rs]
        cap = collections.Counter()
        for r in rs:
            cap.update(r["cap"])
        out[split] = {
            "samples": len(rs), "truncated": sum(r["truncated"] for r in rs),
            "looped_stopped": sum(bool(r.get("looped")) for r in rs),  # included in truncated
            "attempted_per_section": round(att / len(rs), 1),
            "valid_per_section": round(sum(r["valid"] for r in rs) / len(rs), 1),
            "valid_card_rate": round(sum(r["valid"] for r in rs) / att, 3),
            "valid_coverage": round(statistics.mean(r["valid_cov"] for r in rs), 3),
            "section_valid_rate_median": round(statistics.median(rate), 3),
            "sections_90": round(sum(x >= 0.9 for x in rate) / len(rs), 3),
            "sections_100": round(sum(x == 1.0 and not r["truncated"] for x, r in zip(rate, rs)) / len(rs), 3),
            "per_capability_per_100": {c: round(100 * cap.get(c, 0) / att, 1) for c in CAPS},
            "collapsed_cards_per_100": round(100 * sum(r["attempted"] - r["pieces"] for r in rs) / att, 1),
        }
    return out


def main():
    rewards.calibrate_cov(D.REF, D.BOOKS + ["mech_shu"])
    js = jobs()
    res = {}
    for tag in sys.argv[1:]:
        raw = ROOT / "runs/eval_v2" / f"{tag}.raw.json"
        if not raw.exists():
            print("missing", raw)
            continue
        outs = json.loads(raw.read_text(encoding="utf-8"))
        assert len(outs) == len(js), (tag, len(outs), len(js))
        args = [(b, s, "" if str(x[0]).startswith("ERROR") else x[0], bool(x[1])) for (_, b, s, _), x in zip(js, outs)]
        with ProcessPoolExecutor(40) as ex:
            ms = list(ex.map(card_eval, args, chunksize=2))
        recs = [{"split": sp, "book": b, "section": s["id"], "k": k, **m, "looped": bool(x[2]) if len(x) > 2 else None}
                for (sp, b, s, k), m, x in zip(js, ms, outs)]
        summ = summarise(recs)
        (ROOT / "runs/eval_v2" / f"{tag}.cards.json").write_text(json.dumps({"summary": summ, "records": recs},
                                                                             ensure_ascii=False), encoding="utf-8")
        res[tag] = summ
        print(tag, json.dumps(summ, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
