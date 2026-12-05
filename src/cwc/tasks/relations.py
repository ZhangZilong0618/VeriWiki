"""A5 relations task (2026-10-26): give the section, the earlier cards of the chapter (index) and all cards of this
section with their relation fields removed; the model writes the relations of every card.

Output format (YAML mapping card id -> relation field -> target ids):
    fine-grain-strengthening:
      kind_of: [strengthening-mechanism]
      prerequisites: [grain-size, yield-strength]
Scoring (every rule from the ontology):
  * the predicted relations are put back into the cards and the whole section is checked by the validator in the
    chapter's context; a relation is INVALID if its card gets a relation violation it did not have without
    relations (C6 type rules, C7 cycles/direction, C9 missing target), or its field/target is unknown
  * reference = the teacher's relations, minus those both judges called wrong (data_v2_clean)
  * hit = predicted (card, field, target) in the reference; related_to counts 0.5 (the ontology's weak fallback);
    same (card, target) with another field counts 0.3 (kind_of vs part_of are often both defensible)
  * valid relations that are not in the reference: neither reward nor penalty ("neutral zone"), but at most
    2 x the reference count are accepted, beyond that each counts as invalid (no padding)
  reward = clip(weighted recall - invalid share, 0, 1)
  strict_f1 (for the paper's comparison E3): F1 against the reference, every non-reference relation a false positive
"""
from __future__ import annotations

import re

import yaml

from cwc.tasks import common as C

FIELDS = C.LINKS
WEAK = {"related_to": 0.5}
REL_RULES = None  # filled from the capability registry (A5 checks)

SYSTEM = """你是课程知识编译器的关系模块。给定教材一节的原文、本章前面各节的已有卡片，以及本节已经写好的全部卡片（关系字段已去掉），
请为本节每张卡片写出它与其他卡片的关系。关系的含义和能连哪些卡片，按本体规定：
{rules}
目标只能是本节卡片或“已有卡片”清单中的 id；能用具体关系就不要用 related_to。原文没有依据的关系不要写。
只输出 YAML：卡片 id → 关系字段 → 目标 id 列表；没有关系的卡片可以不写。不要输出其他内容。"""


def system_prompt() -> str:
    from cwc import prompt_v2 as P
    from cwc import compile as comp
    rel = comp.SYSTEM.split("# 关系字段")[1].split("# 各类型")[0].strip()
    allowed = P.RULES_EXTRA.split("# 关系能连哪些卡片")[1].split("# 数值")[0]
    return SYSTEM.format(rules=rel + "\n" + allowed.strip())


def rel_checks() -> set[str]:
    reg = C.registry()["capabilities"]
    return set(reg["A5-relations"]["checks"])


def strip(pieces: list[str]):
    """Cards without relation fields + the reference relations {(card, field, target)}."""
    out, ref = {}, set()
    for p in pieces:
        meta = C.meta_of(p)
        cid = str(meta.get("id", ""))
        if not cid:
            continue
        lines, body = C.split_card(p)
        kept, _ = C.drop_fields(lines, FIELDS)
        out[cid] = C.join_card(kept, body)
        for f in FIELDS:
            for t in C.as_list(meta.get(f)):
                ref.add((cid, f, str(t)))
    return out, ref


def make(book: str, title: str, sec: dict, pieces: list[str], index_text: str, removed: set | None = None) -> dict:
    from cwc import compile as comp
    from cwc import prompt_v2 as P
    cards, ref = strip(pieces)
    ref -= set(removed or ())
    text = P.dense_pages(comp.clean(sec["text"]), sec["pages"][0])
    user = (f"资料 doc={book}（{title}）。本节：{sec['chapter']} / {' / '.join(sec['headings'])}\n\n"
            f"# 已有卡片（本章前面各节中与本节相关的部分）\n{index_text}\n\n# 原文\n{text}\n\n"
            f"# 本节卡片（关系字段已去掉）\n" + "\n=====\n".join(cards.values()))
    out = yaml.safe_dump({c: {f: [t for (c2, f2, t) in sorted(ref) if c2 == c and f2 == f]
                              for f in FIELDS if any(c2 == c and f2 == f for (c2, f2, _) in ref)}
                          for c in cards if any(c2 == c for (c2, _, _) in ref)}, allow_unicode=True, sort_keys=False).strip()
    return {"task": "A5-relations", "book": book, "section": sec["id"], "system": system_prompt(), "user": user,
            "reference": out, "ref": sorted(ref), "cards": cards}


def parse(output: str) -> set[tuple[str, str, str]]:
    txt = re.sub(r"^```\w*\n|```\s*$", "", output.strip(), flags=re.M)
    try:
        d = yaml.safe_load(txt)
    except yaml.YAMLError:
        return set()
    rels = set()
    if isinstance(d, dict):
        for c, fs in d.items():
            if isinstance(fs, dict):
                for f, ts in fs.items():
                    for t in C.as_list(ts):
                        rels.add((str(c), str(f), str(t)))
    return rels


def _insert(card_text: str, rels: list[tuple[str, str]]) -> str:
    lines, body = C.split_card(card_text)
    by = {}
    for f, t in rels:
        by.setdefault(f, []).append(t)
    for f, ts in by.items():
        lines += [f"{f}:"] + [f"- {t}" for t in ts]
    return C.join_card(lines, body)


KEEP = {"id", "type", "label", "topic", *FIELDS}


def slim(text: str) -> str:
    """Only what the relation checks read (id, type, topic, relation fields). 2026-10-26: the full cards made one
    score take ~2.5 min (SHACL + page matching over the whole chapter), the bottleneck of RL; the reward is unchanged
    (checked on the first 160 RL samples)."""
    try:
        lines, _ = C.split_card(text)
    except ValueError:
        return text
    drop = [k for k in C.meta_of(text) if k not in KEEP]
    kept, _ = C.drop_fields(lines, drop)
    return C.join_card(kept, "")


def _validate(inst, sec, texts):
    tmp = C.context_dir(inst["book"], sec, {c: slim(t) for c, t in texts.items()})
    for f in tmp.glob("*__*.md"):  # the chapter's earlier cards too
        f.write_text(slim(f.read_text(encoding="utf-8")) + "\n", encoding="utf-8")
    try:
        return C.validate.run(tmp, C.ROOT)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def _invalid(inst, sec, rest: set) -> tuple[set, list[dict]]:
    """Relations the ontology rejects. One run with a probe copy of the card per relation (the copy carries only that
    relation, so a type violation is attributed to it exactly), one run with all relations (cycles, C7)."""
    checks = rel_checks()
    texts = {c: t for c, t in inst["cards"].items()}
    probes = {}
    for k, r in enumerate(sorted(rest)):
        pid = f"{r[0]}--probe{k}"
        probes[pid] = r
        texts[pid] = re.sub(r"(?m)^id:.*$", f"id: {pid}", _insert(inst["cards"][r[0]], [(r[1], r[2])]), count=1)
    rep = _validate(inst, sec, texts)
    viol = [i for i in rep["issues"] if i["severity"] == "Violation" and i["id"] in checks]
    bad = {probes[i["card"].split("/")[0]] for i in viol if i["card"].split("/")[0] in probes}
    issues = [i for i in viol if i["card"].split("/")[0] in probes]
    full = {c: _insert(t, [(f, x) for (c2, f, x) in rest if c2 == c]) for c, t in inst["cards"].items()}
    rep2 = _validate(inst, sec, full)
    cyc = {i["card"].split("/")[0] for i in rep2["issues"] if i["id"].startswith("C7") and i["severity"] == "Violation"}
    ref = {tuple(r) for r in inst["ref"]}
    bad |= {r for r in rest if r[0] in cyc and r[1] == "prerequisites" and r not in ref}
    issues += [i for i in rep2["issues"] if i["id"].startswith("C7") and i["severity"] == "Violation"]
    return bad, issues


def score(inst: dict, output: str, sec: dict, known_ids: set[str]) -> dict:
    pred = parse(output)
    ref = {tuple(r) for r in inst["ref"]}
    if not pred:
        return {"reward": 0.0, "predicted": 0, "reference": len(ref), "hits": 0, "invalid": 0, "neutral": 0,
                "recall_w": 0.0, "strict_f1": 0.0}
    own = set(inst["cards"])
    bad = {r for r in pred if r[0] not in own or r[1] not in FIELDS or (r[2] not in own and r[2] not in known_ids)}
    bad2, issues = _invalid(inst, sec, pred - bad)
    bad |= bad2
    ok = pred - bad
    w = lambda r: WEAK.get(r[1], 1.0)  # noqa: E731
    hits = ok & ref
    pairs_ref = {(c, t): f for (c, f, t) in ref}
    near = {r for r in ok - ref if (r[0], r[2]) in pairs_ref}
    neutral = ok - ref - near
    over = max(0, len(neutral) - 2 * max(1, len(ref)))
    wref = sum(w(r) for r in ref) or 1.0
    recall_w = (sum(w(r) for r in hits) + 0.3 * sum(w(r) for r in near)) / wref
    invalid_share = (len(bad) + over) / len(pred)
    tp = len(hits)
    prec = tp / len(pred)
    rec = tp / max(1, len(ref))
    return {"reward": round(max(0.0, min(1.0, recall_w - invalid_share)), 4), "predicted": len(pred), "reference": len(ref),
            "hits": tp, "near": len(near), "neutral": len(neutral), "invalid": len(bad) + over,
            "recall_w": round(recall_w, 4), "invalid_share": round(invalid_share, 4),
            "strict_f1": round(2 * prec * rec / (prec + rec), 4) if tp else 0.0,
            "invalid_rules": sorted({i["id"] for i in issues})}
