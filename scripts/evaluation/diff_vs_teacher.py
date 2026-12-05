"""Where do the RL policy's cards differ from the teacher's (DeepSeek) on the same sections?
Per card features (type, fields present, links by field, sources, body length, violations by rule), RL completions
(non-truncated, steps in [lo, hi)) vs the teacher's cards of the same sections, validated the same way as the reward.
    python scripts/diff_vs_teacher.py <grpo run dir> [lo] [hi]  -> <run dir>/diff_vs_teacher_<lo>_<hi>.json
"""
import collections
import json
import shutil
import statistics as st
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cwc import rewards  # noqa: E402

comp, validate = rewards.comp, rewards.validate


def chapter_of(book, sec):
    return next(f.parent for f in (ROOT / "runs" / "teacher" / book).glob(f"*/{sec}__*.md"))


def feats(cdir, sec, ids=None):
    """Validate cdir; return per-card feature dicts for cards of section sec (or the given ids)."""
    rep = validate.run(cdir, ROOT)
    viol = collections.defaultdict(list)
    for i in rep["issues"]:
        if i["severity"] == "Violation":
            viol[i["card"].split("/")[0]].append(i["id"])
    w = validate.cards.load(cdir)
    if ids is None:
        ids = [f.stem.split("__", 1)[1] for f in sorted(cdir.glob(f"{sec}__*.md"))]
    out = []
    for c in ids:
        m = w.cards.get(c)
        if m is None:
            out.append({"parsed": False})
            continue
        srcs = [s for s in (m.get("sources") or []) if isinstance(s, dict)]
        out.append({"parsed": True, "type": m.get("type"), "keys": sorted(k for k, v in m.items() if v not in (None, "", [], {})),
                    "links": {k: (len(v) if isinstance(v, list) else 1) for k, v in m.items() if k in validate.cards.LINKS and v},
                    "n_src": len(srcs), "quote_len": sum(len(str(s.get("quote", ""))) for s in srcs),
                    "body_len": len(w.bodies.get(c, "") or ""), "def_len": len(str(m.get("definition", "") or "")),
                    "n_alias": len(m.get("aliases") or []), "viol": viol.get(c, [])})
    return out


def context(book, sec):
    """Temp chapter dir holding _course.yaml and the teacher's cards of earlier sections (what the reward sees)."""
    ch = chapter_of(book, sec)
    tmp = Path(tempfile.mkdtemp(prefix="cwc_d_"))
    shutil.copy(ch / "_course.yaml", tmp / "_course.yaml")
    order = [t["id"] for t in rewards.yaml.safe_load((ch / "_course.yaml").read_text(encoding="utf-8"))["topics"]]
    k = order.index(sec) if sec in order else 0
    for f in ch.glob("*__*.md"):
        if f.name.split("__")[0] in order[:k]:
            shutil.copy(f, tmp / f.name)
    return ch, tmp


def one_rl(r):
    book, sec = r["book"], r["section"]
    _, tmp = context(book, sec)
    try:
        ids = []
        for i, piece in enumerate(comp.parse_cards(r["text"])):
            cid = comp.card_id(piece, i)
            ids.append(cid)
            (tmp / f"{sec}__{cid}.md").write_text(piece + "\n", encoding="utf-8")
        return (book, sec), feats(tmp, sec, ids)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def one_teacher(bs):
    """The teacher's own cards of the section, validated in the same context as the RL completions."""
    book, sec = bs
    ch, tmp = context(book, sec)
    try:
        for f in ch.glob(f"{sec}__*.md"):
            shutil.copy(f, tmp / f.name)
        return bs, feats(tmp, sec)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def summarize(groups):
    """groups: list of per-completion card lists -> per-completion means, then mean over completions."""
    cards = [c for g in groups for c in g if c.get("parsed")]
    n = len(cards)
    S = {"completions": len(groups), "cards": n, "cards_per_section": st.mean(len(g) for g in groups),
         "unparsed_frac": sum(1 for g in groups for c in g if not c.get("parsed")) / max(1, sum(len(g) for g in groups))}
    S["type_frac"] = {t: v / n for t, v in collections.Counter(c["type"] for c in cards).most_common()}
    for k in ("n_src", "quote_len", "body_len", "def_len", "n_alias"):
        S[k] = st.mean(c[k] for c in cards)
    S["links_per_card"] = st.mean(sum(c["links"].values()) for c in cards)
    S["link_field_per_card"] = {f: v / n for f, v in collections.Counter(f for c in cards for f, x in c["links"].items() for _ in range(x)).most_common()}
    S["invalid_frac"] = sum(1 for c in cards if c["viol"]) / n
    S["viol_rule_per_card"] = {r: v / n for r, v in collections.Counter(x for c in cards for x in set(c["viol"])).most_common()}
    by_type = collections.defaultdict(list)
    for c in cards:
        by_type[c["type"]].append(c)
    S["key_presence_by_type"] = {t: {k: v / len(cs) for k, v in collections.Counter(x for c in cs for x in c["keys"]).items()} | {"_n": len(cs)}
                                 for t, cs in by_type.items()}
    S["body_len_by_type"] = {t: st.mean(c["body_len"] for c in cs) for t, cs in by_type.items()}
    return S


if __name__ == "__main__":
    run = Path(sys.argv[1])
    lo = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    hi = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
    rows = [r for r in map(json.loads, open(run / "rewards.jsonl", encoding="utf-8")) if lo <= r["step"] < hi and not r["truncated"]]
    with ProcessPoolExecutor(16) as ex:
        rl = list(ex.map(one_rl, rows))
        secs = sorted({bs for bs, _ in rl})
        te = dict(ex.map(one_teacher, secs))
    # weight the teacher by how often each section appears among RL completions, so section mix is identical
    out = {"steps": [lo, hi], "sections": len(secs), "rl": summarize([g for _, g in rl]),
           "teacher": summarize([te[bs] for bs, _ in rl])}
    p = run / f"diff_vs_teacher_{lo}_{min(hi, 9999)}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(p)
