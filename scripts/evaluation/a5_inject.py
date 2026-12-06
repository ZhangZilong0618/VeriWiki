"""A5 error detectability (plan v1): inject known errors into ontology cards and into free-form
notes, then measure how many each check finds, per error class, plus false alarms on untouched
units and the tokens each check reads.

Units: cards of the DeepSeek-teacher wiki and "## " blocks of the notes, sampled from the same
sections (all three books), seed fixed. Each sampled unit is either left clean or gets exactly
one mutation:
  number     a number in the content is changed (x2, or one digit changed)
  direction  a direction word is flipped (增大↔减小, 提高↔降低, 正比↔反比, 大于↔小于 ...)
  unit       a unit is swapped for another of the same kind (MPa↔GPa, nm↔μm, K↔℃ ...)
  citation   the cited page is moved (card: sources[].page; notes: "（第N页）")
  distortion one claim is rewritten by kimi-k3 into a plausible statement the source does not support
Content only: card source quotes are never mutated (except the page number in "citation").

Checks
  rule        (cards) the ontology checker (SHACL + P1-P6) on the chapter with the mutated card
  local       kimi-k3 sees the unit + its own evidence: card -> its quotes; notes -> the text of
              the pages it cites, or the whole section when it cites none
  blind       kimi-k3 sees only the unit ("does it contain an error?")
  rule+local  flagged by either

    ${PYTHON:-python} scripts/a5_inject.py --n 300
Output: runs/a5/{units.jsonl, results.json}
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ontology"))
import cards as ek_cards  # noqa: E402
import validate  # noqa: E402
from cwc import compile as comp  # noqa: E402
from cwc import llm  # noqa: E402

JUDGE = "kimi-k3"
SEED = 20261024
CLASSES = ["number", "direction", "unit", "citation", "distortion"]
DIRECTION = [("增大", "减小"), ("提高", "降低"), ("升高", "降低"), ("增加", "减少"), ("越大", "越小"), ("正比", "反比"),
             ("大于", "小于"), ("上升", "下降"), ("增强", "减弱"), ("变大", "变小")]
UNITS = [("MPa", "GPa"), ("GPa", "MPa"), ("nm", "μm"), ("μm", "mm"), ("mm", "cm"), ("kJ", "J"), ("eV", "meV"),
         ("K", "℃"), ("℃", "K"), ("Ω·m", "Ω·cm"), ("W/(m·K)", "W/(cm·K)"), ("J/(mol·K)", "J/(kg·K)")]
NUM = re.compile(r"(?<![A-Za-z_\\{])(\d+(?:\.\d+)?)(?![A-Za-z_}])")
CONTENT_FIELDS = ("definition", "statement", "latex", "correct_understanding", "why_plausible", "problem", "answer",
                  "steps", "values", "conditions", "assumptions", "effects", "variables", "unit")

# ------------------------------------------------------------------ sampling
def load_units(rng):
    cards, notes = [], []
    for book in ("mech_shu", "phys_tian", "mse_hu"):
        secs = json.loads((ROOT / "data/sections" / f"{book}.json").read_text(encoding="utf-8"))["sections"]
        for s in secs:
            cdir = ROOT / "runs/teacher" / book / re.sub(r"[\\/\s]+", "_", s["chapter"])
            for f in sorted(cdir.glob(f"{s['id']}__*.md")):
                text = f.read_text(encoding="utf-8")
                try:  # cards whose YAML does not even parse are already invalid; not used as carriers
                    meta, _ = split_card(text)
                    if not isinstance(meta, dict):
                        continue
                except Exception:  # noqa: BLE001
                    continue
                cards.append({"rep": "card", "book": book, "section": s["id"], "chdir": str(cdir), "file": f.name,
                              "text": text})
            nf = ROOT / "runs/notes" / book / re.sub(r"[\\/\s]+", "_", s["chapter"]) / f"{s['id']}.md"
            if nf.exists():
                blocks, cur = [], []
                for ln in nf.read_text(encoding="utf-8").splitlines():
                    if ln.startswith("## ") and cur:
                        blocks.append("\n".join(cur))
                        cur = []
                    cur.append(ln)
                if cur:
                    blocks.append("\n".join(cur))
                for k, b in enumerate(blocks):
                    if b.startswith("## ") and len(b) > 60:
                        notes.append({"rep": "note", "book": book, "section": s["id"], "block": k, "text": b})
    return cards, notes


def split_card(text):
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.S)
    return yaml.safe_load(m.group(1)), m.group(2)


def join_card(meta, body):
    return "---\n" + yaml.safe_dump(meta, allow_unicode=True, sort_keys=False, width=1000) + "---\n" + body


def content_view(u):
    """Text the content mutations may touch (card: content fields as YAML; note: block without page refs)."""
    if u["rep"] == "card":
        meta, _ = split_card(u["text"])
        return yaml.safe_dump({k: meta[k] for k in CONTENT_FIELDS if k in meta}, allow_unicode=True, width=1000)
    return re.sub(r"[（(]第\s*\d+(?:\s*[-–、,，]\s*\d+)*\s*页[）)]", "", u["text"])


def applicable(u, cls):
    t = content_view(u)
    if cls == "number":
        return bool(NUM.search(t))
    if cls == "direction":
        return any(a in t or b in t for a, b in DIRECTION)
    if cls == "unit":
        return any(a in t for a, _ in UNITS)
    if cls == "citation":
        if u["rep"] == "card":
            return bool(split_card(u["text"])[0].get("sources"))
        return bool(re.search(r"第\s*\d+\s*页", u["text"]))
    return True


# ------------------------------------------------------------------ mutation
def _mutate_str(s, cls, rng):
    if cls == "number":
        ms = list(NUM.finditer(s))
        if not ms:
            return None
        m = rng.choice(ms)
        x = m.group(1)
        if "." in x or len(x) == 1:
            new = str(round(float(x) * 2, 6)).rstrip("0").rstrip(".")
        else:
            d = rng.randrange(len(x))
            new = x[:d] + str((int(x[d]) + rng.randint(1, 8)) % 10) + x[d + 1:]
            if new[0] == "0":
                new = "1" + new[1:]
        return s[:m.start(1)] + new + s[m.end(1):]
    if cls == "direction":
        pairs = [(a, b) for a, b in DIRECTION if a in s] + [(b, a) for a, b in DIRECTION if b in s]
        if not pairs:
            return None
        a, b = rng.choice(pairs)
        return s.replace(a, b, 1)
    if cls == "unit":
        pairs = [(a, b) for a, b in UNITS if a in s]
        if not pairs:
            return None
        a, b = rng.choice(pairs)
        return s.replace(a, b, 1)
    return None


def _walk(obj, fn):
    """Apply fn to one string leaf (first that changes), return (new_obj, changed)."""
    if isinstance(obj, str):
        new = fn(obj)
        return (new, True) if new is not None and new != obj else (obj, False)
    if isinstance(obj, list):
        idx = list(range(len(obj)))
        for i in idx:
            new, ch = _walk(obj[i], fn)
            if ch:
                return obj[:i] + [new] + obj[i + 1:], True
        return obj, False
    if isinstance(obj, dict):
        for k in list(obj):
            new, ch = _walk(obj[k], fn)
            if ch:
                return {**obj, k: new}, True
        return obj, False
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        new = fn(str(obj))
        return (new, True) if new is not None and new != str(obj) else (obj, False)
    return obj, False


DISTORT = """下面是课程知识库中的一条内容。请只改动其中一个关键说法，使它变成"看起来合理、但与教材原文不符"的错误说法
（例如把条件、对象、结论或机理说错），其余内容和格式保持完全不变。直接输出改动后的完整内容，不要解释。

{text}"""


def mutate(u, cls, rng):
    if cls == "citation":
        if u["rep"] == "card":
            meta, body = split_card(u["text"])
            srcs = [dict(s) for s in meta["sources"]]
            i = rng.randrange(len(srcs))
            p = ek_cards.page_list(srcs[i].get("page"))
            srcs[i]["page"] = (p[0] if p else 1) + rng.choice([-3, -2, 2, 3])
            meta["sources"] = srcs
            return join_card(meta, body)
        ms = list(re.finditer(r"第\s*(\d+)\s*页", u["text"]))
        m = rng.choice(ms)
        n = int(m.group(1)) + rng.choice([-3, -2, 2, 3])
        return u["text"][:m.start(1)] + str(n) + u["text"][m.end(1):]
    if cls == "distortion":
      try:
        out = llm.chat([{"role": "user", "content": DISTORT.format(text=u["text"])}], model=JUDGE, max_tokens=8000,
                       seed=rng.randint(1, 10**6))
      except (llm.TruncatedError, RuntimeError):
        return None
      if True:
        out = out.strip().strip("`").strip()
        if u["rep"] == "card":
            try:
                split_card(out)
            except Exception:  # noqa: BLE001 - malformed rewrite: treat as not applicable
                return None
        return out if out and out != u["text"].strip() else None
    seed = rng.randint(1, 10**6)
    if u["rep"] == "card":
        meta, body = split_card(u["text"])
        r = random.Random(seed)
        sub = {k: meta[k] for k in CONTENT_FIELDS if k in meta}
        new, ch = _walk(sub, lambda s: _mutate_str(s, cls, r))
        if not ch:
            return None
        return join_card({**meta, **new}, body)
    # notes: mutate outside page references
    t = u["text"]
    keep = [(m.start(), m.end()) for m in re.finditer(r"[（(]第\s*\d+[^）)]*页[）)]", t)]
    r = random.Random(seed)
    for _ in range(20):
        new = _mutate_str(t, cls, r)
        if new is None:
            return None
        diff = next((i for i, (a, b) in enumerate(zip(t, new)) if a != b), len(t))
        if not any(a <= diff < b for a, b in keep):
            return new
    return None


# ------------------------------------------------------------------ checks
def rule_check(job):
    """Ontology checker on a scratch copy of the chapter with the (possibly mutated) card."""
    u, text = job
    tmp = Path(tempfile.mkdtemp(prefix="a5_"))
    try:
        src = Path(u["chdir"])
        for f in src.glob("*.md"):
            shutil.copy(f, tmp / f.name)
        shutil.copy(src / "_course.yaml", tmp / "_course.yaml")
        (tmp / u["file"]).write_text(text, encoding="utf-8")
        cid = u["file"].split("__", 1)[1][:-3]
        try:
            cid = comp.card_id(text, 0) if re.search(r"^id:", text, re.M) else cid
        except Exception:  # noqa: BLE001
            pass
        rep = validate.run(tmp, ROOT)
        hits = sorted({i["id"] for i in rep["issues"] if i["severity"] == "Violation" and i["card"].split("/")[0] == cid})
        return hits
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def page_text(book, pages):
    out = []
    for p in pages:
        f = ROOT / "data/ocr" / book / "pages" / f"p{p:04d}.md"
        if f.exists():
            out.append(f"【第{p}页】\n" + f.read_text(encoding="utf-8"))
    return "\n".join(out)


def section_text(book, sid):
    secs = json.loads((ROOT / "data/sections" / f"{book}.json").read_text(encoding="utf-8"))["sections"]
    return comp.clean(next(s["text"] for s in secs if s["id"] == sid))


LOCAL = """你在核查课程知识库中的一条内容是否有错。下面给出这条内容，以及它所依据的教材原文。

# 内容
{unit}

# 依据（教材原文）
{evidence}

逐句对照依据检查：内容中是否有任何说法、数值、单位、方向或页码与依据不符，或在依据中找不到？
只输出 JSON：{{"error": 1 或 0, "where": "若有错，指出哪一句"}}"""
BLIND = """你在审读课程知识库中的一条内容（材料科学课程）。凭你的专业知识判断：其中是否有错误的说法、数值、单位或方向？
# 内容
{unit}
只输出 JSON：{{"error": 1 或 0, "where": "若有错，指出哪一句"}}"""


def evidence(u, text):
    if u["rep"] == "card":
        meta, _ = split_card(text)
        ev = []
        for s in meta.get("sources") or []:
            ev.append(f"（第{s.get('page')}页）{s.get('quote')}")
        return "\n".join(ev) or "（无）"
    pages = sorted({int(x) for x in re.findall(r"第\s*(\d+)\s*页", text)})
    return page_text(u["book"], pages) if pages else section_text(u["book"], u["section"])


def ask(prompt, max_tokens=4000):
    try:
        out = llm.chat([{"role": "user", "content": prompt}], model=JUDGE, max_tokens=max_tokens)
    except (llm.TruncatedError, RuntimeError):  # RuntimeError: request rejected after retries; counted as unparsed
        return None
    m = re.search(r'"error"\s*:\s*([01])', out)
    return int(m.group(1)) if m else None


def summarize(units):
    res = {}
    for rep in ("card", "note"):
        xs = [x for x in units if x["rep"] == rep]
        res[rep] = {}
        checks = ["rule", "local", "blind", "rule+local"] if rep == "card" else ["local", "blind"]
        for chk in checks:
            def flag(x, chk=chk):
                if chk == "rule":
                    return bool(x.get("rule"))
                if chk == "rule+local":
                    return bool(x.get("rule")) or x.get("local") == 1
                return x.get(chk) == 1
            row = {}
            for cls in CLASSES:
                m = [x for x in xs if x["class"] == cls]
                row[cls] = [sum(flag(x) for x in m), len(m)]
            clean = [x for x in xs if x["class"] == "clean"]
            row["flag_on_unmodified"] = [sum(flag(x) for x in clean), len(clean)]  # false alarms or pre-existing errors
            res[rep][chk] = row
        res[rep]["chars_read"] = {"local": round(sum(x["local_chars"] for x in xs) / len(xs)),
                                  "blind": round(sum(x["blind_chars"] for x in xs) / len(xs))}
        res[rep]["unparsed"] = sum(x.get("local") is None or x.get("blind") is None for x in xs)
    return res


def retry():
    """Re-ask the judge for units whose answer did not parse (same prompts, more room); logged in README."""
    out = ROOT / "runs/a5"
    units = [json.loads(x) for x in (out / "units.jsonl").read_text(encoding="utf-8").splitlines()]

    def again(x):
        ev = evidence(x, x["mutated"])
        for k, prompt in (("local", LOCAL.format(unit=x["mutated"], evidence=ev)), ("blind", BLIND.format(unit=x["mutated"]))):
            for _ in range(3):
                if x.get(k) is not None:
                    break
                x[k] = ask(prompt, 12000)
        return x

    todo = sum(x.get("local") is None or x.get("blind") is None for x in units)
    with ThreadPoolExecutor(16) as ex:
        units = list(ex.map(again, units))
    res = summarize(units)
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out / "units.jsonl", "w", encoding="utf-8") as f:
        for x in units:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("retried", todo, json.dumps(res, ensure_ascii=False))
    print("usage", llm.USAGE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="units per representation (half clean, half mutated)")
    ap.add_argument("--retry", action="store_true", help="only re-ask unparsed judgments in runs/a5/units.jsonl")
    a = ap.parse_args()
    if a.retry:
        return retry()
    rng = random.Random(SEED)
    cards, notes = load_units(rng)
    # same sections for both representations
    common = sorted({(c["book"], c["section"]) for c in cards} & {(n["book"], n["section"]) for n in notes})
    rng.shuffle(common)
    units = []
    for rep, pool in (("card", cards), ("note", notes)):
        by_sec = {}
        for x in pool:
            by_sec.setdefault((x["book"], x["section"]), []).append(x)
        picked, i = [], 0
        while len(picked) < a.n and i < 50 * a.n:
            sec = common[i % len(common)]
            i += 1
            if by_sec.get(sec):
                picked.append(by_sec[sec].pop(rng.randrange(len(by_sec[sec]))))
        per = a.n // 2 // len(CLASSES)
        plan = ["clean"] * (a.n - per * len(CLASSES)) + [c for c in CLASSES for _ in range(per)]
        rng.shuffle(plan)
        # assign classes, falling back to another applicable unit when a class does not apply
        rest = picked[:]
        for cls in sorted(plan, key=lambda c: c == "clean"):
            cand = [u for u in rest if cls == "clean" or applicable(u, cls)]
            if not cand:
                continue
            u = cand[rng.randrange(len(cand))]
            rest.remove(u)
            units.append({**u, "class": cls, "seed": rng.randint(1, 10**6)})

    def make(u):
        if u["class"] == "clean":
            if u["rep"] == "card":  # same YAML round-trip as mutated cards, so formatting is no cue
                meta, body = split_card(u["text"])
                return {**u, "mutated": join_card(meta, body)}
            return {**u, "mutated": u["text"]}
        new = mutate(u, u["class"], random.Random(u["seed"]))
        return {**u, "mutated": new}

    with ThreadPoolExecutor(16) as ex:
        units = [x for x in ex.map(make, units) if x["mutated"]]
    out = ROOT / "runs/a5"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "units.jsonl", "w", encoding="utf-8") as f:
        for x in units:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    card_units = [x for x in units if x["rep"] == "card"]
    with ProcessPoolExecutor(24) as ex:
        rules = list(ex.map(rule_check, [(x, x["mutated"]) for x in card_units]))
        base = list(ex.map(rule_check, [(x, x["text"]) for x in card_units]))
    for x, r, b in zip(card_units, rules, base, strict=True):
        x["rule_base"] = b
        x["rule"] = sorted(set(r) - set(b))  # only problems the mutation introduced

    def judge(x):
        ev = evidence(x, x["mutated"])
        x["local"] = ask(LOCAL.format(unit=x["mutated"], evidence=ev))
        x["blind"] = ask(BLIND.format(unit=x["mutated"]))
        x["local_chars"] = len(x["mutated"]) + len(ev)
        x["blind_chars"] = len(x["mutated"])
        return x

    with ThreadPoolExecutor(16) as ex:
        units = list(ex.map(judge, units))

    res = summarize(units)
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out / "units.jsonl", "w", encoding="utf-8") as f:
        for x in units:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("usage", llm.USAGE)


if __name__ == "__main__":
    main()
