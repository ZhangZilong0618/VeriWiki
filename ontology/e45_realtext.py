"""E4 + E5: does the ontology fit unseen real teaching text, and are its types clear?

E4  The teacher model compiles 10 randomly sampled chunks (not used for the gold
    example, no exercise/answer files) into cards under the generated spec; we
    validate them and collect what the model says it could not fit (LEFTOVER).
E5  The teacher segments each chunk into atomic knowledge statements; three
    model families type every statement independently from the type definitions
    alone; we report pairwise Cohen's kappa and the confusion pairs.

    ~/zhangzl/envs/rl/bin/python ontology/e45_realtext.py
"""

import json
import random
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import fitz  # PyMuPDF
import yaml
from bs4 import BeautifulSoup
from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
import spec  # noqa: E402
import validate  # noqa: E402
from cwc import llm  # noqa: E402

SEED = 20261024
OUT = ROOT / "runs" / "onto-e45"
STAGE = ROOT / "data" / "e45_pages"
GOLD_PAGES = {"mse_hu": {79, 80, 106, 110, 130, 131, 132, 133}, "mech_shu": set(range(23, 30)) | {40, 41}}
# glm-5.3 was dropped (2026-10-24): it cannot switch thinking off and spent 4k-24k reasoning
# tokens per batch, often hitting max_tokens with an empty reply.
MODELS = ["deepseek-v4.1-flash-1017", "kimi-k3", "minimax-m3"]


def strip(md: str) -> str:
    return re.sub(r"<[^>]+>", " ", md)


def sample_chunks(rng: random.Random, exclude: dict | None = None) -> list[dict]:
    """exclude: {"mse_hu": {pages}, "mech_shu": {...}, "slides": {stems}, "doitpoms": {tlp names}}"""
    exclude = exclude or {}
    chunks = []
    for doc, title, lo, hi, n in (("mse_hu", "材料科学基础（胡庚祥 等）", 24, 470, 3),
                                  ("mech_shu", "工程材料力学性能（第3版，束德林）", 12, 262, 3)):
        pages_dir = ROOT / "data" / "ocr" / doc / "pages"
        cands = [p for p in range(lo, hi + 1) if p not in GOLD_PAGES[doc] and p not in exclude.get(doc, set())
                 and len(strip((pages_dir / f"p{p:04d}.md").read_text(encoding="utf-8"))) >= 800]
        for p in sorted(rng.sample(cands, n)):
            text = (pages_dir / f"p{p:04d}.md").read_text(encoding="utf-8")
            chunks.append({"name": f"{doc}-p{p}", "doc": doc, "title": title, "kind": "textbook", "lang": "zh",
                           "pages_dir": f"data/ocr/{doc}/pages", "page": p, "text": text})
    for course, n in (("材料物理性能", 1), ("线性代数", 1)):
        pdfs = [p for p in sorted((ROOT / "raw" / "courses" / course / "课件").glob("*.pdf"))
                if p.stem not in exclude.get("slides", set())]
        for _ in range(n):
            pdf = rng.choice(pdfs)
            doc = fitz.open(pdf)
            texts = [doc[i].get_text() for i in range(doc.page_count)]
            starts = [i for i in range(len(texts) - 2) if sum(len(t) for t in texts[i:i + 3]) >= 700]
            i = rng.choice(starts)
            docid = ("slides_physprop" if course == "材料物理性能" else "slides_linalg") + exclude.get("suffix", "")
            stage = STAGE / docid
            stage.mkdir(parents=True, exist_ok=True)
            for f in stage.glob("*.md"):
                f.unlink()
            parts = []
            for k in range(i, i + 3):  # stage each slide page under its real page number
                (stage / f"p{k + 1:04d}.md").write_text(texts[k], encoding="utf-8")
                parts.append(f"【第{k + 1}页】\n{texts[k]}")
            chunks.append({"name": f"{docid}", "doc": docid, "pdf_stem": pdf.stem, "title": f"{course}课件 {pdf.stem} 第{i + 1}-{i + 3}页",
                           "kind": "slides", "lang": "zh", "pages_dir": f"data/e45_pages/{docid}",
                           "page": f"{i + 1}-{i + 3}（按【第N页】标记填写）", "text": "\n".join(parts)})
    tlps = sorted(p for p in (ROOT / "raw" / "open" / "doitpoms").iterdir()
                  if p.is_dir() and p.name not in exclude.get("doitpoms", set()))
    skip = {"index", "aims", "prereqs", "questions", "links", "summary", "intro", "printall"}
    picked = 0
    while picked < 2:
        tlp = rng.choice(tlps)
        pages = [f for f in sorted(tlp.glob("*.html")) if f.stem not in skip]
        if not pages:
            continue
        f = rng.choice(pages)
        soup = BeautifulSoup(f.read_text(encoding="utf-8"), "html.parser")
        main = soup.find(id="content") or soup.find("main") or soup.body
        text = re.sub(r"\n{3,}", "\n\n", main.get_text("\n")).strip() if main else ""
        if len(text) < 800:
            continue
        docid = f"doitpoms_{tlp.name}"
        stage = STAGE / docid
        stage.mkdir(parents=True, exist_ok=True)
        (stage / f"{f.stem}.txt").write_text(text, encoding="utf-8")
        chunks.append({"name": f"{docid}-{f.stem}", "doc": docid, "tlp": tlp.name, "title": f"DoITPoMS TLP {tlp.name}", "kind": "webpage",
                       "lang": "en", "locator_dir": f"data/e45_pages/{docid}", "locator": f"{f.stem}.txt", "text": text[:9000]})
        picked += 1
    return chunks


GOLD_EXAMPLE = "\n=====\n".join((HERE / "gold" / f"{c}.md").read_text(encoding="utf-8").strip()
                                for c in ("hall-petch", "f-hall-petch", "fine-grain-strengthening"))

SYSTEM = f"""你是课程知识编译器：把教材原文编译成符合本体规范的知识卡片（Markdown + YAML 头）。
{spec.spec()}

# 输出格式
依次输出若干张卡片，卡片之间用单独一行 ===== 分隔；每张卡片以 --- 开头的 YAML 头，后面可跟一两句面向学生的说明。
全部卡片之后，单独一行写 LEFTOVER:，下面用 YAML 列表列出原文中你认为重要、但任何卡片类型都放不下的内容（每项 {{content, reason}}）；没有就写 LEFTOVER: []。
卡片语言与原文一致。

# 示例（来自另一章节）
{GOLD_EXAMPLE}
"""


def compile_chunk(ch: dict) -> dict:
    loc = f"page: {ch['page']}" if "page" in ch else f"locator: {ch['locator']}"
    user = (f"资料 doc={ch['doc']}（{ch['title']}），引用时写 {{doc: {ch['doc']}, {loc}, quote: ...}}；"
            f"所有卡片的 topic 写 t。\n\n原文：\n{ch['text']}")
    out = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                   thinking=True, max_tokens=32000, temperature=0.0)
    wdir = OUT / "wikis" / ch["name"]
    wdir.mkdir(parents=True, exist_ok=True)
    for f in wdir.glob("*.md"):
        f.unlink()
    doc = {"id": ch["doc"], "title": ch["title"], "kind": ch["kind"]}
    if "pages_dir" in ch:
        doc["pages_dir"] = ch["pages_dir"]
    else:
        doc["locator_dir"] = ch["locator_dir"]
    course = {"lang": ch["lang"], "documents": [doc], "topics": [{"id": "t", "label": ch["title"], "order": 1}]}
    (wdir / "_course.yaml").write_text(yaml.safe_dump(course, allow_unicode=True), encoding="utf-8")
    body, _, leftover = out.partition("LEFTOVER:")
    n = 0
    for i, piece in enumerate(re.split(r"\n=====\s*\n", body)):
        piece = piece.strip().strip("`").strip()
        if not piece.startswith("---"):
            continue
        m = re.search(r"^id:\s*(\S+)", piece, re.M)
        name = re.sub(r"[^a-z0-9-]", "-", (m.group(1) if m else f"card-{i}").strip("'\"").lower())
        (wdir / f"{name}.md").write_text(piece + "\n", encoding="utf-8")
        n += 1
    try:
        left = yaml.safe_load(leftover.strip().strip("`")) or []
    except yaml.YAMLError:
        left = [{"content": leftover.strip()[:500], "reason": "unparsed"}]
    rep = validate.run(wdir, ROOT)
    rep.pop("graph")
    types = Counter(c.get("type") for c in validate.cards.load(wdir).cards.values())
    links = Counter(f for c in validate.cards.load(wdir).cards.values() for f in validate.cards.LINKS if c.get(f))
    return {"chunk": ch["name"], "cards_written": n, "types": dict(types), "relations_used": dict(links),
            "leftover": left, **{k: rep[k] for k in ("cards", "violations", "warnings", "by_constraint", "cards_with_violation")},
            "issues": rep["issues"]}


def parse_json(text: str):
    m = re.search(r"(\[.*\]|\{.*\})", text, re.S)
    return json.loads(m.group(1)) if m else None


TYPES = spec.TYPE_ORDER + ["None"]
TOP = {"Quantity": "Concept", "MaterialConcept": "Concept", "ProcessConcept": "Concept"}


def segment(ch: dict) -> list[str]:
    out = llm.chat([{"role": "user", "content":
        "把下面的教材原文拆成原子知识点：每条是一句完整、独立可懂的陈述（补全省略的主语），只保留原文确实讲到的知识，"
        "不要合并多条知识，也不要遗漏。图表标题、页眉页脚不算。只输出 JSON 字符串数组。\n\n原文：\n" + ch["text"]}],
        thinking=False, max_tokens=8000)
    items = parse_json(out) or []
    return [s for s in items if isinstance(s, str) and len(s) >= 6]


def classify(model: str, statements: list[str], onto_path=None) -> list[str]:
    numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(statements))
    prompt = (f"下面是一套知识卡片类型的定义：\n{spec.type_section(onto_path)}\n\n"
              "请给每条知识陈述选择最合适的一个类型（只能从 " + ", ".join(TYPES) + " 中选；Concept 的三个细分只在明确适用时使用，"
              "否则用 Concept；任何类型都不合适时用 None）。只输出 JSON 对象，形如 {\"0\": \"Fact\", \"1\": \"Principle\"}。\n\n" + numbered)
    out = llm.chat([{"role": "user", "content": prompt}], model=model, thinking=False, max_tokens=24000)
    labels = parse_json(out)
    if isinstance(labels, list):  # some models answer [{"id": 0, "label": "Fact"}, ...]
        labels = {str(x.get("id")): x.get("label") or x.get("type") for x in labels if isinstance(x, dict)}
    if not isinstance(labels, dict):
        raise ValueError(f"{model}: no JSON object in reply")
    missing = [i for i in range(len(statements)) if labels.get(str(i)) not in TYPES]
    if len(missing) > 0.05 * len(statements):
        raise ValueError(f"{model}: {len(missing)}/{len(statements)} labels missing or invalid")
    return [labels.get(str(i)) if labels.get(str(i)) in TYPES else "INVALID" for i in range(len(statements))]


def run_e5(chunks, tag: str, versions: dict):
    """versions: {name: ontology file whose type definitions the classifiers see}"""
    stmts = {c["name"]: segment(c) for c in chunks}
    allres = {}
    for ver, onto in versions.items():
        from concurrent.futures import ThreadPoolExecutor
        jobs = [(c, m) for c in chunks for m in MODELS]
        with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
            outs = list(ex.map(lambda cm: classify(cm[1], stmts[cm[0]["name"]], onto), jobs))
        got = {(c["name"], m): o for (c, m), o in zip(jobs, outs, strict=True)}
        rows = []
        for c in chunks:
            labels = {m: got[(c["name"], m)] for m in MODELS}
            for i, st in enumerate(stmts[c["name"]]):
                rows.append({"chunk": c["name"], "statement": st, **{m: labels[m][i] for m in MODELS}})
        (OUT / f"e5_{tag}_{ver}_typing.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        allres[ver] = agreement(rows)
        print(tag, ver, json.dumps({k: allres[ver][k] for k in ("statements", "kappa_fine", "kappa_top", "fleiss_fine", "all_three_agree")}, ensure_ascii=False), flush=True)
    (OUT / f"e5_{tag}_summary.json").write_text(json.dumps(allres, ensure_ascii=False, indent=1), encoding="utf-8")


def fleiss(rows, labels_of):
    cats = sorted({x for r in rows for x in labels_of(r)})
    n = len(MODELS)
    P, pj = [], Counter()
    for r in rows:
        c = Counter(labels_of(r))
        pj.update(c)
        P.append((sum(v * v for v in c.values()) - n) / (n * (n - 1)))
    Pbar = sum(P) / len(P)
    tot = n * len(rows)
    Pe = sum((pj[k] / tot) ** 2 for k in cats)
    return round((Pbar - Pe) / (1 - Pe), 3)


def agreement(rows):
    res = {"statements": len(rows), "kappa_fine": {}, "kappa_top": {}, "confusions": {}}
    for a, b in combinations(MODELS, 2):
        ya, yb = [r[a] for r in rows], [r[b] for r in rows]
        res["kappa_fine"][f"{a}|{b}"] = round(cohen_kappa_score(ya, yb), 3)
        res["kappa_top"][f"{a}|{b}"] = round(cohen_kappa_score([TOP.get(x, x) for x in ya], [TOP.get(x, x) for x in yb]), 3)
        conf = Counter(tuple(sorted((x, y))) for x, y in zip(ya, yb) if x != y)
        res["confusions"][f"{a}|{b}"] = [[f"{p[0]}~{p[1]}", n] for p, n in conf.most_common(8)]
    res["fleiss_fine"] = fleiss(rows, lambda r: [r[m] for m in MODELS])
    res["fleiss_top"] = fleiss(rows, lambda r: [TOP.get(r[m], r[m]) for m in MODELS])
    res["all_three_agree"] = round(sum(len({r[m] for m in MODELS}) == 1 for r in rows) / max(1, len(rows)), 3)
    res["none_rate"] = {m: round(sum(r[m] == "None" for r in rows) / max(1, len(rows)), 3) for m in MODELS}
    res["label_dist"] = {m: dict(Counter(r[m] for r in rows)) for m in MODELS}
    return res


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else "e4"
    OUT.mkdir(parents=True, exist_ok=True)
    dev = sample_chunks(random.Random(SEED))
    if only == "e4":
        (OUT / "chunks.json").write_text(json.dumps([{k: v for k, v in c.items() if k != "text"} for c in dev],
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
        print("chunks:", [c["name"] for c in dev], flush=True)
        run_e4(dev)
    elif only == "e5dev":
        run_e5(dev, "dev", {"v3.0": HERE / "ek-core-v3.0.ttl"})
    elif only == "e5test":
        excl = {"mse_hu": {c["page"] for c in dev if c["doc"] == "mse_hu"},
                "mech_shu": {c["page"] for c in dev if c["doc"] == "mech_shu"},
                "slides": {c["pdf_stem"] for c in dev if "pdf_stem" in c},
                "doitpoms": {c["tlp"] for c in dev if "tlp" in c}, "suffix": "_test"}
        test = sample_chunks(random.Random(SEED + 1), excl)
        (OUT / "chunks_test.json").write_text(json.dumps([{k: v for k, v in c.items() if k != "text"} for c in test],
                                                         ensure_ascii=False, indent=1), encoding="utf-8")
        print("test chunks:", [c["name"] for c in test], flush=True)
        run_e5(test, "test", {"v3.0": HERE / "ek-core-v3.0.ttl", "v3.1": HERE / "ek-core.ttl"})


def run_e4(chunks):
    e4 = [compile_chunk(c) for c in chunks]
    (OUT / "e4_compile.json").write_text(json.dumps(e4, ensure_ascii=False, indent=1), encoding="utf-8")
    tot = sum(r["cards"] for r in e4)
    print(f"E4: {tot} cards, {sum(r['cards_with_violation'] for r in e4)} with violations, "
          f"leftover items {sum(len(r['leftover'] or []) for r in e4)}", flush=True)


if __name__ == "__main__":
    main()
