"""Export the ontology-checked teacher wiki for the local demo system (2026-10-27).

Output (one folder, copied to edu-llm-wiki/data/onto/):
  ontology.json            10 card types and 20 relations with Chinese labels, definitions, allowed fields, the
                           capability registry (A1-A7) and the check catalogue (id -> capability, Chinese name)
  books.json               books, chapters and sections (id, title, order)
  <book>/cards.json        every card: parsed fields, relations, sources, section, chapter, raw markdown text,
                           ontology check result (violations / warnings / recommended-content missing)
  <book>/pages.json        text of every page cited by a card (for the citation viewer; stays on this machine)
  <book>/sections.json     section text with page markers (for "show original")

    PYTHONPATH=src python scripts/export_demo.py runs/teacher /tmp/onto_export
"""
from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ontology"))
import cards as CD  # noqa: E402
import spec as SP  # noqa: E402
import validate as V  # noqa: E402
from rdflib.namespace import RDFS, SKOS  # noqa: E402

BOOKS = ["mse_hu", "phys_tian", "mech_shu"]


def ontology_json():
    types = []
    for t in SP.TYPE_ORDER:
        c = CD.EK[t]
        types.append({"id": t, "label": SP._zh(c, RDFS.label), "definition": SP._zh(c, SKOS.definition),
                      "test": SP._zh(c, CD.EK.decisionTest), "example": SP._zh(c, SKOS.example),
                      "parent": "Concept" if t in CD.SUPER else None,
                      "fields": sorted(CD.FIELDS_BY_TYPE[t] - CD.COMMON)})
    rels = [{"field": f, "label": SP._zh(p, RDFS.label), "definition": SP._zh(p, SKOS.definition)}
            for f, p in CD.LINKS.items()]
    caps = yaml.safe_load((ROOT / "ontology/capabilities.yaml").read_text(encoding="utf-8"))["capabilities"]
    return {"name": "EduOnto", "types": types, "relations": rels, "common_fields": sorted(CD.COMMON),
            "capabilities": caps}


def chapter_job(cdir: str):
    cdir = Path(cdir)
    rep = V.run(cdir, ROOT)
    by = {}
    for i in rep["issues"]:
        cid = i["card"].split("/")[0]
        cid = cid.split("__", 1)[1] if "__" in cid else cid
        by.setdefault(cid, []).append({"id": i["id"], "severity": i["severity"], "msg": str(i["msg"])[:300]})
    course = yaml.safe_load((cdir / "_course.yaml").read_text(encoding="utf-8"))
    out = []
    for f in sorted(cdir.glob("*__*.md")):
        raw = f.read_text(encoding="utf-8")
        m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", raw.strip(), re.S)
        if not m:
            continue
        try:
            meta = yaml.safe_load(m.group(1)) or {}
        except yaml.YAMLError:
            continue
        cid = str(meta.get("id") or f.stem.split("__", 1)[1])
        iss = by.get(cid, []) + by.get(f.stem, [])
        rels = {k: [str(x) for x in (meta.get(k) if isinstance(meta.get(k), list) else [meta.get(k)])]
                for k in CD.LINKS if meta.get(k)}
        out.append({"id": cid, "type": meta.get("type"), "label": meta.get("label"), "topic": meta.get("topic"),
                    "chapter": cdir.name, "fields": {k: v for k, v in meta.items()
                                                     if k not in CD.LINKS and k not in ("id", "type", "label", "topic")},
                    "relations": rels, "body": m.group(2).strip(), "raw": raw,
                    "check": {"violations": [x for x in iss if x["severity"] == "Violation"],
                              "warnings": [x for x in iss if x["severity"] == "Warning"],
                              "missing": [x for x in iss if x["severity"] == "Info"]}})
    return cdir.name, course, out


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "ontology.json").write_text(json.dumps(ontology_json(), ensure_ascii=False, indent=1), encoding="utf-8")
    books = []
    for b in BOOKS:
        secs = json.loads((ROOT / "data/sections" / f"{b}.json").read_text(encoding="utf-8"))
        chapters = sorted(p for p in (src / b).iterdir() if p.is_dir() and (p / "_course.yaml").exists())
        with ProcessPoolExecutor(min(16, len(chapters))) as ex:
            res = list(ex.map(chapter_job, [str(c) for c in chapters]))
        cards = [c for _, _, cs in res for c in cs]
        topics = {}
        for _, course, _ in res:
            for t in course.get("topics", []):
                topics[t["id"]] = t
        sec_list = [{"id": s["id"], "chapter": s["chapter"], "title": s["title"], "headings": s.get("headings", []),
                     "pages": s.get("pages"), "order": i} for i, s in enumerate(secs["sections"])]
        bd = dst / b
        bd.mkdir(exist_ok=True)
        (bd / "cards.json").write_text(json.dumps(cards, ensure_ascii=False), encoding="utf-8")
        (bd / "sections.json").write_text(json.dumps([{**x, "text": s["text"]} for x, s in zip(sec_list, secs["sections"])],
                                                     ensure_ascii=False), encoding="utf-8")
        cited = sorted({str(p) for c in cards for s in (c["fields"].get("sources") or []) if isinstance(s, dict)
                        for p in CD.page_list(s.get("page"))})
        pages = {}
        for p in cited:
            f = ROOT / "data/ocr" / b / "pages" / f"p{int(p):04d}.md"
            if f.exists():
                pages[p] = f.read_text(encoding="utf-8")
        (bd / "pages.json").write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
        nviol = sum(bool(c["check"]["violations"]) for c in cards)
        books.append({"id": b, "title": secs["title"], "cards": len(cards), "cards_with_violation": nviol,
                      "sections": len(sec_list), "chapters": [c.name for c in chapters]})
        print(b, len(cards), "cards,", nviol, "with a violation,", len(pages), "pages", flush=True)
    (dst / "books.json").write_text(json.dumps(books, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
