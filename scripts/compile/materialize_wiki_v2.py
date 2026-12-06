"""Materialize eval_v2 single-pass mech_shu units into wiki dirs for the exam reader."""
from __future__ import annotations
import json, re, shutil, hashlib, sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cwc import compile as comp  # noqa: E402

TEACHER = ROOT / "runs/teacher/mech_shu"
OUT_ROOT = ROOT / "runs/wiki_v2"
SECS = json.loads((ROOT / "data/sections/mech_shu.json").read_text(encoding="utf-8"))
sec_of = {s["id"]: s for s in SECS["sections"]}
book_title = SECS["title"]

TAGS = [
    "deepseek_v2",
    "base_v2prompt",
    "sft_v2",
    "v2.2-global2",
    "v2.2-dyn-ckpt160",
    "v2.2-dyn-final",
]

def fname(cid: str) -> str:
    return cid if len(cid) <= 100 else cid[:80] + "-" + hashlib.sha1(cid.encode()).hexdigest()[:10]

def chapter_dirname(chapter: str) -> str:
    return re.sub(r"[\\/\s]+", "_", chapter)

for tag in TAGS:
    src = ROOT / "runs/eval_v2" / f"{tag}.json"
    if not src.exists():
        print(f"SKIP missing {src}")
        continue
    data = json.loads(src.read_text(encoding="utf-8"))
    recs = [r for r in data["records"] if r.get("book") == "mech_shu" and r.get("split") == "test"]
    by_sec = {}
    for r in recs:
        sid = r["section"]
        k = int(r.get("k", 0) or 0)
        prev = by_sec.get(sid)
        if prev is None or k < int(prev.get("k", 99) or 99):
            by_sec[sid] = r

    out_book = OUT_ROOT / tag / "mech_shu"
    if out_book.exists():
        shutil.rmtree(out_book)

    chapter_order = []
    seen_ch = set()
    for s in SECS["sections"]:
        if s["chapter"] not in seen_ch:
            chapter_order.append(s["chapter"])
            seen_ch.add(s["chapter"])

    n_cards = 0
    n_secs = 0
    empty_secs = 0
    for chapter in chapter_order:
        order_ids = [s["id"] for s in SECS["sections"] if s["chapter"] == chapter]
        items = [(sec_of[sid], by_sec[sid]) for sid in order_ids if sid in by_sec]
        if not items:
            continue
        cdir = out_book / chapter_dirname(chapter)
        cdir.mkdir(parents=True, exist_ok=True)
        tdir = TEACHER / chapter_dirname(chapter)
        if (tdir / "_course.yaml").exists():
            shutil.copy(tdir / "_course.yaml", cdir / "_course.yaml")
        else:
            course = {
                "lang": "zh",
                "documents": [{"id": "mech_shu", "title": book_title, "kind": "textbook",
                               "pages_dir": "data/ocr/mech_shu/pages"}],
                "topics": [{"id": sid, "label": f"{chapter} / {sec_of[sid]['title']}", "order": k}
                           for k, sid in enumerate(order_ids)],
            }
            (cdir / "_course.yaml").write_text(yaml.safe_dump(course, allow_unicode=True), encoding="utf-8")
        for s, r in items:
            sid = s["id"]
            pieces = comp.parse_cards(r.get("text") or "")
            for f in cdir.glob(sid + "__*.md"):
                f.unlink()
            if not pieces:
                empty_secs += 1
            for i, piece in enumerate(pieces):
                cid = comp.card_id(piece, i)
                (cdir / f"{sid}__{fname(cid)}.md").write_text(piece + "\n", encoding="utf-8")
                n_cards += 1
            n_secs += 1

    sys.path.insert(0, str(ROOT / "ontology"))
    import cards as ek  # noqa: E402
    loaded = 0
    for d in sorted(out_book.rglob("_course.yaml")):
        w = ek.load(d.parent)
        loaded += len(w.cards)
    print(f"{tag}: secs={n_secs} empty={empty_secs} file_cards={n_cards} loaded={loaded} -> {out_book}")

print("DONE")
