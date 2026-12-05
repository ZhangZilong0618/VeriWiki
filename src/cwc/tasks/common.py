"""Shared helpers for the curriculum tasks (2026-10-26): capability registry, card text surgery, context."""
from __future__ import annotations

import re
import shutil
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ontology"))
import validate  # noqa: E402
from cwc import compile as comp  # noqa: E402

LINKS = list(validate.cards.LINKS)
KEY = re.compile(r"^([a-z_]+):")


def ontology_checks() -> set[str]:
    """Every check id the ontology can report: SHACL shape names + programmatic checks."""
    from rdflib.namespace import SH
    names = {str(n) for n in validate.SHAPES.objects(None, SH.name)}
    src = (ROOT / "ontology/validate.py").read_text(encoding="utf-8") + (ROOT / "ontology/cards.py").read_text(encoding="utf-8")
    src += (ROOT / "scripts/data_v2_pilot.py").read_text(encoding="utf-8")
    names |= set(re.findall(r"[\"'\(](C0-[a-z-]+|P\d-[a-z]+)[\"',]", src))
    return names


def registry() -> dict:
    reg = yaml.safe_load((ROOT / "ontology/capabilities.yaml").read_text(encoding="utf-8"))["capabilities"]
    have = ontology_checks()
    owned = {}
    for cap, d in reg.items():
        for c in d.get("checks", []):
            if c in owned and c not in d.get("shared", []) and c not in reg[owned[c]].get("shared", []):
                raise ValueError(f"check {c} in two capabilities: {owned[c]}, {cap}")
            owned.setdefault(c, cap)
    missing = sorted(have - set(owned))
    unknown = sorted(set(owned) - have)
    if missing:
        raise ValueError(f"ontology checks without a capability: {missing}")
    return {"capabilities": reg, "owner": owned, "unknown": unknown, "n_checks": len(have)}


def split_card(piece: str):
    """'---\\n<yaml>\\n---\\n<body>' -> (header lines, body). Raises ValueError if the header is not closed."""
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", piece.strip(), re.S)  # = ontology/cards.py _split
    if not m:
        raise ValueError("unclosed header")
    return m.group(1).split("\n"), (m.group(2) or "")


def join_card(lines, body) -> str:
    return "---\n" + "\n".join(lines) + "\n---" + ("\n" + body if body.strip() else "")


def drop_fields(lines: list[str], fields) -> tuple[list[str], list[str]]:
    """Remove top-level keys (with their indented / list continuation lines). Returns (kept, removed)."""
    fields = set(fields)
    kept, removed, cur = [], [], None
    for ln in lines:
        m = KEY.match(ln)
        if m:
            cur = m.group(1)
        (removed if cur in fields else kept).append(ln)
    return kept, removed


def meta_of(piece: str) -> dict:
    try:
        lines, _ = split_card(piece)
        d = yaml.safe_load("\n".join(lines))
        return d if isinstance(d, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def as_list(v):
    return [] if v is None else (v if isinstance(v, list) else [v])


def chapter_dir(book: str, chapter: str, ref: str = "teacher") -> Path:
    return ROOT / "runs" / ref / book / re.sub(r"[\\/\s]+", "_", chapter)


def context_dir(book: str, sec: dict, cards: dict[str, str], ref: str = "teacher") -> Path:
    """Temp wiki: the chapter's earlier reference cards + the given cards of this section (id -> text)."""
    from cwc import rewards
    cdir = chapter_dir(book, sec["chapter"], ref)
    order = [t["id"] for t in yaml.safe_load((cdir / "_course.yaml").read_text(encoding="utf-8"))["topics"]]
    k = order.index(sec["id"])
    tmp = Path(tempfile.mkdtemp(prefix="cwc_task_"))
    shutil.copy(cdir / "_course.yaml", tmp / "_course.yaml")
    for f in cdir.glob("*__*.md"):
        if f.name.split("__")[0] in order[:k]:
            shutil.copy(f, tmp / f.name)
    for cid, text in cards.items():
        (tmp / f"{sec['id']}__{rewards.fname(cid)}.md").write_text(text + "\n", encoding="utf-8")
    return tmp


def page_doc(book: str) -> dict:
    return {"pages_dir": f"data/ocr/{book}/pages"}
