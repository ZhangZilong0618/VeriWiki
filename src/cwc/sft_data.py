"""Build imitation-training (SFT) data from a teacher-compiled wiki.

One example per section: the exact prompt the compiler sees (system spec +
index of earlier cards in the chapter + section text) -> the teacher's final
cards for that section. Only sections whose final cards pass all hard checks are
used. Books are split so the test course is never seen in training.

    python -m cwc.sft_data.py --teacher teacher --train mse_hu,mech_shu --out data/sft/foldA
Output: <out>/train.json (sharegpt format for LLaMA-Factory), dataset_info.json, stats.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ontology"))
import validate  # noqa: E402
from cwc import compile as comp  # noqa: E402


# A section is used if >= this share of its cards pass every hard check; failing cards are
# removed from the target so the student only imitates valid cards.
MIN_PASS_SHARE = 0.6


def drop_links(card: str, removed: set[str]) -> str:
    """Remove relation entries that point to cards dropped from the target (exact `- <id>` list items
    inside the YAML header); a relation key left with no items is removed too."""
    if not removed:
        return card
    lines, out = card.split("\n"), []
    for ln in lines:
        m = re.match(r"^\s*-\s*['\"]?([a-z0-9-]+)['\"]?\s*$", ln)
        if m and m.group(1) in removed:
            continue
        out.append(ln)
    clean = []
    for k, ln in enumerate(out):  # empty relation key: "key:" followed by a non-item line
        nxt = out[k + 1] if k + 1 < len(out) else ""
        if re.match(r"^[a-z_]+:\s*$", ln) and not re.match(r"^\s*-", nxt) and not nxt.startswith("  "):
            continue
        clean.append(ln)
    return "\n".join(clean)


def section_examples(book: str, teacher: str) -> tuple[list[dict], dict]:
    data = json.loads((ROOT / "data" / "sections" / f"{book}.json").read_text(encoding="utf-8"))
    by_ch = {}
    for s in data["sections"]:
        by_ch.setdefault(s["chapter"], []).append(s)
    out, stats = [], {"sections": 0, "used": 0, "dropped_violation": 0, "missing": 0, "cards_kept": 0, "cards_dropped": 0}
    for chapter, secs in by_ch.items():
        cdir = ROOT / "runs" / teacher / book / comp.re.sub(r"[\\/\s]+", "_", chapter)
        if not cdir.exists():
            stats["missing"] += len(secs)
            continue
        rep = validate.run(cdir, ROOT)
        loaded = validate.cards.load(cdir).cards  # once per chapter (was re-loaded per card)
        # parse errors are reported by file stem (<sid>__<id>), other issues by card id (fixed 2026-10-24:
        # before, cards whose YAML could not be read were kept in the target)
        bad_cards = {i["card"].split("/")[0].split("__", 1)[-1] for i in rep["issues"] if i["severity"] == "Violation"}
        earlier: list[str] = []
        for s in secs:
            stats["sections"] += 1
            final_text = comp.section_output(cdir, s["id"])
            files = sorted(cdir.glob(f"{s['id']}__*.md"))
            ids = [f.stem.split("__", 1)[1] for f in files]
            if not final_text or not files:
                stats["missing"] += 1
                continue
            index = "\n".join(earlier) or "（暂无）"
            for f, cid in zip(files, ids, strict=True):
                m = loaded.get(cid, {})
                earlier.append(f"- {cid}: {m.get('label')}（{m.get('type')}）")
            good = [(f, cid) for f, cid in zip(files, ids, strict=True) if cid not in bad_cards]
            if len(good) < MIN_PASS_SHARE * len(ids):
                stats["dropped_violation"] += 1
                continue
            stats["cards_kept"] += len(good)
            stats["cards_dropped"] += len(ids) - len(good)
            removed = set(ids) - {cid for _, cid in good}
            final_text = "\n=====\n".join(drop_links(f.read_text(encoding="utf-8").strip(), removed) for f, _ in good)
            user = (f"资料 doc={book}（{data['title']}）。引用时写 {{doc: {book}, page: 页码, quote: ...}}，页码按原文中的【第N页】标记填写。"
                    f"本节所有卡片的 topic 写 {s['id']}。\n本节：{chapter} / {' / '.join(s['headings'])}\n\n"
                    f"# 已有卡片（本章前面各节）\n{index}\n\n# 原文\n{comp.clean(s['text'])}")
            out.append({"conversations": [{"from": "human", "value": user},
                                          {"from": "gpt", "value": final_text.strip()}],
                        "system": comp.SYSTEM, "meta": {"book": book, "section": s["id"]}})
            stats["used"] += 1
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="teacher")
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, stats = [], {}
    for book in a.train.split(","):
        r, st = section_examples(book, a.teacher)
        rows += r
        stats[book] = st
    random.Random(0).shuffle(rows)
    (out / "train.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    (out / "dataset_info.json").write_text(json.dumps({"cwc_sft": {
        "file_name": str((out / "train.json").resolve()), "formatting": "sharegpt",
        "columns": {"messages": "conversations", "system": "system"}}}, indent=1), encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False), len(rows))


if __name__ == "__main__":
    main()
