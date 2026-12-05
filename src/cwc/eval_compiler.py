"""Evaluate a compiled wiki (any compiler run) section by section.

For every section of every chapter: hard-check violations, grounding, and the
section quiz answered by the frozen reader from that section's cards only.
Re-uses rewards.score so training reward and evaluation are the same measure.

    python -m cwc.eval_compiler.py --tag student0 [--books mech_shu] [--chapters 6,7]
Output: runs/<tag>/eval.json
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cwc import compile as comp  # noqa: E402
from cwc import rewards  # noqa: E402


def section_jobs(tag: str, book: str, chapters: set[int]):
    data = json.loads((ROOT / "data" / "sections" / f"{book}.json").read_text(encoding="utf-8"))
    for s in data["sections"]:
        if chapters and s["chapter_index"] not in chapters:
            continue
        cdir = ROOT / "runs" / tag / book / comp.re.sub(r"[\\/\s]+", "_", s["chapter"])
        yield book, s, cdir, comp.section_output(cdir, s["id"])


def run(j):
    book, s, cdir, completion = j
    if not completion or not (cdir / "_course.yaml").exists():
        return {"book": book, "section": s["id"], "total": 0.0, "cards": 0, "r_valid": 0.0, "r_ground": 0.0, "r_exam": 0.0, "missing": True}
    return {"book": book, "section": s["id"], "chapter": s["chapter_index"], **rewards.score(book, cdir, s["id"], completion)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--books", default="mse_hu,mech_shu,phys_tian")
    ap.add_argument("--chapters", default="")
    a = ap.parse_args()
    chs = {int(x) for x in a.chapters.split(",") if x}
    jobs = [j for b in a.books.split(",") for j in section_jobs(a.tag, b, chs)]

    # processes, not threads: the checks are CPU-bound Python (one core per process under the GIL)
    with ProcessPoolExecutor(32) as ex:
        rows = list(ex.map(run, jobs))
    summ = {}
    for book in a.books.split(","):
        r = [x for x in rows if x["book"] == book]
        if r:
            summ[book] = {k: round(float(np.mean([x[k] for x in r])), 4) for k in ("total", "r_valid", "r_ground", "r_exam", "cards")}
            summ[book]["sections"] = len(r)
            summ[book]["missing"] = sum(1 for x in r if x.get("missing"))
    out = ROOT / "runs" / a.tag / ("eval.json" if not chs else f"eval_ch{a.chapters.replace(',', '-')}.json")
    out.write_text(json.dumps({"summary": summ, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main()
