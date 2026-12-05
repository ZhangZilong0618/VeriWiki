"""Re-grade saved exam runs with the current reader.grade, without re-answering.
Objective items always; open items too with --open (per-point grader, 2026-10-24).

    python -m cwc.regrade.py [--open] runs/exam/*.json
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cwc import reader  # noqa: E402

items = {}
for f in (ROOT / "data" / "exams").glob("*.jsonl"):
    if f.name.startswith("all_"):
        continue
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            it = json.loads(line)
            items[it["id"]] = it
OPEN = "--open" in sys.argv
for f in (ROOT / "data" / "exams").glob("*_keypoints.json"):
    reader.KEYPOINTS.update(json.loads(f.read_text(encoding="utf-8")))


def regrade(r):
    if r["qtype"] in reader.OBJECTIVE:
        return reader.grade(items[r["id"]], r["response"]), None
    marks = reader.point_marks(items[r["id"]], r["response"])
    return sum(marks) / len(marks), marks


for path in [a for a in sys.argv[1:] if not a.startswith("--")]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    todo = [r for r in d["rows"] if OPEN or r["qtype"] in reader.OBJECTIVE]
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(regrade, todo))
    changed = 0
    for r, (new, marks) in zip(todo, res, strict=True):
        changed += new != r["score"]
        if marks is not None:
            r.setdefault("score_v1", r["score"])
            r["marks"] = marks
        r["score"] = new
    by = {}
    for r in d["rows"]:
        by.setdefault(r["qtype"], []).append(r["score"])
    old = d["summary"]["accuracy"]
    d["summary"]["accuracy"] = round(float(np.mean([r["score"] for r in d["rows"]])), 4)
    d["summary"]["by_qtype"] = {k: [len(v), round(float(np.mean(v)), 4)] for k, v in by.items()}
    d["summary"]["regraded"] = ("objective + open items (per-point grader)" if OPEN else "objective items") + " re-graded 2026-10-24"
    Path(path).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{Path(path).name:40} {old} -> {d['summary']['accuracy']}  ({changed} items changed)")
