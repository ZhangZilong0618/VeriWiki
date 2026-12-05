"""Cross-check the local per-point grader (Qwen3-14B) with a stronger API judge (kimi-k3) on
saved answers: same per-point prompt, compare marks and system means. Read-only on results;
writes runs/exam/_judge_check/<course>__<name>.json.

    ${PYTHON:-python} scripts/judge_check.py mech raw notes wiki-teacher wiki-teacher32
"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from cwc import llm, reader  # noqa: E402

JUDGE = "kimi-k3"
course, names = sys.argv[1], sys.argv[2:]
items = {json.loads(x)["id"]: json.loads(x) for x in open(f"data/exams/{course}.jsonl") if x.strip()}
reader.KEYPOINTS.update(json.load(open(f"data/exams/{course}_keypoints.json")))
out_dir = ROOT / "runs" / "exam" / "_judge_check"
out_dir.mkdir(exist_ok=True)


def judge(r):
    it = items[r["id"]]
    pts = reader.KEYPOINTS.get(it["id"]) or [str(it["answer"])]
    marks = []
    for p in pts:
        txt = llm.chat([{"role": "user", "content": reader.POINT_PROMPT.format(stem=it["stem"], resp=r["response"], point=p)}],
                       model=JUDGE, max_tokens=2000)
        m = re.search(r"[01]", txt.strip()[::-1])  # last digit in the reply
        marks.append(int(m.group(0)) if m else 0)
    return marks


for name in names:
    rows = [r for r in json.load(open(f"runs/exam/{course}__{name}__qwen3-8b.json"))["rows"] if r.get("marks") is not None]
    with ThreadPoolExecutor(12) as ex:
        km = list(ex.map(judge, rows))
    a = np.array([x for r in rows for x in r["marks"]])
    b = np.array([x for m in km for x in m])
    agree = float((a == b).mean())
    p_yes = (a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    kappa = (agree - p_yes) / (1 - p_yes) if p_yes < 1 else 1.0
    local = np.mean([np.mean(r["marks"]) for r in rows])
    strong = np.mean([np.mean(m) for m in km])
    print(f"{course} {name}: open items {len(rows)}, points {len(a)} | point agreement {agree:.3f} kappa {kappa:.3f} "
          f"| mean local {local:.3f} vs {JUDGE} {strong:.3f}", flush=True)
    (out_dir / f"{course}__{name}.json").write_text(json.dumps(
        [{"id": r["id"], "local": r["marks"], "judge": m} for r, m in zip(rows, km, strict=True)], ensure_ascii=False), encoding="utf-8")
print("usage", llm.USAGE)
