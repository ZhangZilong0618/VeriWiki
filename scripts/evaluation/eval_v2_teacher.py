"""DeepSeek (the teacher) single-pass on the eval_v2 sections (2026-10-26): first try only, no repair, full v2 prompt,
thinking on, as in the data pipeline. Writes runs/eval_v2/deepseek_v2.raw.json in eval_v2 format; then score with
    PYTHONPATH=src python scripts/eval_v2.py --urls x --tag deepseek_v2
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
for _sd in ("scripts", "scripts/data", "scripts/evaluation", "scripts/compile", "scripts/baselines"):
    sys.path.insert(0, str(ROOT / _sd))
import data_v2_build as B  # noqa: E402
import data_v2_pilot as D  # noqa: E402
import eval_v2 as EV  # noqa: E402

jobs = []
for split, book, title, s, al in EV.targets():
    j = B.job_of(book, title, s, al)
    for k in range(2 if split == "dev" else 1):
        jobs.append((j, k))


def gen(t):
    j, k = t
    text, trunc, _, err = D.generate(j["msgs"], 7 + k)
    return (text if not err else f"ERROR {err}"), trunc


with ThreadPoolExecutor(48) as ex:
    outs = list(ex.map(gen, jobs))
(ROOT / "runs/eval_v2/deepseek_v2.raw.json").write_text(json.dumps(outs, ensure_ascii=False), encoding="utf-8")
print("done", len(outs), sum(t for _, t in outs), "truncated", sum(o.startswith("ERROR") for o, _ in outs), "errors")
