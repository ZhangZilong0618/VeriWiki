#!/usr/bin/env python3
"""(2026-11-01) A1-A7 overall_raw (fixed DEFAULT_W) for v2.1-mix on the held-out book, plus paired bootstrap
intervals over the 78 held-out sections for the compiler comparisons used in Tables 5/10.
Reads runs/eval_v2/a1a7_ab/<method>.test.json (records per section); writes runs/eval_v2/a1a7_extra/."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
for _sd in ("scripts", "scripts/data", "scripts/evaluation", "scripts/compile", "scripts/baselines"):
    sys.path.insert(0, str(ROOT / _sd))
import a1a7_from_raw as A
OUT = ROOT / "runs/eval_v2/a1a7_extra"; OUT.mkdir(parents=True, exist_ok=True)

def score_tag(name, tag):
    raw = json.loads((ROOT / "runs/eval_v2" / f"{tag}.raw.json").read_text(encoding="utf-8"))
    args, meta = [], []
    for (split, book, sec, k), item in zip(A.jobs(), raw):
        if split == "test":
            args.append((book, sec, item[0], item[1])); meta.append(sec["id"])
    with ProcessPoolExecutor(8) as pool:
        scs = list(pool.map(A._one, args, chunksize=1))
    recs = [{"section": m, **s} for m, s in zip(meta, scs)]
    ok = [r for r in recs if r.get("ok")]
    summ = {"method": name, "n": len(recs), "n_ok": len(ok),
            "caps_mean": {c: round(float(np.mean([r["caps"][c] for r in ok])), 4) for c in A.CAPS},
            "overall_raw_mean": round(float(np.mean([r["overall_raw"] for r in ok])), 4),
            "valid_card_rate": round(sum(r["valid"] for r in ok) / sum(r["attempted"] for r in ok), 4)}
    (OUT / f"{name}.test.json").write_text(json.dumps({"summary": summ, "records": recs}, ensure_ascii=False))
    print(json.dumps(summ), flush=True)

score_tag("taskmix", "v2.1-mix")

def per_section(name):
    p = OUT / f"{name}.test.json"
    if not p.exists():
        p = ROOT / "runs/eval_v2/a1a7_ab" / f"{name}.test.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    return {r["section"]: (r["overall_raw"], r["caps"]) for r in d["records"] if r.get("ok")}

rng = np.random.default_rng(20261101)
PAIRS = [("dyn_ckpt160", "fixed_ckpt160"), ("dyn_final", "fixed_ckpt160"), ("fixed_ckpt160", "sft"),
         ("dyn_final", "sft"), ("dyn_final", "deepseek"), ("fixed_grpo", "sft"), ("taskmix", "sft")]
res = {}
for a, b in PAIRS:
    A_, B_ = per_section(a), per_section(b)
    ids = sorted(set(A_) & set(B_))
    out = {}
    for key in ["overall_raw"] + A.CAPS:
        get = (lambda x: x[0]) if key == "overall_raw" else (lambda x, k=key: x[1][k])
        d = np.array([get(A_[i]) - get(B_[i]) for i in ids])
        boots = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[key] = {"diff": round(float(d.mean()), 4), "ci": [round(float(lo), 4), round(float(hi), 4)]}
    res[f"{a} - {b}"] = {"n_sections": len(ids), **out}
    print(a, "-", b, len(ids), out["overall_raw"], flush=True)
(OUT / "paired_bootstrap_sections.json").write_text(json.dumps(res, indent=1))
