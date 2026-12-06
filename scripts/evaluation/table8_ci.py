#!/usr/bin/env python3
"""Table 8 with paired bootstrap CIs (2026-10-31). For every knowledge source and course: accuracy, and the
difference to dense raw-textbook RAG with a 95% paired bootstrap interval over questions (10,000 resamples,
fixed seed). Non-inferiority margin 0.03 was fixed in docs/评测方案_v1.md (H2) before any card result:
a source is non-inferior to raw RAG when the lower CI bound of (source - raw) is above -0.03.

    ${PYTHON:-python} scripts/table8_ci.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MARGIN, B, SEED = 0.03, 10000, 20261031
ROWS = [
    ("Closed-book", "closed"),
    ("Dense RAG (raw textbook)", "raw"),
    ("LightRAG (DeepSeek-built; KG + chunks)", "lightrag-mix-deepseek"),
    ("LightRAG (DeepSeek-built; KG only)", "lightrag-kg-deepseek"),
    ("GraphRAG local search (DeepSeek-built)", "msgraphrag-local-deepseek"),
    ("GraphRAG (DeepSeek-built; KG only)", "msgraphrag-kg-deepseek"),
    ("LightRAG (untuned Qwen3-8B-built; KG + chunks)", "lightrag-mix-qwen8b"),
    ("Free-form notes (teacher)", "notes"),
    ("VeriWiki: DeepSeek teacher (repaired)", "wiki-teacher"),
    ("VeriWiki: DeepSeek teacher (single-pass)", "wiki-deepseek_v2"),
    ("VeriWiki: teacher + relation expansion", "wikig-teacher"),
    ("VeriWiki: teacher, no repair", "wiki-teacher_r0"),
    ("VeriWiki: Qwen3-32B", "wiki-teacher32"),
    ("VeriWiki: Qwen3-8B + SFT", "wiki-sft_v2"),
    ("VeriWiki: Global RL Warm-up (70 steps)", "wiki-v2.2-global2"),
    ("VeriWiki: Fixed-Weight GRPO (step 160)", "wiki-v2.2-fixed-ckpt160"),
    ("VeriWiki: Qwen3-8B-OntoRL (step 160)", "wiki-v2.2-dyn-ckpt160"),
    ("VeriWiki: Qwen3-8B-OntoRL (final)", "wiki-v2.2-dyn-final"),
]
ALIASES = {("phys", "wiki-deepseek_v2"): "wiki-deepseek_teacher", ("mse", "wiki-deepseek_v2"): "wiki-deepseek_teacher"}


def load(course, src):
    if "+" in course:  # pooled: mse excluded on purpose (closed-book 93.8%, cannot discriminate sources)
        parts = [load(c, src) for c in course.split("+")]
        return None if any(p is None for p in parts) else {k: v for p in parts for k, v in p.items()}
    src = ALIASES.get((course, src), src)
    p = ROOT / "runs" / "exam" / f"{course}__{src}__qwen3-8b.json"
    if not p.exists():
        return None
    return {r["id"]: r["score"] for r in json.loads(p.read_text(encoding="utf-8"))["rows"]}


def main():
    rng = np.random.default_rng(SEED)
    out, lines = {}, ["| Source | " + " | ".join(f"{c} acc | Δ vs raw [95% CI]" for c in ("mech", "phys", "mse", "mech+phys")) + " |",
                      "|---|" + "---:|---:|" * 4]
    for name, src in ROWS:
        cells = []
        for c in ("mech", "phys", "mse", "mech+phys"):
            s, r = load(c, src), load(c, "raw")
            if s is None:
                cells += ["—", "—"]
                continue
            ids = sorted(set(s) & set(r))
            d = np.array([s[i] - r[i] for i in ids])
            # independent stream per (store, course): intervals do not depend on which rows the table has
            rng = np.random.default_rng([SEED, sum(map(ord, src)), sum(map(ord, c))])
            idx = rng.integers(0, len(d), size=(B, len(d)))
            boots = d[idx].mean(axis=1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            acc = float(np.mean([s[i] for i in ids]))
            ni = bool(lo > -MARGIN)
            out.setdefault(src, {})[c] = {"acc": round(acc, 4), "n": len(ids), "diff": round(float(d.mean()), 4),
                                         "ci": [round(float(lo), 4), round(float(hi), 4)], "noninferior": ni}
            cells += [f"{100 * acc:.1f}", "—" if src == "raw" else
                      f"{100 * d.mean():+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]{' ✓' if ni else ''}"]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    p = ROOT / "runs" / "exam" / "TABLE8_CI"
    p.with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    p.with_suffix(".md").write_text("\n".join(lines) + f"\n\n✓ = non-inferior to raw RAG (lower bound > -{MARGIN}); "
                                    f"paired bootstrap over questions, {B} resamples, seed {SEED}.\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
