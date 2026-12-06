#!/usr/bin/env python3
"""Full statistical analysis of the completed M1 blind expert evaluation workbook."""
from __future__ import annotations

import json
import sys
import os
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy import stats

ROOT = Path(os.environ.get("VERIWIKI_ROOT", Path(__file__).resolve().parents[2]))
XLSX = ROOT / "M1_Expert_Blind_Evaluation_已打分.xlsx"
KEY_JSON = ROOT / "data" / "M1_BLIND_KEY_DO_NOT_SHARE.json"
OUT_JSON = ROOT / "data" / "M1_blind_eval_results.json"

DIMS = ["Scientific Accuracy", "Pedagogical Utility", "Structure & Traceability", "Overall Quality"]
SYS_ORDER = [
    "VeriWiki: SFT (Qwen3-8B)",
    "VeriWiki: Fixed-Weight GRPO (160)",
    "VeriWiki: Qwen3-8B-OntoRL (final)",
    "VeriWiki: DeepSeek (single-pass)",
]


def read_sheet(ws):
    out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        bid = row[0]
        if not bid:
            continue
        scores = row[6:10]
        if all(isinstance(x, (int, float)) for x in scores):
            out[str(bid)] = [float(x) for x in scores]
    return out


def boot_diff(a, b, n=20000, seed=7):
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diffs = rng.choice(a, (n, len(a)), replace=True).mean(axis=1) - rng.choice(b, (n, len(b)), replace=True).mean(axis=1)
    return float(np.mean(a) - np.mean(b)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    key = json.loads(KEY_JSON.read_text(encoding="utf-8"))
    wb = load_workbook(XLSX, data_only=True)
    ra = read_sheet(wb["盲评打分表_评审人A"])
    rb = read_sheet(wb["盲评打分表_评审人B"])

    # Load content lengths from the sample file for length analysis
    sample = {it["blind_id"]: it for it in json.loads((ROOT / "data" / "m1_blind_eval_sample_160.json").read_text(encoding="utf-8"))}

    rows = []
    for bid, meta in key.items():
        a = ra.get(bid)
        b = rb.get(bid)
        vals = [v for v in (a, b) if v is not None]
        if not vals:
            continue
        avg = np.mean(vals, axis=0)
        rows.append({
            "blind_id": bid,
            "system": meta["system_label"],
            "type": meta["type"],
            "scores": avg.tolist(),
            "rater_a": a,
            "rater_b": b,
            "content_len": len(sample[bid]["content"]) if bid in sample else None,
        })

    print(f"Dual-rated units: {sum(1 for r in rows if r['rater_a'] and r['rater_b'])} / {len(rows)}\n")

    # ---- Inter-rater reliability ----
    def qwk(y1, y2, lo=1, hi=5):
        k = hi - lo + 1
        O = np.zeros((k, k))
        for x, y in zip(y1, y2):
            O[int(x) - lo, int(y) - lo] += 1
        n = O.sum()
        E = np.outer(O.sum(axis=1), O.sum(axis=0)) / n
        W = np.array([[((i - j) ** 2) / ((k - 1) ** 2) for j in range(k)] for i in range(k)])
        den = (W * E).sum()
        return 1.0 - (W * O).sum() / den if den > 0 else float("nan")

    irr = {}
    print("=== Inter-Rater Reliability (quadratic weighted kappa) ===")
    for i, d in enumerate(DIMS):
        a = np.array([r["rater_a"][i] for r in rows])
        b = np.array([r["rater_b"][i] for r in rows])
        k = qwk(a, b)
        irr[d] = {"kappa": round(float(k), 3), "exact": round(float(np.mean(a == b)), 4),
                  "within1": round(float(np.mean(np.abs(a - b) <= 1)), 4)}
        print(f"  {d:26s}: kappa={k:.3f}  exact={np.mean(a==b):.1%}  within-1={np.mean(np.abs(a-b)<=1):.1%}")

    # ---- Per-system descriptive stats ----
    by_sys = {}
    for r in rows:
        by_sys.setdefault(r["system"], []).append(r)

    print("\n=== Per-System Scores (mean of 2 raters, 1-5 scale) ===")
    desc = {}
    for s in SYS_ORDER:
        rr = by_sys.get(s, [])
        if not rr:
            continue
        arr = np.array([r["scores"] for r in rr])
        lens = np.array([r["content_len"] for r in rr if r["content_len"]])
        desc[s] = {
            "n": len(rr),
            "mean": [round(float(x), 3) for x in arr.mean(axis=0)],
            "sd": [round(float(x), 3) for x in arr.std(axis=0, ddof=1)],
            "median": [round(float(x), 2) for x in np.median(arr, axis=0)],
            "content_len_median": int(np.median(lens)) if len(lens) else None,
            "content_len_mean": round(float(lens.mean()), 1) if len(lens) else None,
        }
        m = desc[s]["mean"]
        sd = desc[s]["sd"]
        print(f"  {s:38s} n={len(rr):3d}  " + "  ".join(f"{DIMS[i][:12]}={m[i]:.2f}±{sd[i]:.2f}" for i in range(4))
              + f"   median content={desc[s]['content_len_median']} chars")

    # ---- Pairwise Mann-Whitney + bootstrap diff ----
    print("\n=== Pairwise Comparisons (Mann-Whitney U; bootstrap 95% CI of mean difference) ===")
    pairs = []
    for i in range(len(SYS_ORDER)):
        for j in range(i + 1, len(SYS_ORDER)):
            s1, s2 = SYS_ORDER[i], SYS_ORDER[j]
            if s1 not in by_sys or s2 not in by_sys:
                continue
            a = np.array([r["scores"] for r in by_sys[s1]])
            b = np.array([r["scores"] for r in by_sys[s2]])
            for k, d in enumerate(DIMS):
                u, p = stats.mannwhitneyu(a[:, k], b[:, k], alternative="two-sided")
                diff, lo, hi = boot_diff(a[:, k], b[:, k])
                pairs.append({"a": s1, "b": s2, "dim": d, "diff": round(diff, 3),
                              "ci": [round(lo, 3), round(hi, 3)], "p": round(float(p), 4)})
                flag = "*" if p < 0.05 else " "
                print(f" {flag} {s1.replace('VeriWiki: ',''):28s} vs {s2.replace('VeriWiki: ',''):28s} | {d[:18]:18s} "
                      f"diff={diff:+.2f} [{lo:+.2f},{hi:+.2f}] p={p:.3f}")

    # ---- Content length correlation ----
    print("\n=== Score vs. Unit Content Length (Spearman, pooled n=160) ===")
    lens = np.array([r["content_len"] for r in rows], dtype=float)
    arr = np.array([r["scores"] for r in rows])
    corr = {}
    for k, d in enumerate(DIMS):
        rho, p = stats.spearmanr(lens, arr[:, k])
        corr[d] = {"rho": round(float(rho), 3), "p": round(float(p), 4)}
        print(f"  {d:26s}: rho={rho:+.3f} p={p:.3f}")

    # ---- Type distribution check ----
    print("\n=== Unit-Type Distribution by System ===")
    types = sorted({r["type"] for r in rows})
    tdist = {}
    hdr = f"  {'System':38s} " + " ".join(f"{t[:12]:>13s}" for t in types)
    print(hdr)
    for s in SYS_ORDER:
        rr = by_sys.get(s, [])
        cnt = {t: sum(1 for r in rr if r["type"] == t) for t in types}
        tdist[s] = cnt
        print(f"  {s:38s} " + " ".join(f"{cnt[t]:>13d}" for t in types))

    OUT_JSON.write_text(json.dumps({"irr": irr, "descriptive": desc, "pairwise": pairs,
                                    "length_correlation": corr, "type_distribution": tdist},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full results to {OUT_JSON}")


if __name__ == "__main__":
    main()
