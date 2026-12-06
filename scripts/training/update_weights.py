#!/usr/bin/env python3
"""Update A1-A7 reward weights from probe / rewards.jsonl (dynamic reward).

gap_k = max(0, ref_k - mean_k); weights = w_min + (1-7*w_min) * gap_k / sum(gaps).
Writes JSON consumed by cwc.scorer via CWC_WEIGHTS (mtime hot-reload).
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cwc import scorer  # noqa: E402

CAPS = scorer.CAPS


def load_probe(path: Path) -> set[tuple[str, str]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {(b, s) for b, s in rows}


def means_from_jsonl(path: Path, last_n: int | None) -> dict[str, float]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if last_n:
        lines = lines[-last_n:]
    buckets: dict[str, list[float]] = defaultdict(list)
    for line in lines:
        r = json.loads(line)
        caps = r.get("caps")
        if not caps:
            continue
        for k in CAPS:
            if k in caps:
                buckets[k].append(float(caps[k]))
    return {k: (st.mean(buckets[k]) if buckets.get(k) else 0.0) for k in CAPS}


def means_from_eval(tag: str, probe: set[tuple[str, str]]) -> dict[str, float]:
    for _sd in ("scripts", "scripts/data", "scripts/evaluation", "scripts/compile", "scripts/baselines"):
        sys.path.insert(0, str(ROOT / _sd))
    from cwc import rewards
    import data_v2_pilot as D  # type: ignore

    rewards.rl_mode2()
    rewards.calibrate_cov(D.REF, D.BOOKS + ["mech_shu"])
    secs = {}
    for b in ("mse_hu", "phys_tian", "mech_shu"):
        for s in json.loads((ROOT / "data/sections" / f"{b}.json").read_text(encoding="utf-8"))["sections"]:
            secs[(b, s["id"])] = s
    recs = json.loads((ROOT / "runs/eval_v2" / f"{tag}.json").read_text(encoding="utf-8"))["records"]
    buckets: dict[str, list[float]] = defaultdict(list)
    for r in recs:
        key = (r["book"], r["section"])
        if key not in probe:
            continue
        text = r.get("text") or ""
        if str(text).startswith("ERROR"):
            continue
        out = scorer.score(r["book"], secs[key], text, bool(r.get("truncated")))
        for k in CAPS:
            buckets[k].append(out["caps"][k])
    return {k: (st.mean(buckets[k]) if buckets.get(k) else 0.0) for k in CAPS}


def update(means: dict[str, float], ref: dict[str, float], w_min: float, alpha: float):
    gaps = {k: max(0.0, float(ref[k]) - float(means[k])) ** alpha for k in CAPS}
    s = sum(gaps.values())
    rest = max(0.0, 1.0 - w_min * len(CAPS))
    if s <= 1e-12:
        w = {k: 1.0 / len(CAPS) for k in CAPS}
    else:
        w = {k: w_min + rest * (gaps[k] / s) for k in CAPS}
    z = sum(w.values())
    w = {k: round(w[k] / z, 6) for k in CAPS}
    gaps_out = {k: round(max(0.0, float(ref[k]) - float(means[k])), 6) for k in CAPS}
    return w, gaps_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default=str(ROOT / "runs/data_v2/probe_sections.json"))
    ap.add_argument("--from-jsonl")
    ap.add_argument("--from-eval")
    ap.add_argument("--last-n", type=int, default=64)
    ap.add_argument("--ref", default="1.0")
    ap.add_argument("--w-min", type=float, default=0.05)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=int, default=None)
    a = ap.parse_args()
    probe = load_probe(Path(a.probe))
    if a.ref == "1.0":
        ref = {k: 1.0 for k in CAPS}
    else:
        ref = {k: float(json.loads(Path(a.ref).read_text())[k]) for k in CAPS}
    if a.from_eval:
        means = means_from_eval(a.from_eval, probe)
    elif a.from_jsonl:
        means = means_from_jsonl(Path(a.from_jsonl), a.last_n)
    else:
        raise SystemExit("need --from-jsonl or --from-eval")
    w, gaps = update(means, ref, a.w_min, a.alpha)
    meta = {
        "step": a.step,
        "w_min": a.w_min,
        "alpha": a.alpha,
        "means": {k: round(means[k], 6) for k in CAPS},
        "gaps": gaps,
        "weights": w,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    payload = dict(w)
    payload["_meta"] = meta
    Path(a.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with Path(a.out).with_suffix(".history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
