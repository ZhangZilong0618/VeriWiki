#!/usr/bin/env python3
"""Re-score eval_v2 *.raw.json with cwc.scorer -> canonical calibrated A1-A7 means.

Canonical scoring protocol (unified 2026-12-05):
  - Calls rewards.rl_mode2() (QUOTE_CAP=86), rewards.calibrate_v2(...), and
    rewards.calibrate_cov(...) in every worker so A7-coverage and overall_raw
    match RL training (src/cwc/grpo.py) and sft_repair.py.
  - Labels v2.2-global2 accurately as global_warmup (70-step Global RL Warm-up),
    while preserving legacy alias 'fixed_grpo' for backward compatibility.
"""
from __future__ import annotations
import argparse, json, statistics, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
for _sd in ("scripts", "scripts/data", "scripts/evaluation", "scripts/compile", "scripts/baselines"):
    sys.path.insert(0, str(ROOT / _sd))
import data_v2_pilot as D
import eval_v2
from cwc import rewards, scorer

CAPS = scorer.CAPS
METHODS = [
    ("deepseek", "deepseek_v2"),
    ("base8b", "base_v2prompt"),
    ("sft", "sft_v2"),
    ("global_warmup", "v2.2-global2"),       # 70-step Global RL Warm-up (reward v2)
    ("fixed_ckpt160", "v2.2-fixed-ckpt160"), # matched fixed-weight GRPO (step 160)
    ("dyn_ckpt160", "v2.2-dyn-ckpt160"),     # Qwen3-8B-OntoRL (step 160)
    ("dyn_final", "v2.2-dyn-final"),         # Qwen3-8B-OntoRL (final, 300 steps)
]
ALIASES = {"fixed_grpo": "global_warmup"}

_INITIALIZED = False


def init_canonical(calibrate: bool = True) -> None:
    global _INITIALIZED
    if _INITIALIZED or not calibrate:
        return
    rewards.rl_mode2()
    rewards.calibrate_v2(D.REF, D.BOOKS + ["mech_shu"])
    rewards.calibrate_cov(D.REF, D.BOOKS + ["mech_shu"])
    _INITIALIZED = True


def jobs():
    out = []
    for split, book, title, s, al in eval_v2.targets():
        for k in range(2 if split == "dev" else 1):
            out.append((split, book, s, k))
    return out


def _one(a):
    book, sec, text, trunc = a
    try:
        r = scorer.score(book, sec, text, truncated=bool(trunc), w=dict(scorer.DEFAULT_W))
        return {
            "ok": True,
            "caps": r["caps"],
            "overall_raw": r["overall_raw"],
            "overall": r["overall"],
            "attempted": r["attempted"],
            "valid": r["valid"],
            "parsed": r.get("parsed", r["attempted"]),
            "truncated": r["truncated"],
            "errors": r["errors"],
        }
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=[m[0] for m in METHODS])
    ap.add_argument("--split", default="test", choices=["test", "dev", "all"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "runs/eval_v2/a1a7_ab_calibrated"))
    ap.add_argument("--uncalibrated", action="store_true",
                    help="Disable rl_mode2 + calibrate_cov (legacy uncalibrated A7 mode)")
    a = ap.parse_args()
    calibrate = not a.uncalibrated
    init_canonical(calibrate=calibrate)

    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    tagmap = {n: t for n, t in METHODS}
    all_jobs = jobs()
    summary = {}
    resolved = []
    for raw_name in a.methods:
        name = ALIASES.get(raw_name, raw_name)
        if raw_name in ALIASES:
            print(f"[note] alias '{raw_name}' -> '{name}' (v2.2-global2 is 70-step Global RL Warm-up)", flush=True)
        resolved.append(name)

    for name in resolved:
        tag = tagmap[name]
        raw_path = ROOT / "runs/eval_v2" / f"{tag}.raw.json"
        if not raw_path.exists():
            print("MISSING", raw_path)
            continue
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        assert len(raw) == len(all_jobs), (name, len(raw), len(all_jobs))
        args, meta = [], []
        for (split, book, sec, k), item in zip(all_jobs, raw):
            if a.split != "all" and split != a.split:
                continue
            text, trunc = item[0], item[1]
            args.append((book, sec, text, trunc))
            meta.append({"split": split, "book": book, "section": sec["id"], "k": k, "chapter": sec["chapter"]})
        print(f"[{name}] scoring {len(args)} sections (calibrated={calibrate}) with {a.workers} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=a.workers, initializer=init_canonical, initargs=(calibrate,)) as pool:
            scs = list(pool.map(_one, args, chunksize=1))
        recs = []
        for m, s in zip(meta, scs):
            rec = dict(m)
            rec.update(s)
            recs.append(rec)
        ok = [r for r in recs if r.get("ok")]

        def mean_cap(c):
            return round(statistics.mean(r["caps"][c] for r in ok), 4) if ok else None

        tot_att = sum(r["attempted"] for r in ok)
        tot_val = sum(r["valid"] for r in ok)
        tot_err = sum(sum(v if isinstance(v, int) else len(v) for v in (r.get("errors") or {}).values()) if isinstance(r.get("errors"), dict) else len(r.get("errors") or []) for r in ok)
        summ = {
            "method": name,
            "tag": tag,
            "split": a.split,
            "calibrated": calibrate,
            "n": len(recs),
            "n_ok": len(ok),
            "n_fail": len(recs) - len(ok),
            "caps_mean": {c: mean_cap(c) for c in CAPS},
            "overall_raw_mean": round(statistics.mean(r["overall_raw"] for r in ok), 4) if ok else None,
            "overall_rl_mean": round(statistics.mean(r["overall"] for r in ok), 4) if ok else None,
            "trunc_rate": round(sum(1 for r in ok if r["truncated"]) / len(ok), 4) if ok else None,
            "truncated_sections": sum(1 for r in ok if r["truncated"]),
            "valid_card_rate": round(tot_val / max(1, tot_att), 4) if ok else None,
            "violations_per_100_attempted": round(100.0 * tot_err / max(1, tot_att), 2) if ok else None,
        }
        summary[name] = summ
        (outdir / f"{name}.{a.split}.json").write_text(
            json.dumps({"summary": summ, "records": recs}, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summ, ensure_ascii=False, indent=1), flush=True)
    (outdir / f"summary.{a.split}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "| method | " + " | ".join(CAPS) + " | overall_raw | valid_rate | trunc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in resolved:
        if name not in summary:
            continue
        s = summary[name]
        caps = s["caps_mean"]
        lines.append(
            "| " + name + " | " + " | ".join(f"{caps[c]:.3f}" for c in CAPS)
            + f" | {s['overall_raw_mean']:.3f} | {100*s['valid_card_rate']:.1f}% | {s['truncated_sections']}/{s['n_ok']} |"
        )
    (outdir / f"table.{a.split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("WROTE", outdir)


if __name__ == "__main__":
    main()
