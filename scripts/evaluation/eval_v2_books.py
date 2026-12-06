"""Single-pass compile for full books (phys_tian / mse_hu), same prompt/decoding as eval_v2.py.
Usage:
  PYTHONPATH=src python scripts/eval_v2_books.py --urls http://127.0.0.1:8151,... --model m --tag v2.2-dyn-final --books phys_tian,mse_hu
Writes runs/eval_v2/<tag>.physmse.json (+ .raw.json).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
for _sd in ("scripts", "scripts/data", "scripts/evaluation", "scripts/compile", "scripts/baselines"):
    sys.path.insert(0, str(ROOT / _sd))
import data_v2_build as B  # noqa: E402
import data_v2_pilot as D  # noqa: E402
from cwc import compile as comp  # noqa: E402
from cwc import loopstop  # noqa: E402
from cwc import prompt_v2 as P  # noqa: E402
from cwc import rewards  # noqa: E402

SLIM = P.build_system(slim=True)


def _score(a):
    book, sec, text, trunc = a
    try:
        return rewards.score(
            book, D.chapter_dir(book, sec["chapter"]), sec["id"], text, with_exam=False, truncated=trunc
        )
    except Exception as e:  # noqa: BLE001
        return {"error": type(e).__name__}


def targets(books: list[str]):
    out = []
    for book in books:
        d = json.loads((ROOT / "data/sections" / f"{book}.json").read_text(encoding="utf-8"))
        for s in d["sections"]:
            if not D.chapter_dir(book, s["chapter"]).exists():
                continue
            out.append(("full", book, d["title"], s, d["sections"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urls", required=True)
    ap.add_argument("--model", default="m")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--books", default="phys_tian,mse_hu")
    a = ap.parse_args()
    books = [b.strip() for b in a.books.split(",") if b.strip()]
    urls = itertools.cycle(a.urls.split(","))
    lock = threading.Lock()
    jobs = []
    for split, book, title, s, al in targets(books):
        j = B.job_of(book, title, s, al)
        jobs.append((split, j, 0))

    def gen(t):
        split, j, k = t
        with lock:
            url = next(urls)
        msgs = [{"role": "system", "content": SLIM}, {"role": "user", "content": j["user"]}]
        try:
            return list(
                loopstop.stream_chat(
                    url,
                    {
                        "model": a.model,
                        "messages": msgs,
                        "max_tokens": 16000,
                        "seed": 7 + k,
                        **comp.LOCAL_DECODING,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
            )
        except Exception as e:  # noqa: BLE001
            return [f"ERROR {type(e).__name__}", False, False]

    print(f"jobs={len(jobs)} books={books} tag={a.tag}", flush=True)
    n_urls = len(a.urls.split(","))
    with ThreadPoolExecutor(max_workers=64) as ex:
        outs = list(ex.map(gen, jobs))

    raw_path = ROOT / "runs/eval_v2" / f"{a.tag}.physmse.raw.json"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(json.dumps(outs, ensure_ascii=False), encoding="utf-8")

    records = []
    score_args = []
    meta = []
    for (split, j, k), out in zip(jobs, outs, strict=True):
        if len(out) == 4:
            text, trunc, _, err = out
            if err:
                text = f"ERROR {err}"
                trunc = True
        else:
            text, trunc = (out[0] if out else ""), True
        book = j["book"]
        sec = j["sec"]
        score_args.append((book, sec, text, bool(trunc)))
        meta.append((split, book, sec, k, text, bool(trunc)))

    with ProcessPoolExecutor(max_workers=8) as ex:
        scores = list(ex.map(_score, score_args))

    for (split, book, sec, k, text, trunc), sc in zip(meta, scores, strict=True):
        rec = {
            "split": split,
            "book": book,
            "section": sec["id"],
            "k": k,
            "truncated": trunc,
            "text": text,
        }
        if isinstance(sc, dict):
            rec.update({kk: vv for kk, vv in sc.items() if kk != "text"})
        records.append(rec)

    by_book = {}
    for r in records:
        by_book.setdefault(r["book"], []).append(r)

    def summarize(recs):
        n = len(recs)
        if not n:
            return {}
        def mean(key):
            xs = [r.get(key) for r in recs if isinstance(r.get(key), (int, float))]
            return sum(xs) / len(xs) if xs else None
        return {
            "samples": n,
            "truncated": sum(1 for r in recs if r.get("truncated")),
            "empty": sum(1 for r in recs if not (r.get("text") or "").strip() or str(r.get("text", "")).startswith("ERROR")),
            "rw_total": mean("rw_total"),
            "coverage": mean("coverage"),
            "cards": mean("cards"),
        }

    summary = {b: summarize(rs) for b, rs in by_book.items()}
    summary["all"] = summarize(records)
    out = {"summary": summary, "records": records, "meta": {"tag": a.tag, "books": books, "n_jobs": len(jobs)}}
    out_path = ROOT / "runs/eval_v2" / f"{a.tag}.physmse.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    rewards.rl_mode2()
    rewards.calibrate_v2(D.REF, D.BOOKS + ["mech_shu"])
    rewards.calibrate_cov(D.REF, D.BOOKS + ["mech_shu"])
    main()
