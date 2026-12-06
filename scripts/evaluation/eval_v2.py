"""Single-pass evaluation of the v2 compiler (2026-10-26): no repair, no post-processing.
  dev   : the 10% of the training books' sections held out from the v2 data (2 samples each)
  test  : the held-out book mech_shu (all sections, 1 sample each)
Prompt = what the model was trained on (slim system, v2 user prompt; earlier cards of the chapter from the teacher wiki).

    PYTHONPATH=src python scripts/eval_v2.py --urls http://127.0.0.1:8151,... --model m --tag sft_v2  -> runs/eval_v2/<tag>.json
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import statistics
import sys
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
for _sd in ("scripts", "scripts/data", "scripts/evaluation", "scripts/compile", "scripts/baselines"):
    sys.path.insert(0, str(ROOT / _sd))
import data_v2_build as B  # noqa: E402
import data_v2_pilot as D  # noqa: E402
from cwc import compile as comp  # noqa: E402
from cwc import prompt_v2 as P  # noqa: E402
from cwc import loopstop  # noqa: E402
from cwc import rewards  # noqa: E402

SLIM = P.build_system(slim=True)


def _score(a):
    """The training reward's own parts (same numbers as the earlier evaluations: r_valid = share of valid cards)."""
    book, sec, text, trunc = a
    try:
        return rewards.score(book, D.chapter_dir(book, sec["chapter"]), sec["id"], text, with_exam=False, truncated=trunc)
    except Exception as e:  # noqa: BLE001
        return {"error": type(e).__name__}


def targets():
    dev = {tuple(x) for x in json.loads((ROOT / "runs/data_v2/dev_sections.json").read_text())}
    out = []
    for book in ["mse_hu", "phys_tian", "mech_shu"]:
        d = json.loads((ROOT / "data/sections" / f"{book}.json").read_text(encoding="utf-8"))
        for s in d["sections"]:
            if not D.chapter_dir(book, s["chapter"]).exists():
                continue
            if book == "mech_shu" or (book, s["id"]) in dev:
                out.append(("test" if book == "mech_shu" else "dev", book, d["title"], s, d["sections"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urls", required=True)
    ap.add_argument("--model", default="m")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    urls = itertools.cycle(a.urls.split(","))
    lock = threading.Lock()
    jobs = []
    for split, book, title, s, al in targets():
        j = B.job_of(book, title, s, al)
        for k in range(2 if split == "dev" else 1):
            jobs.append((split, j, k))

    def gen(t):
        split, j, k = t
        with lock:
            url = next(urls)
        msgs = [{"role": "system", "content": SLIM}, {"role": "user", "content": j["user"]}]
        try:  # streamed: a looping output is stopped early and counted as truncated (loopstop.py)
            return list(loopstop.stream_chat(url, {"model": a.model, "messages": msgs, "max_tokens": 16000, "seed": 7 + k,
                                                    **comp.LOCAL_DECODING, "chat_template_kwargs": {"enable_thinking": False}}))
        except Exception as e:  # noqa: BLE001
            return [f"ERROR {type(e).__name__}", False, False]

    raw = ROOT / "runs" / "eval_v2" / f"{a.tag}.raw.json"
    if raw.exists():  # generation is the expensive part: keep it, score again if needed
        outs = [(x[0], x[1]) for x in json.loads(raw.read_text(encoding="utf-8"))]  # [text, truncated(, looped)]
    else:
        with ThreadPoolExecutor(64) as ex:
            full = list(ex.map(gen, jobs))
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text(json.dumps(full, ensure_ascii=False), encoding="utf-8")
        outs = [(x[0], x[1]) for x in full]
    with ProcessPoolExecutor(40) as pool:
        mets = list(pool.map(D._ev, [(j["book"], j["sec"], o if not tr else o, tr) for (_, j, _), (o, tr) in zip(jobs, outs)]))
        scs = list(pool.map(_score, [(j["book"], j["sec"], o, tr) for (_, j, _), (o, tr) in zip(jobs, outs)]))
    recs = [{"split": s, "book": j["book"], "section": j["sec"]["id"], "k": k, **m,
             **{f"rw_{x}": sc.get(x) for x in ("r_valid", "r_ground", "r_cov", "r_link", "r_complete", "total")}, "text": o}
            for (s, j, k), (o, _), m, sc in zip(jobs, outs, mets, scs)]
    summ = {}
    for split in ("dev", "test"):
        rs = [r for r in recs if r["split"] == split]
        fin = [r for r in rs if r["cards"] and not r["truncated"]]
        cards = sum(r["cards"] for r in fin) or 1
        bad = collections.Counter(v["id"] for r in fin for v in r.get("viol_list", []))
        summ[split] = {
            "samples": len(rs), "truncated": sum(r["truncated"] for r in rs), "empty": sum(not r["cards"] for r in rs),
            "fully_valid_share": round(sum(1 for r in fin if not r["violations"]) / len(rs), 3),
            "violations_per_100_cards": round(100 * sum(r["violations"] for r in fin) / cards, 1),
            "by_rule_per_100_cards": {k: round(100 * v / cards, 1) for k, v in bad.most_common(12)},
            **{k: round(statistics.mean(r[k] for r in fin), 3) for k in
               ("cards", "complete", "coverage", "typed_links_per_card", "related_to_share", "key_point_share", "quote_len") if fin},
            **{k: round(statistics.mean(r[k] or 0 for r in rs), 4) for k in
               ("rw_r_valid", "rw_r_ground", "rw_r_cov", "rw_r_link", "rw_r_complete", "rw_total")},
        }
    out = ROOT / "runs" / "eval_v2"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.tag}.json").write_text(json.dumps({"summary": summ, "records": recs}, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    rewards.rl_mode2()
    rewards.calibrate_v2(D.REF, D.BOOKS + ["mech_shu"])  # reference levels from the teacher wiki of each book
    rewards.calibrate_cov(D.REF, D.BOOKS + ["mech_shu"])
    main()
