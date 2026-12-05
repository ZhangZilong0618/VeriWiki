"""Loss of the distilled compiler on teacher cards it never saw (mech_shu) vs on its training
examples, computed with vLLM prompt logprobs on the served adapter (answer tokens only).
    ${PYTHON:-python} scripts/heldout_loss.py --model sftA_ds --url http://127.0.0.1:8105 --n 30
"""
import argparse
import json
import math
import random
import sys
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

import requests
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ontology"))
from cwc import sft_data  # noqa: E402

TOK = AutoTokenizer.from_pretrained(os.environ.get("CWC_MODEL", str(Path.home() / "models/Qwen3-8B")))


def loss(job):
    url, model, ex = job
    msgs = [{"role": "system", "content": ex["system"]}, {"role": "user", "content": ex["conversations"][0]["value"]}]
    pre = TOK.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full = pre + ex["conversations"][1]["value"] + "<|im_end|>"
    n_pre = len(TOK.encode(pre, add_special_tokens=False))
    ids = TOK.encode(full, add_special_tokens=False)
    if len(ids) > 40000:
        return None
    r = requests.post(url + "/v1/completions", json={"model": model, "prompt": ids, "max_tokens": 1,
                                                    "prompt_logprobs": 0, "temperature": 0}, timeout=3600).json()
    lp = r["choices"][0]["prompt_logprobs"]
    vals = []
    for k in range(n_pre, len(ids)):
        d = lp[k]
        v = d.get(str(ids[k])) if d else None
        if v is not None:
            vals.append(v["logprob"])
    return {"section": ex["meta"]["section"], "book": ex["meta"]["book"], "tokens": len(vals), "loss": -sum(vals) / len(vals)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sftA_ds")
    ap.add_argument("--url", default="http://127.0.0.1:8105")
    ap.add_argument("--train", default="data/sft/foldA_ds/train.json")
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    rng = random.Random(0)
    train = json.loads((ROOT / a.train).read_text(encoding="utf-8"))
    held, _ = sft_data.section_examples("mech_shu", "teacher")
    sets = {"train": rng.sample(train, a.n), "heldout_mech": rng.sample(held, a.n)}
    res = {}
    for name, xs in sets.items():
        with ThreadPoolExecutor(4) as ex:
            rows = [r for r in ex.map(loss, [(a.url, a.model, x) for x in xs]) if r]
        tok = sum(r["tokens"] for r in rows)
        res[name] = {"n": len(rows), "loss_token_weighted": round(sum(r["loss"] * r["tokens"] for r in rows) / tok, 4),
                     "loss_mean_of_examples": round(sum(r["loss"] for r in rows) / len(rows), 4), "rows": rows}
        print(name, {k: v for k, v in res[name].items() if k != "rows"}, flush=True)
    out = ROOT / "runs/sft" / f"heldout_loss_{a.model}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
