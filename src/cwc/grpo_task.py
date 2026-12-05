"""GRPO on one curriculum task (2026-10-26, docs/本体课程化训练方案_v1.md): start from a frozen version, train on the
task's train set, reward = the task's ontology scorer (relations.score / grounding.score). A completion that runs out of
length or that the generation server stopped because it looped (vllm_loopstop) gets reward 0 (= no answer).

GPU layout: GPU0-1 policy (DDP, LoRA continued from the frozen adapter); GPU2-3 trl vllm-serve (data parallel 2)
    CUDA_VISIBLE_DEVICES=2,3 PYTHONPATH=src trl vllm-serve --model $CWC_MODEL --data_parallel_size 2 \
        --port 8000 --logits-processors cwc.vllm_loopstop:LoopStop
    CUDA_VISIBLE_DEVICES=0,1 accelerate launch --num_processes 2 src/cwc/grpo_task.py \
        --task A5-relations --init runs/frozen/v2.0-sft --name rl_A5_v1 --steps 150
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

from datasets import Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cwc import loopstop  # noqa: E402
from cwc.grpo import EOS_IDS, patch_vllm_client  # noqa: E402

T = ROOT / "data" / "tasks"
MAX_COMPLETION = {"A3-grounding": 1024, "A5-relations": 4096}
REWARD_LOG = None
INSTS: list[dict] = []
POOL = None


def _score(a):
    task, idx, text = a
    from cwc.tasks import grounding as G
    from cwc.tasks import relations as R
    inst = INSTS[idx]
    sec = _sections()[(inst["book"], inst["section"])]
    try:
        if task == "A3-grounding":
            return G.score(inst, text, sec)
        return R.score(inst, text, sec, set(inst.get("known", [])))
    except Exception as e:  # noqa: BLE001 - a crashing reward must not kill training; logged
        return {"reward": 0.0, "error": f"{type(e).__name__}: {e}"[:200]}


_SECS = {}


def _sections():
    if not _SECS:
        for b in ("mse_hu", "phys_tian", "mech_shu"):
            for s in json.loads((ROOT / "data/sections" / f"{b}.json").read_text(encoding="utf-8"))["sections"]:
                _SECS[(b, s["id"])] = s
    return _SECS


def _init_worker(task):
    global INSTS
    INSTS = [json.loads(l) for l in (T / task / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    from cwc.tasks import grounding as G
    G.SUPPORT_MIN = json.loads((T / "coverage.json").read_text())["support_min"]


def make_reward(task: str):
    def task_reward(prompts, completions, idx, completion_ids=None, **kw):
        ids_list = completion_ids or [None] * len(completions)
        texts, flags = [], []
        for c, ids in zip(completions, ids_list, strict=True):
            text = c[0]["content"] if isinstance(c, list) else c
            trunc = bool(ids) and len(ids) >= MAX_COMPLETION[task] and ids[-1] not in EOS_IDS
            looped = bool(ids) and loopstop.ends_in_loop(ids)
            flags.append((trunc, looped))
            texts.append("" if trunc or looped else text)
        res = list(POOL.map(_score, [(task, i, t) for i, t in zip(idx, texts)]))
        if REWARD_LOG:
            step = kw["trainer_state"].global_step if kw.get("trainer_state") else None
            with open(REWARD_LOG, "a", encoding="utf-8") as f:
                for i, c, ids, (tr, lp), r in zip(idx, completions, ids_list, flags, res, strict=True):
                    inst = INSTS[i]
                    f.write(json.dumps({"step": step, "idx": i, "book": inst["book"], "section": inst["section"],
                                        "card": inst.get("card"), "n_tokens": len(ids) if ids else None,
                                        "truncated": tr, "looped": lp, **r,
                                        "text": c[0]["content"] if isinstance(c, list) else c}, ensure_ascii=False) + "\n")
        return [r["reward"] for r in res]
    task_reward.__name__ = f"{task}_reward"
    return task_reward


def main():
    global REWARD_LOG, POOL
    patch_vllm_client()
    from peft import LoraConfig, set_peft_model_state_dict
    from safetensors.torch import load_file
    from trl import GRPOConfig, GRPOTrainer
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(MAX_COMPLETION))
    ap.add_argument("--init", required=True, help="frozen version dir (runs/frozen/<name>) with adapter_model.safetensors")
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--prompts_per_device", type=int, default=2, help="prompts per device per optimizer step")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--save_steps", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20261026)
    a = ap.parse_args()
    out = ROOT / "runs" / "grpo" / a.name
    out.mkdir(parents=True, exist_ok=True)
    REWARD_LOG = str(out / "rewards.jsonl")
    _init_worker(a.task)
    POOL = ProcessPoolExecutor(16, initializer=_init_worker, initargs=(a.task,))
    ds = Dataset.from_list([{"prompt": [{"role": "system", "content": x["system"]}, {"role": "user", "content": x["user"]}],
                             "idx": i} for i, x in enumerate(INSTS)]).shuffle(seed=a.seed)
    print(f"{a.task}: {len(ds)} training prompts", flush=True)
    # 2026-10-26: 8 completions per micro-batch ran out of memory at step 0 (relations prompts: median 10.7k,
    # max 23.6k tokens); one completion per micro-batch, the group is accumulated (same 32 completions per step)
    per_dev = 1
    cfg = GRPOConfig(
        output_dir=str(out), max_steps=a.steps, learning_rate=a.lr, lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": 0.1}, warmup_steps=a.warmup,
        per_device_train_batch_size=per_dev, gradient_accumulation_steps=a.G * a.prompts_per_device,
        num_generations=a.G, max_completion_length=MAX_COMPLETION[a.task],
        temperature=0.7, top_p=0.8, top_k=20, beta=0.0, loss_type="dr_grpo", scale_rewards="none",
        mask_truncated_completions=False, bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, ddp_find_unused_parameters=False,
        cast_lm_head_to_fp32=False, logging_steps=1, log_completions=False, save_steps=a.save_steps, report_to="none",
        seed=a.seed, use_vllm=True, vllm_mode="server", vllm_server_host="127.0.0.1", vllm_server_port=8000,
        chat_template_kwargs={"enable_thinking": False}, model_init_kwargs={"dtype": "bfloat16"},
        vllm_importance_sampling_mode="token_truncate",
    )
    trainer = GRPOTrainer(model=os.environ.get("CWC_MODEL", str(Path.home() / "models/Qwen3-8B")), reward_funcs=[make_reward(a.task)],
                          args=cfg, train_dataset=ds,
                          peft_config=LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, target_modules="all-linear",
                                                 task_type="CAUSAL_LM"))
    res = set_peft_model_state_dict(trainer.model, load_file(str(ROOT / a.init / "adapter_model.safetensors")))
    if getattr(res, "unexpected_keys", None):
        raise SystemExit(f"adapter keys did not load: {res.unexpected_keys[:5]}")
    trainer.train()
    trainer.save_model(str(out / "final"))


if __name__ == "__main__":
    main()
