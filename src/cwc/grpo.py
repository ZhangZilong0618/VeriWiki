"""Score-based training (GRPO) of the compiler, starting from the imitation-trained LoRA.

Each prompt = one training section (same prompt as compile time). For every
prompt the policy writes G versions of the section's cards; each version is
scored by rewards.score (ontology checks + grounding + quote coverage + section quiz read by
the frozen reader). Generation runs on a separate vLLM server (`trl vllm-serve`).
A completion that runs out of length gets reward 0 and IS trained on (not masked): not stopping
is the main failure of the imitation-trained compiler (2026-10-24).

GPU layout (4x48GB):  GPU0-1 policy training (DDP, LoRA)
                      GPU2-3 trl vllm-serve for generation (data parallel, port 8000)
                      GPU3   also the quiz reader (qwen3-8b, port 8102, small memory share)

    CUDA_VISIBLE_DEVICES=2,3 trl vllm-serve --model $CWC_MODEL --data_parallel_size 2 --port 8000 &
    CUDA_VISIBLE_DEVICES=0,1 accelerate launch --num_processes 2 src/cwc/grpo.py \
        --sft runs/sft/foldA_ds --data data/sft/foldA_ds_v2 --name grpoA_ds --steps 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from datasets import Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cwc import loopstop  # noqa: E402
from cwc import rewards  # noqa: E402
from cwc import scorer  # noqa: E402

REWARD_LOG = None
SECTION_BY = {}


def build_dataset(sft_dir: Path, max_prompt_tokens: int) -> Dataset:
    """Sections whose prompt fits max_prompt_tokens (memory: prompt + completion must fit one 48 GB card)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.environ.get("CWC_MODEL", str(Path.home() / "models/Qwen3-8B")))
    rows = json.loads((sft_dir / "train.json").read_text(encoding="utf-8"))
    data = []
    for r in rows:
        user = r["conversations"][0]["value"]
        if len(tok(r["system"] + user)["input_ids"]) > max_prompt_tokens:
            continue
        data.append({"prompt": [{"role": "system", "content": r["system"]}, {"role": "user", "content": user}],
                     "book": r["meta"]["book"], "section": r["meta"]["section"]})
    return Dataset.from_list(data)


def chapter_dir(teacher: str, book: str, section: str) -> Path:
    data = json.loads((ROOT / "data" / "sections" / f"{book}.json").read_text(encoding="utf-8"))
    ch = next(s["chapter"] for s in data["sections"] if s["id"] == section)
    import re
    return ROOT / "runs" / teacher / book / re.sub(r"[\\/\s]+", "_", ch)


# 2026-10-25: 14000 (compile time allows 16000; teacher answers: max 14208, 90% under 9789 tokens) and prompts
# up to 14000 tokens, so that prompt + completion (<= 28k tokens) fits a training card
MAX_COMPLETION = 14000
EOS_IDS = {151645, 151643}  # Qwen3 <|im_end|>, <|endoftext|>


def _load_sections():
    global SECTION_BY
    if SECTION_BY:
        return SECTION_BY
    for b in ("mse_hu", "phys_tian", "mech_shu"):
        for s in json.loads((ROOT / "data" / "sections" / f"{b}.json").read_text(encoding="utf-8"))["sections"]:
            SECTION_BY[(b, s["id"])] = s
    return SECTION_BY


def make_reward(teacher: str, use_scorer: bool = False):
    """reward 1/2: rewards.score; reward 3: cwc.scorer overall (+ caps logged for dynamic weights)."""
    secs = _load_sections()

    def compile_reward(prompts, completions, book, section, completion_ids=None, **kw):
        out = []
        ids_list = completion_ids or [None] * len(completions)
        for c, b, s, ids in zip(completions, book, section, ids_list, strict=True):
            text = c[0]["content"] if isinstance(c, list) else c
            trunc = bool(ids) and len(ids) >= MAX_COMPLETION and ids[-1] not in EOS_IDS
            # 2026-10-26: the generation server ends a looping completion early (vllm_loopstop); same penalty as truncation
            trunc = trunc or (bool(ids) and loopstop.ends_in_loop(ids))
            try:
                if use_scorer:
                    sec = secs[(b, s)]
                    r = scorer.score(b, sec, text, truncated=trunc)
                    total = float(r["overall"])
                    log_r = {"total": total, "overall": r["overall"], "caps": r["caps"],
                             "errors": r.get("errors"), "attempted": r.get("attempted"),
                             "cards": r.get("cards"), "valid": r.get("valid"),
                             "truncated": r.get("truncated"), "coverage_raw": r.get("coverage_raw")}
                else:
                    r = rewards.score(b, chapter_dir(teacher, b, s), s, text, truncated=trunc)
                    total = float(r["total"])
                    log_r = r
            except Exception as e:  # noqa: BLE001 - a crashing reward must not kill training; logged
                total = 0.0
                log_r = {"total": 0.0, "error": type(e).__name__}
            out.append(total)
            if REWARD_LOG:
                with open(REWARD_LOG, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"book": b, "section": s, "step": kw["trainer_state"].global_step if kw.get("trainer_state") else None,
                                    "n_tokens": len(ids) if ids else None, **log_r, "text": text}, ensure_ascii=False) + "\n")
        return out
    compile_reward.__name__ = "compile_reward"
    return compile_reward


def patch_vllm_client():
    """TRL 1.16 expects vLLM >= 0.22, whose server has /start_weight_update and /finish_weight_update;
    our vLLM 0.19.1 has only /update_weights (which loads the tensors directly). The two calls are
    skipped when the server answers 404. Whether the weights really arrive is checked in the pilot:
    the trainer's and vLLM's log-probabilities of the sampled tokens must agree (the server starts
    from the base model, the trainer from the imitation-trained adapter)."""
    from trl.generation import vllm_client as vc

    def tolerant(path):
        def f(self):
            r = self.session.post(f"{self.base_url}/{path}", json={})
            if r.status_code not in (200, 404):
                raise Exception(f"Request failed: {r.status_code}, {r.text}")
        return f
    vc.VLLMClient._start_weight_update = tolerant("start_weight_update")
    vc.VLLMClient._finish_weight_update = tolerant("finish_weight_update")


def main():
    global REWARD_LOG
    patch_vllm_client()
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True, help="runs/sft/<name> (contains the LoRA adapter)")
    ap.add_argument("--data", required=True, help="data/sft/<name> (training prompts)")
    ap.add_argument("--teacher", default="teacher", help="reference wiki for earlier cards and coverage calibration")
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--G", type=int, default=8)
    # LoRA needs a larger step than full fine-tuning (about 10x); imitation training used 1e-4.
    # 2e-5 for the pilot; lower to 1e-5 if outputs degenerate, raise if reward stays flat (2026-10-25)
    ap.add_argument("--lr", type=float, default=2e-5)
    # pilot: constant after warm-up (too few steps to decay); full run: warm-up ~5% then a cosine
    # decay to 10% of the peak, as in the imitation training
    ap.add_argument("--sched", default="constant_with_warmup", choices=["constant_with_warmup", "cosine_with_min_lr"])
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--max_prompt_tokens", type=int, default=14000)
    ap.add_argument("--save_steps", type=int, default=25)
    ap.add_argument("--per_device", type=int, default=1)
    ap.add_argument("--reward", type=int, default=1, choices=[1, 2, 3], help="2: rewards.rl_mode2; 3: cwc.scorer (+ CWC_WEIGHTS)")
    ap.add_argument("--exclude_probe", default="", help="JSON list of [book,section] to drop from train (fixed probe)")
    ap.add_argument("--weights_out", default="", help="if set with --reward 3, refresh weights every save_steps from rewards.jsonl")
    ap.add_argument("--resume", default="", help="checkpoint dir to resume from; skips --sft adapter load (checkpoint has adapter)")
    a = ap.parse_args()
    out = ROOT / "runs" / "grpo" / a.name
    out.mkdir(parents=True, exist_ok=True)
    REWARD_LOG = str(out / "rewards.jsonl")
    ds = build_dataset(ROOT / a.data, max_prompt_tokens=a.max_prompt_tokens)
    if a.exclude_probe:
        ban = {(b, s) for b, s in json.loads(Path(a.exclude_probe).read_text(encoding="utf-8"))}
        ds = ds.filter(lambda r: (r["book"], r["section"]) not in ban)
        print(f"excluded probe {len(ban)} pairs; {len(ds)} training sections left", flush=True)
    print(f"{len(ds)} training sections with prompt <= {a.max_prompt_tokens} tokens", flush=True)
    if a.reward in (2, 3):
        rewards.rl_mode2()
        rewards.calibrate_v2(a.teacher, sorted(set(ds["book"])))
    else:
        rewards.rl_mode()
    rewards.calibrate_cov(a.teacher, sorted(set(ds["book"])))
    if a.reward == 3 and a.weights_out:
        import os
        os.environ["CWC_WEIGHTS"] = str(Path(a.weights_out).resolve())
        Path(a.weights_out).parent.mkdir(parents=True, exist_ok=True)
        if not Path(a.weights_out).exists():
            # uniform start (= DEFAULT_W file form)
            Path(a.weights_out).write_text(json.dumps(scorer.DEFAULT_W, indent=2), encoding="utf-8")
    cfg = GRPOConfig(
        output_dir=str(out), max_steps=a.steps, learning_rate=a.lr, lr_scheduler_type=a.sched,
        lr_scheduler_kwargs={"min_lr_rate": 0.1} if a.sched == "cosine_with_min_lr" else None,
        warmup_steps=a.warmup, per_device_train_batch_size=a.per_device, gradient_accumulation_steps=a.G // a.per_device,
        num_generations=a.G, max_completion_length=MAX_COMPLETION,
        # 2026-10-25 pilot step 1: at temperature 1.0 with no top-p/top-k the tails of many completions turned
        # into mixed-language garbage; sample as at compile time (Qwen3 non-thinking recommendation)
        temperature=0.7, top_p=0.8, top_k=20, beta=0.0, loss_type="dr_grpo", scale_rewards="none",
        mask_truncated_completions=False, bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False, cast_lm_head_to_fp32=False, logging_steps=1, log_completions=True, num_completions_to_print=0,
        save_steps=a.save_steps, report_to="none", seed=20261024,
        use_vllm=True, vllm_mode="server", vllm_server_host="127.0.0.1", vllm_server_port=8000,
        chat_template_kwargs={"enable_thinking": False},
        # TRL loads a model given by name in float32 unless told otherwise (32 GB for 8B): the cause of the
        # pilot's out-of-memory crashes on 2026-10-25
        model_init_kwargs={"dtype": "bfloat16"},
        # vLLM returns log-probabilities after top-k/top-p, the trainer before: a small per-token gap (mean 0.008)
        # that the default sequence-level correction multiplies over ~13k tokens -> ratio ~1e-12, all sequences
        # masked, zero gradient (pilot step 1, 2026-10-25). Per-token truncated correction instead.
        vllm_importance_sampling_mode="token_truncate",
    )
    trainer = GRPOTrainer(model=os.environ.get("CWC_MODEL", str(Path.home() / "models/Qwen3-8B")), reward_funcs=[make_reward(a.teacher, use_scorer=(a.reward == 3))],
                          args=cfg, train_dataset=ds,
                          peft_config=LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, target_modules="all-linear",
                                                 task_type="CAUSAL_LM"))
    adapter = ROOT / a.sft
    # When --resume is set, the checkpoint already has the adapter + optimizer; do not overwrite from --sft
    if not a.resume and (adapter / "adapter_model.safetensors").exists():  # continue from the imitation-trained adapter
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(trainer.model, load_file(str(adapter / "adapter_model.safetensors")))
    if a.reward == 3 and a.weights_out:
        from transformers import TrainerCallback
        class DynWeights(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step <= 0 or state.global_step % max(1, a.save_steps) != 0:
                    return
                import subprocess
                cmd = [sys.executable, str(ROOT / "scripts/update_weights.py"),
                       "--from-jsonl", REWARD_LOG, "--last-n", "96",
                       "--out", a.weights_out, "--step", str(state.global_step),
                       "--w-min", "0.05", "--alpha", "1.0"]
                subprocess.run(cmd, check=False)
                print(f"[dyn-weights] refreshed at step {state.global_step}: {a.weights_out}", flush=True)
        trainer.add_callback(DynWeights())
    if a.resume:
        print(f"resuming from checkpoint: {a.resume}", flush=True)
        trainer.train(resume_from_checkpoint=a.resume)
    else:
        trainer.train()
    trainer.save_model(str(out / "final"))


if __name__ == "__main__":
    main()
