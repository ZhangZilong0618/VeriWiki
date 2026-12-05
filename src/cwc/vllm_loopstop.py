"""vLLM logits processor that ends a generation once it loops (2026-10-26), for the RL generation server.

Every 16 generated tokens, if the output ends with the same token passage three times in a row (loopstop.
token_loop_period, period 16-1000 tokens), the next token is forced to <|im_end|>. The trainer's reward sees the
loop again with loopstop.ends_in_loop(completion_ids) and scores the completion as truncated.

    trl vllm-serve --model ... --port 8000  --logits-processors cwc.vllm_loopstop:LoopStop   (PYTHONPATH=src)
"""
from __future__ import annotations

import torch
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor

from cwc.loopstop import CHECK_EVERY_TOKENS, token_loop_period

IM_END = 151645


class LoopStop(AdapterLogitsProcessor):
    def is_argmax_invariant(self) -> bool:
        return False

    def new_req_logits_processor(self, params):
        if params.extra_args and params.extra_args.get("loopstop") is False:
            return None

        def stop_if_looping(output_ids: list[int], logits: torch.Tensor) -> torch.Tensor:
            n = len(output_ids)
            if n and n % CHECK_EVERY_TOKENS == 0 and token_loop_period(output_ids):
                forced = torch.full_like(logits, float("-inf"))
                forced[IM_END] = 0.0
                return forced
            return logits

        return stop_if_looping
