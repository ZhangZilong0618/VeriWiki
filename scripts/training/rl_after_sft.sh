#!/bin/bash
# 2026-10-25: after the continued imitation training and its loop test, start the GRPO pilot from the adapter
# that stopped on its own most often (final or one of its epoch checkpoints).
cd "${VERIWIKI_ROOT:-$(pwd)}"
PY="${PYTHON:-python}"; BIN="${VENV_BIN:-$(dirname $(which python))}"
export PATH=$HOME/.local/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log(){ echo "$(date "+%F %T") [rl-pilot2] $*" >> logs/orchestrate.log; }
while [ ! -f runs/_stages/sft_more.done ]; do sleep 60; done
BEST=$($PY - <<'PYEOF'
import json
best = None
for line in open("logs/ckpt_loops_e6.map"):
    port, path = line.split()
    f = f"runs/ckpt_loops/e6_port{port}.json"
    try:
        s = json.load(open(f))["summary"]
    except FileNotFoundError:
        continue
    n = s["heldout"]["stop"] + s["train"]["stop"]
    if best is None or n > best[0]:
        best = (n, path)
print(best[1])
PYEOF
)
for p in 8110 8111 8112; do pgrep -f "port $p" | xargs -r kill; done
sleep 40
log "starting pilot from $BEST (most self-stopping in the loop test); looped samples get partial credit 0.3"
CUDA_VISIBLE_DEVICES=2 setsid nohup $BIN/trl vllm-serve --model ${CWC_MODEL:-$HOME/models/Qwen3-8B} \
  --gpu_memory_utilization 0.78 --max_model_len 40960 --enable_prefix_caching true --port 8000 > logs/rl_vllm.log 2>&1 < /dev/null &
CUDA_VISIBLE_DEVICES=3 setsid nohup $BIN/vllm serve ${CWC_MODEL:-$HOME/models/Qwen3-8B} --served-model-name qwen3-8b --host 127.0.0.1 --port 8102 \
  --gpu-memory-utilization 0.40 --max-model-len 12288 > logs/rl_reader.log 2>&1 < /dev/null &
until curl -sf -m 5 127.0.0.1:8102/v1/models >/dev/null; do sleep 15; done
until curl -sfL -m 5 127.0.0.1:8000/health/ >/dev/null; do sleep 15; done
mkdir -p runs/grpo/grpo_pilot2
CUDA_VISIBLE_DEVICES=0,1 $BIN/accelerate launch --num_processes 2 --mixed_precision bf16 src/cwc/grpo.py \
  --sft $BEST --data data/sft/foldA_ds_v2 --name grpo_pilot2 --steps 10 --save_steps 5 > logs/grpo_pilot2.log 2>&1
log "GRPO pilot2 exited ($?)"
touch runs/_stages/grpo_pilot2.end
