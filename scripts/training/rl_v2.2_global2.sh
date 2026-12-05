#!/bin/bash
# 2026-10-27: continue global GRPO from rl_v2.2-global/final (after 20-step pilot).
# Run name: rl_v2.2-global2. Default 50 steps.
set -u
cd "${VERIWIKI_ROOT:-$(pwd)}"
PY="${PYTHON:-python}"; BIN="${VENV_BIN:-$(dirname $(which python))}"
export PATH=$HOME/.local/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src
log(){ echo "$(date "+%F %T") [rl-v2.2-global2] $*" >> logs/orchestrate.log; }
RUN=rl_v2.2-global2
INIT=runs/grpo/rl_v2.2-global/final
DATA=data/sft/v2
STEPS=${STEPS:-50}
SAVE=${SAVE:-10}

[ -f "$INIT/adapter_model.safetensors" ] || { log "missing $INIT adapter"; exit 1; }
[ -f "$DATA/train.json" ] || { log "missing $DATA/train.json"; exit 1; }
if pgrep -f "/envs/rl/bin/python.*cwc/grpo.py" >/dev/null; then log "refusing: grpo already running"; exit 1; fi

log "stopping old gen/reader servers"
for p in 8000 8102; do pgrep -f "port $p( |$)" | xargs -r kill; done
pgrep -f "port 815[1-4]" | xargs -r kill
sleep 40

log "starting vLLM gen GPU2 :8000 (max_model_len 40960) + quiz reader GPU3 :8102"
CUDA_VISIBLE_DEVICES=2 setsid nohup $BIN/trl vllm-serve --model ${CWC_MODEL:-$HOME/models/Qwen3-8B}   --gpu_memory_utilization 0.78 --max_model_len 40960 --enable_prefix_caching true --port 8000   --logits-processors cwc.vllm_loopstop:LoopStop > logs/${RUN}_vllm.log 2>&1 < /dev/null &
CUDA_VISIBLE_DEVICES=3 setsid nohup $BIN/vllm serve ${CWC_MODEL:-$HOME/models/Qwen3-8B} --served-model-name qwen3-8b   --host 127.0.0.1 --port 8102 --gpu-memory-utilization 0.40 --max-model-len 12288   > logs/${RUN}_reader.log 2>&1 < /dev/null &
until curl -sf -m 5 127.0.0.1:8102/v1/models >/dev/null; do sleep 15; done
until curl -sfL -m 5 127.0.0.1:8000/health/ >/dev/null; do sleep 15; done
curl -sf -m 60 "127.0.0.1:8000/server_info?config_format=json" >/dev/null && log "generation server_info OK" || log "server_info still failing"

log "start: from $INIT, data $DATA, reward 2, $STEPS steps, save every $SAVE"
CUDA_VISIBLE_DEVICES=0,1 $BIN/accelerate launch --num_processes 2 --mixed_precision bf16 src/cwc/grpo.py   --sft $INIT --data $DATA --teacher teacher --name $RUN --reward 2   --steps $STEPS --save_steps $SAVE --sched cosine_with_min_lr --warmup 3 --lr 2e-5   > logs/${RUN}.log 2>&1
rc=$?
log "GRPO exited ($rc)"
[ $rc -eq 0 ] && touch runs/_stages/v2.2-global2.done || touch runs/_stages/v2.2-global2.failed
exit $rc
