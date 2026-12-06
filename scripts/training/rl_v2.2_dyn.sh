#!/bin/bash
# 2026-10-28: formal dynamic-reward GRPO (~2 days). Scorer A1-A7 + REWARD_BASE/SPAN + weight refresh.
# Gen: GPU2+3 DP=2; train: GPU0+1. Init: global2/final.
set -u
cd "${VERIWIKI_ROOT:-$(pwd)}"
PY="${PYTHON:-python}"; BIN="${VENV_BIN:-$(dirname $(which python))}"
export PATH=$HOME/.local/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src
log(){ echo "$(date "+%F %T") [rl-v2.2-dyn] $*" | tee -a logs/orchestrate.log logs/rl_v2.2-dyn.orchestrate.log; }
RUN=rl_v2.2-dyn
INIT=runs/grpo/rl_v2.2-global2/final
DATA=data/sft/v2
PROBE=runs/data_v2/probe_sections.json
W=runs/grpo/$RUN/weights.json
# ~8.5 min/step with DP=2 → ~300 steps ≈ 42h (about two days wall)
STEPS=${STEPS:-300}
SAVE=${SAVE:-10}
WARMUP=${WARMUP:-10}

[ -f "$INIT/adapter_model.safetensors" ] || { log "missing $INIT"; exit 1; }
[ -f "$PROBE" ] || { log "missing $PROBE"; exit 1; }
[ -f "$DATA/train.json" ] || { log "missing $DATA/train.json"; exit 1; }
if pgrep -f "/envs/rl/bin/python.*cwc/grpo.py" >/dev/null; then log "refusing: grpo already running"; exit 1; fi

mkdir -p runs/grpo/$RUN logs runs/_stages
rm -f runs/_stages/v2.2-dyn.done runs/_stages/v2.2-dyn.failed

# Fresh weights for this run (do not reuse smoke weights)
if [ -f runs/eval_v2/v2.2-global2.json ]; then
  $PY scripts/training/update_weights.py --probe $PROBE --from-eval v2.2-global2 --out $W --step 0 --w-min 0.05 || \
    $PY -c "import json,sys;sys.path.insert(0,'src');from cwc import scorer; json.dump(scorer.DEFAULT_W, open('$W','w'), indent=2)"
else
  $PY -c "import json,sys;sys.path.insert(0,'src');from cwc import scorer; json.dump(scorer.DEFAULT_W, open('$W','w'), indent=2)"
fi
export CWC_WEIGHTS=$PWD/$W
log "initial weights: $(tr -d '\n' < $W | head -c 400)"
log "scorer reward map: REWARD_BASE/SPAN from scorer.py (raw overall -> clip((raw-BASE)/SPAN,0,1))"

log "stopping old gen/reader/eval servers"
for p in 8000 8102 8151 8152 8153 8154; do pgrep -f "port $p( |$)" | xargs -r kill; done
sleep 40

log "starting vLLM gen GPU2+3 DP=2 :8000"
CUDA_VISIBLE_DEVICES=2,3 setsid nohup $BIN/trl vllm-serve --model ${CWC_MODEL:-$HOME/models/Qwen3-8B} --data_parallel_size 2 --gpu_memory_utilization 0.78 --max_model_len 40960 --enable_prefix_caching true --port 8000 --logits-processors cwc.vllm_loopstop:LoopStop > logs/${RUN}_vllm.log 2>&1 < /dev/null &
until curl -sfL -m 5 127.0.0.1:8000/health/ >/dev/null; do sleep 15; done
curl -sf -m 60 "127.0.0.1:8000/server_info?config_format=json" >/dev/null && log "generation server_info OK" || log "server_info still failing"

log "start: from $INIT, reward 3 (scorer+dyn+baseline), $STEPS steps, save every $SAVE, warmup $WARMUP"
CUDA_VISIBLE_DEVICES=0,1 $BIN/accelerate launch --num_processes 2 --mixed_precision bf16 src/cwc/grpo.py --sft $INIT --data $DATA --teacher teacher --name $RUN --reward 3 --exclude_probe $PROBE --weights_out $W --steps $STEPS --save_steps $SAVE --sched cosine_with_min_lr --warmup $WARMUP --lr 2e-5 > logs/${RUN}.log 2>&1
rc=$?
log "GRPO exited ($rc)"
[ $rc -eq 0 ] && touch runs/_stages/v2.2-dyn.done || touch runs/_stages/v2.2-dyn.failed
exit $rc
