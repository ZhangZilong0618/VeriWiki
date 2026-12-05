#!/bin/bash
# 2026-10-30: matched FIXED-weight arm for the fixed-vs-dynamic A/B (paper RQ4).
# Identical to rl_v2.2_dyn.sh (same init global2/final, data, probe exclusion, scorer = reward 3 with
# REWARD_BASE/SPAN, seed, LR schedule for 300 steps, warmup 10, save every 10) EXCEPT: no --weights_out,
# CWC_WEIGHTS unset -> scorer.DEFAULT_W for the whole run. Compare checkpoint-160 with rl_v2.2-dyn/checkpoint-160.
# Gen: GPU2+3 DP=2; train: GPU0+1.
set -u
cd "${VERIWIKI_ROOT:-$(pwd)}"
PY="${PYTHON:-python}"; BIN="${VENV_BIN:-$(dirname $(which python))}"
export PATH=$HOME/.local/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src
unset CWC_WEIGHTS
log(){ echo "$(date "+%F %T") [rl-v2.2-fixed] $*" | tee -a logs/orchestrate.log logs/rl_v2.2-fixed.orchestrate.log; }
RUN=rl_v2.2-fixed
INIT=runs/grpo/rl_v2.2-global2/final
DATA=data/sft/v2
PROBE=runs/data_v2/probe_sections.json
STEPS=${STEPS:-300}
SAVE=${SAVE:-10}
WARMUP=${WARMUP:-10}

[ -f "$INIT/adapter_model.safetensors" ] || { log "missing $INIT"; exit 1; }
[ -f "$PROBE" ] || { log "missing $PROBE"; exit 1; }
[ -f "$DATA/train.json" ] || { log "missing $DATA/train.json"; exit 1; }
if pgrep -f "/envs/rl/bin/python.*cwc/grpo" >/dev/null; then log "refusing: grpo already running"; exit 1; fi

mkdir -p runs/grpo/$RUN logs runs/_stages
rm -f runs/_stages/v2.2-fixed.done runs/_stages/v2.2-fixed.failed
{
  echo "# rl_v2.2-fixed — matched fixed-weight arm (2026-10-30)"
  echo "A/B partner: runs/grpo/rl_v2.2-dyn (same command, plus --weights_out = dynamic weights)."
  echo "Weights: scorer.DEFAULT_W, never changed: $($PY -c "import sys;sys.path.insert(0,'src');from cwc import scorer;print(scorer.DEFAULT_W)")"
  echo "Init: $INIT; data: $DATA; probe excluded: $PROBE; steps (schedule): $STEPS; save: $SAVE; warmup: $WARMUP; lr 2e-5 cosine_with_min_lr; seed 20261024 (grpo.py)"
  echo "Code: git $(git rev-parse --short HEAD) + uncommitted diff sha256 $(git diff src/cwc | sha256sum | cut -c1-16)"
  for f in src/cwc/grpo.py src/cwc/scorer.py src/cwc/rewards.py ontology/validate.py; do echo "  $f $(sha256sum $f | cut -c1-16)"; done
  echo "Started: $(date '+%F %T %Z')"
} > runs/grpo/$RUN/README.md
log "weights: DEFAULT_W (fixed), CWC_WEIGHTS unset"

log "stopping old gen/reader/eval servers"
for p in 8000 8102 8151 8152 8153 8154; do pgrep -f "port $p( |$)" | xargs -r kill; done
sleep 40

log "starting vLLM gen GPU2+3 DP=2 :8000"
CUDA_VISIBLE_DEVICES=2,3 setsid nohup $BIN/trl vllm-serve --model ${CWC_MODEL:-$HOME/models/Qwen3-8B} --data_parallel_size 2 --gpu_memory_utilization 0.78 --max_model_len 40960 --enable_prefix_caching true --port 8000 --logits-processors cwc.vllm_loopstop:LoopStop > logs/${RUN}_vllm.log 2>&1 < /dev/null &
until curl -sfL -m 5 127.0.0.1:8000/health/ >/dev/null; do sleep 15; done
curl -sf -m 60 "127.0.0.1:8000/server_info?config_format=json" >/dev/null && log "generation server_info OK" || log "server_info still failing"

log "start: from $INIT, reward 3 (scorer, FIXED DEFAULT_W), $STEPS-step schedule, save every $SAVE, warmup $WARMUP"
CUDA_VISIBLE_DEVICES=0,1 $BIN/accelerate launch --num_processes 2 --mixed_precision bf16 src/cwc/grpo.py --sft $INIT --data $DATA --teacher teacher --name $RUN --reward 3 --exclude_probe $PROBE --steps $STEPS --save_steps $SAVE --sched cosine_with_min_lr --warmup $WARMUP --lr 2e-5 > logs/${RUN}.log 2>&1
rc=$?
log "GRPO exited ($rc)"
[ $rc -eq 0 ] && touch runs/_stages/v2.2-fixed.done || touch runs/_stages/v2.2-fixed.failed
exit $rc
