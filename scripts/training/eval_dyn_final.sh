#!/bin/bash
# Eval rl_v2.2-dyn/final with the same 4-GPU one-shot compile pipeline as v2.2-dyn-ckpt160 / global2.
set -u
cd "${VERIWIKI_ROOT:-$(pwd)}"
PY="${PYTHON:-python}"
BIN="${VENV_BIN:-$(dirname $(which python))}"
export PATH=$HOME/.local/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src
NEW=v2.2-dyn-final
ADAPTER=$PWD/runs/grpo/rl_v2.2-dyn/final
log(){ echo "$(date "+%F %T") [eval-$NEW] $*" | tee -a logs/orchestrate.log; }

[ -f "$ADAPTER/adapter_model.safetensors" ] || { log "missing adapter $ADAPTER"; exit 1; }

log "free leftover training/eval servers"
for p in 8000 8102 8151 8152 8153 8154; do
  pgrep -af "port $p( |$)|--port $p( |$)" | grep -E "vllm|trl" || true
  pgrep -f "port $p( |$)" | xargs -r kill 2>/dev/null || true
  pgrep -f -- "--port $p( |$)" | xargs -r kill 2>/dev/null || true
done
pkill -f "vllm.entrypoints.cli.main serve.*/Qwen3-8B.*port 8000" 2>/dev/null || true
pkill -f "vllm serve.*/Qwen3-8B.*port 8102" 2>/dev/null || true
# kill leftover training vLLM tree if still up
kill 411505 2>/dev/null || true
sleep 45
# force free if still holding GPU mem
for p in 8000 8151 8152 8153 8154; do
  pgrep -f "--port $p( |$)|port $p( |$)" | xargs -r kill -9 2>/dev/null || true
done
sleep 10
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tee -a logs/orchestrate.log

log "starting 4 LoRA eval servers on $ADAPTER"
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i setsid nohup $BIN/vllm serve ${CWC_MODEL:-$HOME/models/Qwen3-8B} --served-model-name qwen3-8b \
    --enable-lora --max-lora-rank 32 --lora-modules m=$ADAPTER --host 127.0.0.1 --port 815$((i+1)) \
    --gpu-memory-utilization 0.85 --max-model-len 32768 \
    > logs/eval_${NEW}_vllm$i.log 2>&1 < /dev/null &
done
for i in 1 2 3 4; do
  until curl -sf -m 5 127.0.0.1:815$i/v1/models >/dev/null; do sleep 15; done
  log "port 815$i ready"
done

U=http://127.0.0.1:8151,http://127.0.0.1:8152,http://127.0.0.1:8153,http://127.0.0.1:8154
log "eval_v2 start"
$PY scripts/eval_v2.py --urls $U --model m --tag $NEW > logs/eval_${NEW}.log 2>&1
rc1=$?
log "eval_v2 exited ($rc1)"
log "eval_v2_metrics start"
$PY scripts/eval_v2_metrics.py $NEW > logs/eval_cards_${NEW}.log 2>&1
rc2=$?
log "eval_v2_metrics exited ($rc2)"
log "summary: $(python3 -c "import json;d=json.load(open(\"runs/eval_v2/$NEW.json\"));print(json.dumps(d.get(\"summary\",{}),ensure_ascii=False)[:800])" 2>/dev/null)"
log "cards: $(grep -h "^$NEW" logs/eval_cards_${NEW}.log | cut -c1-500)"

# write QUICK_EVAL note
python3 - <<PY
import json
from pathlib import Path
from datetime import datetime, timezone, timedelta
CST = timezone(timedelta(hours=8))
tag = "v2.2-dyn-final"
d = json.load(open(f"runs/eval_v2/{tag}.json"))
s = d.get("summary", {}).get("test", d.get("summary", {}))
# cards log
cards = Path(f"logs/eval_cards_{tag}.log").read_text(errors="replace")
line = next((ln for ln in cards.splitlines() if ln.startswith(tag)), "")
now = datetime.now(CST).strftime("%Y-%m-%d %H:%M CST")
txt = f"""QUICK EVAL — rl_v2.2-dyn final
========================================
When (Asia/Shanghai): {now}
Tag: {tag}
Adapter: runs/grpo/rl_v2.2-dyn/final
Outputs:
  runs/eval_v2/{tag}.json
  runs/eval_v2/{tag}.raw.json
  runs/eval_v2/{tag}.cards.json
  logs/eval_{tag}.log
  logs/eval_cards_{tag}.log

summary.test: {json.dumps(s, ensure_ascii=False)[:600]}
cards: {line[:500]}
"""
Path("runs/grpo/rl_v2.2-dyn/QUICK_EVAL_FINAL.txt").write_text(txt)
print(txt)
PY

# shut servers
for p in 8151 8152 8153 8154; do
  pgrep -f "--port $p( |$)" | xargs -r kill 2>/dev/null || true
done
sleep 5
mkdir -p runs/_stages
touch runs/_stages/${NEW}.eval.done
log "done"
