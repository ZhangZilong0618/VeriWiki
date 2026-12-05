#!/bin/bash
# 2026-10-25: held-out compiles with presence_penalty 1.5 (Qwen's remedy for endless repetition) to separate
# "stops looping" from what RL adds. Same settings as the other local compiles otherwise.
#   e6_pp15     imitation-trained (before RL)   GPU2 now
#   p2_pp15     RL pilot step 10                GPU1, after the plain p2 compile (reuses :8121)
#   base_pp15   original Qwen3-8B               GPU2 now
cd "${VERIWIKI_ROOT:-$(pwd)}"
PY="${PYTHON:-python}"
log(){ echo "$(date "+%F %T") [pp15] $*" >> logs/orchestrate.log; }
chs(){ $PY -c "import json;print(\" \".join(sorted({str(s[\"chapter_index\"]) for s in json.load(open(\"data/sections/$1.json\"))[\"sections\"]},key=int)))"; }
serve(){ # gpu port lora-path-or-empty
  local lora=""; [ -n "$3" ] && lora="--enable-lora --max-lora-rank 32 --lora-modules m=$PWD/$3"
  CUDA_VISIBLE_DEVICES=$1 setsid nohup $PY -m vllm.entrypoints.cli.main serve ${CWC_MODEL:-$HOME/models/Qwen3-8B} --served-model-name base $lora \
    --host 127.0.0.1 --port $2 --gpu-memory-utilization 0.90 --max-model-len 40960 > logs/vllm_pp_$2.log 2>&1 < /dev/null &
  until curl -sf -m 5 127.0.0.1:$2/v1/models >/dev/null; do sleep 15; done
}
run(){ # tag port model
  log "compiling mech_shu: $1 (port $2, presence 1.5)"
  local pids=""
  for ci in $(chs mech_shu); do CWC_PRESENCE=1.5 CWC_LOCAL_URL=http://127.0.0.1:$2/v1/chat/completions \
    $PY src/cwc/compile.py mech_shu --chapters $ci --workers 1 --model local:$3 --repair 0 --tag $1 >> logs/ch/$1_$ci.log 2>&1 & pids="$pids $!"; done
  wait $pids
  $PY src/cwc/eval_compiler.py --tag $1 --books mech_shu >> logs/pp15.log 2>&1
  log "$1 compiled: $(tail -1 logs/pp15.log | cut -c1-250)"
  touch runs/_stages/$1.compiled
}
# e6 + presence 1.5 already compiled as sftA_e6_pp15 (compile_e6.sh)
( while [ ! -f runs/_stages/grpo_pilot2.compiled ]; do sleep 60; done; run p2_pp15 8121 m; pgrep -f "port 812[1]" | xargs -r kill ) &
( serve 2 8132 ""; run base_pp15 8132 base; pgrep -f "port 813[2]" | xargs -r kill ) &
wait
log "all presence-1.5 compiles done"
touch runs/_stages/pp15.done
