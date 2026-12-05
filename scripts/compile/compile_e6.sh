#!/bin/bash
# 2026-10-25: held-out compiles of the RL starting point (foldA_ds_e6), once plain (GPU3, :8131) and once with
# presence_penalty 1.5 (GPU0, :8132), single shot, to compare card quality with the RL adapter (grpo_pilot2).
cd "${VERIWIKI_ROOT:-$(pwd)}"
PY="${PYTHON:-python}"
log(){ echo "$(date "+%F %T") [e6-compile] $*" >> logs/orchestrate.log; }
chs(){ $PY -c "import json;print(\" \".join(sorted({str(s[\"chapter_index\"]) for s in json.load(open(\"data/sections/$1.json\"))[\"sections\"]},key=int)))"; }
while [ ! -f runs/_stages/presence_test.done ]; do sleep 60; done; sleep 40
for x in "2 8131"; do set -- $x
  CUDA_VISIBLE_DEVICES=$1 setsid nohup $PY -m vllm.entrypoints.cli.main serve ${CWC_MODEL:-$HOME/models/Qwen3-8B} --served-model-name base \
    --enable-lora --max-lora-rank 32 --lora-modules e6=$PWD/runs/sft/foldA_ds_e6 --host 127.0.0.1 --port $2 \
    --gpu-memory-utilization 0.90 --max-model-len 40960 > logs/vllm_e6_$2.log 2>&1 < /dev/null &
done
for p in 8131; do until curl -sf -m 5 127.0.0.1:$p/v1/models >/dev/null; do sleep 15; done; done
log "compiling mech_shu with foldA_ds_e6: plain and presence_penalty 1.5, one server on GPU2 (GPU0/3 grading)"
pids=""
for ci in $(chs mech_shu); do
  CWC_LOCAL_URL=http://127.0.0.1:8131/v1/chat/completions $PY src/cwc/compile.py mech_shu --chapters $ci --workers 1 --model local:e6 --repair 0 --tag sftA_e6 >> logs/ch/sftA_e6_$ci.log 2>&1 & pids="$pids $!"
  CWC_PRESENCE=1.5 CWC_LOCAL_URL=http://127.0.0.1:8131/v1/chat/completions $PY src/cwc/compile.py mech_shu --chapters $ci --workers 1 --model local:e6 --repair 0 --tag sftA_e6_pp15 >> logs/ch/sftA_e6_pp15_$ci.log 2>&1 & pids="$pids $!"
done
wait $pids
for t in sftA_e6 sftA_e6_pp15; do $PY src/cwc/eval_compiler.py --tag $t --books mech_shu >> logs/e6c_$t.log 2>&1; log "$t compiled: $(tail -1 logs/e6c_$t.log | cut -c1-300)"; done
touch runs/_stages/e6_compiles.done
