#!/bin/bash
# 2026-10-25: compile the held-out book once (no resampling) with the RL pilot's final adapter, on the server
# that already serves it for the loop test (GPU1, :8121). Same settings as the sftA_ds compile.
cd "${VERIWIKI_ROOT:-$(pwd)}"
PY="${PYTHON:-python}"
log(){ echo "$(date "+%F %T") [p2-compile] $*" >> logs/orchestrate.log; }
chs(){ $PY -c "import json;print(\" \".join(sorted({str(s[\"chapter_index\"]) for s in json.load(open(\"data/sections/$1.json\"))[\"sections\"]},key=int)))"; }
grep -q "8121 runs/grpo/grpo_pilot2/final" logs/ckpt_loops_p2.map || { log "8121 is not the final adapter; abort"; exit 1; }
log "compiling mech_shu with the RL pilot adapter (final, step 10) on GPU1"
export CWC_LOCAL_URL=http://127.0.0.1:8121/v1/chat/completions
pids=""
for ci in $(chs mech_shu); do $PY src/cwc/compile.py mech_shu --chapters $ci --workers 1 --model local:m --repair 0 --tag grpo_pilot2 >> logs/ch/grpo_pilot2_$ci.log 2>&1 & pids="$pids $!"; done
wait $pids
$PY src/cwc/eval_compiler.py --tag grpo_pilot2 --books mech_shu >> logs/p2.log 2>&1
log "grpo_pilot2 compiled: $(tail -1 logs/p2.log | cut -c1-300)"
touch runs/_stages/grpo_pilot2.compiled
