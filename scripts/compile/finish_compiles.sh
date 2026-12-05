#!/bin/bash
# After the page-range crash (2026-10-24): wait for running compiles, then resume each book
# once more with the fixed checker (finished sections are skipped), then mark stages done.
cd "${VERIWIKI_ROOT:-$(pwd)}"
PY="${PYTHON:-python}"; ST=runs/_stages
log(){ echo "$(date '+%F %T') [finish] $*" | tee -a logs/orchestrate.log; }
for p in $(pgrep -f "bash scripts/teacher32_par.sh"); do kill $p; done   # its 'wait' would mark done too early
$PY src/cwc/compile.py mech_shu --workers 16 --model local:qwen3-32b --repair 1 --tag teacher32 >> logs/teacher32_mech_shu.log 2>&1
while pgrep -f "compile.py .* --tag teacher32" >/dev/null; do sleep 60; done
for b in mech_shu mse_hu phys_tian; do $PY src/cwc/compile.py $b --workers 16 --model local:qwen3-32b --repair 1 --tag teacher32 >> logs/teacher32_$b.log 2>&1; done
touch $ST/teacher32.done; log "teacher32 complete"
while pgrep -f "compile.py .* --tag student0" >/dev/null; do sleep 60; done
for b in mech_shu phys_tian mse_hu; do $PY src/cwc/compile.py $b --workers 12 --model local:qwen3-8b --repair 0 --tag student0 >> logs/student0_compile.log 2>&1; done
touch $ST/student0.done; log "student0 complete"
