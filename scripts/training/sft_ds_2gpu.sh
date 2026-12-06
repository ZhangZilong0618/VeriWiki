#!/bin/bash
# 2026-10-24: foldA_ds on 1 GPU runs ~355 s/step (54 steps ~ 5.3 h). As soon as the sftA compile
# on GPU1 is finished, stop that server and restart foldA_ds on GPUs 0,1 with grad-accum 8
# (same effective batch 2 x 1 x 8 = 16 as the 1-GPU run's 1 x 1 x 16; all else identical).
cd "${VERIWIKI_ROOT:-$(pwd)}"
log(){ echo "$(date "+%F %T") [sft-2gpu] $*" | tee -a logs/orchestrate.log; }
until [ "$(ls runs/sftA/mech_shu/*/_sections/*/done.json 2>/dev/null | wc -l)" -ge 78 ] && ! pgrep -f "tag sftA$" >/dev/null; do sleep 30; done
for p in $(pgrep -f "port 8106"); do kill $p; done
for p in $(pgrep -f "run_sft.sh teacher mse_hu,phys_tian foldA_ds"); do kill $p; done
for p in $(pgrep -f "llamafactory-cli train runs/sft/foldA_ds"); do kill $p; done
sleep 60
while nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F", " '($1==0||$1==1)&&$2>2000{f=1} END{exit !f}'; do sleep 15; done
rm -rf runs/sft/foldA_ds
log "foldA_ds restarted on GPUs 0,1 (GA 8)"
GA=8 bash scripts/training/run_sft.sh teacher mse_hu,phys_tian foldA_ds 0,1 >> logs/chain6.log 2>&1 && log "foldA_ds finished" || log "foldA_ds FAILED"
