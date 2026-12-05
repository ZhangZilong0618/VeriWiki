#!/bin/bash
# 2026-10-25: second held-out fold (train mech_shu + phys_tian, hold out mse_hu), same recipe as the fold-A
# compiler that RL started from: imitation 3 epochs lr 1e-4, then 3 more epochs lr 5e-5 from that adapter
# (fold A's first stage used the uncleaned data; here both stages use the cleaned v2 data). GPU2 only (idle).
cd "${VERIWIKI_ROOT:-$(pwd)}"
PY="${PYTHON:-python}"
log(){ echo "$(date "+%F %T") [foldB] $*" >> logs/orchestrate.log; }
D=data/sft/foldB_ds_v2
[ -f $D/train.json ] || $PY src/cwc/sft_data.py --teacher teacher --train mech_shu,phys_tian --out $D >> logs/foldB.log 2>&1
log "data: $(python3 -c "import json;print(len(json.load(open('$D/train.json'))))") examples; stage 1 (3 epochs, lr 1e-4) on GPU2"
export PATH=${FT_BIN:-$HOME/.venvs/ft/bin}:$PATH
for st in 1 2; do
  O=runs/sft/foldB_ds_s$st; mkdir -p $O
  sed -e "s#dataset_dir: .*#dataset_dir: $PWD/$D#" -e "s#output_dir: .*#output_dir: $PWD/$O#" \
      -e "s#gradient_accumulation_steps: .*#gradient_accumulation_steps: 16#" runs/sft/foldA_ds/config.yaml > $O/config.yaml
  if [ $st = 2 ]; then
    sed -i -e "s#learning_rate: .*#learning_rate: 5.0e-5#" -e "s#^finetuning_type: lora#finetuning_type: lora\nadapter_name_or_path: $PWD/runs/sft/foldB_ds_s1#" $O/config.yaml
  fi
  CUDA_VISIBLE_DEVICES=2 FORCE_TORCHRUN=1 NPROC_PER_NODE=1 ${FT_BIN:-$HOME/.venvs/ft/bin}/llamafactory-cli train $O/config.yaml > $O/train.log 2>&1 \
    && log "stage $st done ($(grep -o '"train_loss": [0-9.]*' $O/train_results.json))" || { log "stage $st FAILED"; exit 1; }
done
touch runs/_stages/foldB_sft.done
