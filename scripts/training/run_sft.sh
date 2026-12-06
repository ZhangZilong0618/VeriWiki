#!/bin/bash
# usage: scripts/training/run_sft.sh <teacher_tag> <train_books_csv> <name> <gpus>
set -e
cd "${VERIWIKI_ROOT:-$(pwd)}"
export PATH=${FT_BIN:-$HOME/.venvs/ft/bin}:$PATH   # torchrun lives in the ft env
TAG=$1; BOOKS=$2; NAME=$3; GPUS=${4:-0,1}
D=data/sft/$NAME; O=runs/sft/$NAME
[ -f $D/train.json ] || ${PYTHON:-python} src/cwc/sft_data.py --teacher $TAG --train $BOOKS --out $D
mkdir -p $O
sed -e "s#DATASET_DIR#$PWD/$D#" -e "s#OUTPUT_DIR#$PWD/$O#" -e "s#gradient_accumulation_steps: 8#gradient_accumulation_steps: ${GA:-8}#" configs/sft_qwen3_8b.yaml > $O/config.yaml
NP=$(echo $GPUS | tr ',' '\n' | wc -l)
CUDA_VISIBLE_DEVICES=$GPUS FORCE_TORCHRUN=1 NPROC_PER_NODE=$NP ${FT_BIN:-$HOME/.venvs/ft/bin}/llamafactory-cli train $O/config.yaml > $O/train.log 2>&1
echo SFT_DONE $NAME
