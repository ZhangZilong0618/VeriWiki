#!/bin/bash
# 2026-10-31 Microsoft GraphRAG 3.3.0 per book: init -> setup (input + proxy) -> prompt-tune (Chinese) -> index.
set -u
cd "${VERIWIKI_ROOT:-$(pwd)}"
B=$1
G=${MSGRAPHRAG_BIN:-$HOME/.venvs/msgraphrag/bin}
R=runs/graphrag/msgraphrag_deepseek/$B
log(){ echo "$(date '+%F %T') [msgraphrag $B] $*" | tee -a logs/orchestrate.log logs/graphrag/exams.log; }
mkdir -p $R
[ -f $R/settings.yaml ] || printf "deepseek-v4.1-flash-1017\nQwen3-Embedding-0.6B\n" | $G/graphrag init --root $R --force > /dev/null
$G/python scripts/baselines/strengths_msgraphrag_setup.py $B
( cd $R && $G/graphrag prompt-tune --root . --language Chinese --output prompts ) > logs/graphrag/msgraphrag_tune_$B.log 2>&1
log "prompt-tune done; entity types: $(grep -o 'entity_type: One of the following types: \[[^]]*\]' $R/prompts/extract_graph.txt | head -1)"
t0=$(date +%s)
( cd $R && $G/graphrag index --root . --method standard ) > logs/graphrag/msgraphrag_index_$B.log 2>&1
log "index exit=$? wall=$(( $(date +%s) - t0 ))s"
