# Reproducing the paper

Every number and figure in the manuscript is reproducible from this repository.
Commands below assume the environment described in the top-level `README.md`.

---

## 0. Environment

```bash
export CWC_SECRETS=~/.veriwiki/llm.env
export CWC_MODEL=/path/to/Qwen3-8B
export CWC_EMBED_MODEL=/path/to/Qwen3-Embedding-0.6B
export PYTHONPATH=src
```

Hardware used in the paper: 4 × NVIDIA RTX 5880 Ada (48 GB). Generation used
2 data-parallel vLLM servers; training used 2 bf16 GPUs.

---

## 1. Corpus preparation

```bash
python -m cwc.ocr_pdf --book mech_shu --pdf /path/to/mech_shu.pdf
python -m cwc.sections mse_hu mech_shu phys_tian
python scripts/data/data_v2_build.py
python scripts/data/freeze.py            # freezes data/splits/
```

---

## 2. Teacher data construction

```bash
# single-pass teacher compilation (DeepSeek-V4.1-Flash) over the training books
bash scripts/compile/compile_e6.sh

# materialize the compiled units into the wiki layout
python scripts/compile/materialize_wiki_v2.py

# build the SFT set (2,000 examples from 281 sections)
python scripts/data/data_v2_clean.py
python scripts/data/build_tasks.py
```

---

## 3. SFT

```bash
bash scripts/training/run_sft.sh          # LoRA r=32, alpha=64
```

---

## 4. OntoRL training

```bash
# warm-up (70 steps, global fixed weights)
bash scripts/training/rl_v2.2_global2.sh

# OntoRL: adaptive reweighting, 300 steps
bash scripts/training/rl_v2.2_dyn.sh

# matched Fixed-Weight GRPO control, 160 steps
bash scripts/training/rl_v2.2_fixed.sh
```

Both arms start from the identical warm-up checkpoint and use the same data, probe
exclusion, seed, and LR schedule. The only difference is `--weights_out` (dynamic) vs
`CWC_WEIGHTS` unset (static `scorer.DEFAULT_W`).

---

## 5. Table 1 — Construction quality

```bash
# evaluate every checkpoint on the held-out 78 sections
bash scripts/training/eval_dyn_final.sh

# recompute per-capability scores and paired bootstrap CIs
python scripts/evaluation/a1a7_from_raw.py
python scripts/evaluation/a1a7_extra_ci.py
```

Released output: `results/table1_construction/*.test.json`

Each file contains a `summary` block (`caps_mean`, `overall_raw_mean`,
`overall_rl_mean`, `trunc_rate`) and 78 per-section `records`.

---

## 6. Table 2 — Provenance and dual-judge faithfulness

```bash
# VeriWiki stores
python scripts/baselines/graph_audit.py \
    --store cards:runs/wiki_v2/v2.2-dyn-final --name cards_ontorl
python scripts/baselines/graph_audit.py \
    --store cards:runs/wiki_v2/sft_v2 --name cards_sft
python scripts/baselines/graph_audit.py \
    --store cards:runs/wiki_v2/deepseek_v2 --name cards_deepseek

# GraphRAG baselines
python scripts/baselines/graph_lightrag.py build --book mech_shu --builder qwen8b
python scripts/baselines/graph_audit.py \
    --store lightrag:runs/graphrag/lightrag_qwen8b --name lightrag_qwen8b

python scripts/baselines/msgraphrag_build.sh
python scripts/baselines/graph_audit.py \
    --store msgraphrag:runs/graphrag/msgraphrag_qwen8b --name msgraphrag_qwen8b

# prompt-tuned concise-evidence LightRAG control
python scripts/baselines/m3_lightrag_prompt_tuned.py
```

The audit samples 150 items per store with fixed seed `20261031` and runs two
external judges (`glm-5.3`, `kimi-k3`). Unparsed judge outputs are excluded from
denominators rather than zero-filled; exact valid counts are reported per cell.

Released output: `results/table2_provenance/*.json`

---

## 7. Table 3 — Blind domain-expert evaluation

```bash
# sample 160 stratified, de-identified units (40 per system, seed 20261205)
# → generates the rating workbook
python scripts/evaluation/build_m1_blind_eval.py

# after two raters fill the workbook
python scripts/evaluation/analyze_m1_blind_eval.py path/to/rated_workbook.xlsx
```

Released output: `results/table3_blind_expert.json`, `results/table3_type_diversity.json`

Statistics: quadratic weighted Cohen's $\kappa$ for inter-rater reliability;
two-sided Mann–Whitney $U$ with Holm step-down correction across all 24 pairwise
tests; 10,000-resample bootstrap 95% CIs for mean differences.

---

## 8. Table 4 — Downstream course-exam retrieval

```bash
# build retrieval contexts under an equal 5,000-character budget
python -m cwc.reader --course mech --source raw   --out runs/exam/mech_raw.json
python -m cwc.reader --course mech --source cards --out runs/exam/mech_cards.json

# answer + grade, then compute paired bootstrap CIs
python -m cwc.regrade runs/exam/*.json
python scripts/evaluation/table8_ci.py
```

Released output: `results/table4_exam_qa.json`

Non-inferiority margin: $-3.0$ pp on the lower bound of the paired 95% bootstrap CI
(10,000 resamples, seed `20261031`).

---

## 9. Table 5 — Automated error auditing

```bash
# build the 598-unit frozen benchmark (149 injected + 150 untouched, ×2 formats)
python scripts/evaluation/a5_inject.py
python scripts/evaluation/a5_variants.py

# run the three auditing conditions
python scripts/evaluation/err_breakdown.py
```

Released output: `results/table5_error_audit.json`

Benchmark composition: 299 VeriWiki units (149 mutated across 5 classes — 29 number,
30 direction, 30 unit, 30 citation, 30 distortion — plus 150 untouched) and 299
parallel free-form note units (149 mutated plus 150 untouched).

---

## 10. Figures

All figures are pre-rendered in `results/figures/` as PDF and PNG.

| File | Paper reference |
|---|---|
| `fig1_overview` | Fig. 1 — VeriWiki overview |
| `fig2_framework` | Fig. 2 — OntoRL training framework |
| `fig3_capability` | Fig. 3 — eight-dimension capability radar |
| `fig4_dynamics` | Fig. 4 — training dynamics |
| `fig5_functional` | Fig. 5 — functional verification |
| `fig6_blind_eval` | Fig. 6 — blind evaluation + type diversity |
| `figA1_a3_a7_tradeoff` | Fig. A.1 — A3 vs A7 trade-off |

---

## 11. Compute budget

| Stage | Wall time | GPUs |
|---|---|---|
| Teacher compilation (281 sections) | ~6 h | API only |
| SFT (2,000 examples) | ~4 h | 2 |
| Warm-up GRPO (70 steps) | ~10 h | 4 |
| **OntoRL (300 steps)** | **~42 h** | 4 |
| Fixed-Weight GRPO (160 steps) | ~23 h | 4 |
| Evaluation (all tables) | ~8 h | 4 |
| Prompt-tuned LightRAG build | ~40 min | API only |

OntoRL's 300-step run is the dominant cost, which is why the paper reports a single
training seed and discusses run-to-run variance as a limitation.
