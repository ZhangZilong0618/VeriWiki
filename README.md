<div align="center">

# VeriWiki

**Constructing Verifiable Ontology-Guided Knowledge Stores via Adaptive Multi-Capability Reinforcement Learning**

[![Paper](https://img.shields.io/badge/Paper-Information%20Sciences-1E4E8C?style=flat-square)](https://www.sciencedirect.com/journal/information-sciences)
[![Model](https://img.shields.io/badge/🤗%20Model-Qwen3--8B--OntoRL-FFD21E?style=flat-square)](https://huggingface.co/ArthurCU123/Qwen3-8B-OntoRL)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square)](requirements.txt)

<br>

*Move verification from the retrieval side **upstream to the knowledge-construction side**.*

</div>

---

## TL;DR

Graph-based RAG pipelines build knowledge stores by prompting LLMs to emit **untyped entity summaries linked to coarse text chunks**. With compact local models, those stores silently accumulate schema violations, hallucinated descriptions, dimensional errors, and unverifiable claims.

**VeriWiki** replaces that with **ontology-typed, graph-linked knowledge units** — each carrying an **exact page citation** and a **verbatim quote** checkable by a *deterministic* verifier. **OntoRL** trains a local 8B builder to produce them in a single pass, using the same deterministic checks as RL reward and reallocating reward weights toward empirical capability gaps.

<div align="center">

| | VeriWiki + Qwen3-8B-OntoRL | Microsoft GraphRAG (Qwen3-8B) |
|---|---|---|
| **Dual-judge faithfulness** | **85.3%** | 27.3% |
| **Median verification span** | **56 chars** | 2,584 chars |
| **Exact quote-on-page** | **95.5%** | — |
| **Deterministic error screening FPR** | **0.0%** | — |

</div>

> *Same Qwen3-8B builder scale. 46× shorter to verify, 58.0 pp more faithful.*

---

## 1. Overview

![VeriWiki overview](results/figures/fig1_overview.png)

### 1.1 What a knowledge unit looks like

```yaml
---
id: hall-petch-law
type: Principle
label: Hall–Petch 关系
topic: c03-s02
statement: 晶粒细化使屈服强度升高，屈服强度与 d^(-1/2) 呈线性关系。
latex: \sigma_s = \sigma_i + k_y d^{-1/2}
variables: {σs: 屈服强度, σi: 晶格摩擦阻力, ky: Hall–Petch 系数, d: 平均晶粒直径}
conditions: 适用于常规多晶材料，不适用于纳米晶（反 Hall–Petch 效应）
sources:
  - doc: mech_shu
    page: 87
    quote: "屈服强度与晶粒直径的负二分之一次方成线性关系"
---
```

Every field is machine-checkable: the `type` must satisfy the SHACL shape for that class, `latex` must parse, `variables` must be dimensionally consistent, and the `quote` must be found on the cited `page` by fuzzy matching.

### 1.2 The seven deterministic capabilities

No neural reward model. No LLM judge. Just SHACL + programmatic checks:

| | Capability | $w_{\text{def}}$ | What is checked |
|---|---|:---:|---|
| **A1** | Segmentation & Type | 0.10 | single valid type, unique naming, taxonomy rules |
| **A2** | Schema & Format | 0.15 | YAML parseability, required SHACL slots, no unknown fields |
| **A3** | Verbatim Grounding | 0.20 | quote found on the cited page (RapidFuzz `partial_ratio ≥ 90`) |
| **A4** | Formula & Unit Fidelity | 0.10 | LaTeX syntax, variable completeness, Pint dimensional consistency |
| **A5** | Typed Relations | 0.20 | relation type legality, forward-reference acyclicity, no dangling links |
| **A6** | Content Completeness | 0.10 | recommended-content SHACL `sh:Info` shapes (R1–R9) |
| **A7** | Calibrated Coverage | 0.15 | section character coverage by valid quotes, normalized by teacher median |

![OntoRL training framework](results/figures/fig2_framework.png)

### 1.3 OntoRL: adaptive multi-capability RL

Static multi-objective reward weights let easy objectives dominate the gradient. OntoRL refreshes the weight vector **every 10 steps** toward the empirical capability gap:

$$w_k(t) = \max\!\left(w_{\min},\; \frac{(1 - \bar{A}_k(t))^{\alpha}}{\sum_j (1 - \bar{A}_j(t))^{\alpha}}\right)$$

with $w_{\min}=0.05$, $\alpha=1.0$, and a 64-rollout rolling window — under length-unbiased Dr. GRPO.

**Why it matters.** Fixed-weight GRPO silently collapses into a `Fact`-dominated store (**87.4% `Fact`, 1.84 effective types**). Adaptive reweighting preserves teacher-like structural diversity (**40.7% `Principle`, 5.16 effective types**).

---

## 2. Installation

```bash
git clone https://github.com/ZhangZilong0618/VeriWiki.git
cd VeriWiki
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Configure the teacher/judge gateway (only needed for data construction and the external audits):

```bash
mkdir -p ~/.veriwiki
cp .env.example ~/.veriwiki/llm.env
# edit ~/.veriwiki/llm.env: LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, JUDGE_MODEL, ...
export CWC_SECRETS=~/.veriwiki/llm.env
export CWC_MODEL=/path/to/Qwen3-8B
export CWC_EMBED_MODEL=/path/to/Qwen3-Embedding-0.6B
```

---

## 3. Quick start

### 3.1 Score a knowledge unit with the deterministic verifier (no GPU, no API)

```python
import sys; sys.path.insert(0, "src")
from cwc import scorer

result = scorer.score("mech_shu", "c03-s02", unit_text, truncated=False)
print(result["overall"], result["caps"])
# 0.9054 {'A1-segment-type': 0.976, 'A2-schema': 0.923, 'A3-grounding': 0.866, ...}
```

### 3.2 Compile a textbook section into knowledge units (single pass)

```bash
python -m cwc.compile mech_shu --chapters 3,4 --workers 12
```

### 3.3 Train OntoRL

```bash
bash scripts/training/rl_v2.2_dyn.sh        # adaptive weights, 300 steps
bash scripts/training/rl_v2.2_fixed.sh      # matched fixed-weight control
```

### 3.4 Evaluate (reproduces the paper tables)

```bash
bash scripts/training/eval_dyn_final.sh              # Table 1: construction quality
python scripts/evaluation/a1a7_from_raw.py           # Table 1: per-capability + CIs
python scripts/baselines/graph_audit.py \
    --store cards:runs/wiki_v2/v2.2-dyn-final \
    --name cards_ontorl                              # Table 2: provenance audit
python scripts/evaluation/analyze_m1_blind_eval.py   # Table 3: blind expert study
python scripts/evaluation/table8_ci.py               # Table 4: downstream exam QA
python scripts/evaluation/err_breakdown.py           # Table 5: automated error audit
```

---

## 4. Main results

### Table 1 — Construction quality (held-out `mech_shu`, 78 sections)

| Method | Overall (cal.) | Overall (uncal.) | A3 Grounding | A7 Coverage |
|---|:---:|:---:|:---:|:---:|
| Untuned Qwen3-8B | 0.053 | 0.050 | 0.132 | 0.091 |
| Qwen3-8B + SFT | 0.777 | 0.724 | 0.660 | 0.865 |
| Fixed-Weight GRPO (160) | 0.874 | 0.819 | 0.696 | 0.924 |
| **Qwen3-8B-OntoRL (160)** | **0.904** | **0.850** | **0.819** | **0.874** |
| **Qwen3-8B-OntoRL (final)** | **0.905** | **0.850** | **0.866** | **0.885** |
| *DeepSeek-V4.1-Flash (single-pass)* | *0.884* | *0.831* | *0.831* | *0.840* |

### Table 2 — Provenance & inspection cost

| System | Builder | Items | Exact quote & page | Num. trace | GLM | Kimi | **Both** | **Median evid.** |
|---|---|---:|:---:|:---:|:---:|:---:|:---:|---:|
| LightRAG | Qwen3-8B | 7,999 | — | 99.9% | 69.0% | 66.0% | 56.0% | 1,531 |
| MS GraphRAG | Qwen3-8B | 8,207 | — | 99.5% | 35.7% | 39.0% | 27.3% | 2,584 |
| **VeriWiki (OntoRL)** | **Qwen3-8B-OntoRL** | **2,610** | **95.5%** | **96.4%** | **89.1%** | **84.7%** | **85.3%** | **56** |
| *LightRAG (prompt-tuned)* | *DeepSeek* | *7,637* | *91.8%* | *100.0%* | *98.2%* | *90.7%* | *95.5%* | *1,531 / 21* |

![Functional verification](results/figures/fig5_functional.png)

### Table 3 — Blind domain-expert evaluation (2 raters, n = 40/system)

| System | Scientific accuracy | Pedagogical utility | Structure & traceability | Overall quality | Effective types |
|---|:---:|:---:|:---:|:---:|:---:|
| VeriWiki: SFT | 4.60 ± 0.73 | 3.91 ± 0.66 | 4.36 ± 0.91 | 3.81 ± 0.66 | 4.91 |
| VeriWiki: Fixed-Weight GRPO (160) | 4.55 ± 0.81 | 3.70 ± 0.67 | 4.36 ± 0.90 | 3.71 ± 0.69 | **1.84** |
| **VeriWiki: Qwen3-8B-OntoRL** | **4.64 ± 0.61** | 3.84 ± 0.79 | 4.04 ± 1.00 | 3.73 ± 0.72 | **5.16** |
| *VeriWiki: DeepSeek (single-pass)* | *4.72 ± 0.44* | *4.15 ± 0.51* | *4.47 ± 0.80* | *4.10 ± 0.52* | *5.87* |

Quadratic weighted Cohen's κ = 0.69–0.82 across dimensions; within-one-point agreement 98.8–100%.

![Blind evaluation and type diversity](results/figures/fig6_blind_eval.png)

---

## 5. Repository layout

```
VeriWiki/
├── ontology/
│   ├── ek-core-v3.0.ttl        # EduOnto v3 OWL ontology (10 unit types, 6 typed relations)
│   └── ek-shapes.ttl           # SHACL shapes partitioning A1–A7 checks
├── src/cwc/                    # Core library
│   ├── compile.py              # single-pass section → knowledge units
│   ├── prompt_v2.py            # ontology-derived compilation prompt
│   ├── scorer.py               # seven-capability deterministic scorer
│   ├── rewards.py              # RL reward functions + coverage calibration
│   ├── grpo.py                 # OntoRL trainer (adaptive weight refresh)
│   ├── llm.py                  # cached teacher/judge gateway client
│   ├── reader.py               # dense retrieval + exam reader
│   └── tasks/                  # curriculum tasks (grounding, relations)
├── scripts/
│   ├── training/               # SFT + OntoRL + Fixed-Weight GRPO launchers
│   ├── evaluation/             # Tables 1/3/4/5, capability CIs, error breakdown
│   ├── baselines/              # LightRAG / Microsoft GraphRAG + prompt-tuned control
│   ├── compile/                # batch compilation and materialization
│   └── data/                   # SFT data construction and split freezing
├── results/
│   ├── table1_construction/    # per-section capability scores (anonymized chapters)
│   ├── table2_provenance/      # audit summaries + anonymized judge votes
│   ├── table3_blind_expert.json # blind domain-expert evaluation (2 raters, n=160)
│   ├── table3_type_diversity.json # full-store unit-type distribution & 2^H
│   ├── table4_exam_qa.json     # downstream exam accuracy + bootstrap CIs
│   ├── table5_error_audit.json # 598-unit error-injection benchmark
│   └── figures/                # all paper figures (PDF + PNG)
├── docs/
│   ├── ARCHITECTURE.md         # VeriWiki + OntoRL in depth
│   ├── ONTOLOGY.md             # EduOnto v3 and the A1–A7 rule partition
│   ├── REPRODUCE.md            # exact commands for every table and figure
│   ├── PROMPTS.md              # every prompt used in the paper
│   └── DATA.md                 # corpus provenance and what is / is not released
└── .env.example
```

---

## 6. Model

The trained LoRA adapter is released on Hugging Face:

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base, "ArthurCU123/Qwen3-8B-OntoRL")
tok = AutoTokenizer.from_pretrained("ArthurCU123/Qwen3-8B-OntoRL")
```

LoRA $r=32$, $\alpha=64$, all linear target modules. Trained with group size $G=8$, lr $2\times10^{-5}$, 300 steps, 40,960-token context.

---

## 7. Data availability

**Released**: ontology specifications, SHACL shapes, the deterministic verification engine, all training and evaluation scripts, aggregate result tables, figures, and de-identified evaluation metadata.

**Not released**: the three copyrighted Chinese engineering textbooks, OCR pages, examination questions, answer keys, and source excerpts. Full bibliographic details are given in [`docs/DATA.md`](docs/DATA.md) so the corpus can be reconstructed from lawful institutional copies.

---

## 8. Citation

```bibtex
@article{zhang2026veriwiki,
  title   = {VeriWiki: Constructing Verifiable Ontology-Guided Knowledge Stores
             via Adaptive Multi-Capability Reinforcement Learning},
  author  = {Zhang, Zilong and Lang, Zhiyuan and Bi, Xinru and Pei, Tiantian and
             Lv, Meng and Su, Chunhao and Liu, Jiayuan and Zhang, Yuyue and
             Li, Xuan and Shi, Junhao and Yu, Kehang and Gong, Shufei and
             Qin, Bowen and Xi, Jinyang and Xi, Lili and Yang, Jiong},
  journal = {Information Sciences},
  year    = {2026},
  note    = {Submitted}
}
```

---

## 9. Acknowledgements

This work was supported by the National Key Research and Development Program of China (No. 2024YFF0505900) and the National Natural Science Foundation of China (Grant No. 12504283).

**Authors** — Zilong Zhang<sup>a</sup>, Zhiyuan Lang<sup>a</sup>, Xinru Bi<sup>a</sup>, Tiantian Pei<sup>a,b</sup>, Meng Lv<sup>a,b</sup>, Chunhao Su<sup>a,b</sup>, Jiayuan Liu<sup>a,b</sup>, Yuyue Zhang<sup>a,b</sup>, Xuan Li<sup>a,b</sup>, Junhao Shi<sup>a,b</sup>, Kehang Yu<sup>a,b</sup>, Shufei Gong<sup>a,b</sup>, Bowen Qin<sup>a,b</sup>, Jinyang Xi<sup>a</sup>, Lili Xi<sup>a,*</sup>, and Jiong Yang<sup>a,*</sup>

- <sup>a</sup> Materials Genome Institute, State Key Laboratory of Advanced Refractories, Shanghai University, Shanghai 200444, China
- <sup>b</sup> Qianweichang College, Shanghai University, Shanghai 200444, China
- <sup>*</sup> Corresponding authors: Lili Xi (`lilyxi@t.shu.edu.cn`), Jiong Yang (`jiongy@t.shu.edu.cn`)

---

## 10. License

MIT — see [LICENSE](LICENSE). The bundled ontology and SHACL shapes are released under the same terms.
