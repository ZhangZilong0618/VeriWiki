# Architecture

This document describes how VeriWiki turns a textbook section into a verifiable
knowledge store, and how OntoRL trains a compact local model to do it in a single pass.

---

## 1. Design principle

> **Verification belongs at construction time, not at retrieval time.**

Mainstream graph-RAG systems verify nothing when they build a store. They prompt an
LLM to emit entity summaries, link them to coarse text chunks, and defer all
trust decisions to the retrieval and generation stages. When the builder is a compact
local model, the store silently accumulates:

- schema violations (wrong or missing fields),
- hallucinated descriptions that extrapolate beyond the source chunk,
- dimensional and numerical errors in formulas,
- unverifiable claims with no page-level pointer.

Every downstream consumer inherits those defects. VeriWiki instead makes each
emitted unit **self-verifying**: it carries an exact page number and a verbatim
quote that a deterministic program can check against the source in milliseconds.

![VeriWiki overview](../results/figures/fig1_overview.png)

---

## 2. Representation: EduOnto v3

### 2.1 Unit types

Every knowledge unit receives exactly one of seven pairwise-disjoint top-level classes.
`Concept` admits three optional disjoint refinements, giving **ten concrete types**:

| Top-level class | Refinements |
|---|---|
| `Concept` | `Quantity`, `MaterialConcept`, `ProcessConcept` |
| `Principle` | — |
| `Formula` | — |
| `Fact` | — |
| `Procedure` | — |
| `WorkedExample` | — |
| `Misconception` | — |

### 2.2 Provenance modelling

Each unit is modelled as an `obo:IAO_0000030` information content entity *and* a
`prov:Entity`, separated from physical domain entities via `ek:isAbout` rather than
direct subclassing. This keeps the ontology's epistemic layer clean: a unit is a
*statement about* a material, not a material.

### 2.3 Typed relations

`basedOn`, `explains`, `appliesTo`, `exemplifies`, `distorts`, `prerequisite`.
Relations may only reference units in the current or preceding sections, which makes
forward-reference cycles structurally impossible.

### 2.4 Serialization

Structured YAML frontmatter. Type-specific scientific fields include:

| Type | Required fields |
|---|---|
| `Concept` | `definition` |
| `Quantity` | `symbol`, `unit`, `value` |
| `Formula` | `latex`, `variables`, `conditions` |
| `Misconception` | `wrong_statement`, `correct_understanding` |

Every unit carries mandatory `sources` entries with an exact `page` and a short
verbatim `quote`.

---

## 3. The seven-capability deterministic verifier

A single validation pass builds an isolated chapter graph containing the preceding
sections' units plus the new units, then runs every SHACL shape and programmatic
check. Each violation is assigned to exactly one capability.

| Capability | $w_{\text{def}}$ | Owning shapes and checks |
|---|:---:|---|
| **A1** Segmentation & Type | 0.10 | `C0-type`, `C1-single-type`, `C2-C4-card`, `C8-taxonomy`, `C8-taxonomy-subtype`, `C12-unique-name` |
| **A2** Schema & Format | 0.15 | `C0-parse`, `C0-unparsed`, `C0-duplicate-id`, `C0-unknown-field`, `C0-field-for-type`, `C0-value`, `C0-topic`, `C0-doc`, `C0-link-by-label`, `C2-id`, `C2-label`, `C4-topic`, `C5-*` (11 type shapes), `C10-bloom`, `C10-difficulty`, `C11-relatedTo-cap` |
| **A3** Verbatim Grounding | 0.20 | `P1-grounding` (RapidFuzz partial ratio ≥ 90 on the cited page), `C3-source`, `C3-source-span` |
| **A4** Formula & Unit Fidelity | 0.10 | `P2-variables`, `P3-latex`, `P4-unit` (Pint dimensional check), `P6-number`, `C5-value`, `C5-variable` |
| **A5** Typed Relations | 0.20 | `C6-relations`, `C6-concept-relations`, `C6-explains`, `C6-appliesTo`, `C6-formula-relations`, `C6-quantity-relations`, `C6-basedOn`, `C6-exemplifies`, `C6-about`, `C6-distorts`, `C7-prerequisite`, `C7-prerequisite-direction`, `P5-forward`, `C9-dangling` |
| **A6** Content Completeness | 0.10 | recommended `sh:Info` shapes `R1-concept-placed` … `R9-misconception-fix` |
| **A7** Calibrated Coverage | 0.15 | section character coverage by valid quotes (`QUOTE_CAP = 86`), normalized by the per-book teacher median $c_{\text{ref}}(b)$ |

The canonical evaluation weight vector is

$$\mathbf{w}_{\text{def}} = (0.10,\ 0.15,\ 0.20,\ 0.10,\ 0.20,\ 0.10,\ 0.15)$$

### 3.1 Grounding check detail

`P1-grounding` runs on the **full** quote before any truncation:

```python
rapidfuzz.fuzz.partial_ratio(norm(quote), norm(page_text)) >= 90
```

`QUOTE_CAP = 86` is applied **only** inside `rewards.quote_coverage()` when computing
A7 section coverage. This ordering matters: truncating first would make the grounding
check trivially passable.

### 3.2 Coverage calibration

Raw coverage is not comparable across books because section length distributions
differ. A7 therefore normalizes by the teacher's per-book median:

$$A_7 = \operatorname{clip}\!\left(\frac{\text{coverage}}{c_{\text{ref}}(b)},\ 0,\ 1\right)$$

with $c_{\text{ref}}(\texttt{mech\_shu}) = 0.5435$. Both calibrated and uncalibrated
overall scores are reported in the paper.

---

## 4. OntoRL

![OntoRL training framework](../results/figures/fig2_framework.png)

### 4.1 Reward

The RL reward is the same deterministic verifier, mapped to $[0,1]$:

$$r = \operatorname{clip}\!\left(\frac{\text{raw overall} - \text{REWARD\_BASE}}{\text{REWARD\_SPAN}},\ 0,\ 1\right)$$

No neural reward model is used anywhere in training.

### 4.2 Adaptive weight refresh

Every 10 optimization steps the controller recomputes

$$w_k(t) = \max\!\left(w_{\min},\ \frac{(1-\bar{A}_k(t))^{\alpha}}{\sum_j (1-\bar{A}_j(t))^{\alpha}}\right)$$

where $\bar{A}_k(t)$ is the rolling mean capability score over $N_{\text{win}}=64$
rollouts, $w_{\min}=0.05$, and $\alpha=1.0$.

The weights are written to a JSON file that the scorer re-reads on mtime change, so
the reward function is hot-swappable without restarting the trainer.

### 4.3 Training configuration

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen3-8B` (bf16) |
| Adapter | LoRA $r=32$, $\alpha=64$, dropout 0, all linear modules |
| Context window | 40,960 tokens |
| Max completion | 14,000 tokens |
| Rollout sampling | $T=0.7$, top-$p=0.8$, top-$k=20$, repetition loop stopping |
| Rollout servers | 2 × vLLM, data-parallel |
| Group size | $G=8$ |
| Loss | Dr. GRPO, $\beta=0.0$, no reward-std scaling |
| Optimizer | lr $2\times10^{-5}$, 10-step warmup, cosine decay to 0.1× |
| Steps | 300 (OntoRL) / 160 matched (Fixed-Weight control) |
| Weight refresh | every 10 steps |

Both arms initialize from the identical 70-step warm-up checkpoint.

---

## 5. Why adaptive reweighting matters

### 5.1 The A3–A7 tension

Strict verbatim grounding (A3) rewards short, precise quotes. Section coverage (A7)
rewards covering more of the section text. These objectives pull in opposite
directions.

![A3 vs A7 trade-off](../results/figures/figA1_a3_a7_tradeoff.png)

Early training prunes verbosity — mean rollout length falls **43%** from 7,314 to
4,195 tokens — which temporarily depresses A7 to 0.742. The controller responds by
raising $w_{A_7}$ from 0.073 to 0.266–0.272 to counter coverage drop, holding
rollouts compact (~5k tokens) while sustaining high A3 (0.90–0.93) and stable A7.

### 5.2 Type collapse under fixed weights

Full-store composition analysis exposes a failure mode invisible to aggregate scores:

| System | `Fact` | `Principle` | Effective types $2^H$ | JS divergence to teacher |
|---|:---:|:---:|:---:|:---:|
| SFT | 46.7% | 22.3% | 4.91 | 0.011 |
| **Fixed-Weight GRPO (160)** | **87.4%** | **1.2%** | **1.84** | **0.236** |
| **Qwen3-8B-OntoRL** | 28.9% | **40.7%** | **5.16** | **0.028** |
| *DeepSeek (single-pass)* | *36.6%* | *24.9%* | *5.87* | *—* |

Fixed-weight training degenerates into shallow fact extraction. Adaptive reweighting
preserves teacher-like structural diversity. $\chi^2$ test of independence between
Fixed-Weight GRPO and OntoRL: $\chi^2 = 1993.8$, $\text{dof}=9$, $p < 10^{-16}$.

---

## 6. Single-pass deployment

At inference the trained builder maps one section to its full unit sequence in a
single forward pass:

$$\pi_\theta(y \mid x_i, \mathcal{O}) \to \mathcal{U}(y) = \{u_1,\dots,u_n\}$$

There is no iterative repair loop and no second model. The deterministic verifier
then runs once over the emitted units; units that fail are rejected before they can
enter the persistent store.
