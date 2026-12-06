# Prompt templates

Every prompt used in the paper, in English translation. The original prompts are
Chinese; the model outputs are Chinese because the corpus is Chinese.

---

## 1. Knowledge-unit compilation prompt (`src/cwc/prompt_v2.py`)

Used by the teacher, by SFT, and by every RL rollout. One forward pass produces the
complete unit sequence for a section.

### System role

```
You are a course-wiki compiler. Convert one textbook section into a sequence of
ontology-typed knowledge units in YAML frontmatter.

Rules
1. Emit each unit as a separate `---` fenced YAML block, followed by `=====`.
2. Every unit must carry exactly one `type` from the ten allowed types.
3. Every unit must carry at least one `sources` entry with an exact `page` and a
   verbatim `quote` copied from that page. The quote must appear on the cited page.
4. Quotes must be 8–150 characters. Do not paraphrase.
5. Do not invent numbers, units, or conditions that are absent from the section.
6. `key_point` may be set only when the unit states a conclusion the student is
   expected to remember; do not set it on routine definitions.
7. Relations may only reference units in the current or preceding sections.
```

### User role (per section)

```
【第41页】
3.2 硅酸盐水泥的水化与硬化
<... section text with a 【第N页】 marker before every paragraph ...>

--- Existing units in this chapter (previous section + most related) ---
- binder: 胶凝材料（MaterialConcept）
- concrete: 混凝土（MaterialConcept）
- compressive-strength: 抗压强度（Quantity）
- setting-hardening: 凝结硬化（ProcessConcept）

--- What to write, per type (read off ek-shapes.ttl R1–R9) ---
Concept        → definition
Principle      → statement, conditions
Formula        → latex, variables, conditions
Fact           → statement
Procedure      → steps
WorkedExample  → problem, solution
Misconception  → wrong_statement, correct_understanding
Quantity       → symbol, unit, value
MaterialConcept → definition, composition
ProcessConcept → definition, stages
```

### Design notes

The v2 prompt fixes four observed failure modes of the trained 8B model:

| Change | Reason |
|---|---|
| One example of each of the 10 types, on a self-written passage about cement | v1's four examples were all on one topic and came from the held-out test book |
| `【第N页】` marker before **every paragraph** | 64% of failed quotes were copied correctly but attributed to the adjacent page (quote within ~120 chars of a page break) |
| Per-type "what to write" derived from SHACL `R1`–`R9` | the model was omitting type-specific scientific fields |
| Quote length 8–150 (was 8–300) | teacher 90th percentile is 86 chars; the student's quotes grew to 138 on average |
| Explicit rule for when *not* to set `key_point` | the student marked 92% of concepts as key points |

The index of earlier units is pruned to the previous section plus the most related
units, because listing every earlier unit of the chapter reached a median of 4.7k and
a maximum of 19k tokens.

---

## 2. Provenance faithfulness judge (`scripts/baselines/graph_audit.py`)

Used with `glm-5.3` and `kimi-k3` for Table 2. Each sampled item is reduced to a
statement–evidence pair; one knowledge unit per item for VeriWiki, one entity or
relation per item for LightRAG and Microsoft GraphRAG.

```
Below is a knowledge item extracted from a textbook together with the source
textbook passage it points to.

[Knowledge]: {statement}

[Source]: {evidence}     (capped at 12,000 characters)

Judge whether every claim in this knowledge item (definition, value, formula,
condition, causal relation, etc.) is directly supported by the source text above.
If any single detail is not mentioned in the source, contradicts the source, or is
exaggerated, score it as unsupported.

Output only a single digit: 1 (fully supported) or 0 (unsupported).
```

**Denominator policy.** Unparsed or timed-out judge outputs are excluded from
denominators rather than zero-filled, and the exact valid count is reported in every
table cell. `glm-5.3` frequently returned prose without a trailing binary digit on
long GraphRAG descriptions (only 70/150 valid on Qwen3-8B-backed Microsoft GraphRAG),
so the paper additionally reports a unified all-150 `kimi-k3` sensitivity check.

---

## 3. Error-auditing prompts (Table 5)

### 3.1 Original binary prompt (`kimi-k3`)

```
You are auditing whether a course knowledge-base entry contains any error.
Given the entry {unit} and its textbook evidence {evidence}, check sentence by
sentence whether any claim, number, physical unit, direction, or page citation
disagrees with the evidence or cannot be found in the evidence.

Output only JSON: {"error": 1 or 0, "where": "..."}
```

### 3.2 Revised three-way prompt (`kimi-k3`)

The binary prompt conflated *explicit contradiction* with *insufficient context*,
which produced elevated false alarms when only the short native quote was supplied.

```
You are a textbook content auditor. Judging strictly from the supplied textbook
evidence, evaluate the reliability of the substantive scientific claims in {unit}
against {evidence} (allowing equivalent paraphrases, synonyms, and dimensionally
equivalent units; ignoring identifiers and navigation links).

Distinguish explicit contradiction from insufficient context:
  - return `contradicted` only when the evidence explicitly refutes a substantive
    claim;
  - return `insufficient` when context is missing, unmentioned, or cannot be
    independently verified (e.g., page numbers without independent page text);
  - return `supported` only when all substantive claims are directly supported or
    unambiguously entailed.

Output a single JSON object with keys `verdict` (`contradicted` / `insufficient` /
`supported`), `claim`, `evidence`, and `reason`.
```

**Scoring.** *Strict* recall counts only `contradicted`; *broad* recall counts
`contradicted` or `insufficient`.

---

## 4. Prompt-tuned concise-evidence LightRAG control

Appended to LightRAG's `entity_extraction_system_prompt` and
`entity_extraction_json_system_prompt` for the Table 2 prompt-tuned control.

```
---Concise Verbatim Evidence Requirement---
- Every `entity_description` and `relationship_description` MUST end with one short
  verbatim evidence sentence copied directly from `---Input Text---` (at most 90
  characters), formatted strictly as `[Evidence: "<verbatim quote>"]`.
- Keep descriptions concise and strictly faithful to the input text; never
  extrapolate or invent numbers, units, or conditions absent from the input text.
```

And to `summarize_entity_descriptions`:

```
Preserve one short verbatim `[Evidence: "..."]` quote (<=90 chars) at the end of
the merged description.
```

---

## 5. Blind expert evaluation rubric

Supplied to the two raters with the de-identified workbook. Scores are 1–5 integers.

| Dimension | 1 (poor) | 3 (acceptable) | 5 (excellent) |
|---|---|---|---|
| **Scientific accuracy** | clear scientific error, formula/dimensional error, wrong number, or contradiction with the source | core concept correct but imprecise wording, missing conditions, or minor detail deviation | definition, formula, symbols, units, and applicability conditions fully accurate and strictly faithful to the source |
| **Pedagogical utility** | fragmented, meaningless copying, or too vague to support study or review | useful reference but needs substantial editing before classroom use | precise, well-structured, and directly usable as a high-quality course knowledge entry |
| **Structure & traceability** | wrong type, chaotic fields, or quote unrelated to the page so it cannot be located | classification and fields broadly reasonable; quote locatable but imprecise or verbose | correct type, complete well-formed fields, and the verbatim quote locatable at a glance in the supplied page excerpt |
| **Overall quality** | unusable, needs complete rewrite | usable with minor manual revision | publication- or textbook-grade, ready to enter the store unchanged |

Each rated row supplies the unit's structured fields, its cited verbatim quotes, and a
750-character excerpt of the cited textbook page, so raters can verify without
consulting the source book.
