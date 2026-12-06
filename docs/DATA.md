# Data provenance and release policy

## 1. Corpus

The study uses three commercially published Chinese engineering textbooks. Because
they are under publisher copyright, **the raw texts, OCR pages, examination questions,
answer keys, and source excerpts are not redistributed**.

| Book ID | Role | Sections | Description |
|---|---|---:|---|
| `mse_hu` | training | 142 | Fundamentals of materials science |
| `phys_tian` | training | 139 | Physical properties of materials |
| `mech_shu` | **held-out test** | 78 | Mechanical properties of engineering materials |

Full bibliographic details are provided below so the corpus can be reconstructed from
lawful institutional copies.

### Bibliographic details

```
[1] 胡赓祥, 蔡珣, 戎咏华. 材料科学基础 (第3版). 上海交通大学出版社.
[2] 田莳. 材料物理性能. 北京航空航天大学出版社.
[3] 束德林. 工程材料力学性能 (第3版). 机械工业出版社.
```

> **Note for reviewers.** If you need corpus access for replication, please contact the
> corresponding authors. We can provide the derived section split identifiers and the
> processing scripts, which are sufficient to reproduce every number in the paper from
> your own lawful copies.

## 2. Splits

The split is strictly section-level and fixed before any model training.

| Split | Books | Sections | Use |
|---|---|---:|---|
| Train | `mse_hu`, `phys_tian` | 281 | SFT + RL rollouts |
| Probe | 5 from `mse_hu`, 3 from `phys_tian` | 8 | adaptive-weight probe set (excluded from RL rollouts) |
| **Test** | `mech_shu` | **78** | all reported construction, provenance, and audit numbers |

**Leakage control.** Exercise and review material with answers is used *only* for
evaluation and never enters compilation; otherwise the store would contain the answers.
The split manifests live in `data/splits/` on the experiment workstation.

## 3. SFT data construction

2,000 supervised examples were generated from the 281 training sections using the
pinned teacher `deepseek-v4.1-flash-1017`:

| Source book | Examples |
|---|---:|
| `mse_hu` | 1,114 |
| `phys_tian` | 886 |
| **Total** | **2,000** |

By generation round: 734 (round 0), 951 (round 1), 315 (round 2).

## 4. What is released

| Artifact | Location | Status |
|---|---|---|
| EduOnto v3 OWL ontology | `ontology/ek-core-v3.0.ttl` | ✅ released |
| SHACL shapes (A1–A7 partition) | `ontology/ek-shapes.ttl` | ✅ released |
| Deterministic verification engine | `src/cwc/scorer.py`, `src/cwc/rewards.py` | ✅ released |
| Compilation prompt | `src/cwc/prompt_v2.py` | ✅ released |
| OntoRL trainer | `src/cwc/grpo.py` | ✅ released |
| Training / evaluation launchers | `scripts/` | ✅ released |
| Aggregate result tables | `results/*.json` | ✅ released |
| Paper figures | `results/figures/` | ✅ released |
| Judge and audit prompts | `docs/PROMPTS.md` | ✅ released |
| Blind-evaluation rubric and analysis | `scripts/evaluation/` + `results/table3_blind_expert.json` | ✅ released |
| LoRA adapter | Hugging Face | ✅ released |
| Raw textbook text / OCR | — | ❌ copyright |
| Examination questions and answer keys | — | ❌ copyright |
| Generated knowledge units (raw) | — | ❌ derived from copyright |
| Request caches | — | ❌ size |

## 5. Anonymization of released result files

To avoid redistributing textbook-derived content, the released result JSONs are
processed as follows:

- **Table 1** (`results/table1_construction/`): per-section capability scores and
  validity flags are kept; chapter titles are replaced by chapter indices
  (`Chapter 1`, `Chapter 2`, …).
- **Table 2** (`results/table2_provenance/`): aggregate audit summaries are kept in
  full; per-item records retain only the item kind, a hashed identifier, and the two
  judge votes. All extracted statement text is removed.
- **Table 3–5**: aggregate metrics only.

## 6. External model calls

All teacher and judge calls were routed through an institutional OpenAI-compatible
gateway with deterministic request-hash disk caching, during
October–December 2026. Pinned identifiers:

| Role | Model ID |
|---|---|
| Teacher (data construction, single-pass baseline) | `deepseek-v4.1-flash-1017` |
| External judge 1 | `glm-5.3` |
| External judge 2 | `kimi-k3` |
| Local builder / reader / grader | `Qwen/Qwen3-8B`, `Qwen/Qwen3-14B` |
| Dense retrieval embedding | `Qwen3-Embedding-0.6B` |

## 7. Reproducing the corpus

If you have lawful access to the three textbooks:

```bash
# 1. OCR the PDFs into page-marked text
python -m cwc.ocr_pdf --book mech_shu --pdf /path/to/mech_shu.pdf

# 2. Split into ordered sections with page-boundary markers
python -m cwc.sections mse_hu mech_shu phys_tian

# 3. Build the inventory and freeze the splits
python scripts/data/data_v2_build.py
python scripts/data/freeze.py
```

The page-boundary marker format is `【第N页】`, inserted before every paragraph in the
compilation prompt. This is required for the A3 grounding check to work, because quotes
must be verifiable against a specific page rather than the whole section.
