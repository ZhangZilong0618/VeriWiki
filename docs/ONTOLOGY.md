# EduOnto v3 and the A1–A7 rule partition

## 1. Files

| File | Contents |
|---|---|
| `ontology/ek-core-v3.0.ttl` | EduOnto v3 OWL ontology: class hierarchy, ten unit types, six typed relations, provenance model |
| `ontology/ek-shapes.ttl` | SHACL shapes that partition every deterministic check into exactly one capability A1–A7 |

---

## 2. Class hierarchy

```
iao:IAO_0000030  information content entity
└── ek:KnowledgeUnit
    ├── ek:Concept
    │   ├── ek:Quantity
    │   ├── ek:MaterialConcept
    │   └── ek:ProcessConcept
    ├── ek:Principle
    ├── ek:Formula
    ├── ek:Fact
    ├── ek:Procedure
    ├── ek:WorkedExample
    └── ek:Misconception
```

The seven top-level classes are pairwise disjoint. The three `Concept` refinements are
optional and mutually disjoint, yielding **ten concrete unit types**.

### Epistemic separation

Each unit is simultaneously an `obo:IAO_0000030` information content entity and a
`prov:Entity`. Physical domain entities are linked via `ek:isAbout` rather than by
direct subclassing:

```turtle
ek:hall-petch-law a ek:Principle, prov:Entity, iao:IAO_0000030 ;
    ek:isAbout <http://example.org/material/steel> ;
    ek:sources [ ek:page 87 ;
                 ek:quote "屈服强度与晶粒直径的负二分之一次方成线性关系" ] .
```

This keeps the ontology's epistemic layer clean: a unit is a *statement about* a
material, not a material. It also means SHACL can validate the statement's provenance
without needing any knowledge of the physical domain.

---

## 3. Typed relations

| Relation | Domain → Range | Meaning |
|---|---|---|
| `basedOn` | any → any | unit is derived from another unit |
| `explains` | `Principle`/`Concept` → `Fact`/`Phenomenon` | provides a mechanism for |
| `appliesTo` | `Principle`/`Formula` → `MaterialConcept`/`ProcessConcept` | is applicable to |
| `exemplifies` | `WorkedExample` → `Principle`/`Formula` | concretely instantiates |
| `distorts` | `Misconception` → `Principle`/`Concept` | is a misconception of |
| `prerequisite` | any → any | must be understood first |

**Acyclicity by construction.** Relations may only reference units in the current or
preceding sections, so forward references — and therefore cycles — are structurally
impossible. The `P5-forward` check enforces this.

---

## 4. The A1–A7 partition

Every rule violation is assigned to **exactly one** capability. This is what makes the
capability scores interpretable as independent diagnostics rather than overlapping
penalty counts.

| Capability | $w_{\text{def}}$ | Owning shapes and checks |
|---|:---:|---|
| **A1** Segmentation & Type | 0.10 | `C0-type`, `C1-single-type`, `C2-C4-card`, `C8-taxonomy`, `C8-taxonomy-subtype`, `C12-unique-name` |
| **A2** Schema & Format | 0.15 | `C0-parse`, `C0-unparsed`, `C0-duplicate-id`, `C0-unknown-field`, `C0-field-for-type`, `C0-value`, `C0-topic`, `C0-doc`, `C0-link-by-label`, `C2-id`, `C2-label`, `C4-topic`, `C5-*` (11 type shapes), `C10-bloom`, `C10-difficulty`, `C11-relatedTo-cap` |
| **A3** Verbatim Grounding | 0.20 | `P1-grounding` (RapidFuzz partial ratio ≥ 90 on the cited page), `C3-source`, `C3-source-span` |
| **A4** Formula & Unit Fidelity | 0.10 | `P2-variables`, `P3-latex`, `P4-unit` (Pint dimensional check), `P6-number`, `C5-value`, `C5-variable` |
| **A5** Typed Relations | 0.20 | `C6-relations`, `C6-concept-relations`, `C6-explains`, `C6-appliesTo`, `C6-formula-relations`, `C6-quantity-relations`, `C6-basedOn`, `C6-exemplifies`, `C6-about`, `C6-distorts`, `C7-prerequisite`, `C7-prerequisite-direction`, `P5-forward`, `C9-dangling` |
| **A6** Content Completeness | 0.10 | recommended `sh:Info` shapes `R1-concept-placed` … `R9-misconception-fix` |
| **A7** Calibrated Coverage | 0.15 | section character coverage by valid quotes (`QUOTE_CAP = 86`), normalized by the per-book teacher median $c_{\text{ref}}(b)$ |

Naming convention: `C*` are closed-world SHACL constraints; `P*` are programmatic
Python checks; `R*` are recommended-content `sh:Info` shapes.

### Canonical weights

$$\mathbf{w}_{\text{def}} = (0.10,\ 0.15,\ 0.20,\ 0.10,\ 0.20,\ 0.10,\ 0.15)$$

Defined in `src/cwc/scorer.py` as `DEFAULT_W`. During OntoRL training the weights are
overridden by the JSON file at `$CWC_WEIGHTS`, which the scorer re-reads on mtime
change so the reward function is hot-swappable without restarting the trainer.

---

## 5. Two checks worth reading closely

### 5.1 `P1-grounding` (A3)

```python
rapidfuzz.fuzz.partial_ratio(norm(quote), norm(page_text)) >= 90
```

This runs on the **full** quote. `QUOTE_CAP = 86` is applied **only** inside
`rewards.quote_coverage()` when computing A7 section coverage. The ordering matters:
truncating first would make the grounding check trivially passable by any short
prefix of a real sentence.

`norm()` strips all whitespace, so line-break artifacts in the OCR text do not cause
false failures.

### 5.2 `P4-unit` (A4)

Pint resolves each `Quantity`'s `unit` string and checks dimensional consistency
against the `symbol`'s declared physical dimension. This catches the most common
silent error in materials-science extraction — a stress reported in the wrong unit,
or a length reported as a reciprocal length.

---

## 6. Recommended content (`R1`–`R9`)

These are `sh:Info` shapes, so violating them lowers A6 but never invalidates a unit.
They encode what a *good* unit of each type should contain, and they are the source of
the per-type "what to write" block in the compilation prompt (`src/cwc/prompt_v2.py`).

| Shape | Requirement |
|---|---|
| `R1-concept-placed` | a `Concept` should be placed in the concept taxonomy (`isKindOf`, `partOf`, `contrastsWith`, `propertyOf`, or `measuredBy`) |
| `R2-quantity-unit` | a `Quantity` should specify its `unit` (`1` if dimensionless) |
| `R3-principle-scope` | a `Principle` should link via `explains` or `appliesTo` |
| `R4-formula-meaning` | a `Formula` should link via `formalizes`, `defines`, `derivedFrom`, or `basedOn` |
| `R5-fact-about` | a `Fact` should state which knowledge unit it is `about` |
| `R6-procedure-basis` | a `Procedure` should link via `basedOn` to its underlying principle |
| `R7-example-solution` | a `WorkedExample` should provide ordered solution steps (`hasStep`) and an `answer` |
| `R8-example-basis` | a `WorkedExample` should link via `basedOn` to the principle or formula it applies |
| `R9-misconception-fix` | a `Misconception` should specify both `correctedBy` and `whyPlausible` |

---

## 7. Validating the ontology

```python
from rdflib import Graph
from pyshacl import validate

data = Graph().parse("ontology/ek-core-v3.0.ttl", format="turtle")
shapes = Graph().parse("ontology/ek-shapes.ttl", format="turtle")
conforms, results_graph, results_text = validate(data, shacl_graph=shapes)
print(conforms, results_text[:2000])
```

To validate a compiled store rather than the ontology itself, point `data` at the
materialized unit graph and run `scorer.score()` instead — that is what the training
reward and the paper's Table 1 both use.
