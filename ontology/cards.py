"""Convert compiled wiki cards (Markdown + YAML front matter) to RDF under EduOnto v3.

A wiki is a directory with
    _course.yaml   documents and topic tree
    *.md           one card per file

Unknown fields, unknown card types and malformed values are reported as
schema errors (constraint id C0) instead of being silently dropped, because the
same report is used as a training reward.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, SKOS, XSD

EK = Namespace("https://edu-llm-wiki.org/ontology/edu-onto-v3#")
EO = Namespace("https://edu-llm-wiki.org/ontology/edu-onto-v2#")

SUPER = {"Quantity": ["Concept"], "MaterialConcept": ["Concept"], "ProcessConcept": ["Concept"]}
TYPES = {t: EK[t] for t in ("Concept", "Quantity", "MaterialConcept", "ProcessConcept", "Principle",
                            "Formula", "Fact", "Procedure", "WorkedExample", "Misconception")}
BLOOM = {"remember": EO.lvRemember, "understand": EO.lvUnderstand, "apply": EO.lvApply,
         "analyze": EO.lvAnalyze, "evaluate": EO.lvEvaluate, "create": EO.lvCreate}

# card field -> ek property, for links to other cards (values are card ids)
LINKS = {
    "prerequisites": EK.hasPrerequisite, "kind_of": EK.isKindOf, "part_of": EK.partOf,
    "contrasts_with": EK.contrastsWith, "related_to": EK.relatedTo, "explains": EK.explains,
    "applies_to": EK.appliesTo, "formalizes": EK.formalizes, "defines": EK.defines,
    "derived_from": EK.derivedFrom, "approximates": EK.approximates, "based_on": EK.basedOn, "measured_by": EK.measuredBy,
    "property_of": EK.propertyOf, "indicates": EK.indicates, "observed_in": EK.observedIn,
    "exemplifies": EK.exemplifies, "about": EK.about, "distorts": EK.distorts,
    "corrected_by": EK.correctedBy,
}
# card field -> ek data property (string values; lists allowed where noted)
TEXT = {
    "definition": SKOS.definition, "statement": EK.statement, "symbol": EK.symbol, "unit": EK.unit,
    "latex": EK.latex, "principle_kind": EK.principleKind, "procedure_kind": EK.procedureKind,
    "standard": EK.standardCode, "problem": EK.problem, "answer": EK.answer,
    "correct_understanding": EK.correctUnderstanding, "why_plausible": EK.whyPlausible,
}
TEXT_LISTS = {"conditions": EK.condition, "assumptions": EK.assumption, "aliases": SKOS.altLabel}
STRUCTURED = {"id", "type", "label", "topic", "sources", "variables", "values", "steps", "effects",
              "bloom", "difficulty", "key_point", "is_about"}
ALLOWED = set(LINKS) | set(TEXT) | set(TEXT_LISTS) | STRUCTURED

COMMON = {"id", "type", "label", "aliases", "topic", "sources", "prerequisites", "contrasts_with", "related_to",
          "indicates", "observed_in", "is_about", "bloom", "difficulty", "key_point", "effects", "conditions"}
CONCEPT = COMMON | {"definition", "kind_of", "part_of"}
# Which fields each card type may carry (closed per type, so a mistyped card is caught
# even when no other card points at it).
FIELDS_BY_TYPE = {
    "Concept": CONCEPT,
    "Quantity": CONCEPT | {"symbol", "unit", "measured_by", "property_of"},
    "MaterialConcept": CONCEPT,
    "ProcessConcept": CONCEPT,
    "Principle": COMMON | {"statement", "principle_kind", "explains", "applies_to"},
    "Formula": COMMON | {"latex", "variables", "formalizes", "defines", "derived_from", "approximates",
                         "assumptions", "applies_to", "based_on"},
    "Fact": COMMON | {"statement", "about", "values", "exemplifies"},
    "Procedure": COMMON | {"procedure_kind", "steps", "standard", "applies_to", "based_on"},
    "WorkedExample": COMMON | {"problem", "steps", "answer", "exemplifies", "based_on"},
    "Misconception": COMMON | {"statement", "correct_understanding", "why_plausible", "distorts", "corrected_by"},
}


@dataclass
class Wiki:
    graph: Graph
    cards: dict = field(default_factory=dict)      # id -> parsed front matter
    bodies: dict = field(default_factory=dict)     # id -> markdown body
    errors: list = field(default_factory=list)     # (constraint, card id, message)
    docs: dict = field(default_factory=dict)       # doc id -> document record
    base: str = "https://example.org/wiki/"
    resolver: object = None

    def card(self, cid: str) -> URIRef:
        from urllib.parse import quote
        return URIRef(self.base + "card/" + quote(str(cid), safe="-_.~"))


def _split(text: str) -> tuple[dict, str]:
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.S)
    if not m:
        raise ValueError("缺少 YAML 头")
    meta = yaml.safe_load(m.group(1)) or {}
    if not isinstance(meta, dict):
        raise ValueError("YAML 头不是映射")
    return meta, m.group(2)


def page_list(p) -> list[int]:
    """"117" / 117 / "117-118" / "117–118" / "117,118" -> [117, 118]; [] if not page numbers."""
    import re as _re
    if isinstance(p, int):
        return [p] if p > 0 else []
    nums = [int(x) for x in _re.findall(r"\d+", str(p))]
    if not nums or _re.search(r"[^\d\s,，、\-–~～至]", str(p)):
        return []
    if len(nums) == 2 and _re.search(r"[-–~～至]", str(p)) and nums[1] >= nums[0] and nums[1] - nums[0] <= 5:
        return list(range(nums[0], nums[1] + 1))
    return nums


def _as_list(v):
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


def load(wiki_dir: str | Path, base: str = "https://example.org/wiki/") -> Wiki:
    wiki_dir = Path(wiki_dir)
    g = Graph()
    g.bind("ek", EK), g.bind("skos", SKOS)
    w = Wiki(g, base=base)
    course = yaml.safe_load((wiki_dir / "_course.yaml").read_text(encoding="utf-8"))
    lang = course.get("lang", "zh")

    for d in course.get("documents", []):
        w.docs[d["id"]] = d
        doc = URIRef(base + "doc/" + d["id"])
        g.add((doc, RDF.type, EK.Document))
        g.add((doc, SKOS.prefLabel, Literal(d.get("title", d["id"]))))
        if d.get("kind"):
            g.add((doc, EK.docKind, Literal(d["kind"])))
    for t in course.get("topics", []):
        node = URIRef(base + "topic/" + t["id"])
        g.add((node, RDF.type, EK.Topic))
        g.add((node, SKOS.prefLabel, Literal(t.get("label", t["id"]), lang=lang)))
        if t.get("parent"):
            g.add((node, SKOS.broader, URIRef(base + "topic/" + t["parent"])))
        if t.get("order") is not None:
            g.add((node, EK.topicOrder, Literal(int(t["order"]))))
    topic_ids = {t["id"] for t in course.get("topics", [])}

    for path in sorted(wiki_dir.glob("*.md")):
        try:
            meta, body = _split(path.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001 - every parse problem becomes a schema error
            w.errors.append(("C0-parse", path.stem, str(e)))
            continue
        cid = str(meta.get("id", path.stem))
        if cid in w.cards:
            w.errors.append(("C0-duplicate-id", cid, "卡片编号重复"))
            continue
        w.cards[cid], w.bodies[cid] = meta, body
    # links may name a card by its label or alias instead of its id: resolve, but warn
    names = {}
    for cid, meta in w.cards.items():
        for n in [meta.get("label")] + _as_list(meta.get("aliases")):
            if n:
                names.setdefault(str(n).strip().lower(), cid)
    w.resolver = lambda target, cid: _resolve(w, names, target, cid)
    for cid, meta in w.cards.items():
        _card_to_rdf(w, cid, meta, lang, topic_ids)
    return w


def _resolve(w: Wiki, names: dict, target: str, cid: str) -> str:
    target = str(target).strip()
    if target in w.cards or target == "self":
        return target
    hit = names.get(target.lower())
    if hit:
        w.errors.append(("C0-link-by-label", cid, f"关系用名称“{target}”而不是编号引用卡片"))
        return hit
    return target


def _card_to_rdf(w: Wiki, cid: str, m: dict, lang: str, topic_ids: set) -> None:
    g, s = w.graph, w.card(cid)
    err = lambda c, msg: w.errors.append((c, cid, msg))  # noqa: E731
    for k in m:
        if k not in ALLOWED:
            err("C0-unknown-field", f"未知字段 {k}")
    t = m.get("type")
    if t not in TYPES:
        err("C0-type", f"未知类型 {t}")
    else:
        for tt in [t] + SUPER.get(t, []) + ["KnowledgeUnit"]:
            g.add((s, RDF.type, EK[tt]))
        for k in m:
            if k in ALLOWED and k not in FIELDS_BY_TYPE[t]:
                err("C0-field-for-type", f"{t} 卡片不应有字段 {k}")
    g.add((s, EK.cardId, Literal(cid)))
    if m.get("label"):
        g.add((s, SKOS.prefLabel, Literal(str(m["label"]), lang=lang)))
    if m.get("topic"):
        if m["topic"] not in topic_ids:
            err("C0-topic", f"未知主题 {m['topic']}")
        g.add((s, EK.inTopic, URIRef(w.base + "topic/" + str(m["topic"]))))

    for f, p in LINKS.items():
        for target in _as_list(m.get(f)):
            g.add((s, p, w.card(w.resolver(target, cid))))
    for f, p in TEXT.items():
        if m.get(f) is not None:
            if isinstance(m[f], (list, dict)):
                err("C0-value", f"{f} 应为单个值")
                continue
            g.add((s, p, Literal(str(m[f]), lang=lang) if p in (SKOS.definition,) else Literal(str(m[f]))))
    for f, p in TEXT_LISTS.items():
        for v in _as_list(m.get(f)):
            g.add((s, p, Literal(str(v))))
    for iri in _as_list(m.get("is_about")):
        g.add((s, EK.isAbout, URIRef(str(iri))))

    if m.get("bloom") is not None:
        if m["bloom"] in BLOOM:
            g.add((s, EK.bloomLevel, BLOOM[m["bloom"]]))
        else:
            err("C0-value", f"bloom 取值错误 {m['bloom']}")
    if m.get("difficulty") is not None:
        g.add((s, EK.difficulty, Literal(m["difficulty"], datatype=XSD.integer)))
    if m.get("key_point") is not None:
        g.add((s, EK.isKeyPoint, Literal(bool(m["key_point"]))))

    for i, src in enumerate(_as_list(m.get("sources"))):
        if not isinstance(src, dict):
            err("C0-value", "sources 每项应为 {doc, page|locator, quote}")
            continue
        span = URIRef(f"{w.base}card/{cid}/src{i}")
        g.add((s, EK.hasSource, span))
        g.add((span, RDF.type, EK.SourceSpan))
        if src.get("doc"):
            if src["doc"] not in w.docs:
                err("C0-doc", f"未知资料 {src['doc']}")
            g.add((span, EK.inDocument, URIRef(w.base + "doc/" + str(src["doc"]))))
        if src.get("page") is not None:
            pages = page_list(src["page"])
            if pages:
                g.add((span, EK.page, Literal(pages[0], datatype=XSD.positiveInteger)))
            else:
                err("C0-value", f"页码无法识别: {src['page']}")
        if src.get("locator"):
            g.add((span, EK.locator, Literal(str(src["locator"]))))
        if src.get("quote"):
            g.add((span, EK.quote, Literal(str(src["quote"]))))

    for i, v in enumerate(_as_list(m.get("variables"))):
        node = URIRef(f"{w.base}card/{cid}/var{i}")
        g.add((s, EK.hasVariable, node))
        g.add((node, RDF.type, EK.Variable))
        for f, p in (("symbol", EK.symbol), ("meaning", EK.meaning), ("unit", EK.unit)):
            if v.get(f) is not None:
                g.add((node, p, Literal(str(v[f]))))
        if v.get("quantity"):
            g.add((node, EK.refersTo, w.card(w.resolver(v["quantity"], cid))))

    for i, v in enumerate(_as_list(m.get("values"))):
        node = URIRef(f"{w.base}card/{cid}/val{i}")
        g.add((s, EK.hasValue, node))
        g.add((node, RDF.type, EK.QuantityValue))
        if v.get("quantity"):
            q = w.resolver(v["quantity"], cid)
            if q in w.cards:  # a card exists for this quantity: link it (must then be a Quantity card)
                g.add((node, EK.ofQuantity, w.card(q)))
            else:             # incidental quantity without its own card: keep its name
                g.add((node, EK.quantityName, Literal(str(v["quantity"]))))
        for f, p in (("value", EK.numericValue), ("min", EK.minValue), ("max", EK.maxValue)):
            if v.get(f) is not None:
                from validate import to_number
                num = to_number(v[f])
                if num is None:
                    err("C0-value", f"{f} 不是数值: {v[f]}")
                else:
                    g.add((node, p, Literal(num, datatype=XSD.double)))
        if v.get("unit") is not None:
            g.add((node, EK.unit, Literal(str(v["unit"]))))
        if v.get("condition"):
            g.add((node, EK.condition, Literal(str(v["condition"]))))

    for i, step in enumerate(_as_list(m.get("steps")), start=1):
        node = URIRef(f"{w.base}card/{cid}/step{i}")
        g.add((s, EK.hasStep, node))
        g.add((node, RDF.type, EK.Step))
        g.add((node, EK.stepOrder, Literal(i, datatype=XSD.positiveInteger)))
        g.add((node, EK.stepText, Literal(str(step))))

    for i, e in enumerate(_as_list(m.get("effects"))):
        node = URIRef(f"{w.base}card/{cid}/eff{i}")
        g.add((s, EK.assertsCausal, node))
        g.add((node, RDF.type, EK.CausalStatement))
        for f, p, pname in (("cause", EK.cause, EK.causeName), ("effect", EK.effect, EK.effectName)):
            target = e.get(f)
            if not target:
                continue
            t = cid if target == "self" else w.resolver(target, cid)
            if t in w.cards:
                g.add((node, p, w.card(t)))
            else:  # a factor without its own card: keep its name
                g.add((node, pname, Literal(str(target))))
        if e.get("polarity"):
            g.add((node, EK.polarity, Literal(str(e["polarity"]))))
        if e.get("condition"):
            g.add((node, EK.condition, Literal(str(e["condition"]))))
