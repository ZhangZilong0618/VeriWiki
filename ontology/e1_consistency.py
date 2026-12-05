"""E1: logical consistency (OWL-RL closure over TBox + gold ABox) and pitfall scan of the TBox.

Pitfall ids follow OOPS! (Poveda-Villalón et al., 2014) where applicable:
P04 unconnected elements, P08 missing annotations, P11 missing domain/range,
P13 inverse not declared (informational), P06 cycles in the class hierarchy.
"""

import itertools
import json
from collections import defaultdict
from pathlib import Path

import owlrl
from rdflib import BNode, Graph
from rdflib.collection import Collection
from rdflib.namespace import OWL, RDF, RDFS, SKOS

import cards

HERE = Path(__file__).resolve().parent
EK = cards.EK

tbox = Graph().parse(HERE / "ek-core.ttl")
abox = cards.load(HERE / "gold").graph
g = Graph()
for t in tbox:
    g.add(t)
for t in abox:
    g.add(t)
n_before = len(g)
owlrl.DeductiveClosure(owlrl.OWLRL_Semantics, axiomatic_triples=False, datatype_axioms=False).expand(g)

problems = []
# disjointness
for d in tbox.subjects(RDF.type, OWL.AllDisjointClasses):
    members = list(Collection(tbox, tbox.value(d, OWL.members)))
    for a, b in itertools.combinations(members, 2):
        both = set(g.subjects(RDF.type, a)) & set(g.subjects(RDF.type, b))
        for x in both:
            problems.append(("disjointness", str(x), f"{a.n3(g.namespace_manager)} & {b.n3(g.namespace_manager)}"))
# owl:Nothing, irreflexive, asymmetric, functional
for x in g.subjects(RDF.type, OWL.Nothing):
    problems.append(("owl:Nothing", str(x), ""))
for p in tbox.subjects(RDF.type, OWL.IrreflexiveProperty):
    for s, o in g.subject_objects(p):
        if s == o:
            problems.append(("irreflexive", str(s), str(p)))
for p in tbox.subjects(RDF.type, OWL.AsymmetricProperty):
    for s, o in g.subject_objects(p):
        if (o, p, s) in g:
            problems.append(("asymmetric", str(s), str(p)))
for p in tbox.subjects(RDF.type, OWL.FunctionalProperty):
    vals = defaultdict(set)
    for s, o in g.subject_objects(p):
        vals[s].add(o)
    for s, os in vals.items():
        if len(os) > 1:
            problems.append(("functional", str(s), f"{p} -> {len(os)} values"))

# pitfall scan on the TBox
pit = []
classes = {c for c in tbox.subjects(RDF.type, OWL.Class) if not isinstance(c, BNode) and str(c).startswith(str(EK))}
oprops = {p for p in tbox.subjects(RDF.type, OWL.ObjectProperty) if str(p).startswith(str(EK))}
dprops = {p for p in tbox.subjects(RDF.type, OWL.DatatypeProperty) if str(p).startswith(str(EK))}
for e in classes | oprops | dprops:
    langs = {getattr(l, "language", None) for l in tbox.objects(e, RDFS.label)}
    if "zh" not in langs:
        pit.append(("P08-missing-zh-label", str(e)))
    if e in classes and not (set(tbox.objects(e, SKOS.definition)) | set(tbox.objects(e, RDFS.comment))):
        pit.append(("P08-missing-definition", str(e)))
for p in oprops:
    if not set(tbox.objects(p, RDFS.domain)) and not set(tbox.objects(p, RDFS.subPropertyOf)) and not set(tbox.objects(p, OWL.equivalentProperty)) and not set(tbox.objects(p, OWL.inverseOf)):
        pit.append(("P11-missing-domain", str(p)))
    if not set(tbox.objects(p, RDFS.range)) and not set(tbox.objects(p, OWL.inverseOf)) and not set(tbox.objects(p, OWL.equivalentProperty)):
        pit.append(("P11-missing-range", str(p)))
sub = defaultdict(set)
for c in classes:
    for sup in tbox.objects(c, RDFS.subClassOf):
        sub[c].add(sup)
def reach(c, seen=()):
    for s in sub.get(c, ()):
        if s == c or s in seen:
            return True
        if reach(s, seen + (c,)):
            return True
    return False
for c in classes:
    if reach(c):
        pit.append(("P06-class-cycle", str(c)))
used = {p for _, p, _ in abox}
types_used = set(abox.objects(None, RDF.type))
unused_props = sorted(str(p).split("#")[1] for p in oprops | dprops if p not in used)
unused_classes = sorted(str(c).split("#")[1] for c in classes if c not in types_used)

report = {
    "triples_asserted": n_before, "triples_after_owlrl": len(g),
    "inconsistencies": problems, "pitfalls": pit,
    "tbox": {"classes": len(classes), "object_properties": len(oprops), "datatype_properties": len(dprops)},
    "gold_coverage": {"unused_properties": unused_props, "unused_classes": unused_classes},
}
(HERE / "results").mkdir(exist_ok=True)
(HERE / "results" / "e1_consistency.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: (v if k != "inconsistencies" else v[:10]) for k, v in report.items()}, ensure_ascii=False, indent=1))
