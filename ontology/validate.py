"""Validate a compiled wiki: SHACL (ek-shapes.ttl) + checks SHACL cannot express.

    python validate.py <wiki_dir> [--json report.json]

Programmatic checks
  P1-grounding   every source quote must occur (fuzzy, >= 90) in the cited page text
  P2-variables   every declared variable symbol occurs in the LaTeX; undeclared symbols warned
  P3-latex       LaTeX braces balanced and parseable
  P4-unit        units parse with pint
  P5-forward     prerequisite taught in a later chapter (warning)
  P6-number      every numeric value of a Fact occurs in the cited page text
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pint
from pylatexenc.latexwalker import LatexWalker
from pyshacl import validate as shacl_validate
import rdflib.plugins.sparql.processor as _sparql

# 2026-10-26: pyshacl runs every SPARQL constraint once per focus node with the same query text, and rdflib parses the
# text again each time (about 3/4 of a validation of a 600-card chapter). Parse once and reuse the prepared query, the
# path rdflib itself offers for repeated queries; results unchanged (checked on 160 RL samples' rewards).
_PREPARED = {}
_orig_query = _sparql.SPARQLProcessor.query


def _prepared_query(self, strOrQuery, initBindings=None, initNs=None, base=None, DEBUG=False):
    if isinstance(strOrQuery, str):
        key = (strOrQuery, base, tuple(sorted((initNs or {}).items(), key=lambda kv: kv[0])))
        if key not in _PREPARED:
            _PREPARED[key] = _sparql.translateQuery(_sparql.parseQuery(strOrQuery), base, initNs)
        strOrQuery = _PREPARED[key]
    return _orig_query(self, strOrQuery, initBindings, initNs, base, DEBUG)


_sparql.SPARQLProcessor.query = _prepared_query
from rapidfuzz import fuzz
from rdflib import Graph, URIRef
from rdflib.namespace import SH

import cards

HERE = Path(__file__).resolve().parent
ONTO = Graph().parse(HERE / "ek-core.ttl")
SHAPES = Graph().parse(HERE / "ek-shapes.ttl")
UREG = pint.UnitRegistry()
WARN_CODES = {"C0-link-by-label"}
UNIT_MAP = {"℃": "degC", "°C": "degC", "μm": "um", "µm": "um", "Å": "angstrom", "次": "count", "周次": "count",
            "cycle": "count", "%": "percent", "‰": "permille", "Ω": "ohm", "·": "*", "×": "*", "−": "-"}


COUNT_WORDS = {"个", "种", "条", "次", "篇", "组", "项", "件", "块", "items", "count"}


def _unit(u: str):
    u = str(u).strip()
    if u in COUNT_WORDS:
        return UREG.dimensionless
    for a, b in UNIT_MAP.items():
        u = u.replace(a, b)
    u = re.sub(r"\^\(?\s*([-+]?\d+)\s*/\s*(\d+)\s*\)?", lambda m: f"**({m.group(1)}/{m.group(2)})", u)
    u = re.sub(r"\^\{([^}]*)\}", r"**(\1)", u)
    return UREG.parse_units(u.replace("^", "**"))

# Shape IRI -> constraint id (sh:name of the shape or of its property shape)
def _names(shapes: Graph) -> dict:
    out = {}
    for s, n in shapes.subject_objects(SH.name):
        out[s] = str(n)
    return out


SHAPE_NAMES = _names(SHAPES)


def _norm(text: str) -> str:
    # 2026-10-26: only real HTML tags (was <[^>]+>, which also ate the text between a formula "<" and the next ">")
    text = re.sub(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*)?/?>", "", text)
    text = re.sub(r"\\(mathrm|boldsymbol|mathbf|text)\s*", "", text)
    return re.sub(r"[\s$\\{}~*#_^|·，。,.;；:：、（）()\[\]【】“”\"'‘’-]", "", text)


def _page_text(doc: dict, page, locator: str | None, root: Path) -> str | None:
    if page is not None and doc.get("pages_dir"):
        texts = []
        for p in cards.page_list(page):
            f = (root / doc["pages_dir"] / f"p{p:04d}.md")
            if f.exists():
                texts.append(f.read_text(encoding="utf-8"))
        return "\n".join(texts) if texts else None
    if locator and doc.get("locator_dir"):
        f = (root / doc["locator_dir"] / locator)
        return f.read_text(encoding="utf-8") if f.exists() else None
    return None


LATEX_SYMBOL = re.compile(r"(\\[A-Za-z]+|[A-Za-z])(?:_\{([^{}]*)\}|_([A-Za-z0-9]))?")
NOT_SYMBOLS = {"\\frac", "\\sqrt", "\\left", "\\right", "\\cdot", "\\times", "\\mathrm", "\\text", "\\ln",
               "\\exp", "\\log", "\\sin", "\\cos", "\\tan", "\\sum", "\\int", "\\approx", "\\le", "\\ge",
               "\\leq", "\\geq", "\\infty", "\\partial", "\\mathbf", "\\boldsymbol", "\\quad", "\\,", "\\d"}


def _symbols(latex: str) -> set[str]:
    out = set()
    clean = _unwrap(latex)  # 2026-10-26: was removed, which turned x_{\mathrm{e}} into x_ (false P2 violations)
    for m in LATEX_SYMBOL.finditer(clean):
        base = m.group(1)
        if base in NOT_SYMBOLS:
            continue
        sub = m.group(2) or m.group(3) or ""
        out.add(base + ("_" + sub.replace(" ", "") if sub else ""))
    return out


def _unwrap(latex: str) -> str:
    return re.sub(r"\\(?:mathrm|text|rm|mathit|operatorname)\s*\{([^{}]*)\}", r"\1", latex)


def _canon_symbol(sym: str) -> str:
    sym = _unwrap(sym.strip().strip("$")).replace(" ", "")
    m = re.fullmatch(r"(\\?[A-Za-z]+)(?:_\{?([^{}]*)\}?)?", sym)
    if not m:
        return sym
    return m.group(1) + ("_" + m.group(2) if m.group(2) else "")


def _num_norm(text: str) -> str:
    text = text.replace(" ", "").replace("{", "").replace("}", "").replace("\\times", "×")
    return text


def to_number(x) -> float | None:
    """Parse 1e6, '10^6', '5×10^19', '5*10^19' -> float; None if not a number."""
    if isinstance(x, (int, float)):
        return float(x)
    t = str(x).strip().replace(" ", "").replace("×", "*").replace("−", "-").replace("{", "").replace("}", "")
    m = re.fullmatch(r"([-+]?\d*\.?\d+)?\*?10\^([-+]?\d+)", t)
    if m:
        return float(m.group(1) or 1) * 10 ** int(m.group(2))
    try:
        return float(t)
    except ValueError:
        return None


def _num_forms(x) -> set[str]:
    """String forms a number may take in OCR text (10^{6} -> 10^6, 1e6, 1×10^6 ...)."""
    import math
    x = to_number(x)
    if x is None or not math.isfinite(x):  # inf/nan (e.g. "1e999") cannot be grounded; 2026-10-25 crash fix
        return set()
    forms = {f"{x:g}", f"{x:.1f}", str(int(x)) if x == int(x) else f"{x:g}"}
    if x > 0:
        k = math.log10(x)
        if abs(k - round(k)) < 1e-9:
            forms |= {f"10^{int(round(k))}", f"10^({int(round(k))})", f"10{int(round(k))}"}
        else:
            mant, exp = f"{x:e}".split("e")
            mant = f"{float(mant):g}"
            forms |= {f"{mant}×10^{int(exp)}", f"{mant}*10^{int(exp)}", f"{mant}×10{int(exp)}"}
    return forms


def run(wiki_dir: str | Path, root: str | Path | None = None) -> dict:
    wiki_dir = Path(wiki_dir)
    root = Path(root) if root else wiki_dir
    w = cards.load(wiki_dir)
    issues = [{"id": c, "card": cid, "msg": msg, "severity": "Warning" if c in WARN_CODES else "Violation"}
              for c, cid, msg in w.errors]

    conforms, report, _ = shacl_validate(w.graph, shacl_graph=SHAPES, ont_graph=None, inference="none",
                                         advanced=True, allow_warnings=True)
    for r in report.subjects(SH.focusNode, None):
        pass
    for res in report.subjects(predicate=None, object=SH.ValidationResult):
        focus = report.value(res, SH.focusNode)
        shape = report.value(res, SH.sourceShape)
        sev = report.value(res, SH.resultSeverity)
        msg = report.value(res, SH.resultMessage)
        path = report.value(res, SH.resultPath)
        cid = str(focus).split("/card/")[-1].split("/")[0] if "/card/" in str(focus) else str(focus).rsplit("/", 1)[-1]
        cname = SHAPE_NAMES.get(shape)
        if cname is None:  # property shape without its own name: use the parent node shape's name
            parent = next(SHAPES.subjects(SH.property, shape), None)
            cname = SHAPE_NAMES.get(parent, "C?")
        issues.append({"id": cname, "card": cid, "severity": str(sev).rsplit("#", 1)[-1],
                       "msg": f"{msg or ''}{' [' + str(path).rsplit('#', 1)[-1] + ']' if path else ''}"})

    # P1 grounding
    for cid, m in w.cards.items():
        for src in cards._as_list(m.get("sources")):
            if not isinstance(src, dict) or not src.get("quote"):
                continue
            doc = w.docs.get(src.get("doc"))
            text = _page_text(doc, src.get("page"), src.get("locator"), root) if doc else None
            if text is None:
                issues.append({"id": "P1-grounding", "card": cid, "severity": "Violation", "msg": "找不到所引页面"})
                continue
            score = fuzz.partial_ratio(_norm(str(src["quote"])), _norm(text))
            if score < 90:
                issues.append({"id": "P1-grounding", "card": cid, "severity": "Violation",
                               "msg": f"引文与原文不符（相似度 {score:.0f}）"})
    # P2-P4 formulas and units
    for cid, m in w.cards.items():
        if m.get("type") == "Formula" and m.get("latex"):
            latex = str(m["latex"])
            if latex.count("{") != latex.count("}"):
                issues.append({"id": "P3-latex", "card": cid, "severity": "Violation", "msg": "LaTeX 括号不配对"})
            else:
                try:
                    LatexWalker(latex, tolerant_parsing=False).get_latex_nodes()
                except Exception as e:  # noqa: BLE001
                    issues.append({"id": "P3-latex", "card": cid, "severity": "Violation", "msg": f"LaTeX 无法解析: {e}"[:120]})
            in_latex = {_canon_symbol(x) for x in _symbols(latex)}
            declared = {_canon_symbol(str(v.get("symbol", ""))) for v in cards._as_list(m.get("variables"))}
            for sym in declared - in_latex:
                issues.append({"id": "P2-variables", "card": cid, "severity": "Violation", "msg": f"变量 {sym} 不在公式中"})
            for sym in in_latex - declared:
                issues.append({"id": "P2-variables", "card": cid, "severity": "Warning", "msg": f"公式中的 {sym} 未说明"})
        units = [m.get("unit")] + [v.get("unit") for v in cards._as_list(m.get("variables")) + cards._as_list(m.get("values"))
                                   if isinstance(v, dict)]
        for u in units:
            if u in (None, "", "1"):
                continue
            try:
                _unit(u)
            except Exception:  # noqa: BLE001
                issues.append({"id": "P4-unit", "card": cid, "severity": "Violation", "msg": f"单位无法解析: {u}"})
    # P6 numbers must be grounded in the cited pages
    for cid, m in w.cards.items():
        vals = [v for v in cards._as_list(m.get("values")) if isinstance(v, dict)]
        if not vals:
            continue
        pages = []
        for src in cards._as_list(m.get("sources")):
            doc = w.docs.get(src.get("doc")) if isinstance(src, dict) else None
            text = _page_text(doc, src.get("page"), src.get("locator"), root) if doc else None
            if text:
                pages.append(_num_norm(text))
        blob = "\n".join(pages)
        for v in vals:
            for f in ("value", "min", "max"):
                if v.get(f) is None:
                    continue
                forms = _num_forms(v[f])
                if not forms:
                    issues.append({"id": "C0-value", "card": cid, "severity": "Violation", "msg": f"{f} 不是数值: {v[f]}"})
                elif not any(form in blob for form in forms):
                    issues.append({"id": "P6-number", "card": cid, "severity": "Violation",
                                   "msg": f"数值 {v[f]} 在所引页面中找不到"})
    # P5 forward prerequisites
    course = __import__("yaml").safe_load((wiki_dir / "_course.yaml").read_text(encoding="utf-8"))
    order = {t["id"]: t.get("order", 0) for t in course.get("topics", [])}
    for cid, m in w.cards.items():
        for pre in cards._as_list(m.get("prerequisites")):
            pm = w.cards.get(str(pre))
            if pm and order.get(pm.get("topic"), 0) > order.get(m.get("topic"), 0):
                issues.append({"id": "P5-forward", "card": cid, "severity": "Warning",
                               "msg": f"先修 {pre} 在更靠后的章节"})

    hard = [i for i in issues if i["severity"] == "Violation"]
    return {"cards": len(w.cards), "triples": len(w.graph), "violations": len(hard),
            "warnings": sum(1 for i in issues if i["severity"] == "Warning"),
            "recommended_missing": sum(1 for i in issues if i["severity"] == "Info"),  # R shapes (v3.2), reward only "by_constraint": dict(Counter(i["id"] for i in issues)),
            "cards_with_violation": len({i["card"] for i in hard}), "issues": issues, "graph": w.graph}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wiki")
    ap.add_argument("--root", default=None)
    ap.add_argument("--json")
    a = ap.parse_args()
    rep = run(a.wiki, a.root)
    g = rep.pop("graph")
    print(json.dumps({k: v for k, v in rep.items() if k != "issues"}, ensure_ascii=False, indent=1))
    for i in rep["issues"]:
        print(f"  [{i['severity'][:4]}] {i['id']:<22} {i['card']:<28} {i['msg']}")
    if a.json:
        Path(a.json).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
