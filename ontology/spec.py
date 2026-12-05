"""Generate the compiler-facing specification text directly from the ontology files.

Keeping the prompt generated (not hand-written) guarantees that what the model is
told and what the validator checks are the same thing.
"""

from pathlib import Path

from rdflib import Graph
from rdflib.namespace import RDFS, SKOS

import cards

HERE = Path(__file__).resolve().parent
EK = cards.EK
ONTO = Graph().parse(HERE / "ek-core.ttl")

TYPE_ORDER = ["Concept", "Quantity", "MaterialConcept", "ProcessConcept", "Principle", "Formula", "Fact",
              "Procedure", "WorkedExample", "Misconception"]
REL_FIELDS = {v: k for k, v in cards.LINKS.items()}


def _zh(node, prop, g=None):
    for o in (g or ONTO).objects(node, prop):
        if getattr(o, "language", None) == "zh":
            return str(o)
    return ""


def type_section(onto_path: str | Path | None = None) -> str:
    """Type definitions + decision tests; pass an older ontology file to reproduce its wording."""
    g = Graph().parse(onto_path) if onto_path else ONTO
    lines = []
    for t in TYPE_ORDER:
        c = EK[t]
        parent = " (Concept 的细分)" if t in ("Quantity", "MaterialConcept", "ProcessConcept") else ""
        ex = _zh(c, SKOS.example, g)
        lines.append(f"- {t}「{_zh(c, RDFS.label, g)}」{parent}：{_zh(c, SKOS.definition, g)}"
                     f"\n  判定：{_zh(c, EK.decisionTest, g)}" + (f"\n  例：{ex}" if ex else ""))
    return "\n".join(lines)


def relation_section() -> str:
    lines = []
    for field, prop in cards.LINKS.items():
        d = _zh(prop, SKOS.definition)
        lines.append(f"- {field}（{_zh(prop, RDFS.label)}）" + (f"：{d}" if d else ""))
    return "\n".join(lines)


def fields_section() -> str:
    common = sorted(cards.COMMON)
    lines = [f"所有类型共有：{', '.join(common)}"]
    for t in TYPE_ORDER:
        extra = sorted(cards.FIELDS_BY_TYPE[t] - cards.COMMON)
        lines.append(f"- {t}：{', '.join(extra)}")
    return "\n".join(lines)


RULES = """硬性规则（违反会被自动检查出来）：
1. 每张卡片恰有一个 type；只能使用该类型允许的字段。
2. id 用小写英文、数字、连字符；label 1–40 字。
3. 每张卡片至少一个 sources，每项 {doc, page|locator, quote}；quote 必须从原文逐字复制 8–300 字（含原文中的公式写法），不得改写。
4. Concept 及其细分必须有 definition；Quantity 必须有 symbol（LaTeX 写法）和 unit（如 MPa、cm^-2、1）。
5. Principle 必须有 statement 和 principle_kind（law/rule/theorem/theory/model/mechanism/criterion）。
6. Formula 必须有 latex 和 variables（每个变量 {symbol, meaning, unit, quantity?}），symbol 必须原样出现在 latex 中。
7. Fact 必须有 statement；带数值时写 values（{quantity, value 或 min/max, unit, condition}），数值必须能在原文中找到；quantity 优先写已有物理量卡片的 id，没有卡片时直接写量的名称。
8. Procedure 必须有 procedure_kind（experiment/test_standard/calculation/algorithm/fabrication/analysis）和至少 2 个 steps。
9. WorkedExample 必须有 problem 和 exemplifies；Misconception 必须有 statement、correct_understanding、distorts。
10. 关系字段只能指向本批或已有卡片的 id；先修关系不能成环；relatedTo 每张最多 5 条，能用具体关系就不要用 relatedTo。
11. effects 写因果：{cause, effect, polarity: increases|decreases|causes|enables|inhibits, condition?}，cause/effect 可写 self。
12. 不要编造原文没有的知识；原文没讲清的内容宁可不写。"""


def spec() -> str:
    return (f"# 卡片类型\n{type_section()}\n\n# 关系字段（值为卡片 id 列表）\n{relation_section()}\n\n"
            f"# 各类型允许的字段\n{fields_section()}\n\n# {RULES}")


if __name__ == "__main__":
    print(spec())
