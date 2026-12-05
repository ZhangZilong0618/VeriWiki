"""Compile prompt v2 (2026-10-26, data pilot): richer examples, ontology-derived "what to write",
page markers at every paragraph, and a shortened index of earlier cards.

Changes against compile.SYSTEM (v1), each from an observed failure of the trained 8B:
  * examples: v1 had 4 cards on one topic (Principle, Formula, ProcessConcept, Misconception), quoted from the
    held-out test book; v2 has one card of each of the 10 types, on a self-written passage about a subject that is
    in none of the books (cement), with the source passage shown so that the page rule can be seen in use
  * page rule: v1 had one 【第N页】 marker per page; 64% of the student's failed quotes were copied correctly but given
    the page next to it (quote within ~120 characters of a page break). v2 puts a marker before every paragraph
  * "what to write" per type is read off the ontology's recommended-content shapes (ek-shapes.ttl R1-R9)
  * key_point: v1 never said when not to set it (student: 92% of concepts marked); v2 gives a rule
  * quotes: 8-300 characters -> 8-150 (teacher 90th percentile 86; the student's quotes grew to 138 on average)
  * index of earlier cards: v1 listed every earlier card of the chapter (median 4.7k, max 19k tokens); v2 lists
    the cards of the previous section plus the cards most related to this section's text
"""

from __future__ import annotations

import re

from cwc import compile as comp

# ---------------------------------------------------------------- example (self-written, not from any book)
EXAMPLE_INDEX = """- binder: 胶凝材料（MaterialConcept）
- concrete: 混凝土（MaterialConcept）
- compressive-strength: 抗压强度（Quantity）
- setting-hardening: 凝结硬化（ProcessConcept）"""

EXAMPLE_TEXT = """【第41页】
3.2 硅酸盐水泥的水化与硬化

【第41页】
硅酸盐水泥是以硅酸钙为主要成分的熟料，加入适量石膏磨细制成的水硬性胶凝材料。硅酸盐水泥熟料的主要矿物是硅酸三钙（C3S）、硅酸二钙（C2S）、铝酸三钙（C3A）和铁铝酸四钙（C4AF），其中 C3S 的含量为 37%～60%。

【第41页】
水泥加水拌和后，熟料矿物与水发生化学反应，称为水化。水化产物逐渐形成网状结构，使浆体失去可塑性并产生强度。

【第41页】
混凝土的强度主要取决于水泥强度和水灰比（拌合用水与水泥的质量比）。在水泥强度相同时，水灰比越大，多余的水分蒸发后留下的孔隙越多，混凝土强度越低。这一规律可用鲍罗米公式表示：

【第41页】
$$ f_{cu}=\\alpha_{a}f_{ce}\\left(\\frac{C}{W}-\\alpha_{b}\\right) $$
式中 fcu 为混凝土 28 d 抗压强度，fce 为水泥实际强度，C/W 为灰水比，αa、αb 为回归系数，采用碎石时 αa=0.53、αb=0.20。

【第41页】
常有人认为拌合时多加水能使混凝土更密实、强度更高。实际上，水泥水化所需的水只占水泥质量的 23% 左右，多加的水
【第42页】
蒸发后留下孔隙，反而使强度降低。

【第42页】
水泥胶砂强度的测定方法如下：先按水泥与标准砂质量比 1:3、水灰比 0.5 拌制胶砂；再将胶砂装入 40 mm×40 mm×160 mm 试模振实成型；试件在标准条件下养护至规定龄期后，分别测定其抗折强度和抗压强度。

【第42页】
例 3.1 某混凝土采用碎石，水泥实际强度 fce=48.0 MPa，灰水比 C/W=2.0，试估算其 28 d 抗压强度。
解：由鲍罗米公式，fcu=0.53×48.0×(2.0−0.20)=45.8 MPa。"""

EXAMPLE_CARDS = [
    """---
id: portland-cement
type: MaterialConcept
label: 硅酸盐水泥
topic: ex-3-2
definition: 以硅酸钙为主要成分的熟料加适量石膏磨细制成的水硬性胶凝材料。
kind_of:
- binder
sources:
- doc: demo_book
  page: 41
  quote: 硅酸盐水泥是以硅酸钙为主要成分的熟料，加入适量石膏磨细制成的水硬性胶凝材料。
key_point: true
---""",
    """---
id: clinker-minerals
type: Concept
label: 水泥熟料矿物
aliases:
- 熟料矿物
topic: ex-3-2
definition: 硅酸盐水泥熟料中的主要矿物，包括 C3S、C2S、C3A 和 C4AF。
part_of:
- portland-cement
sources:
- doc: demo_book
  page: 41
  quote: 硅酸盐水泥熟料的主要矿物是硅酸三钙（C3S）、硅酸二钙（C2S）、铝酸三钙（C3A）和铁铝酸四钙（C4AF）
---""",
    """---
id: fact-c3s-content
type: Fact
label: 熟料中 C3S 的含量
topic: ex-3-2
statement: 硅酸盐水泥熟料中 C3S 的含量为 37%～60%。
values:
- quantity: C3S 含量
  min: 37
  max: 60
  unit: '%'
  condition: 硅酸盐水泥熟料
about:
- clinker-minerals
sources:
- doc: demo_book
  page: 41
  quote: 其中 C3S 的含量为 37%～60%
---""",
    """---
id: cement-hydration
type: ProcessConcept
label: 水泥的水化
topic: ex-3-2
definition: 水泥加水拌和后熟料矿物与水发生的化学反应。
part_of:
- setting-hardening
prerequisites:
- clinker-minerals
sources:
- doc: demo_book
  page: 41
  quote: 水泥加水拌和后，熟料矿物与水发生化学反应，称为水化。
---""",
    """---
id: water-cement-ratio
type: Quantity
label: 水灰比
aliases:
- W/C
topic: ex-3-2
definition: 拌合用水与水泥的质量比。
symbol: W/C
unit: '1'
property_of:
- concrete
sources:
- doc: demo_book
  page: 41
  quote: 混凝土的强度主要取决于水泥强度和水灰比（拌合用水与水泥的质量比）
---""",
    """---
id: wc-ratio-strength
type: Principle
label: 水灰比对混凝土强度的影响
topic: ex-3-2
principle_kind: rule
statement: 水泥强度相同时，水灰比越大，水分蒸发后留下的孔隙越多，混凝土强度越低。
conditions:
- 水泥强度相同
applies_to:
- concrete
effects:
- cause: water-cement-ratio
  effect: compressive-strength
  polarity: decreases
  condition: 水泥强度相同
prerequisites:
- water-cement-ratio
sources:
- doc: demo_book
  page: 41
  quote: 在水泥强度相同时，水灰比越大，多余的水分蒸发后留下的孔隙越多，混凝土强度越低。
key_point: true
---""",
    """---
id: f-bolomey
type: Formula
label: 鲍罗米公式
topic: ex-3-2
latex: f_{cu}=\\alpha_{a}f_{ce}\\left(\\frac{C}{W}-\\alpha_{b}\\right)
variables:
- symbol: f_{cu}
  meaning: 混凝土 28 d 抗压强度
  quantity: compressive-strength
  unit: MPa
- symbol: \\alpha_{a}
  meaning: 回归系数（碎石取 0.53）
  unit: '1'
- symbol: f_{ce}
  meaning: 水泥实际强度
  unit: MPa
- symbol: C
  meaning: 每立方米混凝土的水泥用量（与 W 之比为灰水比）
  unit: kg
- symbol: W
  meaning: 每立方米混凝土的用水量
  unit: kg
- symbol: \\alpha_{b}
  meaning: 回归系数（碎石取 0.20）
  unit: '1'
formalizes:
- wc-ratio-strength
conditions:
- 采用碎石时 αa=0.53、αb=0.20
sources:
- doc: demo_book
  page: 41
  quote: 这一规律可用鲍罗米公式表示
- doc: demo_book
  page: 41
  quote: 采用碎石时 αa=0.53、αb=0.20
---""",
    """---
id: mortar-strength-test
type: Procedure
label: 水泥胶砂强度的测定
topic: ex-3-2
procedure_kind: test_standard
steps:
- 按水泥与标准砂质量比 1:3、水灰比 0.5 拌制胶砂
- 将胶砂装入 40 mm×40 mm×160 mm 试模振实成型
- 试件在标准条件下养护至规定龄期
- 分别测定抗折强度和抗压强度
based_on:
- compressive-strength
sources:
- doc: demo_book
  page: 42
  quote: 先按水泥与标准砂质量比 1:3、水灰比 0.5 拌制胶砂
---""",
    """---
id: ex-3-1-strength-estimate
type: WorkedExample
label: 例 3.1 估算混凝土 28 d 抗压强度
topic: ex-3-2
problem: 碎石混凝土，水泥实际强度 fce=48.0 MPa，灰水比 C/W=2.0，估算 28 d 抗压强度。
steps:
- 碎石取 αa=0.53、αb=0.20
- fcu=0.53×48.0×(2.0−0.20)=45.8 MPa
answer: 约 45.8 MPa
exemplifies:
- f-bolomey
based_on:
- f-bolomey
sources:
- doc: demo_book
  page: 42
  quote: 由鲍罗米公式，fcu=0.53×48.0×(2.0−0.20)=45.8 MPa
---""",
    """---
id: mc-more-water-stronger
type: Misconception
label: 多加水使混凝土更强
topic: ex-3-2
statement: 拌合时多加水能使混凝土更密实、强度更高。
correct_understanding: 水化只需水泥质量约 23% 的水，多余的水蒸发后留下孔隙，使强度降低。
why_plausible: 加水后拌合物更稀、更易浇筑密实，看起来质量更好。
distorts:
- wc-ratio-strength
corrected_by:
- wc-ratio-strength
sources:
- doc: demo_book
  page: 41-42
  quote: 实际上，水泥水化所需的水只占水泥质量的 23% 左右，多加的水蒸发后留下孔隙，反而使强度降低。
---""",
]

# ---------------------------------------------------------------- "what to write", from the ontology's R shapes
RECOMMENDED = {  # shape name -> how it is said to the compiler; keys must equal rewards.R_SHAPES (checked in build)
    "R1-concept-placed": "概念类（含物理量、材料、过程）：尽量说明它是什么的一种（kind_of）、是什么的一部分（part_of）、"
                         "与什么对比（contrasts_with）、是什么的性质（property_of）或用什么测定（measured_by）",
    "R2-quantity-unit": "物理量：写单位（无量纲写 1）",
    "R3-principle-scope": "原理：写它解释什么（explains）或适用于什么（applies_to）",
    "R4-formula-meaning": "公式：写它定量表达哪条原理（formalizes）、定义哪个量（defines）、由什么推导（derived_from）或依据什么（based_on）",
    "R5-fact-about": "事实：写它讲的是哪条知识（about）",
    "R6-procedure-basis": "方法：写它依据的原理、公式或概念（based_on）",
    "R7-example-solution": "例题：写解题步骤（steps）和答案（answer）",
    "R8-example-basis": "例题：写用到的原理或公式（based_on）",
    "R9-misconception-fix": "错误理解：写为什么容易犯（why_plausible）和由哪条知识纠正（corrected_by）",
}

RULES_EXTRA = """
# 卡片格式
- 每张卡片的 YAML 头以单独一行 --- 开始，也必须以单独一行 --- 结束（最后一张卡片也一样）；面向学生的说明写在结束的 --- 之后。缺了结束的 --- 整张卡片无法读取。
- 列表中的对象（variables、values、effects、sources）用分行写法（每个字段一行），不要写成 {...} 行内格式：行内格式里的花括号、冒号会让整张卡片无法读取。

# 页码与引文
- 原文每一段前都标有【第N页】，表示这一段从第 N 页开始；段落中间若出现新的【第N页】，其后的文字在新的一页。
- 引文的 page 写引文开头所在的页：即引文前面最近的那个【第N页】。引文跨过段内的页码标记时写成范围，如 page: 41-42。
- quote 只抄原文文字，不要把【第N页】标记抄进去；抄能支撑本卡片的最短完整句子或短语，8–150 字。

# 该写的内容（本体推荐：缺了不判错，但卡片不完整）
{recommended}
- 原文明确给出这些信息时就写上；原文没有讲到的不要编。

# 重点标记
- key_point: true 只给本节最核心、最可能被考到的知识（一般不超过本节卡片的三分之一）；其余卡片不写这个字段。

# 关系能连哪些卡片（本体规定，连错类型会被判为不合格）
- kind_of、part_of：只能在概念类卡片之间（Concept、Quantity、MaterialConcept、ProcessConcept）。
- explains：只能由原理（Principle）发出。
- applies_to：由原理、公式或方法发出，只能指向概念类卡片（不能指向原理、事实、公式）。
- formalizes 指向原理；defines 指向物理量；approximates 指向公式；derived_from 指向公式或原理；这四种只能由公式发出。
- measured_by（指向方法）和 property_of（指向概念类卡片）只能由物理量发出。
- based_on 只能由方法、例题或公式发出；exemplifies 只能由例题或事实发出；about 只能由事实发出。
- distorts、corrected_by 只能由错误理解发出；indicates 指向概念类卡片；observed_in 指向材料概念。
- 所有关系的目标只能是本节新建卡片或“已有卡片”清单中的 id，清单以外的 id 一律不要写。

# 数值、单位和公式符号
- values 中的 value、min、max 只写纯数字（如 0.225、1.0e6、-0.3）；带字母或表达式的数（如 0.225R）不要写进 values，写在 statement 里。
- unit 写标准单位符号（如 MPa、cm^-2、℃、%、J/mol）；无量纲写 1；“个数量级”“倍”“—”都不是单位，不要写成 unit。
- Formula 的 variables 中，symbol 只写单个符号，并且与 latex 中的写法完全一致（如 latex 写 \\varepsilon_{e}，symbol 也写 \\varepsilon_{e}）；不要把分式或表达式写成 symbol。
- Fact 的数值必须在所引页面上原样出现；表格中的数值也要写明是表中哪一行哪一列的条件。
"""


def build_system(slim: bool = False) -> str:
    """slim=True: the 8B compiler's prompt (no worked example, ~2k tokens shorter); the teacher gets the full one."""
    from cwc import rewards
    assert set(RECOMMENDED) == set(rewards.R_SHAPES), "RECOMMENDED out of sync with the ontology's R shapes"
    s = comp.SYSTEM
    head, ex = s.split("# 示例（来自另一章节）", 1)
    head = head.replace("quote 必须从原文逐字复制 8–300 字（含原文中的公式写法），不得改写。",
                        "quote 必须从原文逐字复制 8–150 字（含原文中的公式写法），不得改写。")
    assert "8–150 字" in head
    extra = RULES_EXTRA.replace("{recommended}", "\n".join(f"- {v}" for v in RECOMMENDED.values()))
    if slim:
        return head.rstrip() + "\n" + extra
    example = ("# 示例（一本不在本课程中的教材；先给出它的“已有卡片”和原文片段，再给出编译结果）\n"
               f"## 已有卡片\n{EXAMPLE_INDEX}\n\n## 原文片段\n{EXAMPLE_TEXT}\n\n## 编译结果\n"
               + "\n=====\n".join(EXAMPLE_CARDS) + "\n")
    return head.rstrip() + "\n" + extra + "\n" + example


# ---------------------------------------------------------------- input text and index
MARK = re.compile(r"【第(\d+)页】")


def dense_pages(text: str, first_page: int) -> str:
    """Put the current page marker before every paragraph (markers inside a paragraph are kept)."""
    page, out = first_page, []
    for para in re.split(r"\n{2,}", text):
        if not para.strip():
            continue
        lead = MARK.match(para.lstrip())
        if lead:
            page = int(lead.group(1))
            body = para.lstrip()[lead.end():].lstrip("\n")
        else:
            body = para
        if not body.strip():  # a marker standing alone between paragraphs
            continue
        out.append(f"【第{page}页】\n{body}")
        for m in MARK.finditer(body):  # a page break inside the paragraph: the next paragraph starts there
            page = int(m.group(1))
    return "\n\n".join(out)


def _bigrams(s: str) -> set[str]:
    s = re.sub(r"\s", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def select_index(earlier: list[dict], text: str, prev_section: str | None, k: int = 60) -> list[dict]:
    """earlier: [{id, label, type, aliases, section}] in chapter order. Keeps the previous section's cards, every card
    whose label or alias occurs in the text, and the k cards whose names overlap the text most (2026-10-25 check on
    the teacher's links: k=60 keeps 90% of its links to earlier cards with 19% of the index)."""
    flat = re.sub(r"\s", "", text)
    tb = _bigrams(text)

    def names(c):
        return [n for n in [c.get("label"), *(c.get("aliases") or [])] if n]

    keep = {c["id"] for c in earlier if c.get("section") == prev_section}
    keep |= {c["id"] for c in earlier if any(len(re.sub(r"\s", "", str(n))) >= 2 and re.sub(r"\s", "", str(n)) in flat
                                            for n in names(c))}

    def score(c):
        return max((len(_bigrams(str(n)) & tb) / max(1, len(_bigrams(str(n)))) for n in names(c)), default=0)

    keep |= {c["id"] for c in sorted(earlier, key=score, reverse=True)[:k]}
    return [c for c in earlier if c["id"] in keep]


def index_text(cards: list[dict]) -> str:
    return "\n".join(f"- {c['id']}: {c['label']}（{c['type']}）" for c in cards) or "（暂无）"


def user_prompt(book: str, title: str, chapter: str, sec: dict, index: str) -> str:
    text = dense_pages(comp.clean(sec["text"]), sec["pages"][0])
    return (f"资料 doc={book}（{title}）。引用时写 {{doc: {book}, page: 页码, quote: ...}}，页码按“页码与引文”的规则填写。"
            f"本节所有卡片的 topic 写 {sec['id']}。\n本节：{chapter} / {' / '.join(sec['headings'])}\n\n"
            f"# 已有卡片（本章前面各节中与本节相关的部分）\n{index}\n\n# 原文\n{text}")
