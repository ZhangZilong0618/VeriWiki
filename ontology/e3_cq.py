"""E3: competency questions (CQs) as SPARQL over the gold wiki, with expected answers.

A CQ passes when the query returns exactly the expected set (order-insensitive).
CQs are grouped by the teaching function they support.
"""

import json
from pathlib import Path

from rdflib import Graph

import cards

HERE = Path(__file__).resolve().parent
g = cards.load(HERE / "gold").graph
g += Graph().parse(HERE / "ek-core.ttl")

PFX = """PREFIX ek: <https://edu-llm-wiki.org/ontology/edu-onto-v3#>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
"""
L = "skos:prefLabel"

CQS = [
    # ---- 学习路径（先修与层级）
    ("CQ01", "学习路径", "学“位错密度”之前要先掌握什么（含间接先修与上位概念）？",
     f"SELECT DISTINCT ?x WHERE {{ ?c {L} '位错密度'@zh . ?c (ek:hasPrerequisite|ek:isKindOf)+ ?k . ?k {L} ?x }}",
     {"位错", "线缺陷", "晶体缺陷"}),
    ("CQ02", "学习路径", "位错有哪些基本类型？",
     f"SELECT ?x WHERE {{ ?c {L} '位错'@zh . ?k ek:isKindOf ?c ; {L} ?x }}", {"刃型位错", "螺型位错"}),
    ("CQ03", "学习路径", "解理断裂属于哪些断裂类别（传递）？",
     f"SELECT DISTINCT ?x WHERE {{ ?c {L} '解理断裂'@zh . ?c ek:isKindOf+ ?k . ?k {L} ?x }}",
     {"脆性断裂", "穿晶断裂", "断裂"}),
    ("CQ04", "学习路径", "“霍尔-派奇关系”这一章的重点卡片有哪些？",
     f"SELECT ?x WHERE {{ ?c ek:inTopic/{L} '影响屈服强度的因素'@zh ; ek:isKeyPoint true ; {L} ?x }}",
     {"细晶强化", "霍尔-派奇关系"}),
    # ---- 解释（为什么）
    ("CQ05", "解释", "哪个原理解释了细晶强化？",
     f"SELECT ?x WHERE {{ ?c {L} '细晶强化'@zh . ?p ek:explains ?c ; {L} ?x }}", {"霍尔-派奇关系"}),
    ("CQ06", "解释", "什么会提高屈服强度？（原因与方向）",
     f"SELECT ?x ?pol WHERE {{ ?e {L} '屈服强度'@zh . ?s ek:effect ?e ; ek:cause ?c ; ek:polarity ?pol . ?c {L} ?x }}",
     {("晶粒平均直径", "decreases")}),
    ("CQ07", "解释", "位错增殖靠什么机制？",
     f"SELECT ?x WHERE {{ ?c {L} '位错增殖'@zh . ?p ek:explains ?c ; ek:principleKind 'mechanism' ; {L} ?x }}",
     {"弗兰克-里德位错源"}),
    ("CQ08", "解释", "正离子配位数由什么决定、方向如何？",
     f"SELECT ?x ?pol WHERE {{ ?e {L} '正离子配位数'@zh . ?s ek:effect ?e ; ek:cause ?c ; ek:polarity ?pol . ?c {L} ?x }}",
     {("正负离子半径比", "increases")}),
    # ---- 计算
    ("CQ09", "计算", "霍尔-派奇公式里每个符号的含义和单位？",
     f"SELECT ?sym ?u WHERE {{ ?f {L} '霍尔-派奇公式'@zh ; ek:hasVariable ?v . ?v ek:symbol ?sym ; ek:unit ?u }}",
     {("\\sigma_{s}", "MPa"), ("\\sigma_{i}", "MPa"), ("k_{y}", "MPa*m^0.5"), ("d", "m")}),
    ("CQ10", "计算", "霍尔-派奇公式在什么条件下成立？",
     f"SELECT ?x WHERE {{ ?f {L} '霍尔-派奇公式'@zh ; ek:formalizes ?p . {{ ?f ek:condition ?x }} UNION {{ ?p ek:condition ?x }} }}",
     {"σi 和 ky 在一定的试验温度和应变速率下为材料常数", "一定的试验温度和应变速率", "铁素体为基的钢晶粒大小在 0.3～400 μm 之间"}),
    ("CQ11", "计算", "哪个公式定义了位错密度？",
     f"SELECT ?x WHERE {{ ?q {L} '位错密度'@zh . ?f ek:defines ?q ; ek:latex ?x }}", {"\\rho=\\frac{L}{V}"}),
    ("CQ12", "计算", "哪些公式是近似式？近似的前提是什么？",
     f"SELECT ?x ?a WHERE {{ ?f ek:approximates ?g ; ek:assumption ?a ; {L} ?x }}",
     {("位错密度的面密度近似式", "位错线当作直线"), ("位错密度的面密度近似式", "位错从晶体一端平行地延伸到另一端")}),
    ("CQ13", "计算", "屈服强度出现在哪些公式里？",
     f"SELECT ?x WHERE {{ ?q {L} '屈服强度'@zh . ?f ek:hasVariable/ek:refersTo ?q ; {L} ?x }}", {"霍尔-派奇公式"}),
    ("CQ14", "计算", "弗兰克-里德临界切应力公式是从哪个公式推出来的？",
     f"SELECT ?x WHERE {{ ?f {L} '弗兰克-里德源临界切应力'@zh ; ek:derivedFrom ?g . ?g ek:latex ?x }}", {"\\tau=\\frac{G b}{2 r}"}),
    # ---- 事实与数据
    ("CQ15", "事实", "退火多晶金属的位错密度范围？",
     f"SELECT ?lo ?hi WHERE {{ ?v ek:ofQuantity/{L} '位错密度'@zh ; ek:condition '充分退火的多晶体金属' ; ek:minValue ?lo ; ek:maxValue ?hi }}",
     {("1000000.0", "100000000.0")}),
    # ---- 方法
    ("CQ16", "方法", "屈服强度怎么测？按顺序列出步骤。",
     f"SELECT ?o ?t WHERE {{ ?q {L} '屈服强度'@zh ; ek:measuredBy ?p . ?p ek:hasStep ?s . ?s ek:stepOrder ?o ; ek:stepText ?t }}",
     None),  # checked by count and order below
    # ---- 诊断与纠错
    ("CQ17", "诊断", "看到冰糖状断口，可判断是什么断裂？",
     f"SELECT ?x WHERE {{ ?c {L} '冰糖状断口'@zh ; ek:indicates ?k . ?k {L} ?x }}", {"沿晶断裂"}),
    ("CQ18", "诊断", "与位错增殖有关的常见错误理解？用哪些知识纠正？",
     f"SELECT ?m ?fix WHERE {{ ?k {L} '位错增殖'@zh . ?mc ek:distorts ?k ; {L} ?m ; ek:correctedBy ?c . ?c {L} ?fix }}",
     {("变形使位错越来越少", "弗兰克-里德位错源"), ("变形使位错越来越少", "剧烈冷变形金属的位错密度")}),
    ("CQ19", "诊断", "学生持有“脆性断裂完全没有塑性变形”，应先补哪条知识及其先修？",
     f"SELECT DISTINCT ?x WHERE {{ ?mc {L} '脆性断裂完全没有塑性变形'@zh ; ek:distorts ?k . ?k (ek:isKindOf|ek:hasPrerequisite)* ?y . ?y {L} ?x }}",
     {"脆性断裂", "断裂"}),
    ("CQ20", "诊断", "哪些概念容易与脆性断裂混淆？",
     f"SELECT ?x WHERE {{ ?c {L} '脆性断裂'@zh ; ek:contrastsWith ?k . ?k {L} ?x }}", {"韧性断裂"}),
    # ---- 例题与出处
    ("CQ21", "例题", "屈服现象有哪些例题或案例？",
     f"SELECT ?x WHERE {{ ?c {L} '屈服现象'@zh . ?e a ek:WorkedExample ; ek:exemplifies ?c ; {L} ?x }}", {"低碳钢冲压件表面皱褶及其预防"}),
    ("CQ22", "出处", "“鲍林第一规则”出自哪本书哪几页？",
     f"SELECT DISTINCT ?d ?p WHERE {{ ?c {L} '鲍林第一规则'@zh ; ek:hasSource ?s . ?s ek:inDocument/{L} ?d ; ek:page ?p }}",
     {("材料科学基础（胡庚祥 等）", "80")}),
    ("CQ23", "对齐", "“位错”卡片对应领域本体里的哪个术语？",
     f"SELECT ?x WHERE {{ ?c {L} '位错'@zh ; ek:isAbout ?x }}", {"https://w3id.org/pmd/co/PMD_0020233"}),
    ("CQ24", "质量", "有哪些物理量还没有测定方法？",
     f"SELECT ?x WHERE {{ ?q a ek:Quantity ; {L} ?x . FILTER NOT EXISTS {{ ?q ek:measuredBy ?p }} }}",
     {"正负离子半径比", "正离子配位数", "位错密度", "晶粒平均直径"}),
]


def norm(row):
    vals = tuple(str(v) for v in row)
    return vals[0] if len(vals) == 1 else vals


results, passed = [], 0
for cid, group, question, q, expected in CQS:
    rows = list(g.query(PFX + q))
    got = {norm(r) for r in rows}
    if cid == "CQ16":
        ok = [int(r[0]) for r in sorted(rows, key=lambda r: int(r[0]))] == [1, 2, 3, 4]
    else:
        ok = got == expected
    passed += ok
    results.append({"id": cid, "group": group, "question": question, "pass": ok,
                    "got": sorted(map(str, got)), "expected": sorted(map(str, expected)) if expected else "4 ordered steps"})
    print(f"{'✓' if ok else '✗'} {cid} [{group}] {question}" + ("" if ok else f"\n     got {sorted(map(str, got))}\n     exp {sorted(map(str, expected or []))}"))
print(f"{passed}/{len(CQS)} competency questions answered correctly")
(HERE / "results" / "e3_cq.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
