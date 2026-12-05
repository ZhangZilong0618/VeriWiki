"""Mutation test: inject one known error into the gold wiki and check it is caught.

Each mutation edits the YAML of one or two cards, re-runs validate.run() and
records whether a NEW violation appears (warnings do not count as detection).
Mutations are tagged structural (should be caught by the ontology checks) or
semantic (wrong direction/polarity/value: expected to need the exam/judge rewards).
"""

import copy
import json
import shutil
import sys
import tempfile
from pathlib import Path

import yaml

import validate

HERE = Path(__file__).resolve().parent
GOLD = HERE / "gold"


def load_cards():
    out = {}
    for f in GOLD.glob("*.md"):
        text = f.read_text(encoding="utf-8")
        _, front, body = text.split("---\n", 2)
        out[f.stem] = (yaml.safe_load(front), body)
    return out


def write(tmp: Path, cards: dict):
    for f in tmp.glob("*.md"):
        f.unlink()
    for cid, (meta, body) in cards.items():
        front = yaml.safe_dump(meta, allow_unicode=True, sort_keys=False, width=1000)
        (tmp / f"{meta.get('id', cid)}.md").write_text(f"---\n{front}---\n{body}", encoding="utf-8")


def m(c, cid):
    return c[cid][0]


MUTATIONS = [
    # (name, kind, function(cards) -> None)
    ("删除出处", "structural", lambda c: m(c, "hall-petch").pop("sources")),
    ("引文改成编造的句子", "structural", lambda c: m(c, "hall-petch")["sources"][0].update(quote="屈服强度与晶粒大小成正比，晶粒越大越强")),
    ("引文页码写错", "structural", lambda c: m(c, "dislocation-density")["sources"][0].update(page=131)),
    ("概念缺定义", "structural", lambda c: m(c, "dislocation").pop("definition")),
    ("公式缺变量说明", "structural", lambda c: m(c, "f-hall-petch").pop("variables")),
    ("变量符号不在公式里", "structural", lambda c: m(c, "f-hall-petch")["variables"][3].update(symbol="D")),
    ("先修互相指向（2 环）", "structural", lambda c: m(c, "dislocation").setdefault("prerequisites", []).append("dislocation-density")),
    ("先修 3 环", "structural", lambda c: (m(c, "dislocation").setdefault("prerequisites", []).append("dislocation-multiplication"))),
    ("关系指向不存在的卡片", "structural", lambda c: m(c, "yield-strength")["prerequisites"].append("tensile-curve")),
    ("explains 从概念卡发出（主体类型错）", "structural", lambda c: m(c, "grain-size").update(explains=["fine-grain-strengthening"])),
    ("错误理解歪曲另一条错误理解", "structural", lambda c: m(c, "mc-absolute-brittle").update(distorts=["mc-dislocations-run-out"])),
    ("错误理解没说歪曲了什么", "structural", lambda c: m(c, "mc-absolute-brittle").pop("distorts")),
    ("原理类别取值非法", "structural", lambda c: m(c, "hall-petch").update(principle_kind="theorm")),
    ("单位无法解析", "structural", lambda c: m(c, "yield-strength").update(unit="兆帕斯卡")),
    ("LaTeX 括号不配对", "structural", lambda c: m(c, "f-hall-petch").update(latex=r"\sigma_{s=\sigma_{i}+k_{y}d^{-1/2}")),
    ("出现未知字段", "structural", lambda c: m(c, "dislocation").update(color="red")),
    ("两张卡同名（重复建卡）", "structural", lambda c: m(c, "line-defect").update(label="位错")),
    ("“是一种”成环", "structural", lambda c: m(c, "crystal-defect").update(kind_of=["dislocation"])),
    ("量值下限大于上限", "structural", lambda c: m(c, "fact-density-annealed")["values"][0].update(min=1e9)),
    ("方法只有一步", "structural", lambda c: m(c, "tensile-test-yield").update(steps=["做拉伸试验"])),
    ("例题没指向任何知识", "structural", lambda c: m(c, "ex-stamping-wrinkles").pop("exemplifies")),
    ("类型错：公式卡标成事实卡", "structural", lambda c: m(c, "f-dislocation-density").update(type="Fact", statement="位错密度定义式")),
    ("细分类型错：物理量标成过程", "structural", lambda c: m(c, "grain-size").update(type="ProcessConcept")),
    ("结构自洽但类型错（断裂标成物理量并加符号）", "semantic", lambda c: m(c, "fracture").update(type="Quantity", symbol="F")),
    ("事实卡里混入公式字段", "structural", lambda c: m(c, "fact-bcc-ky").update(latex="k_{y}")),
    ("事实数值写错（10^6 改成 10^9）", "semantic", lambda c: m(c, "fact-density-annealed")["values"][0].update(min=1e9, max=1e10)),
    ("先修方向写反", "semantic", lambda c: (m(c, "dislocation-density").pop("prerequisites"), m(c, "dislocation").update(prerequisites=["dislocation-density"]))),
    ("因果方向写反", "semantic", lambda c: m(c, "fine-grain-strengthening")["effects"][0].update(polarity="increases")),
]


def main():
    base = load_cards()
    tmp = Path(tempfile.mkdtemp())
    shutil.copy(GOLD / "_course.yaml", tmp / "_course.yaml")
    write(tmp, base)
    clean = validate.run(tmp, HERE)
    assert clean["violations"] == 0, clean["issues"]
    clean_warn = {i["id"] for i in clean["issues"]}
    rows = []
    for name, kind, fn in MUTATIONS:
        cards = copy.deepcopy(base)
        if name == "先修 3 环":
            m(cards, "dislocation-multiplication").setdefault("prerequisites", [])  # already -> dislocation-density -> dislocation
        fn(cards)
        write(tmp, cards)
        rep = validate.run(tmp, HERE)
        hits = sorted({i["id"] for i in rep["issues"] if i["severity"] == "Violation"})
        warns = sorted({i["id"] for i in rep["issues"] if i["severity"] == "Warning"} - set(clean_warn))
        rows.append({"mutation": name, "kind": kind, "detected": bool(hits), "by": hits, "warned_by": warns})
        mark = "✓" if hits else ("△" if warns else "✗")
        print(f"{mark} [{kind:10}] {name:<28} {', '.join(hits)}{'  (warning: ' + ', '.join(warns) + ')' if warns else ''}", flush=True)
    for kind in ("structural", "semantic"):
        sub = [r for r in rows if r["kind"] == kind]
        print(f"{kind}: {sum(r['detected'] for r in sub)}/{len(sub)} detected as violation, "
              f"{sum((not r['detected']) and bool(r['warned_by']) for r in sub)} more flagged as warning")
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "mutation.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
