"""Filter / normalize the A2 inventory with an independent judge (kimi-k3: a different model
family from every compiler under test). Keeps the raw items; writes the decision per item.

  formula : KEY (a named law, definition or relationship a student is expected to know) vs
            MINOR (derivation step, numeric substitution, fragment, OCR garbage)
  teacher : rewritten as one self-contained knowledge point, or DROP (noise, bare question)
headings and terms are kept as they are.

    python -m cwc.inventory_filter.py
Output: data/inventory/<book>.final.jsonl  (items kept, with "name"/"point"), <book>.decisions.jsonl
"""

from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cwc import llm  # noqa: E402

JUDGE = "kimi-k3"

F_PROMPT = """下面是从教材《{title}》第{page}页（{section}）识别出的一个独立公式（LaTeX，可能有识别错误）：

{eq}

判断它是否属于"学生应当掌握的关键公式"：即一个有名的定律/定义式/基本关系式/重要的计算公式（如菲克第一定律、霍尔-佩奇关系、K_I=Yσ√a）。
以下情况都不算：推导中的中间步骤、代入具体数字的算式、单位换算、只是某个式子的一部分、识别错误无法辨认。
只输出 JSON：{{"key": 1 或 0, "name": "若为关键公式，用不超过15字写出它的名称或含义；否则空字符串"}}"""

T_PROMPT = """下面是任课教师复习材料中的一条内容（从 PDF 提取，可能有断行、错字或混入题目答案）：

{text}

如果其中包含一个明确的知识点（概念定义、规律、性质、影响因素、判断结论等），请把它改写成一句完整、独立的陈述（不超过80字，保留原意，不要添加材料里没有的内容）。
如果只是标题、碎片、没有内容的题目或无法理解，输出 DROP。
只输出 JSON：{{"point": "改写后的知识点，或 DROP"}}"""


def ask(prompt: str) -> dict:
    try:
        out = llm.chat([{"role": "user", "content": prompt}], model=JUDGE, max_tokens=2000)
    except llm.TruncatedError:  # long reasoning: one retry with more room, then give up on the item
        try:
            out = llm.chat([{"role": "user", "content": prompt}], model=JUDGE, max_tokens=8000)
        except llm.TruncatedError:
            return {}
    m = re.search(r"\{.*\}", out, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def main():
    for book in ("mech_shu", "phys_tian", "mse_hu"):
        title = json.loads((ROOT / "data" / "sections" / f"{book}.json").read_text(encoding="utf-8"))["title"]
        secs = {s["id"]: s for s in json.loads((ROOT / "data" / "sections" / f"{book}.json").read_text(encoding="utf-8"))["sections"]}
        items = [json.loads(x) for x in (ROOT / "data" / "inventory" / f"{book}.jsonl").read_text(encoding="utf-8").splitlines()]

        def decide(it):
            if it["kind"] == "formula":
                s = secs.get(it.get("section"), {})
                r = ask(F_PROMPT.format(title=title, page=it.get("page"), section=s.get("title", ""), eq=it["text"]))
                return {"id": it["id"], "keep": int(r.get("key", 0)) == 1, "name": r.get("name", "")}
            if it["kind"] == "teacher":
                r = ask(T_PROMPT.format(text=it["text"]))
                p = str(r.get("point", "DROP")).strip()
                return {"id": it["id"], "keep": bool(p) and p != "DROP", "point": p}
            return {"id": it["id"], "keep": True}

        with ThreadPoolExecutor(16) as ex:
            dec = list(ex.map(decide, items))
        with open(ROOT / "data" / "inventory" / f"{book}.decisions.jsonl", "w", encoding="utf-8") as f:
            for d in dec:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        kept = []
        for it, d in zip(items, dec, strict=True):
            if d["keep"]:
                kept.append({**it, **{k: v for k, v in d.items() if k in ("name", "point")}})
        with open(ROOT / "data" / "inventory" / f"{book}.final.jsonl", "w", encoding="utf-8") as f:
            for it in kept:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        kinds = {}
        for it in kept:
            kinds[it["kind"]] = kinds.get(it["kind"], 0) + 1
        print(book, "kept", kinds, flush=True)
    print("usage", llm.USAGE)


if __name__ == "__main__":
    main()
