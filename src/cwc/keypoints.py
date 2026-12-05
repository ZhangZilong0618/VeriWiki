"""Split each open question's reference answer into scoring key points (rubric).

Uses a model family different from the reader (Qwen) and the grader (Qwen):
kimi-k3. Objective items (choice/multi/tf) need no rubric.

    python -m cwc.keypoints.py mech phys
Output: data/exams/<course>_keypoints.json  {item id: [point, ...]}
"""

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cwc import llm  # noqa: E402

MODEL = "kimi-k3"
PROMPT = """把下面这道考题的参考答案拆成 2～5 个得分要点。每个要点是参考答案中一个可以独立判断对错的具体知识点（如某个结论、某个因素、某个数值结果），用一句话写清楚，保留关键术语和数值。不要添加参考答案中没有的内容。计算题的要点包括最终结果。
只输出 JSON 字符串数组。

题目：{stem}
参考答案：{answer}"""


def points(it):
    out = llm.chat([{"role": "user", "content": PROMPT.format(stem=it["stem"], answer=it["answer"])}],
                   model=MODEL, thinking=False, max_tokens=2000)
    m = re.search(r"\[.*\]", out, re.S)
    try:
        arr = [str(x) for x in json.loads(m.group(0))] if m else []
    except json.JSONDecodeError:
        arr = []
    return arr or [str(it["answer"])]


def main(courses):
    for c in courses:
        items = [json.loads(line) for line in (ROOT / "data" / "exams" / f"{c}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        items = [it for it in items if it["qtype"] not in ("choice", "multi", "tf")]
        with ThreadPoolExecutor(16) as ex:
            res = list(ex.map(points, items))
        out = {it["id"]: p for it, p in zip(items, res, strict=True)}
        (ROOT / "data" / "exams" / f"{c}_keypoints.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(c, len(out), "items, mean points", round(sum(map(len, out.values())) / max(1, len(out)), 2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["mech", "phys"])
