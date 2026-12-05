"""Build exam sets (held-out test questions with reference answers).

Sources
  - course exercise files with worked answers (OCR'd to data/ocr/exam_*)
  - senior's ChatMat question bank, 材科基 only (ChatMat saw paraphrases: flagged seen_by_chatmat)
Steps
  1. extract: teacher model pulls (question, reference answer) pairs out of OCR text,
     verbatim, only when the answer is present in the file
  2. dedupe on normalized stem
  3. verify: a second model family checks each item: self-contained? answer correct?
     Only items judged self-contained and correct are kept; everything is logged.

    python -m cwc.exams.py
Output: data/exams/<course>.jsonl and data/exams/build_log.json
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cwc import llm  # noqa: E402

OCR_SOURCES = {  # ocr dir -> course
    "exam_mech_qa_bank": "mech", "exam_mech_review": "mech",
    "exam_phys_review": "phys", "exam_phys_bank": "phys", "exam_phys_keypoints": "phys",
}
COURSE_NAME = {"mech": "材料力学性能", "phys": "材料物理性能", "mse": "材料科学基础"}
SENIOR = Path.home() / "lzy/lzy_backup/llm4matedu/data/question_json"
VERIFIER = "kimi-k3"
# Exam extraction is data preparation; recorded per item. The pinned teacher's free
# quota ran out on 2026-10-24, so extraction uses DeepSeek-V4-Pro (0813) instead.
EXTRACTOR = "deepseek-v4-pro-0813"


def norm(s: str) -> str:
    return re.sub(r"[\W_]+", "", str(s))[:80]


EXTRACT = """下面是《{course}》习题资料 OCR 后的一段文字（含页码标记）。请抽取其中**同时给出了题目和答案/解答**的题目。

要求：
- 题干、选项、答案尽量逐字保留原文；只修复明显的 OCR 断行、乱码，公式用 LaTeX。
- 没有给出答案的题目不要抽取；不要自己补答案。
- 依赖图片才能作答的题目，needs_figure 记为 true。
- qtype 取 choice（单选）/ multi（多选）/ tf（判断）/ fill（填空）/ short（简答）/ calc（计算）。
- 跨页被截断、题目或答案不完整的不要抽取。
只输出 JSON 数组，每项 {{"qtype":..., "stem":..., "options": [..] 或 null, "answer":..., "needs_figure": true/false, "page": 页码}}。

{text}"""


def ocr_chunks(d: Path, size: int = 4, overlap: int = 1):
    files = sorted((d / "pages").glob("p*.md"))
    step = size - overlap
    for i in range(0, max(1, len(files) - overlap), step):
        part = files[i:i + size]
        yield "\n".join(f"【第{int(f.stem[1:])}页】\n{f.read_text(encoding='utf-8')}" for f in part)


def extract_ocr(src: str, course: str) -> list[dict]:
    reqs = [{"messages": [{"role": "user", "content": EXTRACT.format(course=COURSE_NAME[course], text=t)}],
             "model": EXTRACTOR, "thinking": False, "max_tokens": 16000} for t in ocr_chunks(ROOT / "data" / "ocr" / src)]
    outs = llm.batch(reqs, workers=8)
    items = []
    for out in outs:
        m = re.search(r"\[.*\]", out, re.S)
        try:
            arr = json.loads(m.group(0)) if m else []
        except json.JSONDecodeError:
            arr = []
        for it in arr:
            if isinstance(it, dict) and it.get("stem") and it.get("answer"):
                items.append({**it, "course": course, "source": src, "seen_by_chatmat": False, "extractor": EXTRACTOR})
    return items


def senior_items() -> list[dict]:
    items = []
    for kind, qtype in (("single_question", "choice"), ("multi_question", "multi"), ("judge_question", "tf")):
        for f in sorted((SENIOR / kind).glob("材科基*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                opts = [o.strip() for o in str(r.get("选项") or "").split("\n") if o.strip()] or None
                items.append({"qtype": qtype, "stem": r.get("问题"), "options": opts, "answer": r.get("正确答案"),
                              "needs_figure": False, "page": None, "course": "mse",
                              "source": f"senior_bank/{kind}", "seen_by_chatmat": True})
    return items


VERIFY = """你是《{course}》课程的阅卷专家。请审核下面这道考题及其参考答案。

题型：{qtype}
题目：{stem}
{options}参考答案：{answer}

请判断：
1. self_contained：只看题目（和选项）文字，不看图、不看上下文，学生能否作答？
2. answer_correct：参考答案是否正确（计算题看结果和主要步骤；简答题看要点是否正确，允许不完整）？取 yes / no / unsure。
只输出 JSON：{{"self_contained": true/false, "answer_correct": "yes|no|unsure", "reason": "一句话"}}"""


def verify(item: dict) -> dict:
    opts = ("选项：" + " | ".join(item["options"]) + "\n") if item.get("options") else ""
    out = llm.chat([{"role": "user", "content": VERIFY.format(course=COURSE_NAME[item["course"]], qtype=item["qtype"],
                                                              stem=item["stem"], options=opts, answer=item["answer"])}],
                   model=VERIFIER, thinking=False, max_tokens=4000)
    m = re.search(r"\{.*\}", out, re.S)
    try:
        v = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        v = {}
    return {"self_contained": bool(v.get("self_contained")), "answer_correct": v.get("answer_correct", "unsure"),
            "reason": v.get("reason", "")}


def main():
    raw = []
    for src, course in OCR_SOURCES.items():
        if (ROOT / "data" / "ocr" / src / "pages").exists():
            got = extract_ocr(src, course)
            print(f"extract {src}: {len(got)}", flush=True)
            raw += got
    raw += senior_items()
    seen, items = set(), []
    for it in raw:
        k = (it["course"], norm(it["stem"]) + norm(it.get("options") or ""))
        if k not in seen:
            seen.add(k)
            items.append(it)
    with ThreadPoolExecutor(16) as ex:
        verdicts = list(ex.map(verify, items))
    log = Counter()
    outdir = ROOT / "data" / "exams"
    outdir.mkdir(parents=True, exist_ok=True)
    kept = {c: [] for c in COURSE_NAME}
    for it, v in zip(items, verdicts, strict=True):
        it["verify"] = {"model": VERIFIER, **v}
        it["id"] = f"{it['course']}-" + hashlib.sha1((it["source"] + it["stem"]).encode()).hexdigest()[:10]
        ok = (not it.get("needs_figure")) and v["self_contained"] and v["answer_correct"] == "yes"
        it["kept"] = ok
        log[(it["course"], it["source"], "kept" if ok else ("figure" if it.get("needs_figure") else
             "not_self_contained" if not v["self_contained"] else f"answer_{v['answer_correct']}"))] += 1
        if ok:
            kept[it["course"]].append(it)
    for c, arr in kept.items():
        with open(outdir / f"{c}.jsonl", "w", encoding="utf-8") as f:
            for it in arr:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(outdir / "all_with_verdicts.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    summary = {"raw": len(raw), "deduped": len(items), "kept": {c: len(a) for c, a in kept.items()},
               "kept_by_qtype": {c: dict(Counter(i["qtype"] for i in a)) for c, a in kept.items()},
               "log": {" / ".join(k): n for k, n in sorted(log.items())}, "llm_usage": llm.USAGE}
    (outdir / "build_log.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
