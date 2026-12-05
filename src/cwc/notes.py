"""Ablation: compile without the ontology (free-form "LLM Wiki" notes).

Same teacher, same sections, same chapter order and the same "earlier material" index as
compile.py, but the teacher only gets a plain instruction to write study notes in Markdown:
no card types, no fields, no relations, no checker and no repair. Each "## " block of the
notes is one passage for the exam reader (as one card is one passage for the ontology wiki).

    python -m cwc.notes.py mse_hu mech_shu phys_tian [--workers 40] [--tag notes]
Output: runs/<tag>/<book>/<chapter>/<section>.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cwc import compile as comp  # noqa: E402
from cwc import llm  # noqa: E402

SYSTEM = """你是课程知识整理助手：把教材原文整理成供学生复习和查阅的知识笔记（Markdown）。

# 要求
- 覆盖原文中所有可考查的知识：定义、规律、公式、重要数据、方法步骤、例题、易错点；不要只挑重点。
- 每个知识点单独成段，以一行“## 标题”开头，标题写清这个知识点是什么。
- 公式用 LaTeX 写在 $...$ 中，并说明各符号的含义和单位、公式成立的条件。
- 内容必须忠实于原文，不要编造原文没有的数据和结论；可以在段末注明页码，如（第12页）。
- 章末习题不要整理。

只输出笔记本身，不要输出其他内容。"""


def headings(cdir: Path) -> str:
    out = []
    for f in sorted(cdir.glob("*.md")):
        out += [f"- {ln[3:].strip()}" for ln in f.read_text(encoding="utf-8").splitlines() if ln.startswith("## ")]
    return "\n".join(out) or "（暂无）"


def compile_chapter(book: str, title: str, chapter: str, secs: list[dict], out_root: Path) -> int:
    cdir = out_root / re.sub(r"[\\/\s]+", "_", chapter)
    cdir.mkdir(parents=True, exist_ok=True)
    n = 0
    for s in secs:
        path = cdir / f"{s['id']}.md"
        if path.exists():
            continue
        user = (f"资料：{title}。本节：{chapter} / {' / '.join(s['headings'])}\n\n"
                f"# 本章前面各节已有的笔记标题\n{headings(cdir)}\n\n# 原文\n{comp.clean(s['text'])}")
        try:
            out = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                           thinking=True, max_tokens=48000)
        except llm.TruncatedError:
            print(f"{book} {s['id']}: truncated", flush=True)
            continue
        path.write_text(out.strip() + "\n", encoding="utf-8")
        n += 1
        print(f"{book} {chapter} {s['id']}: {sum(1 for ln in out.splitlines() if ln.startswith('## '))} notes", flush=True)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("books", nargs="+")
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--tag", default="notes")
    a = ap.parse_args()
    jobs = []
    for book in a.books:
        data = json.loads((ROOT / "data" / "sections" / f"{book}.json").read_text(encoding="utf-8"))
        chapters = {}
        for s in data["sections"]:
            chapters.setdefault((s["chapter_index"], s["chapter"]), []).append(s)
        for (_, ch), secs in sorted(chapters.items()):
            jobs.append((book, data["title"], ch, secs, ROOT / "runs" / a.tag / book))
    with ThreadPoolExecutor(a.workers) as ex:
        done = list(ex.map(lambda j: compile_chapter(*j), jobs))
    print(f"DONE notes: {sum(done)} sections written; usage {llm.USAGE}", flush=True)


if __name__ == "__main__":
    main()
