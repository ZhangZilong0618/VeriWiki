"""Why are a compile run's cards invalid? Per card: the set of hard violations; how many cards would pass if only
link errors (target missing / wrong type) and/or quote-page errors were fixed.
    python scripts/err_breakdown.py <tag> [book]  -> runs/<tag>/err_breakdown.json
"""
import collections
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ontology"))
import validate  # noqa: E402

LINK = {"C9-dangling", "C6-relations", "C6-about", "C6-appliesTo", "C6-quantity-relations", "C5-variable"}


def one(cdir):
    rep = validate.run(Path(cdir), ROOT)
    per = collections.defaultdict(set)
    for i in rep["issues"]:
        if i["severity"] == "Violation":
            per[i["card"].split("/")[0]].add(i["id"])
    return len(list(Path(cdir).glob("*__*.md"))), {k: sorted(v) for k, v in per.items()}


tag = sys.argv[1]
book = sys.argv[2] if len(sys.argv) > 2 else "mech_shu"
dirs = [str(p) for p in (ROOT / "runs" / tag / book).iterdir() if (p / "_course.yaml").exists()]
with ProcessPoolExecutor(len(dirs)) as ex:
    res = list(ex.map(one, dirs))
n = sum(r[0] for r in res)
per = {k: set(v) for r in res for k, v in r[1].items()}
only = lambda S: sum(1 for s in per.values() if s <= S)
out = {"cards": n, "invalid": len(per), "invalid_only_links": only(LINK), "invalid_only_links_or_grounding": only(LINK | {"P1-grounding"}),
       "top": collections.Counter(x for s in per.values() for x in s).most_common(12)}
(ROOT / "runs" / tag / "err_breakdown.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(tag, json.dumps(out, ensure_ascii=False))
