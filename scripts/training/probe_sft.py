import glob
import json
import re
import sys

import requests

sys.path.insert(0, "src")
sys.path.insert(0, "ontology")
from cwc import compile as comp  # noqa: E402

data = json.load(open("data/sections/mech_shu.json"))
secs = data["sections"]
trunc = sorted(json.load(open(f))["section"] for f in glob.glob("runs/sftA/mech_shu/*/_sections/*/done.json")
               if "error" in json.load(open(f))["rounds"][0])
s = [x for x in secs if x["id"] == trunc[int(sys.argv[1]) if len(sys.argv) > 1 else 3]][0]
head = " / ".join(s["headings"])
user = (f"资料 doc=mech_shu（{data['title']}）。引用时写 {{doc: mech_shu, page: 页码, quote: ...}}，页码按原文中的【第N页】标记填写。"
        f"本节所有卡片的 topic 写 {s['id']}。\n本节：{s['chapter']} / {head}\n\n# 已有卡片（本章前面各节）\n（暂无）\n\n# 原文\n{comp.clean(s['text'])}")
msgs = [{"role": "system", "content": comp.SYSTEM}, {"role": "user", "content": user}]
r = requests.post("http://127.0.0.1:8106/v1/chat/completions", json={
    "model": "sftA", "messages": msgs, "temperature": 0, "max_tokens": 16000,
    "chat_template_kwargs": {"enable_thinking": False}}, timeout=1800).json()
c = r["choices"][0]
out = c["message"]["content"] or ""
print(s["id"], s["chars"], "finish", c["finish_reason"], "tokens", r["usage"]["completion_tokens"],
      "prompt", r["usage"]["prompt_tokens"], "cards", len(comp.parse_cards(out)))
ids = re.findall(r"^id:\s*(\S+)", out, re.M)
print("ids:", len(ids), "unique", len(set(ids)), ids[:5], ids[-5:])
print("TAIL:", out[-700:])
