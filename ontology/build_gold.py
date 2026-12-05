"""Build the gold-standard example wiki (hand-written cards) from gold_cards.yaml."""

from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
OUT = HERE / "gold"
OUT.mkdir(exist_ok=True)
for f in OUT.glob("*.md"):
    f.unlink()

data = yaml.safe_load((HERE / "gold_cards.yaml").read_text(encoding="utf-8"))
(OUT / "_course.yaml").write_text(yaml.safe_dump(data["course"], allow_unicode=True, sort_keys=False), encoding="utf-8")
for card in data["cards"]:
    body = card.pop("body", "")
    front = yaml.safe_dump(card, allow_unicode=True, sort_keys=False, width=1000)
    (OUT / f"{card['id']}.md").write_text(f"---\n{front}---\n{body}\n", encoding="utf-8")
print(len(data["cards"]), "cards")
