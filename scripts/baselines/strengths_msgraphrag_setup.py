#!/usr/bin/env python3
"""Prepare an isolated Microsoft GraphRAG 3.3.0 project for the VeriWiki provenance audit.

The input is exactly the OCR section JSON used by the existing course experiments. Only the
output project, section limit, and local proxy URL are parameterized; native GraphRAG indexing
and prompt tuning remain unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", default="mech_shu")
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--proxy-url", default="http://127.0.0.1:8198/v1")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    workdir = Path(args.workdir).resolve()
    source = ROOT / "data" / "sections" / f"{args.book}.json"
    sections = json.loads(source.read_text(encoding="utf-8"))["sections"]
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        sections = sections[: args.limit]
    if not sections:
        raise ValueError("No sections selected")

    input_dir = workdir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    expected = set()
    for section in sections:
        text = re.sub(r"<[^>]+>", " ", section["text"])
        path = input_dir / f"{section['id']}.txt"
        path.write_text(f"[{section['chapter']} / {section['title']}]\n{text}", encoding="utf-8")
        expected.add(path.name)
    for path in input_dir.glob("*.txt"):
        if path.name not in expected:
            raise RuntimeError(f"Unexpected stale input would contaminate the run: {path}")

    settings_path = workdir / "settings.yaml"
    config = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    for section in ("completion_models", "embedding_models"):
        for model in config[section].values():
            model["api_base"] = args.proxy_url
            model["api_key"] = "local-proxy"
    settings_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")

    manifest = {
        "book": args.book,
        "sections": len(sections),
        "section_ids": [s["id"] for s in sections],
        "characters": sum(len((input_dir / f"{s['id']}.txt").read_text(encoding="utf-8")) for s in sections),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "builder_model": "qwen3-8b",
        "embedding_model": "Qwen3-Embedding-0.6B",
        "proxy_url": args.proxy_url,
        "native_pipeline": "Microsoft GraphRAG 3.3.0 standard indexing with Chinese prompt-tune",
    }
    (workdir / "strengths_input_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "section_ids"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
