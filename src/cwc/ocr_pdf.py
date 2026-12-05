"""OCR a scanned PDF page by page with PaddleOCR-VL-1.5 (layout + VLM recognition).

Run with the ppocrv5 env; the VLM is served by vLLM (envs/rl) on 127.0.0.1:8118:
    ~/miniconda3/envs/ppocrv5/bin/python src/cwc/ocr_pdf.py <pdf> <out_dir> [--pages 1-20]

Output: <out_dir>/pages/p0001.md (+ .json) for every page, and meta.json with
source sha256, page count, settings and per-page timing. Already finished pages
are skipped, so the job can be resumed after an interruption.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")

import fitz  # PyMuPDF
from paddleocr import PaddleOCRVL

ap = argparse.ArgumentParser()
ap.add_argument("pdf")
ap.add_argument("out")
ap.add_argument("--pages", default="", help="e.g. 1-20 (1-based, inclusive); default all")
ap.add_argument("--dpi", type=int, default=200)
ap.add_argument("--server", default="http://127.0.0.1:8118/v1")
args = ap.parse_args()

pdf = Path(args.pdf).resolve()
out = Path(args.out).resolve()
(out / "pages").mkdir(parents=True, exist_ok=True)
(out / "img").mkdir(exist_ok=True)

doc = fitz.open(pdf)
n = doc.page_count
if args.pages:
    a, b = (int(x) for x in args.pages.split("-"))
    todo = list(range(a, min(b, n) + 1))
else:
    todo = list(range(1, n + 1))

meta_path = out / "meta.json"
meta = json.loads(meta_path.read_text()) if meta_path.exists() else {
    "source": str(pdf), "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(), "pages": n,
    "dpi": args.dpi, "pipeline": "PaddleOCRVL (PaddleOCR-VL-1.5-0.9B via vllm-server)", "timing": {}}

pipe = PaddleOCRVL(vl_rec_backend="vllm-server", vl_rec_server_url=args.server,
                   use_doc_orientation_classify=False, use_doc_unwarping=False)

for p in todo:
    md_path = out / "pages" / f"p{p:04d}.md"
    if md_path.exists():
        continue
    t0 = time.perf_counter()
    img = out / "img" / f"p{p:04d}.png"
    doc[p - 1].get_pixmap(dpi=args.dpi).save(img)
    texts, blocks = [], []
    for res in pipe.predict(str(img)):
        md = res.markdown
        texts.append(md.get("markdown_texts", "") if isinstance(md, dict) else str(md))
        blocks.append(res.json)
    md_path.write_text("\n".join(texts), encoding="utf-8")
    (out / "pages" / f"p{p:04d}.json").write_text(json.dumps(blocks, ensure_ascii=False, default=str), encoding="utf-8")
    img.unlink()
    meta["timing"][str(p)] = round(time.perf_counter() - t0, 2)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"page {p}/{n} {meta['timing'][str(p)]}s", flush=True)
