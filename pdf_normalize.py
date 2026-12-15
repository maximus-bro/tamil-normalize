# -*- coding: utf-8 -*-
"""
Build the normalized PDF corpus (separate from the main normalized dataset).

Inputs (pdf_work/):
  *.pages.jsonl - text-layer extraction of all 5 PDFs (pdf_extract.py)
  *.ocr.jsonl   - Tesseract OCR of the scanned / legacy-font PDFs (pdf_ocr.py)

For each PDF: keep usable pages in page order, join them, and chunk into
~2k-char documents at line boundaries. Chunks then go through the same
normalize/filter/dedup/split pipeline as the main dataset (normalize.py)
and are written as JSONL shards to normalized_pdf/.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import normalize as N  # noqa: E402

WORK = Path(r"C:\Users\akalv\tamil-normalize\pdf_work")
OUT = Path(r"E:\TamilWorks\Tamil\dataset\Grounding Dataset\normalized_pdf")

TARGET, MAX_CHARS = 2000, 4000


def chunk_text(text: str, target: int = TARGET, max_chars: int = MAX_CHARS):
    buf, size = [], 0
    for ln in text.split("\n"):
        if size + len(ln) + 1 > max_chars and buf:
            yield "\n".join(buf)
            buf, size = [], 0
        buf.append(ln)
        size += len(ln) + 1
        if size >= target:
            yield "\n".join(buf)
            buf, size = [], 0
    if buf:
        yield "\n".join(buf)


def pages_from_text_layer(path: Path):
    pages = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["class"] == "text":
                pages.append((r["page"], r["text"]))
    return pages


def pages_from_ocr(path: Path):
    pages = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["text"].strip():
                pages.append((r["page"], r["text"]))
    return pages


def iter_pdf_chunks():
    stats = {}
    stems = {}
    for path in sorted(WORK.glob("*.pages.jsonl")):
        stems[path.name.replace(".pages.jsonl", "")] = ("text", path)
    for path in sorted(WORK.glob("*.ocr.jsonl")):
        stems[path.name.replace(".ocr.jsonl", "")] = ("ocr", path)
    for name, (kind, path) in stems.items():
        # OCR output wins: legacy-font text layers decode to garbage
        pages = pages_from_ocr(path) if kind == "ocr" else pages_from_text_layer(path)
        stats[name] = {"kind": kind, "pages": len(pages)}
        yield from chunk_text("\n\n".join(t for _, t in sorted(pages)))
    print("pages per PDF:", json.dumps(stats, ensure_ascii=False, indent=1),
          file=sys.stderr)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    writer = N.ShardWriter(OUT)
    stats = N.process_source("pdf", iter_pdf_chunks(), writer)
    writer.close()
    outputs = {}
    for split in ("train", "valid", "test"):
        d = OUT / split
        files = sorted(d.glob("shard_*.jsonl")) if d.exists() else []
        outputs[split] = {
            "shards": len(files),
            "bytes": sum(f.stat().st_size for f in files),
        }
    manifest = {
        "sources": {"pdf": stats},
        "config": {
            "min_chars": N.MIN_CHARS,
            "min_tamil_ratio": N.MIN_TAMIL_RATIO,
            "split": "hash-based 98/1/1 (same hash as normalized/)",
            "note": "text-layer pages extracted directly; scanned/legacy PDFs OCRed with Tesseract tam_best @300dpi",
        },
        "outputs": outputs,
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("manifest:", OUT / "manifest.json", file=sys.stderr)


if __name__ == "__main__":
    main()
