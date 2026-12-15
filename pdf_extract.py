# -*- coding: utf-8 -*-
"""
Per-page analysis + text extraction for the Tamil inscription PDFs.

For every page records: extracted text, Tamil/letter counts, replacement
chars, zero-width chars, embedded font names and whether the page has
images. Classifies each page as one of:

  text        - usable Tamil text layer
  non_tamil   - text layer but (almost) no Tamil
  empty       - no text at all (likely scanned image)
  garbage     - text layer that is mostly decode junk

Writes one JSONL per PDF plus a summary report, and a joined .txt of all
'text' pages for convenience.
"""

import json
import re
import sys
import time
from pathlib import Path

from pypdf import PdfReader

SRC = Path(r"E:\TamilWorks\Tamil\dataset\Grounding Dataset\Tamil-Inscriptions-PDF-Corpus")
OUT = Path(r"C:\Users\akalv\tamil-normalize\pdf_work")

TAMIL_RE = re.compile("[\u0b80-\u0bff]")
LETTER_RE = re.compile(r"[^\W\d_]", re.UNICODE)
ZW_RE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff\u00ad]")
REPL = "\ufffd"


def page_fonts(page):
    names = set()
    try:
        res = page.get("/Resources")
        if res is None:
            return names
        fonts = res.get("/Font")
        if fonts is None:
            return names
        for _, f in fonts.items():
            f = f.get_object()
            bf = f.get("/BaseFont")
            if bf is not None:
                names.add(str(bf))
    except Exception:
        pass
    return names


def has_images(page):
    try:
        xo = page.get("/Resources", {}).get("/XObject")
        if xo is None:
            return False
        for _, obj in xo.items():
            if obj.get_object().get("/Subtype") == "/Image":
                return True
    except Exception:
        pass
    return False


def classify(text, tamil, letters):
    if len(text.strip()) < 20:
        return "empty"
    if tamil == 0:
        return "non_tamil"
    if REPL and text.count(REPL) > 0.02 * max(1, len(text)):
        return "garbage"
    if letters and tamil / letters < 0.05:
        return "non_tamil"
    return "text"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for pdf in sorted(SRC.glob("*.pdf")):
        t0 = time.time()
        reader = PdfReader(str(pdf))
        out_jsonl = OUT / (pdf.stem + ".pages.jsonl")
        good_txt = OUT / (pdf.stem + ".text.txt")
        counts = {"text": 0, "non_tamil": 0, "empty": 0, "garbage": 0}
        fonts_seen = set()
        n_img = 0
        with open(out_jsonl, "w", encoding="utf-8") as jf, \
                open(good_txt, "w", encoding="utf-8") as tf:
            for i, page in enumerate(reader.pages, 1):
                try:
                    text = page.extract_text() or ""
                except Exception as e:  # noqa: BLE001
                    text = ""
                    print(f"  page {i} extract error: {e}", file=sys.stderr)
                fonts = page_fonts(page)
                fonts_seen.update(fonts)
                img = has_images(page)
                n_img += img
                tamil = len(TAMIL_RE.findall(text))
                letters = len(LETTER_RE.findall(text))
                cls = classify(text, tamil, letters)
                counts[cls] += 1
                rec = {
                    "pdf": pdf.name, "page": i, "class": cls,
                    "tamil": tamil, "letters": letters,
                    "chars": len(text), "repl": text.count(REPL),
                    "zw": len(ZW_RE.findall(text)),
                    "images": img, "fonts": sorted(fonts),
                    "text": text,
                }
                jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if cls == "text":
                    tf.write(f"\n\n===== page {i} =====\n\n")
                    tf.write(text)
        report[pdf.name] = {
            "pages": len(reader.pages),
            "classes": counts,
            "pages_with_images": n_img,
            "fonts": sorted(fonts_seen),
            "seconds": round(time.time() - t0, 1),
        }
        print(f"[{pdf.name}] {report[pdf.name]}", file=sys.stderr, flush=True)
    (OUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("report:", OUT / "report.json", file=sys.stderr)


if __name__ == "__main__":
    main()
