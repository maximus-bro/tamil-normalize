# -*- coding: utf-8 -*-
"""
OCR the scanned / legacy-font Tamil PDFs with Tesseract.

For each PDF: renders every page at 300 DPI (pypdfium2) and OCRs it with
Tesseract (Tamil 'best' model) in a process pool. Writes <stem>.ocr.jsonl
with one record per page into pdf_work/.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

TESS = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
TESSDATA = r"C:\Users\akalv\tessdata"
LANG = os.environ.get("OCR_LANG", "tam_best")
DPI = 300
WORKERS = min(8, os.cpu_count() or 4)
OUT = Path(r"C:\Users\akalv\tamil-normalize\pdf_work")

_pdf = None


def _init(pdf_path):
    global _pdf
    import pypdfium2 as pdfium
    _pdf = pdfium.PdfDocument(pdf_path)


def _ocr_page(idx):
    page = _pdf[idx]
    pil = page.render(scale=DPI / 72).to_pil()
    with tempfile.TemporaryDirectory() as td:
        png = os.path.join(td, "p.png")
        base = os.path.join(td, "o")
        pil.save(png)
        t0 = time.time()
        subprocess.run(
            [TESS, png, base, "-l", LANG, "--tessdata-dir", TESSDATA],
            capture_output=True, check=False,
            env=dict(os.environ, TESSDATA_PREFIX=TESSDATA),
        )
        txt_path = base + ".txt"
        text = ""
        if os.path.exists(txt_path):
            with open(txt_path, encoding="utf-8", errors="replace") as f:
                text = f.read()
        return idx, text, round(time.time() - t0, 2)


def ocr_pdf(pdf_path: Path):
    import pypdfium2 as pdfium
    n_pages = len(pdfium.PdfDocument(str(pdf_path)))
    out_path = OUT / (pdf_path.stem + ".ocr.jsonl")
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=WORKERS,
                             initializer=_init,
                             initargs=(str(pdf_path),)) as ex, \
            open(out_path, "w", encoding="utf-8") as out:
        results = {}
        for idx, text, secs in ex.map(_ocr_page, range(n_pages), chunksize=4):
            results[idx] = (text, secs)
            done += 1
            if done % 25 == 0 or done == n_pages:
                el = time.time() - t0
                print(f"  {pdf_path.name}: {done}/{n_pages} pages "
                      f"({el:.0f}s elapsed)", file=sys.stderr, flush=True)
        for idx in range(n_pages):
            text, secs = results[idx]
            out.write(json.dumps({
                "pdf": pdf_path.name, "page": idx + 1,
                "text": text, "seconds": secs,
            }, ensure_ascii=False) + "\n")
    print(f"[{pdf_path.name}] OCR done in {time.time() - t0:.0f}s -> {out_path}",
          file=sys.stderr, flush=True)


PDFS = [
    "Thanjai kovil kalvettukalin arunchor porutkurippu.pdf",
    "THF_TanjoreBigTemple (1).pdf",
    "\u0b95\u0bb2\u0bcd\u0bb5\u0bc6\u0b9f\u0bcd\u0b9f\u0bc1\u0b9a\u0bcd \u0b9a\u0bca\u0bb2\u0bcd\u0bb2\u0b95\u0bb0\u0bbe\u0ba4\u0bbf VVV.pdf",
]


def main():
    args = sys.argv[1:]
    if args:
        for a in args:
            ocr_pdf(Path(a))
        return
    src = Path(r"E:\TamilWorks\Tamil\dataset\Grounding Dataset\Tamil-Inscriptions-PDF-Corpus")
    for name in PDFS:
        p = src / name
        if not p.exists():
            print("missing:", p, file=sys.stderr)
            continue
        ocr_pdf(p)


if __name__ == "__main__":
    main()
