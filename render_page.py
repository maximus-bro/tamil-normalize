# -*- coding: utf-8 -*-
"""Render one PDF page to PNG for OCR testing."""
import sys
import pypdfium2 as pdfium

pdf_path, page_idx, out_png, dpi = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
pdf = pdfium.PdfDocument(pdf_path)
page = pdf[page_idx]
bitmap = page.render(scale=dpi / 72)
bitmap.to_pil().save(out_png)
print("saved", out_png)
