# tamil-normalize

Toolkit to turn raw Tamil corpora (Tamil articles/news/inscriptions/wiki) into
Gemma-ready JSONL training data, and to run LoRA/QLoRA continued-pretraining
on top of it.

## Scripts

| File | Purpose |
|---|---|
| `normalize.py` | Main pipeline: txt / CSV / docx / wiki -> clean, filter, dedup, split -> JSONL shards (`{"text": ...}`, 500 MB shards, hash-based 98/1/1 split) |
| `verify.py` | Integrity check of output shards (every line must parse as a non-empty `{"text": ...}` record) |
| `pdf_extract.py` | Per-page text-layer analysis of PDFs (classifies pages as text / scanned / legacy-font) |
| `pdf_ocr.py` | OCR driver: renders pages at 300 DPI (pypdfium2) and runs Tesseract Tamil in a process pool |
| `pdf_normalize.py` | Merges text-layer + OCR pages, chunks books at line boundaries, feeds them through `normalize.py` |
| `merge_pdf.py` | Appends the PDF corpus into the main normalized dataset |
| `render_page.py` | Renders one PDF page to PNG (OCR testing) |
| `train_lora.py` | LoRA/QLoRA continued-pretraining for Gemma (token packing with cache, 4-bit loading, resume, language-model-only LoRA targets on multimodal checkpoints) |

## Normalization rules (per document)

HTML unescape -> mojibake repair -> Unicode NFC -> control/zero-width removal
-> whitespace collapse -> line dedup -> quality filters (min 100 chars, >=25%
Tamil among letters, no decode garbage, no repetitive boilerplate) -> exact +
200-char-prefix dedup.

## Environment notes (Windows)

- Tesseract 5.4 (UB Mannheim) + Tamil `best` LSTM model for OCR
- CUDA PyTorch (cu128) for the RTX 2000 Ada (16 GB)
- With 4-bit Gemma 4 E2B at seq 1024 / batch 1 the card fits comfortably; at
  seq 2048 VRAM pressure makes WDDM spill to shared memory (~20x slower)
- `USE_HUB_KERNELS=NO` avoids stalling on HF hub kernel fetches
