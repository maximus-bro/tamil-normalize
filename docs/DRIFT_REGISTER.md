# Docs drift register

Project: `tamil-normalize` (C:\Users\akalv\tamil-normalize)
Format: plain-Markdown fallback (`docs/` on GitHub, Mermaid native, no Mintlify host)
Register opened: 2026-12-21

| D-ID | Scope | Files | Expectation |
|---|---|---|---|
| DOC-001 | start here + vocabulary | `docs/index.md`, `docs/00-start-here/vocabulary.md`, `docs/00-start-here/quickstart.md` | Every term used later is defined here first, in plain English with a real example from this repo; a reader who knows no ML or Tamil epigraphy can follow the rest of the handbook |
| DOC-002 | architecture | `docs/01-architecture/system-map.md` | Whole-repo map: 5 data sources -> normalized corpus -> training -> adapters -> app; Mermaid data-flow diagram; each box names the real script/file it maps to |
| DOC-003 | normalization components | `docs/02-components/normalize.md`, `docs/02-components/verify.md`, `docs/02-components/merge-pdf.md` | Line-by-line behavior of `normalize.py` (filters, dedup, splits, sharding), what `verify.py` proves, how `merge_pdf.py` appends without breaking existing shards |
| DOC-004 | PDF pipeline | `docs/02-components/pdf-pipeline.md` | `pdf_extract.py`, `pdf_ocr.py`, `pdf_normalize.py`, `render_page.py`: page classification, OCR with Tesseract, chunking; the honest legacy-font/English-scan findings |
| DOC-005 | DHARMA + web corpora | `docs/02-components/dharma-pipeline.md`, `docs/02-components/web-corpora.md` | `dharma_classify/extract`, `add_chola`, `scan_scripts`, `web_build_corpus`: how IAST is converted to Tamil script, king classification, what was actually found online |
| DOC-006 | training | `docs/02-components/training.md` | `train_lora.py` and `train_sft.py`: packing, 4-bit loading, LoRA targets, answer masking, resume, checkpoints; the measured numbers (PPL 129->19.5->9.4->8.12) with an honest caveat |
| DOC-007 | evaluation + chat | `docs/02-components/evaluation.md` | `eval_adapter.py`, `test_dharma.py`, `test_sft.py`, `chat.py`: what each measures, how to reproduce, what the numbers mean |
| DOC-008 | workbench app | `docs/02-components/workbench-app.md` | `tamil_app.py`: mini-DAG staleness logic, detached job runner, chat tab; failure modes |
| DOC-009 | operations + reference | `docs/04-operations/environment.md`, `docs/04-operations/gpu-notes.md`, `docs/05-reference/known-issues.md` | Reproducible setup (CUDA torch, Tesseract, tessdata), the VRAM-spill lesson, every real gotcha hit in this project |

Rules: one D per worker; mother runs `scripts/verify-docs.ps1` per D; Critic pass required before commit; each commit carries its D-ID.
