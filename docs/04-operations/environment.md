---
title: Environment Setup
description: The exact software tamil-normalize needs on this Windows machine - versions, install and verify commands for CUDA PyTorch, the Hugging Face training stack, Streamlit and Tesseract with Tamil tessdata - where everything lives on disk, and one command that checks the whole stack.
---

# Environment Setup

> **In one line:** Python 3.11.9 with CUDA PyTorch (`2.11.0+cu128`), the Hugging Face training stack, Streamlit and Tesseract 5.4 with Tamil models - installed with the exact commands below and checked by one import line.

New words below - **CUDA**, **tessdata**, **4-bit**, **bf16** - are defined in the [vocabulary](../00-start-here/vocabulary.md).

## The machine this was verified on

| Part | Detail |
|---|---|
| OS | Windows |
| CPU | 28 cores |
| RAM | 31.7 GB |
| GPU | NVIDIA RTX 2000 Ada Generation, 16 GB VRAM, compute capability 8.9 |
| GPU driver | 621.47 (CUDA 13.5 capable) |
| System disk | `C:` 477 GB NVMe SSD |
| Data disk | `E:` 2 TB HDD |
| Python | 3.11.9 |

What the GPU can and cannot do is on [GPU notes](gpu-notes.md). The repo has **no `requirements.txt` or `pyproject.toml`** - the scripts' imports are the dependency list, and this page is the snapshot of what satisfies them on this machine.

## Software inventory

| Software | Version on this machine | Install | Verify |
|---|---|---|---|
| Python | 3.11.9 | [python.org](https://www.python.org/downloads/) or `winget install Python.Python.3.11` | `python --version` |
| pip | bundled with Python | `python -m ensurepip --upgrade` | `python -m pip --version` |
| PyTorch | 2.11.0+cu128 (CUDA 12.8 wheel) | `pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128` (see the warning below) | `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"` |
| transformers | 5.27.1 | the second pip line | `python -c "import transformers; print(transformers.__version__)"` |
| peft | 0.22.0 | same | `python -c "import peft; print(peft.__version__)"` |
| trl | 1.20.0 | same | `python -c "import trl; print(trl.__version__)"` |
| datasets | 5.2.0 | same | `python -c "import datasets; print(datasets.__version__)"` |
| accelerate | 1.16.0 | same | `python -c "import accelerate; print(accelerate.__version__)"` |
| bitsandbytes | 0.51.0 | same | `python -c "import bitsandbytes; print(bitsandbytes.__version__)"` |
| streamlit | 1.68.0 | same | `python -c "import streamlit; print(streamlit.__version__)"` |
| pypdf | 7.3.1 | same | `python -c "import pypdf; print(pypdf.__version__)"` |
| pypdfium2 | 5.15.2 | same | `python -c "import pypdfium2; print('ok')"` |
| Aksharamukha | 2.3 | same | `python -c "from aksharamukha import transliterate; print('ok')"` |
| sentencepiece | 0.2.3 | same | `python -c "import sentencepiece; print(sentencepiece.__version__)"` |
| pandas | 3.1.2 (dependency) | pulled in by the stack | `python -c "import pandas; print(pandas.__version__)"` |
| numpy | 2.4.6 (dependency) | pulled in by the stack | `python -c "import numpy; print(numpy.__version__)"` |
| Tesseract OCR | 5.4.0.20240606 (leptonica 1.84.1) | `winget install UB-Mannheim.TesseractOCR` or the [UB-Mannheim installer](https://github.com/UB-Mannheim/tesseract/wiki) | `& "C:\Program Files\Tesseract-OCR\tesseract.exe" --version` |
| Tamil tessdata | `tam`, `tam_best`, `tam_fast` (plus `eng`, `osd`) | copy `.traineddata` files - see below | `& "C:\Program Files\Tesseract-OCR\tesseract.exe" --list-langs --tessdata-dir "C:\Users\akalv\tessdata"` |

## Install the Python stack

### 1. CUDA PyTorch

```powershell
pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128
```

The `--index-url` is not optional on this machine. The cu128 index currently ships **2.11.0+cu128**, while PyPI ships a **newer CPU-only build** (2.15.0 was installed when this was written). pip compares version numbers, not CUDA support: if the CPU build is already present, the command above prints `Requirement already satisfied: torch ... (2.15.0)` and installs nothing. That exact output is in `torch_cuda_install.log` at the repo root. Pin the CUDA wheel explicitly when it happens:

```powershell
pip install --force-reinstall "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128
```

Verify - the three values must be a version ending in `+cu128`, a CUDA version (`12.8` here), and `True`:

```powershell
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

A version without `+cu128` or `False` means you are on the CPU build: training would run on the CPU at a fraction of the speed, and 4-bit loading through bitsandbytes would fail.

### 2. Everything else

```powershell
pip install transformers peft trl datasets accelerate bitsandbytes streamlit pypdf pypdfium2 aksharamukha sentencepiece
```

`pandas` and `numpy` come along as dependencies of these packages (3.1.2 and 2.4.6 here). Which script imports what:

| Library | Imported by |
|---|---|
| torch | `train_lora.py`, `train_sft.py`, `eval_adapter.py`, `chat.py`, `test_dharma.py`, `test_sft.py` |
| transformers, peft | same six scripts |
| datasets | `train_lora.py`, `train_sft.py`, `eval_adapter.py` |
| bitsandbytes | through `transformers`' `BitsAndBytesConfig` (4-bit loading) |
| accelerate | through `transformers`' `Trainer` |
| streamlit | `tamil_app.py` |
| pypdf | `pdf_extract.py` |
| pypdfium2 | `pdf_ocr.py`, `render_page.py` |
| Aksharamukha | `dharma_extract.py`, `add_chola.py`, `test_dharma.py` |
| pandas / numpy | not imported directly by the current scripts - they arrive with the stack |
| trl / sentencepiece | installed, but no current script imports them directly |

Honest note: `trl` is in the standard install line but nothing in the repo imports it today (the SFT trainer uses `transformers.Trainer`), and `sentencepiece` is a tokenizer backend rather than a direct import. Keep them - they are part of the tested stack - but do not expect to find them in the source.

## Tesseract OCR + Tamil models

Only the PDF branch needs this. `pdf_ocr.py` hard-codes the locations at its top:

```python
TESS = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
TESSDATA = r"C:\Users\akalv\tessdata"
LANG = os.environ.get("OCR_LANG", "tam_best")
```

1. **Install Tesseract** (UB-Mannheim build):

   ```powershell
   winget install UB-Mannheim.TesseractOCR
   ```

   or download the installer from https://github.com/UB-Mannheim/tesseract/wiki.

2. **Put the language models in the user tessdata folder** `C:\Users\akalv\tessdata` (create it if needed). On this machine it holds:

   | File | Comes from | Used for |
   |---|---|---|
   | `eng.traineddata` | the Tesseract install's own `tessdata` | English pages |
   | `osd.traineddata` | same | page orientation / script detection |
   | `tam.traineddata` | [tessdata](https://github.com/tesseract-ocr/tessdata) | standard Tamil model |
   | `tam_best.traineddata` | [tessdata_best](https://github.com/tesseract-ocr/tessdata_best), the best LSTM model renamed | the default - `OCR_LANG=tam_best` |
   | `tam_fast.traineddata` | [tessdata_fast](https://github.com/tesseract-ocr/tessdata_fast) | faster, less accurate |

   The `_best` / `_fast` suffixes are local names: Tesseract selects a model by file name, so whatever you call the files must match `OCR_LANG` (default `tam_best`).

3. **Verify** the model list:

   ```powershell
   & "C:\Program Files\Tesseract-OCR\tesseract.exe" --list-langs --tessdata-dir "C:\Users\akalv\tessdata"
   ```

   It should print `eng`, `osd`, `tam`, `tam_best`, `tam_fast`.

The Tesseract install ships its own `tessdata` next to `tesseract.exe`; `pdf_ocr.py` passes `--tessdata-dir` and `TESSDATA_PREFIX`, so the user folder wins. If Tesseract lives somewhere else on your machine, edit `TESS` and `TESSDATA` at the top of `pdf_ocr.py`.

## Where everything lives on disk

| What | Path |
|---|---|
| Python | `C:\Users\akalv\AppData\Local\Programs\Python\Python311\python.exe` |
| pip | `C:\Users\akalv\AppData\Local\Programs\Python\Python311\Scripts\pip.exe` |
| Installed packages | `C:\Users\akalv\AppData\Local\Programs\Python\Python311\Lib\site-packages` |
| Repo | `C:\Users\akalv\tamil-normalize` |
| Dataset root | `E:\TamilWorks\Tamil\dataset\Grounding Dataset` |
| Hugging Face cache | `C:\Users\akalv\.cache\huggingface` (`hub`, `datasets`, `xet`) |
| Tesseract | `C:\Program Files\Tesseract-OCR\tesseract.exe` |
| Tessdata | `C:\Users\akalv\tessdata` |
| Adapters / runs | `C:\Users\akalv\tamil-normalize\runs` |
| Packed-data cache | `C:\Users\akalv\tamil-normalize\data_cache` |
| PDF work files | `C:\Users\akalv\tamil-normalize\pdf_work` |
| App logs | `C:\Users\akalv\tamil-normalize\app_logs` |

`where python` also lists the Microsoft Store stub (`C:\Users\akalv\AppData\Local\Microsoft\WindowsApps\python.exe`); the first entry in PATH is the real Python311 install. The HF cache is where `google/gemma-4-E2B` and its tokenizer land after the first download - about 9.6 GB for all cached models at the time of writing - so a fresh machine needs network access once, then runs offline.

## Check the whole stack in one command

From the repo root:

```powershell
python -c "import sys, torch, transformers, peft, trl, datasets, accelerate, bitsandbytes, streamlit, pypdf, pypdfium2, aksharamukha, pandas, numpy; print(sys.version.split()[0]); print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.is_available(), torch.cuda.get_device_name(0)); print('transformers', transformers.__version__, 'peft', peft.__version__, 'trl', trl.__version__, 'datasets', datasets.__version__, 'accelerate', accelerate.__version__, 'bitsandbytes', bitsandbytes.__version__, 'streamlit', streamlit.__version__, 'pypdf', pypdf.__version__, 'pandas', pandas.__version__, 'numpy', numpy.__version__)"
```

Output on this machine (torch prints a harmless `triton not found` warning on the way):

```text
3.11.9
torch 2.11.0+cu128 cuda 12.8 gpu True NVIDIA RTX 2000 Ada Generation
transformers 5.27.1 peft 0.22.0 trl 1.20.0 datasets 5.2.0 accelerate 1.16.0 bitsandbytes 0.51.0 streamlit 1.68.0 pypdf 7.3.1 pandas 3.1.2 numpy 2.4.6
```

PowerShell may still report `Exit code: 1` for that command even though every line printed - see the stderr note in [Known issues](../05-reference/known-issues.md). Tesseract, separately:

```powershell
& "C:\Program Files\Tesseract-OCR\tesseract.exe" --version
& "C:\Program Files\Tesseract-OCR\tesseract.exe" --list-langs --tessdata-dir "C:\Users\akalv\tessdata"
```

## Honest notes

- **Versions here are a snapshot, not a lockfile.** There is no requirements file; the table records what worked together on this machine. A fresh `pip install` months later may resolve different versions.
- **pypdfium2 and Aksharamukha are unpinned** in the install line; 5.15.2 and 2.3 are simply what was installed.
- **`expandable_segments:True` is set by the training scripts but unsupported on Windows** - every run warns `expandable_segments not supported on this platform`. It is harmless; the allocator falls back to its default.
- **The corpus sits on a HDD (`E:`), the caches on the NVMe system disk (`C:`)** - keep that in mind when you wonder why shard reads are slower than checkpoint writes.

## Where to next

- [Quickstart](../00-start-here/quickstart.md) - the two commands that use this environment.
- [GPU notes](gpu-notes.md) - what the 16 GB card can actually run.
- [Known issues](../05-reference/known-issues.md) - the failures these versions produced.
- [Handbook index](../index.md) - the full reading order.
