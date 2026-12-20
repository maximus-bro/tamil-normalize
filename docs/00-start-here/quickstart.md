---
title: Quickstart
description: The shortest real path - what to install, where the data lives, the two commands that open the workbench and the chat, and what each app tab does.
---

# Quickstart

> **In one line:** Install Python 3.11 (plus CUDA torch and Tesseract if you will train or OCR), make sure the Grounding Dataset is on `E:`, then run `python -m streamlit run tamil_app.py` for the workbench or `python -X utf8 chat.py` to talk to the model.

If any word below is new, look it up in the [vocabulary](vocabulary.md) first.

## The shortest path

```mermaid
flowchart LR
    I["Install<br/>Python 3.11 + packages"] --> D["Data on disk<br/>E:\\TamilWorks\\...\\Grounding Dataset"]
    D --> W["python -m streamlit run tamil_app.py<br/>workbench"]
    D --> C["python -X utf8 chat.py<br/>talk to the model"]
    W --> T["Pipeline tab -> run stages"]
    W --> G["Training tab -> launch GPU jobs"]
    W --> H["Chat tab -> generate text"]
```

## 1. What you need installed

| Software | Version / detail | Needed for | Where the code expects it |
|---|---|---|---|
| Python | 3.11 | everything | run every script |
| PyTorch | CUDA build (cu128) | training and chat | `train_lora.py`, `train_sft.py`, `chat.py`, Chat tab |
| Tesseract OCR | 5.4 (UB Mannheim) + Tamil `best` LSTM model | PDF OCR only | `pdf_ocr.py`: `C:\Program Files\Tesseract-OCR\tesseract.exe`, tessdata at `C:\Users\akalv\tessdata` |
| Streamlit | recent version | the workbench | `tamil_app.py` |

There is **no requirements file** in the repo - install the Python packages the scripts import:

```text
torch  transformers  datasets  peft  bitsandbytes  streamlit  pypdfium2  Aksharamukha
```

(`Aksharamukha` is used by `dharma_extract.py` for IAST -> Tamil conversion; `pypdfium2` renders PDF pages for OCR.)

Training and chat are the GPU-heavy parts; the Pipeline tab runs data-processing scripts (and PDF OCR still needs Tesseract installed).

## 2. Where the data lives

Everything reads from one root, `SRC_ROOT` in `normalize.py`:

```text
E:\TamilWorks\Tamil\dataset\Grounding Dataset
```

| Source | What it is | Path under the root (from `normalize.py` / `pdf_ocr.py`) |
|---|---|---|
| articles | Tamil articles, one per line | `Tamil_Articles_Corpus\Tamil_Articles_Corpus\Tamil_Articles_Corpus.txt` |
| news | news CSVs with `news_title` + `news_article` columns | `Tamil_News_Corpus\Tamil_news_Dataset\*.csv` |
| docx | Word documents of Tamil inscriptions | `Tamil-Inscriptions-Corpus\*.docx` |
| wiki | pre-split wiki text with `<doc>` tags | `tamil-language-Corpus\tamil-language-Corpus\{train,valid,test}\*.txt` |
| PDFs | scanned / printed inscription books | `Tamil-Inscriptions-PDF-Corpus\*.pdf` |
| **output** | normalized shards + manifest | `normalized\{train,valid,test}\shard_XXXXX.jsonl`, `normalized\manifest.json` |

The normalized output is written *inside* the dataset root (`OUT_ROOT = SRC_ROOT / "normalized"`), not into the repo.

## 3. Command 1 - open the workbench

From the repo root (`C:\Users\akalv\tamil-normalize`):

```powershell
python -m streamlit run tamil_app.py
```

The app's own docstring shows the equivalent `streamlit run tamil_app.py`. A browser tab opens with the "Tamil Epigraphy Workbench".

### What the three tabs do

| Tab | What it does | Where results go |
|---|---|---|
| ⚙️ **Pipeline** | Shows the nine data stages from `STAGES` with a badge: ✅ fresh, ⚠️ stale or ⭕ never run. Each stage has a **Run** button; **Run all stale stages** re-runs only out-of-date stages. It also tails recent logs. | `app_logs\<stage-id>_<timestamp>.log` |
| 🏋️ **Training** | Two preset GPU jobs from `TRAIN_JOBS` - `cpt-extended` (continued pretraining on the Chola corpus) and `sft` (instruction tuning) - with editable steps and learning rate. **Launch** starts the job detached, so it survives closing the app; the tab shows running/idle, tails the log, and lists checkpoints under `runs/`. | process ids and logs in `app_jobs.json`, logs in `app_logs/`, adapters in `runs/` |
| 💬 **Chat** | Loads `google/gemma-4-E2B` in 4-bit (plus any adapter in `runs/` that has an `adapter_model.safetensors`), then generates from a prompt with sliders for max new tokens, temperature and repetition penalty. | nothing is saved - output is shown in the page |

Note that `normalize.py` is **not** one of the app's stages - run it from the shell (see below).

## 4. Command 2 - talk to the model

```powershell
python -X utf8 chat.py
```

`-X utf8` forces Python's text I/O to UTF-8; without it a Windows console can mangle Tamil. The repo uses the same flag everywhere it launches scripts (`[PY, "-X", "utf8", ...]` in `tamil_app.py`).

Useful options of `chat.py`:

| Option | Effect |
|---|---|
| `--prompt "தமிழ்நாட்டின் தலைநகரம்"` | one-shot answer instead of the interactive loop |
| `--no-adapter` | talk to the base model |
| `--adapter <path>` | use a different LoRA adapter (default: `runs\gemma4-e2b-tamil-qlora-20M`) |
| `--max-new`, `--temperature`, `--top-p`, `--rep-penalty` | generation settings |

The model is a **base** model continued-pretrained on Tamil text: give it text to continue, not instructions. Type `exit` or press Ctrl+C to quit.

## 5. The shortest data path (optional)

If the normalized dataset does not exist yet, run the core pipeline yourself:

```powershell
python normalize.py --limit-mb 50    # quick test on a slice
python normalize.py                 # full run, all sources
```

Then, when you want a trained adapter:

```powershell
python train_lora.py --max-tokens 20000000 --steps 1250
```

## Gotchas

- **Hard-coded Windows paths.** `tamil_app.py` (`ROOT`, `DATA`), `normalize.py` (`SRC_ROOT`), `pdf_ocr.py` (`TESS`, `TESSDATA`) and `chat.py` (default adapter) all contain absolute paths from the author's machine. If your checkout or data lives elsewhere, edit them first.
- **`normalize.py` is not in the workbench.** The Pipeline tab covers the DHARMA, web, SFT and PDF stages only; normalization is a CLI step.
- **Tesseract must be exactly where `pdf_ocr.py` expects it**, with the Tamil `best` model in `tessdata`, or the `pdf-ocr` stage fails.
- **VRAM:** the README notes that 4-bit Gemma at sequence length 1024 / batch 1 fits the 16 GB card comfortably, but at 2048 Windows spills to shared memory and training becomes ~20x slower.
- **`Run all stale stages` launches one stage per click** - the code `break`s after starting one ("one at a time; rerun to launch the next").
- **`USE_HUB_KERNELS=NO`** is set automatically by the scripts (`os.environ.setdefault`) to avoid stalling on Hugging Face hub kernel fetches; if you set it yourself, your value wins.

## Where to next

- [Vocabulary](vocabulary.md) - every term above, defined.
- System map (planned: `01-architecture/system-map.md`) - how the scripts connect.
- Workbench app (planned: `02-components/workbench-app.md`) - the app tab by tab.
- Environment setup (planned: `04-operations/environment.md`) - install CUDA torch and Tesseract properly.
