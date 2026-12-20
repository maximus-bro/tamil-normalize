---
title: System Map
description: How tamil-normalize fits together - five raw data sources, the text/PDF/DHARMA branches that turn them into JSONL, the mixed training set, LoRA/QLoRA runs, and the adapters consumed by evaluation, chat and the Streamlit workbench. Every box names the real script or artifact it represents.
---

# System Map

> **In one line:** One page that shows every input, every transformation branch and every artifact in `tamil-normalize` - from raw Tamil text on the `E:` drive to a LoRA adapter in `runs/` that the Streamlit app and the chat CLI can load.

This page is the map, not the territory. Each box below is a real script or a real file the scripts read or write; the tables give the same information as text, and later handbook pages go through each script line by line. Two terms first, because everything else is built on them: a **JSONL** file is a text file where each line is one complete JSON record - here almost always `{"text": "..."}` - so a dataset can be streamed one document at a time; a **shard** is one numbered slice of a large dataset (`shard_00000.jsonl`, `shard_00001.jsonl`, ...) so no single file becomes unmanageable. The `ShardWriter` class in `normalize.py` produces both, rotating to a new file at 500 MB.

## The whole system on one page

Rectangles are scripts or artifacts. Solid arrows are data flow performed by code; dashed arrows are steps a human does (or optional paths). The subgraphs group nodes by branch, not strictly by disk - storage locations are explained [further down](#where-things-live-three-storage-locations).

```mermaid
flowchart TD
    subgraph RAW["Raw corpus - E: Grounding Dataset"]
        ART["Tamil_Articles_Corpus.txt<br/>one article per line"]
        NEWS["Tamil_news_Dataset/*.csv<br/>news_title + news_article"]
        DOCX["Tamil-Inscriptions-Corpus/*.docx<br/>Word inscriptions"]
        WIKI["tamil-language-Corpus/<br/>train, valid and test folders<br/>doc-tagged wiki text"]
        PDFS["Tamil-Inscriptions-PDF-Corpus/*.pdf<br/>scanned and text-layer books"]
    end

    subgraph CXML["XML and web inputs - C: repo"]
        SII["dharma/south-indian-inscriptions/<br/>TEI XML editions"]
        WEBIN["web_corpora/inscriptionsearch/<br/>metadata JSON dumps"]
    end

    subgraph TEXT["Text branch - normalize.py"]
        IA["normalize.py<br/>iter_articles"]
        IN["normalize.py<br/>iter_news_file"]
        ID["normalize.py<br/>iter_docx"]
        IW["normalize.py<br/>iter_wiki, keeps official split"]
        CORE["core pipeline<br/>unescape, mojibake fix, NFC<br/>whitespace, line dedup<br/>quality filter, exact and prefix dedup"]
        SW["ShardWriter<br/>500 MB shards"]
    end

    subgraph PDFB["PDF branch"]
        PE["pdf_extract.py<br/>classify pages: text / non_tamil /<br/>empty / garbage"]
        PO["pdf_ocr.py<br/>render 300 DPI + Tesseract tam_best"]
        PW["pdf_work/*.pages.jsonl<br/>+ *.text.txt + report.json"]
        OW["pdf_work/*.ocr.jsonl"]
        PN["pdf_normalize.py<br/>OCR wins, join pages, chunk ~2k chars"]
        NP["normalized_pdf/<br/>train, valid, test shards<br/>+ manifest.json"]
        MP["merge_pdf.py<br/>append into main dataset"]
    end

    subgraph DHB["DHARMA and web branch"]
        DC["dharma_classify.py<br/>king match + meta.tsv join"]
        CSV["dharma/sii_classified.csv"]
        DE["dharma_extract.py<br/>edition body + clean IAST"]
        AM["Aksharamukha<br/>IAST to Tamil<br/>Grantha letters kept"]
        CI["dharma/chola_inscriptions.jsonl"]
        AC["add_chola.py<br/>+ SII02 texts + Big Temple docx"]
        CIP["dharma/chola_inscriptions_plus.jsonl"]
        BM["build_mix.py"]
        MIX["dharma/mixed/train/mix.jsonl"]
        SB["sft_build.py<br/>4 instruction task types"]
        SFTJ["dharma/chola_sft.jsonl"]
        WB["web_build_corpus.py"]
        WC["web_corpora/inscriptionsearch_corpus.jsonl"]
    end

    subgraph DS["Normalized dataset - E:"]
        NORM["normalized/train, valid, test/<br/>shard_*.jsonl + manifest.json"]
    end

    subgraph TR["Training - C:"]
        PACK["train_lora.py<br/>tokenize + EOS, pack into max_len blocks"]
        CACHE["data_cache/packed_*<br/>packed dataset cache"]
        TL["train_lora.py<br/>LoRA / QLoRA on Gemma 4 E2B"]
        RUNS["runs/RUN_NAME/<br/>adapter_model.safetensors<br/>+ checkpoints"]
        TS["train_sft.py<br/>masked-loss SFT"]
        RUNS2["runs/gemma4-e2b-chola-sft2"]
    end

    subgraph USE["Consumers"]
        EV["eval_adapter.py<br/>perplexity base vs adapter<br/>+ side-by-side generations"]
        APP["tamil_app.py<br/>Streamlit workbench"]
        CH["chat.py<br/>CLI chat"]
        LOGS["app_jobs.json + app_logs/*.log"]
    end

    ART --> IA
    NEWS --> IN
    DOCX --> ID
    WIKI --> IW
    IA --> CORE
    IN --> CORE
    ID --> CORE
    IW --> CORE
    CORE --> SW
    SW --> NORM

    PDFS --> PE
    PDFS --> PO
    PE --> PW
    PO --> OW
    PW --> PN
    OW --> PN
    PN --> NP
    NP --> MP
    MP --> NORM

    SII --> DC
    SII --> DE
    DC --> CSV
    DE --> AM
    AM --> CI
    CSV --> AC
    CI --> AC
    DOCX --> AC
    AC --> CIP
    CIP --> BM
    NORM --> BM
    BM --> MIX
    CI --> SB
    SB --> SFTJ
    WEBIN --> WB
    WB --> WC

    NORM --> PACK
    MIX --> PACK
    PACK --> CACHE
    CACHE --> TL
    TL --> RUNS
    RUNS -->|"init-adapter"| TS
    SFTJ -.->|"--data (not the default path)"| TS
    TS --> RUNS2
    NORM --> EV
    RUNS --> EV
    RUNS --> APP
    RUNS --> CH
    APP --> LOGS
```

**How to read the two dataset outputs.** There are two normalized corpora, both on `E:`. `normalized/` is the main one, built from articles, news, docx and wiki by `normalize.py`, then extended with the PDF branch by `merge_pdf.py`. `normalized_pdf/` is the PDF-only corpus written by `pdf_normalize.py`; it exists separately so PDF text can be inspected and then merged in one controlled step.

The train/valid/test decision is worth seeing once, because it explains why the split is stable across runs - it is derived from the document's own hash, not from its position in the file (comments after the first line added for teaching):

```python
# normalize.py
TRAIN_PCT, VALID_PCT = 9800, 9900    # permille thresholds out of 10000

def split_for(digest: bytes) -> str:
    r = int.from_bytes(digest[:8], "big") % 10000
    if r < TRAIN_PCT:      # 98% -> train
        return "train"
    if r < VALID_PCT:      # next 1% -> valid
        return "valid"
    return "test"          # last 1% -> test
```

The wiki source is the exception: it arrives pre-split, so `iter_wiki` yields `(split, text)` pairs and `process_source(..., forced_split="from_iter")` keeps the official split instead of hashing.

## The DHARMA sub-pipeline

DHARMA is the research project whose XML editions of South Indian inscriptions feed the epigraphy branch. The chain below is the one the workbench exposes as separate stages: the XML is already cloned onto disk, `dharma_classify.py` labels the texts by dynasty and king, `dharma_extract.py` pulls out the edition body in IAST and converts it to Tamil script with Aksharamukha, `add_chola.py` extends the corpus, `build_mix.py` mixes it with general Tamil, and `sft_build.py` turns it into instruction pairs.

```mermaid
flowchart LR
    XML["dharma/south-indian-inscriptions/<br/>TEI XML editions on disk<br/>(cloned in a separate step)"]
    XML --> DC["dharma_classify.py<br/>match Chola king names<br/>join meta.tsv by volume:page:inscr"]
    DC --> CSV["dharma/sii_classified.csv<br/>id, king, dynasty, lang, script"]
    XML --> DE["dharma_extract.py<br/>keep Chola texts<br/>walk div type=edition"]
    DE --> CLEAN["clean_iast()<br/>drop editorial markers<br/>normalize caps like T to ṭ"]
    CLEAN --> AK["Aksharamukha<br/>IAST to Tamil"]
    AK --> CI["dharma/chola_inscriptions.jsonl<br/>id, source, king, text"]
    CSV --> AC["add_chola.py<br/>unlabeled SII02 texts<br/>+ Big Temple docx"]
    CI --> AC
    DOCX["Tamil-Inscriptions-Corpus/*.docx<br/>Tamil already"] --> AC
    AC --> CIP["dharma/chola_inscriptions_plus.jsonl"]
    CIP --> BM["build_mix.py<br/>NFC clean + replay slice"]
    NORM["normalized/train/*.jsonl"] --> BM
    BM --> MIX["dharma/mixed/train/mix.jsonl"]
    CI --> SB["sft_build.py<br/>script_id, list_grantha,<br/>continue, fill_span"]
    SB --> SFTJ["dharma/chola_sft.jsonl"]
```

**IAST** is the International Alphabet of Sanskrit Transliteration - Latin letters with diacritics (`ā`, `ī`, `ṣ`, `ś`, ...) used to write Indic text in a Western alphabet. The DHARMA editions are in IAST, so `dharma_extract.py` calls `transliterate.process("IAST", "Tamil", iast)` to get Tamil script back. **Grantha** letters (ஜ ஷ ஸ ஹ ஶ) are kept because Tamil uses them for sounds it lacks - the same five letters `sft_build.py` later asks the model to identify.

## Stage tables

### Data side - stage, script, input, output, where it runs

"Where it runs" separates storage from execution: every command runs on the same Windows machine; `C:` and `E:` say where the bytes live.

| Stage | Script | Input | Output | Where it runs |
|---|---|---|---|---|
| Articles | `normalize.py` - `iter_articles` | `E:\TamilWorks\Tamil\dataset\Grounding Dataset\Tamil_Articles_Corpus\Tamil_Articles_Corpus\Tamil_Articles_Corpus.txt` | `normalized\<split>\shard_*.jsonl` | script C:, data E: |
| News | `normalize.py` - `iter_news_file` | `...\Tamil_News_Corpus\Tamil_news_Dataset\*.csv` | same shards | script C:, data E: |
| Docx inscriptions | `normalize.py` - `iter_docx` | `...\Tamil-Inscriptions-Corpus\*.docx` | same shards | script C:, data E: |
| Wiki | `normalize.py` - `iter_wiki` | `...\tamil-language-Corpus\tamil-language-Corpus\{train,valid,test}\*.txt` | same shards, official split kept | script C:, data E: |
| PDF page analysis | `pdf_extract.py` | `...\Tamil-Inscriptions-PDF-Corpus\*.pdf` | `pdf_work\<stem>.pages.jsonl`, `<stem>.text.txt`, `report.json` | C: (reads E:) |
| PDF OCR | `pdf_ocr.py` | same PDFs (three named by default), or paths passed as arguments | `pdf_work\<stem>.ocr.jsonl` | C: (reads E:) |
| PDF normalize | `pdf_normalize.py` | `pdf_work\*.pages.jsonl` + `pdf_work\*.ocr.jsonl` | `E:\...\normalized_pdf\<split>\shard_*.jsonl` + `manifest.json` | script C:, output E: |
| PDF merge | `merge_pdf.py` | `E:\...\normalized_pdf\` | `E:\...\normalized\` (appended) + manifest updated | script C:, data E: |
| DHARMA classify | `dharma_classify.py` | `dharma\south-indian-inscriptions\SII_B_clean\**\*.xml` + `SII_A_raw\3out\meta.tsv` | `dharma\sii_classified.csv` | C: |
| DHARMA extract | `dharma_extract.py` | `dharma\<repo>\**\*.xml` | `dharma\chola_inscriptions.jsonl` | C: |
| Extend Chola corpus | `add_chola.py` | `chola_inscriptions.jsonl`, `sii_classified.csv`, `...\Tamil-Inscriptions-Corpus\*.docx` | `dharma\chola_inscriptions_plus.jsonl` | C: (reads E: docx) |
| Build mix | `build_mix.py` | `chola_inscriptions_plus.jsonl` (or base), `E:\...\normalized\train\*.jsonl` | `dharma\mixed\train\mix.jsonl` | C: (reads E:) |
| SFT build | `sft_build.py` | `dharma\chola_inscriptions.jsonl` | `dharma\chola_sft.jsonl` | C: |
| Web corpus | `web_build_corpus.py` | `web_corpora\inscriptionsearch\**\*.json` | `web_corpora\inscriptionsearch_corpus.jsonl` | C: |
| Integrity check | `verify.py` | a normalized output root (argument; default `test_out`) | console report: records, bad lines, one sample doc | C: |

### Training side - run, script, base or adapter, data, artifact

| Run | Script | Base / adapter | Data | Artifact |
|---|---|---|---|---|
| General CPT (defaults) | `train_lora.py` | default `google/gemma-3-1b-pt`; the app passes `--model google/gemma-4-E2B` | `E:\...\normalized\train\*.jsonl` | `runs\gemma3-1b-tamil-lora` (default `--out`) |
| cpt-extended | `train_lora.py`, launched from `tamil_app.py` | `google/gemma-4-E2B` + `--init-adapter runs/gemma4-e2b-chola-cpt` | `dharma/mixed` (`mix.jsonl`) | `runs\gemma4-e2b-chola-cpt2` |
| SFT | `train_sft.py`, launched from `tamil_app.py` | `google/gemma-4-E2B` + `--init-adapter runs/gemma4-e2b-chola-cpt` (default) | default `dharma\sft\train\sft.jsonl` (`--data`) | `runs\gemma4-e2b-chola-sft2` (default `--out`) |
| Evaluation | `eval_adapter.py` | base + `runs\gemma4-e2b-tamil-qlora-20M` (default) | `E:\...\normalized\valid\*.jsonl`, 40 blocks x 1024 tokens | console: perplexity base vs finetuned, generations |
| CLI chat | `chat.py` | base + `runs\gemma4-e2b-tamil-qlora-20M` (default) | a prompt string | generated text |
| Workbench | `tamil_app.py` | any adapter directory in `runs\` containing `adapter_model.safetensors` | `STAGES` outputs and prompts | `app_jobs.json`, `app_logs\*.log`, chat replies |

Two things to notice in that table. `train_lora.py` is both the packer and the trainer: with `--pack-only` it only tokenizes and caches, otherwise it packs and then trains. And `tamil_app.py` is not a separate pipeline - it is a front end that runs the scripts above as subprocesses, with `STAGES` describing the data DAG and `TRAIN_JOBS` describing the GPU jobs.

## Where things live: three storage locations

Working on this repo means working with three storage locations, and mixing them up is the fastest way to "lose" data.

1. **Repo scripts on `C:`** - `C:\Users\akalv\tamil-normalize` holds all the `.py` files, plus working directories the scripts write into: `pdf_work\` (PDF page analysis and OCR output), `dharma\` (classified CSVs, converted inscriptions, mixed and SFT JSONL), `web_corpora\`, `runs\` and `data_cache\`. This is the code and the intermediate results.
2. **Training artifacts on `C:`** - adapters and checkpoints under `runs\<run-name>\` (each run directory can contain `checkpoint-*` folders and a final adapter), and the token-packed dataset cache under `data_cache\packed_*`. The workbench's Training tab lists these checkpoint folders, and its Chat tab offers every `runs\` directory that has an `adapter_model.safetensors`.
3. **Corpus data on `E:`** - `E:\TamilWorks\Tamil\dataset\Grounding Dataset` holds the raw sources (articles, news CSVs, docx, wiki, PDFs) and the two normalized outputs, `normalized\` and `normalized_pdf\`. It is the big, shared, read-mostly data.

The boundary is real: a `runs\` adapter on `C:` can be small, but the corpus on `E:` is what every training run reads from. When a script has both a `C:` and an `E:` path, it is usually bridging the two - for example `merge_pdf.py` reads `normalized_pdf` and writes `normalized`, both on `E:`.

## One GPU, one training at a time

The machine has a single 16 GB GPU (RTX 2000 Ada, per the README), and the training and inference entry points that load the model in 4-bit pin it to device 0 with `device_map={"": 0}` (`train_lora.py` when `--load-4bit` is set, `train_sft.py`, `eval_adapter.py`, `chat.py`, `tamil_app.py`'s Chat tab). Two 4-bit Gemma runs at the same time would compete for the same 16 GB of VRAM, so the project rule is simple: **only one training job runs at a time.** The workbench supports the rule but does not enforce it - `tamil_app.py` tracks each job's process ID in `app_jobs.json`, shows a green "running" or grey "idle" badge via `pid_alive()`, and can tail the log, but nothing in the code stops you from launching a second job while the first is alive. That is why the rule is stated here as a human convention: check the badge, wait for idle, launch the next. The same caution applies to the data stages: "Run all stale stages" launches one stage and then `break`s with the comment `# one at a time; rerun to launch the next`.

## Honest notes

- **Hard-coded absolute paths.** Nearly every entry point pins Windows paths as module constants: `SRC_ROOT` and `OUT_ROOT` in `normalize.py`, `SRC`/`OUT` in `pdf_extract.py`, `TESS`/`TESSDATA`/`OUT` in `pdf_ocr.py`, `WORK`/`OUT` in `pdf_normalize.py`, `MAIN`/`PDF` in `merge_pdf.py`, `ROOT`/`DHARMA` in the DHARMA scripts, `DATA`/`CACHE` in `train_lora.py`, `MODEL`/`ADAPTER`/`VALID` in `eval_adapter.py`, `DEFAULT_ADAPTER` in `chat.py`, and `ROOT`/`DATA`/`MODEL` in `tamil_app.py`. A few have CLI overrides (`normalize.py --out`, `train_lora.py --model/--data-dir/--out`, `train_sft.py --data/--out`, `chat.py --adapter`); most do not. Moving the repo or the dataset means editing the constants.
- **PDFs are partly OCR noise.** `pdf_extract.py` only keeps pages it classifies as usable text, and `pdf_normalize.py` deliberately prefers OCR over the text layer, with the comment `# OCR output wins: legacy-font text layers decode to garbage`. But the OCR is Tesseract with the Tamil `best` model at 300 DPI - good, not perfect. Treat PDF-derived documents as noisier than the article/news/wiki text.
- **The web corpora are mostly English metadata.** The `inscriptionsearch` JSON files are metadata dumps per record; `web_build_corpus.py` reads only the `remarks` and `commentary` cells, strips HTML, and keeps a record only if it contains at least 50 Tamil characters. So the English catalogue fields never reach the corpus - but the source is a catalogue with some Tamil text in it, not a curated Tamil corpus.
- **Small drifts between comment and code.** `build_mix.py`'s docstring says the inscriptions are repeated twice, while `CHOLA_REPEAT = 1`; `train_sft.py` defaults `--data` to `dharma\sft\train\sft.jsonl` while `sft_build.py` writes `dharma\chola_sft.jsonl`; and `train_lora.py` defaults to `google/gemma-3-1b-pt` while the app, `train_sft.py`, `eval_adapter.py` and `chat.py` all name `google/gemma-4-E2B`. In each case the code (or the explicit CLI flag) is the truth, not the comment or the default.

## Where to next

- [Vocabulary](../00-start-here/vocabulary.md) - every term used here, defined once in plain English.
- [Quickstart](../00-start-here/quickstart.md) - the shortest path to running something.
- [Handbook index](../index.md) - the full reading order and planned component pages.
