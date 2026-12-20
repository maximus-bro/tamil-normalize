---
title: Tamil-Normalize Handbook
description: A from-zero handbook for the tamil-normalize toolkit - Tamil corpus normalization, LoRA/QLoRA training, and the Streamlit epigraphy workbench.
---

# Tamil-Normalize Handbook

> **In one line:** Everything you need to read, run and understand the `tamil-normalize` toolkit - even if Tamil epigraphy and machine learning are both completely new to you.

`tamil-normalize` turns raw Tamil text - news articles, Wikipedia text, Word documents of temple inscriptions, scanned PDFs read by OCR, and DHARMA XML editions - into clean JSONL training data for a Gemma language model. On top of that corpus it trains LoRA/QLoRA adapters and ships a Streamlit workbench that runs the data stages, launches GPU jobs and chats with the model. This handbook documents every script, stage and term in the repository, starting from zero.

## Reading order

```mermaid
flowchart TD
    IDX["docs/index.md<br/>(you are here)"] --> V["00-start-here/vocabulary.md<br/>every term, defined once"]
    V --> Q["00-start-here/quickstart.md<br/>shortest path to running things"]
    Q --> A["01-architecture/system-map.md<br/>how the whole repo fits together"]
    A --> C["02-components/*<br/>one page per script group"]
    C --> O["04-operations/*<br/>environment and GPU notes"]
    O --> R["05-reference/known-issues.md<br/>real failures and their fixes"]
```

## Sections

### 00 - Start here

- [Vocabulary](00-start-here/vocabulary.md) - every term used anywhere in this handbook, in plain English.
- [Quickstart](00-start-here/quickstart.md) - what to install, where the data lives, the two commands that start everything.

### 01 - Architecture

- System map (planned: `01-architecture/system-map.md`) - five data sources to normalized corpus to training to adapters to app.

### 02 - Components

- Normalize: `normalize.py` (planned: `02-components/normalize.md`)
- Verify: `verify.py` (planned: `02-components/verify.md`)
- Merge PDF output: `merge_pdf.py` (planned: `02-components/merge-pdf.md`)
- The PDF pipeline (planned: `02-components/pdf-pipeline.md`)
- The DHARMA pipeline (planned: `02-components/dharma-pipeline.md`)
- Web corpora (planned: `02-components/web-corpora.md`)
- Training (planned: `02-components/training.md`)
- Evaluation and chat (planned: `02-components/evaluation.md`)
- The workbench app (planned: `02-components/workbench-app.md`)

### 04 - Operations

- Environment setup (planned: `04-operations/environment.md`)
- GPU notes (planned: `04-operations/gpu-notes.md`)

### 05 - Reference

- Known issues (planned: `05-reference/known-issues.md`)

## I want to...

| I want to... | Read |
|---|---|
| Understand a word I keep seeing | [Vocabulary](00-start-here/vocabulary.md) |
| Get something running fast | [Quickstart](00-start-here/quickstart.md) |
| See how all the scripts fit together | System map (planned: `01-architecture/system-map.md`) |
| Know how text is cleaned, filtered and deduplicated | Normalize (planned: `02-components/normalize.md`) |
| Prove the output shards are valid | Verify (planned: `02-components/verify.md`) |
| Understand OCR of scanned Tamil PDFs | PDF pipeline (planned: `02-components/pdf-pipeline.md`) |
| Understand the DHARMA XML and IAST conversion | DHARMA pipeline (planned: `02-components/dharma-pipeline.md`) |
| See what was collected from the web | Web corpora (planned: `02-components/web-corpora.md`) |
| Train or fine-tune a model | Training (planned: `02-components/training.md`) |
| Measure whether an adapter beats the base model | Evaluation (planned: `02-components/evaluation.md`) |
| Use the Streamlit app | Workbench app (planned: `02-components/workbench-app.md`) |
| Set up the machine from scratch | Environment (planned: `04-operations/environment.md`), GPU notes (planned: `04-operations/gpu-notes.md`) |
| Debug a real failure | Known issues (planned: `05-reference/known-issues.md`) |

## Where to next

Start with the [vocabulary](00-start-here/vocabulary.md), then follow the [quickstart](00-start-here/quickstart.md).
