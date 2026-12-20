---
title: Web Corpora
description: What the InscriptionSearch metadata dumps contain, how web_build_corpus.py turns remarks and commentary into JSONL, and why only 220 of 98,323 records clear the 50-Tamil-character threshold.
---

# Web Corpora

> **In one line:** `web_build_corpus.py` reads the InscriptionSearch metadata dumps, keeps only the Tamil-bearing `remarks` and `commentary` text, and writes a small JSONL corpus - 220 records out of 98,323 - because most of the web catalogue is English metadata and Latin transliteration, not Tamil script.

This page covers the other half of the "DHARMA + web corpora" branch: the InscriptionSearch dumps saved under `web_corpora/` and the one script that processes them. If you have not read it yet, [Vocabulary](../00-start-here/vocabulary.md) defines the terms used here - [JSONL](../00-start-here/vocabulary.md), [Tamil script](../00-start-here/vocabulary.md), [SII](../00-start-here/vocabulary.md), [corpus](../00-start-here/vocabulary.md) - and the DHARMA side is on the sibling page [DHARMA pipeline](dharma-pipeline.md).

## What InscriptionSearch is

InscriptionSearch is a web catalogue of South Indian inscriptions that aggregates several printed corpora: the **ARE** (Annual Report on Epigraphy), **EpCa** (Epigraphia Carnatica), **SII** (South Indian Inscriptions), **TaKa** (Tamil Kanyakumari / Tamil Nadu epigraphy volumes) and **TrAS** (Travancore Archaeological Series). Each record is one inscription with catalogue cells - dynasty, date, language, location, remarks - and the remarks often quote the printed text of the inscription.

The site was saved to disk under `web_corpora/inscriptionsearch/`: HTML pages, `*_index.json` index files, and one JSON array per volume under five source folders:

| Path | Contents |
|---|---|
| `inscriptionsearch/are/` | 65 JSON dumps of ARE volumes |
| `inscriptionsearch/epca/` | 16 JSON dumps of Epigraphia Carnatica volumes |
| `inscriptionsearch/sii/` | 44 JSON dumps of South Indian Inscriptions volumes |
| `inscriptionsearch/taka/` | 61 JSON dumps of the TaKa volumes |
| `inscriptionsearch/tras/` | 15 JSON dumps of Travancore Archaeological Series volumes |
| `inscriptionsearch/*.html`, `*_index.json` | The website pages and indexes - **ignored** by the script |

Each dump is a JSON array of records shaped like this (abridged from `sii/I.json`):

```json
{
  "id": "sii|i||1",
  "cells": {
    "sl_no": "1-17",
    "kind": "<span title=\"Stone and Other Materials\">Stone</span>",
    "location": "<span ...>Mamallapuram, Chingleput, CHINGLEPUT �? Tamil Nadu</span>",
    "dynasty": "<span ...>Pallava</span>",
    "language": "<span ...>Sanskrit</span>",
    "remarks": "<div class=\"remarks-clamp\">First storey :�?a. North. ...",
    "commentary": "",
    "page": "2"
  },
  "filters": { "kind": "Stone and Other Materials", "volume": "I (1)", "state": "Tamil Nadu" }
}
```

Two things matter for the script: the text lives in `cells.remarks` and `cells.commentary`, and every cell value is an HTML fragment, not plain text.

## The pipeline

```mermaid
flowchart LR
    J["inscriptionsearch/*/*.json<br/>98,323 records"] --> L["json.load one file at a time"]
    L --> R["r['cells']"]
    R --> C["clean(remarks)<br/>+ clean(commentary)"]
    C --> T{"at least 50<br/>Tamil characters?"}
    T -->|yes| O["inscriptionsearch_corpus.jsonl<br/>220 records"]
    T -->|no| X["dropped<br/>98,103 records"]
```

## `web_build_corpus.py` line by line

### Constants

```python
# web_build_corpus.py:19-22
ROOT = Path(r"C:\Users\akalv\tamil-normalize\web_corpora\inscriptionsearch")
OUT = Path(r"C:\Users\akalv\tamil-normalize\web_corpora\inscriptionsearch_corpus.jsonl")
TAMIL = re.compile("[\u0b80-\u0bff]")
TAG = re.compile(r"<[^>]+>")
```

| Line | Name | Meaning |
|---|---|---|
| 19 | `ROOT` | Where the dumps live (absolute Windows path) |
| 20 | `OUT` | The single JSONL file written |
| 21 | `TAMIL` | Matches any code point in the Tamil block U+0B80-U+0BFF - the threshold counts *matches of this regex* |
| 22 | `TAG` | Matches an HTML tag from `<` to the next `>` |

### Cleaning one cell

```python
# web_build_corpus.py:25-31
def clean(v):
    if not isinstance(v, str):
        return ""
    v = TAG.sub(" ", v)
    v = html.unescape(v)
    v = re.sub(r"[ \t]+", " ", v)
    return v.strip()
```

| Line(s) | What it does | Why |
|---|---|---|
| 26-27 | Returns `""` for anything that is not a string | A missing or null cell should not crash the loop |
| 28 | Replaces every `<...>` with a space | The cells are HTML fragments (`<span>`, `<div>`, `<button>`) |
| 29 | `html.unescape` | Turns `&amp;`, `&#127991;` and friends back into characters |
| 30 | Collapses runs of spaces and tabs | Newlines are preserved, so multi-line remarks stay multi-line |
| 31 | `strip()` | Drops the surrounding whitespace |

This is a cheap cleanup, not a parser: it removes markup but does not repair the encoding damage already present in the dumps - note the `�?` replacement characters in the sample above. They survive into the corpus.

### The main loop

```python
# web_build_corpus.py:37-56
    with open(OUT, "w", encoding="utf-8") as out:
        for corpus_dir in sorted(p for p in ROOT.iterdir() if p.is_dir()):
            key = corpus_dir.name
            for f in sorted(corpus_dir.glob("*.json")):
                try:
                    rows = json.load(open(f, encoding="utf-8"))
                except json.JSONDecodeError:
                    continue
                for r in rows:
                    stats[key] += 1
                    cells = r.get("cells", {})
                    parts = [clean(cells.get("remarks", "")),
                             clean(cells.get("commentary", ""))]
                    text = "\n".join(p for p in parts if p)
                    if len(TAMIL.findall(text)) < 50:
                        continue
                    out.write(json.dumps({
                        "id": r.get("id", ""), "source": key, "text": text,
                    }, ensure_ascii=False) + "\n")
                    kept[key] += 1
```

| Line(s) | What it does |
|---|---|
| 37 | Opens the output once; everything is appended in this single pass |
| 38-39 | Iterates only the **directories** of `inscriptionsearch/`; the folder name (`are`, `sii`, ...) becomes the record's `source` |
| 40 | Every `*.json` in that folder |
| 42-44 | Loads the whole file; a malformed JSON file is skipped silently |
| 45-46 | Counts each record read, per source |
| 47 | Reads `cells`, defaulting to `{}` |
| 48-49 | Cleans **only** `remarks` and `commentary` - no other cell is ever read |
| 50 | Joins the non-empty parts with a newline |
| 51-52 | **The filter:** fewer than 50 Tamil-block characters means drop the record |
| 53-55 | Writes `id`, `source`, `text` as one JSON line |
| 56 | Counts each kept record per source |

### The threshold, exactly

The keep rule is:

```python
if len(TAMIL.findall(text)) < 50:
    continue
```

with `TAMIL = re.compile("[\u0b80-\u0bff]")`. In words: **a record is kept only if `remarks` + `commentary`, after HTML stripping, contain at least 50 code points in the Tamil Unicode block.** It is a character count, not a word count - combining vowel signs and Grantha letters each count as one - so it measures "how much Tamil-script material is here", not "is this good Tamil".

### Output record fields

`web_corpora/inscriptionsearch_corpus.jsonl`:

| Field | Value | Example |
|---|---|---|
| `id` | Top-level `r["id"]` (not `cells.id`), `""` if absent | `sii|i||61` |
| `source` | Folder name the dump came from | `sii`, `taka`, `tras` |
| `text` | Cleaned `remarks` + newline + cleaned `commentary` | English note plus Tamil passage |

## Real numbers

Counted from the dumps and the output file:

| Source | JSON files | Records read | Records kept | Tamil chars in all remarks/commentary |
|---|---|---|---|---|
| `are` | 65 | 57,918 | **0** | 1,866 |
| `epca` | 16 | 11,684 | **0** | 17 |
| `sii` | 44 | 17,845 | 58 | 34,231 |
| `taka` | 61 | 10,379 | 82 | 59,053 |
| `tras` | 15 | 497 | 80 | 55,041 |
| **Total** | **201** | **98,323** | **220** | **150,208** |

The output file holds 220 records and 1,033,590 characters of text.

## Why the web corpora yielded so little Tamil

- **The catalogue is mostly English prose and Latin transliteration.** ARE alone contributes 57,918 records - 59% of everything read - but only 1,866 Tamil-script characters across all its remarks and commentary. Its notes describe inscriptions in English ("This inscription is dated in the twenty-fourth year of ..."), and names are given in IAST-style Latin (`Rājarāja-deva`), which is not in the Tamil block. EpCa is even emptier: 17 Tamil characters in 11,684 records.
- **The Tamil that exists is concentrated in a few sources.** TrAS keeps 80 of only 497 records - the densest source by far - because its remarks quote long Tamil passages. TaKa and SII are in between.
- **The threshold is a floor, not a quality bar.** A kept record can be mostly English: the first output record, `sii|i||61`, starts "This inscription is dated in the twenty-fourth year of Tribhuvanachakravartin Rājarāja-deva ...". It passed because something later in the same record had enough Tamil characters.
- **The dumps are damaged.** The saved HTML-derived JSON contains replacement characters and mojibake (`CHINGLEPUT �? Tamil Nadu`), and `clean()` does not repair encoding - it only strips tags and unescapes entities.
- **Only two cells are considered.** Dynasty, date, language, location and page are ignored by design, so anything Tamil that might live in another cell never reaches the corpus.

## What can go wrong

- **A malformed JSON file vanishes silently.** Only `json.JSONDecodeError` is caught; a missing file (`OSError`) or a dump whose top level is an object instead of an array (`AttributeError` on `r.get`) crashes the run.
- **Whole files are loaded into memory.** `json.load` reads each dump entirely - fine for the largest file here (~7 MB), but it does not stream.
- **The id comes from the wrong level.** The script writes `r.get("id", "")`, not `cells["id"]`; records without a top-level id get an empty string.
- **`clean()` silently drops non-strings.** A cell that is a number or a list becomes `""` instead of being converted.
- **HTML is stripped by regex, not parsed.** `TAG = r"<[^>]+>"` removes anything between `<` and `>`, which is correct for the simple fragments in these dumps but can eat real text if a remark contains a bare `<`.
- **No deduplication.** The same inscription can appear in several corpora (SII and TrAS overlap), and the output does not check.
- **The threshold can be gamed by noise.** 50 Tamil code points may be a few damaged characters; the filter does not verify that they form words.
- **It depends on the dumps existing.** The top-level HTML pages and `*_index.json` are ignored - if only those were saved, the script would write an empty corpus.
- **Hard-coded absolute path.** `ROOT` points at `C:\Users\akalv\tamil-normalize\web_corpora\inscriptionsearch`; moving the data breaks the run until the constant is edited.

## Where to next

- [Vocabulary](../00-start-here/vocabulary.md) - JSONL, Tamil script, corpus, SII and the rest, defined once.
- [DHARMA pipeline](dharma-pipeline.md) - the sibling branch: XML editions to Tamil-script JSONL.
- [System map](../01-architecture/system-map.md) - where this corpus sits in the whole repository.
- [Quickstart](../00-start-here/quickstart.md) - the shortest path to running something.
- [Handbook index](../index.md) - the full reading order.
