---
title: PDF Pipeline
description: The PDF branch of tamil-normalize, script by script - per-page classification in pdf_extract.py, parallel Tesseract OCR at 300 DPI in pdf_ocr.py, the OCR-wins rule and line-boundary chunking in pdf_normalize.py, and the honest limits found in real runs.
---

# PDF Pipeline

> **In one line:** A PDF is not one kind of input - it can be real text, pictures of text, or text in a font that lies about its letters - so this branch inspects every page, OCRs the books that need it, and turns the result into chunked JSONL documents.

If a term below is new - **OCR**, **text layer**, **JSONL**, **shard**, **document** - the [vocabulary](../00-start-here/vocabulary.md) defines it first, in plain English.

A PDF is a container of pages, and each page can hold a *text layer* (characters the PDF stores directly), an *image* (a scan - the pixels of a printed page), or both. That is why this pipeline is not one script but three: `pdf_extract.py` looks at every page and labels it, `pdf_ocr.py` renders pages to images and asks Tesseract to read them, and `pdf_normalize.py` merges the two results, chunks them into documents and feeds them through the same cleaning machinery as the main text corpus. A fourth tiny script, `render_page.py`, renders a single page so a human can eyeball what OCR is working from.

## Why PDFs need three different treatments

| What the PDF really contains | How the pipeline sees it | What happens to it |
|---|---|---|
| A real text layer (born-digital or already-OCRed book) | `class: "text"` in `*.pages.jsonl` | text is used directly |
| Scanned page images (no text at all) | `class: "empty"` and `images: true` | Tesseract OCR |
| A legacy-font text layer (text exists, but glyphs map to the wrong characters) | text present, plus embedded subset fonts like `/CIDFont+F1` | OCR is preferred over the text layer |
| English or other non-Tamil pages | `class: "non_tamil"` (zero Tamil, or under 5% Tamil among letters) | kept out of the joined text file; still OCRed if the whole PDF is OCRed |
| Text layer full of decode junk | `class: "garbage"` (over 2% replacement characters) | kept out of the joined text file |

The three treatments are the three rows that matter: **trust the text layer**, **OCR the scan**, and **OCR despite the text layer** when the text layer is a legacy font. The rest of this page walks the branch in order.

## The branch at a glance

```mermaid
flowchart TD
    P["Tamil-Inscriptions-PDF-Corpus/*.pdf"] --> E["pdf_extract.py<br/>per-page analysis"]
    E --> C{"classify page"}
    C -->|text| T["usable text layer<br/>pages.jsonl + text.txt"]
    C -->|empty, garbage, non_tamil| S["scanned or legacy-font page"]
    S --> O["pdf_ocr.py<br/>render 300 DPI with pypdfium2<br/>Tesseract OCR in process pool"]
    O --> OCR["stem.ocr.jsonl"]
    T --> N["pdf_normalize.py<br/>OCR wins when both files exist"]
    OCR --> N
    N --> CH["chunk_text()<br/>TARGET 2000 / MAX_CHARS 4000"]
    CH --> NM["normalize.py machinery<br/>clean, filter, dedupe, split"]
    NM --> J["normalized_pdf/train, valid, test<br/>shard_*.jsonl + manifest.json"]
```

Two things the diagram hides, and both matter:

1. **OCR is chosen per book, not per page.** `pdf_ocr.py` does not read the classification at all - it renders and OCRs *every* page of whatever PDF it is given. "If needed" is a human decision: you pass the books that need OCR, or rely on the three default names.
2. **A book is either text-layer or OCR in `pdf_normalize.py`.** If both `<stem>.pages.jsonl` and `<stem>.ocr.jsonl` exist, the OCR file wins for the whole book - even pages whose text layer was fine.

## Stage 1 - `pdf_extract.py`: look at every page

`pdf_extract.py` opens every PDF in the corpus folder with `pypdf`, extracts each page's text, counts Tamil characters and letters, counts replacement characters (U+FFFD) and zero-width characters, records the embedded font names and whether the page contains images, and classifies the page. It writes one JSONL record per page plus a summary report.

### The classification labels

`classify()` is checked top to bottom - the first matching rule wins, so order is part of the behavior:

| Label | Exact rule (checked in this order) | Plain English |
|---|---|---|
| `empty` | `len(text.strip()) < 20` | fewer than 20 visible characters - this includes "no text at all", i.e. a pure scan |
| `non_tamil` | `tamil == 0` | text exists but not one Tamil character |
| `garbage` | `text.count(REPL) > 0.02 * max(1, len(text))` | more than 2% of characters are the U+FFFD replacement character (decode junk) |
| `non_tamil` | `letters and tamil / letters < 0.05` | fewer than 5% of the letters are Tamil |
| `text` | otherwise | a usable Tamil text layer |

Because `non_tamil` is tested before `garbage`, a page with zero Tamil and lots of junk is labeled `non_tamil`, not `garbage`; `garbage` needs at least one Tamil character to be reached. And because `empty` is tested first, `empty` means "almost no text", not strictly "zero text".

```python
# pdf_extract.py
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
```

Line by line:

| Line | What it does | Why it matters |
|---|---|---|
| `def classify(text, tamil, letters):` | takes the page text plus the two pre-counted numbers | the counters are computed once in `main()`, not inside the classifier |
| `if len(text.strip()) < 20:` | strips whitespace before measuring | a page of pure whitespace is `empty`, like a scan |
| `return "empty"` | first exit | the label a scanned page gets - which is why `empty` pages are the ones sent to OCR |
| `if tamil == 0:` | no Tamil code point in the Tamil block at all | catches English-only pages immediately |
| `return "non_tamil"` | second exit | |
| `if REPL and text.count(REPL) > 0.02 * max(1, len(text)):` | more than 2% U+FFFD | `max(1, ...)` avoids dividing by zero on an empty string |
| `return "garbage"` | third exit | a text layer that decoded into junk |
| `if letters and tamil / letters < 0.05:` | at least some Tamil, but under 5% of letters | a mostly-English page with a few Tamil words lands here |
| `return "non_tamil"` | fourth exit | |
| `return "text"` | default | only pages that survive every check are used as text |

### What it records per page

Each line of `pdf_work\<stem>.pages.jsonl` is one JSON object with exactly these fields:

| Field | Meaning |
|---|---|
| `pdf`, `page` | file name and 1-based page number |
| `class` | one of the four labels above |
| `tamil`, `letters` | count of Tamil characters; count of all letters |
| `chars` | `len(text)` |
| `repl`, `zw` | count of U+FFFD; count of zero-width / invisible characters |
| `images` | whether the page's resources contain an image XObject |
| `fonts` | sorted embedded font names, e.g. `["/CIDFont+F1", ...]` |
| `text` | the extracted text itself |

### What it writes

| File | Written for | Contents |
|---|---|---|
| `pdf_work\<stem>.pages.jsonl` | every PDF | one record per page (fields above) |
| `pdf_work\<stem>.text.txt` | every PDF | only `text`-class pages, each preceded by `===== page N =====` |
| `pdf_work\report.json` | end of the run | per-PDF `pages`, `classes`, `pages_with_images`, `fonts`, `seconds` |

The `.text.txt` file is the honest indicator of a scanned book: in the real run it is 0 bytes for `Thanjai kovil kalvettukalin arunchor porutkurippu.pdf` and `THF_TanjoreBigTemple (1).pdf`, because every page was classified `empty`.

### What the real run found

Copied from `pdf_work\report.json`:

| PDF | pages | text | non_tamil | empty | garbage | pages_with_images | fonts |
|---|---|---|---|---|---|---|---|
| `Thanjai kovil kalvettukalin arunchor porutkurippu.pdf` | 25 | 0 | 0 | 25 | 0 | 25 | none |
| `THF_TanjoreBigTemple (1).pdf` | 330 | 0 | 0 | 330 | 0 | 330 | none |
| `TVA_BOK_0002443_தமிழ்_கல்வெட்டுச்_சொல்லகராதி.pdf` | 340 | 338 | 1 | 1 | 0 | 340 | none |
| `TVA_BOK_0011128_தஞ்சைப்_பெருவுடையார்_கோயில்_கல்வெட்டுகள்.pdf` | 285 | 283 | 0 | 2 | 0 | 285 | none |
| `கல்வெட்டுச் சொல்லகராதி VVV.pdf` | 85 | 84 | 0 | 1 | 0 | 1 | `/CIDFont+F1`, `/CIDFont+F2`, `/CIDFont+F3`, `/CIDFont+F4` |

Two scanned books (355 pages together) have no text layer at all, two big books are mostly usable text, and one book has text in a legacy font - exactly the three cases the pipeline exists for.

## Stage 2 - `pdf_ocr.py`: render and recognize

OCR needs an image, so the first half of this script is rendering: `pypdfium2` draws each PDF page as a bitmap at 300 DPI, the bitmap is saved as a PNG, and Tesseract is invoked on it. Because each page is independent, the work is spread across a process pool.

### The OCR settings

| Setting | Value in code | Where |
|---|---|---|
| Renderer | `pypdfium2`, `page.render(scale=DPI / 72).to_pil()` | `pdf_ocr.py` |
| Resolution | `DPI = 300` (PDF points are 1/72 inch, so scale ≈ 4.17) | `pdf_ocr.py` |
| OCR engine | Tesseract, `TESS = r"C:\Program Files\Tesseract-OCR\tesseract.exe"` | `pdf_ocr.py` |
| Language model | `LANG = os.environ.get("OCR_LANG", "tam_best")` - override with the `OCR_LANG` environment variable | `pdf_ocr.py` |
| Tessdata folder | `TESSDATA = r"C:\Users\akalv\tessdata"`, passed both as `--tessdata-dir` and `TESSDATA_PREFIX` | `pdf_ocr.py` |
| Workers | `WORKERS = min(8, os.cpu_count() or 4)` | `pdf_ocr.py` |
| Work distribution | `ex.map(_ocr_page, range(n_pages), chunksize=4)` | `pdf_ocr.py` |
| Output | `pdf_work\<stem>.ocr.jsonl`, one record per page: `pdf`, `page`, `text`, `seconds` | `pdf_ocr.py` |

### The per-page worker

```python
# pdf_ocr.py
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
```

Line by line:

| Line | What it does | Why it matters |
|---|---|---|
| `def _ocr_page(idx):` | one page index in, one tuple out | the pool maps it over `range(n_pages)` |
| `page = _pdf[idx]` | uses the module-global document | `_pdf` is opened once per worker by the pool's `_init` initializer, not once per page |
| `pil = page.render(scale=DPI / 72).to_pil()` | rasterizes the page | 300 / 72 ≈ 4.17 bitmap pixels per PDF point - 300 DPI |
| `with tempfile.TemporaryDirectory() as td:` | scratch folder per page | deleted automatically, so pages cannot collide |
| `png = ...; base = ...; pil.save(png)` | Tesseract reads `p.png` and writes `o.txt` beside it | Tesseract's output path is an extension-less base name |
| `t0 = time.time()` | starts the per-page timer | the recorded `seconds` covers Tesseract only, not rendering |
| `subprocess.run([TESS, png, base, "-l", LANG, ...])` | one Tesseract process per page | `-l` selects the model; `--tessdata-dir` tells it where models live |
| `capture_output=True, check=False` | hides Tesseract's output and ignores its exit code | a failed OCR does not raise here |
| `env=dict(os.environ, TESSDATA_PREFIX=TESSDATA)` | also sets the legacy environment variable | belt and braces for Tesseract builds that still read it |
| `txt_path = base + ".txt"` ... `if os.path.exists(txt_path):` | reads the result only if Tesseract actually wrote it | on failure the page silently becomes empty text |
| `return idx, text, round(time.time() - t0, 2)` | returns the page index with its text | the index lets the caller restore page order |

The pool side:

```python
# pdf_ocr.py
WORKERS = min(8, os.cpu_count() or 4)
...
with ProcessPoolExecutor(max_workers=WORKERS,
                         initializer=_init,
                         initargs=(str(pdf_path),)) as ex, \
        open(out_path, "w", encoding="utf-8") as out:
    ...
    for idx, text, secs in ex.map(_ocr_page, range(n_pages), chunksize=4):
```

`initializer=_init` means every worker process opens its own `PdfDocument` once (`_init` imports `pypdfium2` and stores the document in the module global `_pdf`); `chunksize=4` hands out pages four at a time. Results are collected into a dict keyed by page index and written back in order 1..n, so the JSONL is in page order even though the pool finishes out of order.

### Which PDFs it runs on

With no arguments it OCRs three books by name:

```python
PDFS = [
    "Thanjai kovil kalvettukalin arunchor porutkurippu.pdf",
    "THF_TanjoreBigTemple (1).pdf",
    "\u0b95\u0bb2\u0bcd\u0bb5\u0bc6\u0b9f\u0bcd\u0b9f\u0bc1\u0b9a\u0bcd \u0b9a\u0bca\u0bb2\u0bcd\u0bb2\u0b95\u0bb0\u0bbe\u0ba4\u0bbf VVV.pdf",
]
```

The third entry is written as `\u` escapes in the source; it is `கல்வெட்டுச் சொல்லகராதி VVV.pdf`. With one or more arguments, it OCRs exactly those paths instead:

```python
args = sys.argv[1:]
if args:
    for a in args:
        ocr_pdf(Path(a))
    return
```

That is the path the archive.org SII scan took - it lives in `archive_org_pdfs\`, not in the corpus folder, so it was passed on the command line.

Real timings from the logs (`pdf_ocr.log`, `archive_sii_ocr.log`): `THF_TanjoreBigTemple (1).pdf` 330 pages in 73 s, `கல்வெட்டுச் சொல்லகராதி VVV.pdf` 85 pages in 14 s, `Thanjai kovil kalvettukalin arunchor porutkurippu.pdf` 25 pages in 3 s, and `SII_Vol2_Tamil_1916.pdf` 54 pages in 30 s. Progress is printed every 25 pages.

## Stage 3 - `pdf_normalize.py`: OCR wins, then chunk

This script reads everything in `pdf_work\`, picks one source per book, filters pages, joins them, cuts them into documents and runs them through the main pipeline. Its two key decisions are the OCR-wins rule and the chunk sizes.

### Inputs and outputs

| Path | Role |
|---|---|
| `pdf_work\*.pages.jsonl` | text-layer pages from `pdf_extract.py` |
| `pdf_work\*.ocr.jsonl` | OCR pages from `pdf_ocr.py` |
| `E:\TamilWorks\Tamil\dataset\Grounding Dataset\normalized_pdf\<split>\shard_XXXXX.jsonl` | final JSONL shards (`train`, `valid`, `test`) |
| `E:\TamilWorks\Tamil\dataset\Grounding Dataset\normalized_pdf\manifest.json` | per-source stats, config and output totals |

### The OCR-wins rule

```python
# pdf_normalize.py
def iter_pdf_chunks():
    stats = {}
    stems = {}
    for path in sorted(WORK.glob("*.pages.jsonl")):
        stems[path.name.replace(".pages.jsonl", "")] = ("text", path)
    for path in sorted(WORK.glob("*.ocr.jsonl")):
        stems[path.name.replace(".ocr.jsonl", "")] = ("ocr", path)
    for name, (kind, path) in stems.items():
        # OCR output wins: legacy-font text layers decode to garbage
        pages = pages_from_ocr(path) if kind == "ocr" else pages_from_text_layer(path)
        stats[name] = {"kind": kind, "pages": len(pages)}
        yield from chunk_text("\n\n".join(t for _, t in sorted(pages)))
```

Line by line:

| Line | What it does | Why it matters |
|---|---|---|
| `stems = {}` | maps a book stem to `(kind, path)` | one book, one chosen source |
| first loop | registers every text-layer file as `("text", path)` | |
| second loop | registers every OCR file as `("ocr", path)` | the same key is *overwritten* - this is the whole "OCR wins" mechanism |
| `# OCR output wins: ...` | the author's reason | legacy-font text layers decode to garbage |
| `pages_from_ocr(...) if kind == "ocr" else pages_from_text_layer(...)` | picks the page reader | |
| `sorted(pages)` | sorts `(page_number, text)` tuples | restores page order |
| `"\n\n".join(...)` | joins pages into one book-sized string | paragraphs are separated by a blank line |
| `yield from chunk_text(...)` | cuts the book into documents | the next stage sees documents, not books |

The two page readers filter differently:

```python
def pages_from_text_layer(path: Path):
    ...
        if r["class"] == "text":
            pages.append((r["page"], r["text"]))

def pages_from_ocr(path: Path):
    ...
        if r["text"].strip():
            pages.append((r["page"], r["text"]))
```

The text layer keeps only pages classified `text`; OCR keeps any page whose recognized text is non-blank. There is no Tamil check on OCR pages - an English page OCRed by the Tamil model still has text and is kept here (the quality filter later decides its fate).

### Chunking

```python
# pdf_normalize.py
TARGET, MAX_CHARS = 2000, 4000

def chunk_text(text: str, target: int = TARGET, max_chars: int = MAX_CHARS):
    buf, size = [], 0
    for ln in text.split("\n"):
        if size + len(ln) + 1 > max_chars and buf:
            yield "\n".join(buf)
            buf, size = [], 0
        buf.append(ln)
        size += len(ln) + 1
        if size >= target:
            yield "\n".join(buf)
            buf, size = [], 0
    if buf:
        yield "\n".join(buf)
```

Line by line:

| Line | What it does | Why it matters |
|---|---|---|
| `TARGET, MAX_CHARS = 2000, 4000` | the only two numbers that control chunk size | |
| `for ln in text.split("\n"):` | works line by line | cuts always fall on a line boundary |
| `if size + len(ln) + 1 > max_chars and buf:` | would this line overflow the buffer? | `+ 1` accounts for the newline that `join` adds |
| `yield "\n".join(buf); buf, size = [], 0` | flush before overflowing | so no chunk exceeds `MAX_CHARS` - unless a single line does |
| `buf.append(ln); size += len(ln) + 1` | add the line and its newline | |
| `if size >= target:` | big enough? | flush at the first line that reaches 2000 |
| `yield ...` | emit the chunk | |
| `if buf:` at the end | flush the remainder | the last chunk may be shorter than `TARGET` |

| Constant | Value | Meaning |
|---|---|---|
| `TARGET` | `2000` | soft target: after appending a line, emit once the buffer is at least this many characters |
| `MAX_CHARS` | `4000` | hard cap: before appending a line, emit if it would push the buffer past this |

Consequences worth knowing: chunks are line-aligned, usually between 2,000 and 4,000 characters; a single line longer than 4,000 characters becomes its own oversized chunk (the `and buf` guard lets it through); and a book shorter than 2,000 characters yields one chunk.

### The manifest

At the end, `pdf_normalize.py` writes `manifest.json` with the per-source stats from `process_source`, the config inherited from `normalize.py`, and per-split shard counts and byte totals. The hardcoded note reads:

```text
text-layer pages extracted directly; scanned/legacy PDFs OCRed with Tesseract tam_best @300dpi
```

That note always says `tam_best`, even if `OCR_LANG` was set to another model - a small comment/code drift to keep in mind.

## Stage 4 - the `normalize.py` machinery it reuses

`pdf_normalize.py` does not reimplement cleaning, filtering or sharding. It imports `normalize as N` and calls `N.process_source("pdf", iter_pdf_chunks(), writer)` with a `N.ShardWriter(OUT)`. Each chunk from `pdf_normalize.py` is treated like one document from any other source:

1. `normalize_text()` - HTML unescape, mojibake repair, NFC, control/zero-width removal, whitespace collapse.
2. `dedupe_lines()` - drop consecutive duplicate lines and lines repeated more than 3 times.
3. `quality_issue()` - drop the document if it fails a filter.
4. Exact dedup on the SHA-1 of the whole document, then prefix dedup on the SHA-1 of the first 200 characters.
5. Hash-based split: a number out of 10000 from the SHA-1 decides `train` (< 9800), `valid` (< 9900) or `test`.
6. `ShardWriter.write()` - append `{"text": ...}` to `shard_XXXXX.jsonl`, rotating at 500 MB (`SHARD_BYTES = 500 * 1024 * 1024`).

The filters a PDF chunk can hit (`quality_issue()` in `normalize.py`):

| Reason | Rule | Constant |
|---|---|---|
| `short` | `len(text) < 100` | `MIN_CHARS = 100` |
| `decode_errors` | U+FFFD count > 1% of length | |
| `no_letters` | fewer than 20 letters | |
| `low_tamil` | Tamil characters / letters < 0.25 | `MIN_TAMIL_RATIO = 0.25` |
| `repetitive` | at least 4 lines longer than 20 chars, and fewer than half of them unique | |

This is where English OCR text finally dies: an English page has almost no Tamil, so it is dropped as `low_tamil` - if it survives as a chunk at all.

## `render_page.py`: look at one page

An 11-line debugging helper, not part of the data flow:

```text
python render_page.py <pdf_path> <page_idx> <out_png> <dpi>
```

| Argument | Meaning |
|---|---|
| `pdf_path` | any PDF |
| `page_idx` | **0-based** page index (`pdf[page_idx]`) |
| `out_png` | output image path |
| `dpi` | resolution; the code renders at `scale=dpi / 72` |

It is how you check what Tesseract is actually seeing - the `test_page.png`, `test_page_best.txt` and `test_page_fast.txt` files in `pdf_work\` are leftovers of exactly that kind of experiment.

## What can go wrong

These are real failure modes, not hypotheticals:

- **Mixed English and Tamil pages.** `pdf_ocr.py` applies one language model to every page. On the archive.org SII scan the Tamil model produced mangled English - `PREF AOD.` for "PREFACE", `Pu.D.` for "Ph.D.", `MADEREAS` - because most of that book is English. There is no per-page language detection anywhere in the chain.
- **Legacy fonts.** A text layer can exist and still be useless: the glyphs are drawn from embedded subsets (`/CIDFont+F1` ... in `report.json`) whose character codes do not match Unicode. The author's comment in `pdf_normalize.py` says it directly: `# OCR output wins: legacy-font text layers decode to garbage`. The flip side: OCR is the only remedy, and OCR is imperfect too.
- **Missing Tesseract.** `TESS` is a hard-coded absolute path. If the executable is missing, `subprocess.run` raises `FileNotFoundError` inside a worker process - the pool surfaces the error. If Tesseract runs but fails, `check=False` means the exit code is ignored and, since no `.txt` is written, the page silently becomes empty text.
- **Wrong tessdata location.** The models must be in `C:\Users\akalv\tessdata` (`TESSDATA`), which is passed both as `--tessdata-dir` and as `TESSDATA_PREFIX`. If `tam_best.traineddata` is not there, Tesseract fails and - because of `check=False` - you get empty pages instead of an exception.
- **OCR wins wholesale.** For a book that has both files, every page comes from OCR, even good text pages. There is no per-page comparison.
- **Hard-coded paths.** The PDF corpus is assumed at `E:\TamilWorks\Tamil\dataset\Grounding Dataset\Tamil-Inscriptions-PDF-Corpus`, OCR output at `C:\Users\akalv\tamil-normalize\pdf_work`, and the normalized output at `E:\...\normalized_pdf`. Moving anything means editing constants.
- **Mangled Tamil in a terminal.** A Windows console without `-X utf8` shows Tamil as `?`. Do not conclude OCR failed from a terminal preview - the JSONL files are UTF-8 and contain real Tamil; only the console rendering is broken.

## Honest findings from the actual runs

- **The archive.org SII scan is English.** `SII_Vol2_Tamil_1916.pdf` was OCRed (54 pages, 30 s) and its text is overwhelmingly English prose - title page, preface, catalogue. Counting the `text` fields of `SII_Vol2_Tamil_1916.ocr.jsonl` gives 1,441 Tamil characters against 101,795 letters (about 1.4%). Feeding it to the Tamil corpus would add English noise, not Tamil.
- **There are no Grantha or Brahmi OCR models.** The installed tessdata folder contains only `eng`, `osd`, `tam`, `tam_best` and `tam_fast`. Tesseract can only recognize scripts it has a model for, so inscriptions using Grantha letters or Tamil-Brahmi cannot be OCRed reliably - the Tamil model will force them into Tamil shapes or junk. This pipeline is for printed Tamil books, not for estampages or stone inscriptions.
- **Two of the five corpus PDFs are pure scans.** `THF_TanjoreBigTemple (1).pdf` (330 pages) and `Thanjai kovil kalvettukalin arunchor porutkurippu.pdf` (25 pages) have zero text-layer pages and images on every page - they only exist as OCR output.
- **OCR quality is "good, not perfect".** Tesseract with the Tamil `best` model at 300 DPI is the best available here, but the output still contains recognition errors that downstream cleaning cannot detect - the quality filter drops short, low-Tamil, repetitive or decode-error documents, but it cannot tell a misread Tamil letter from a correct one. Treat PDF-derived documents as noisier than articles, news or wiki text.

## Where to next

- [Vocabulary](../00-start-here/vocabulary.md) - every term on this page, defined once.
- [Quickstart](../00-start-here/quickstart.md) - install Tesseract and run the pipeline.
- [System map](../01-architecture/system-map.md) - where the PDF branch sits in the whole system.
- [Handbook index](../index.md) - the full reading order.
