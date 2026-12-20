---
title: Normalize
description: Line-by-line walkthrough of normalize.py - the four source readers, the per-document cleaning pipeline, every filter threshold, both dedup checks, the hash-based split, and 500 MB shard rotation.
---

# Normalize (normalize.py)

> **In one line:** `normalize.py` reads four raw Tamil sources, cleans and filters each document through a fixed pipeline, drops duplicates, assigns each survivor to train/valid/test by its own hash, and writes JSONL shards plus a manifest.

If any word below is new, look it up in the [vocabulary](../00-start-here/vocabulary.md) first - this page uses its terms exactly as defined there.

## Why this page exists

`normalize.py` is where the whole project's training text is born. Everything downstream - the mix with Chola inscriptions, LoRA/QLoRA training, perplexity evaluation, the chat tab - consumes the JSONL it writes. If you cannot explain what happens to one document between the raw corpus and a shard line, you cannot explain the quality of the model that follows. This page follows one document all the way through, then shows every place the code can silently drop it or corrupt the output.

## What the script is for

The module docstring names its sources and output:

```python
"""
Normalize the Tamil grounding dataset into Gemma-ready JSONL shards.

Sources
-------
  articles : Tamil_Articles_Corpus.txt   (one article per line, UTF-8)
  news     : Tamil_news_Dataset/*.csv    (news_title + news_article columns)
  docx     : Tamil-Inscriptions-Corpus/*.docx (one document per file)
  wiki     : tamil-language-Corpus/{train,valid,test}/*.txt (<doc> tagged)
...
Output
------
  normalized/{train,valid,test}/shard_XXXXX.jsonl   ({"text": ...} per line)
  normalized/manifest.json                          (counts + config)
"""
```

(excerpt, abridged in the middle)

Each **document** is one unit of text: one line of the article file, one news CSV row, one whole `.docx`, or one `<doc>...</doc>` block. Each document becomes at most one JSONL line, and each line is either written to a shard or counted under the reason it was dropped.

## The whole pipeline on one page

The module docstring states the order, and `process_source()` implements exactly that:

```text
html.unescape -> mojibake repair -> NFC -> control/zero-width removal
-> whitespace collapse -> line dedup -> quality filter -> exact dedup
-> prefix dedup -> hash-based train/valid/test split -> JSONL shard
```

```mermaid
flowchart TD
    RAW["raw document<br/>article line, CSV row, docx or doc-tagged block"] --> NU["normalize_text()"]
    subgraph NT["normalize_text(s)"]
        HU["html.unescape()<br/>only when '&' and ';' are both present"] --> MF["maybe_fix_mojibake()"]
        MF --> NFC["unicodedata.normalize('NFC', s)"]
        NFC --> CW["cleanup_ws()<br/>CRLF, control chars, zero-width,<br/>whitespace runs, blank-line runs"]
    end
    NU --> DL["dedupe_lines()<br/>drop consecutive duplicates,<br/>cap repeats at 3"]
    DL --> QI{"quality_issue()"}
    QI -->|"short, decode_errors,<br/>no_letters, low_tamil, repetitive"| D1["dropped<br/>counted in stats"]
    QI -->|None| EX{"sha1(text) seen?"}
    EX -->|yes| D2["dropped as dup_exact"]
    EX -->|no| PR{"sha1(text[:200]) seen?"}
    PR -->|yes| D3["dropped as dup_prefix"]
    PR -->|no| SP["split = wiki hint<br/>or split_for(digest)"]
    SP --> SW["ShardWriter.write()"]
    SW --> SH["normalized/&lt;split&gt;/shard_XXXXX.jsonl"]
```

## Constants that control everything

All of these sit at the top of the file:

| Constant | Value in code | What it controls |
|---|---|---|
| `SRC_ROOT` | `Path(r"E:\TamilWorks\Tamil\dataset\Grounding Dataset")` | where all raw sources are read from |
| `OUT_ROOT` | `SRC_ROOT / "normalized"` | default output root (`--out` overrides) |
| `SHARD_BYTES` | `500 * 1024 * 1024` | rotate to a new shard once the current one reaches ~500 MB |
| `MIN_CHARS` | `100` | minimum document length |
| `MIN_TAMIL_RATIO` | `0.25` | minimum Tamil characters / letter characters |
| `TRAIN_PCT, VALID_PCT` | `9800, 9900` | split thresholds out of 10000 (98% / 1% / 1%) |
| `LOG_EVERY` | `100_000` | documents between progress logs on stderr |

## Regexes

| Constant | Pattern | What it matches |
|---|---|---|
| `TAMIL_RANGE` | `("\u0b80", "\u0bff")` | the Tamil Unicode block, as a pair of bounds - documentation only; the counting below uses `NON_TAMIL_RE` |
| `NON_TAMIL_RE` | `[^\u0b80-\u0bff]` | anything *not* in the Tamil block |
| `NON_LETTER_RE` | `[\W\d_]` with `re.UNICODE` | non-word characters, digits and underscore |
| `CTRL_RE` | `[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]` | C0/C1 control characters, keeping `\n` and `\t` |
| `ZW_RE` | `[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]` | soft hyphen, zero-width and bidi formatting characters, BOM |
| `WS_RE` | `[ \t\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+` | horizontal whitespace runs (not `\n`) |
| `NL3_RE` | `\n{3,}` | three or more newlines |
| `WIKI_DOC_RE` | `<doc[^>]*>(.*?)</doc>` with `re.S` | one wiki document inside its tags, across newlines |

Then, before any reading:

```python
# some news articles are far larger than the csv module's default 128 KB field cap
csv.field_size_limit(2**31 - 1)
```

This is a real fix, not decoration: the Python `csv` module refuses fields over 128 KB by default, and news articles routinely exceed that. Without this line, `iter_news_file` raises `csv.Error: field larger than field limit`.

## The helpers, one by one

### tamil_count - how much Tamil is in a string

```python
def tamil_count(s: str) -> int:
    return len(NON_TAMIL_RE.sub("", s))
```

It deletes every code point outside U+0B80-U+0BFF and counts what is left. That includes Tamil combining marks (vowel signs), not just base letters - which matters for the ratio check below.

### cleanup_ws - the whitespace and invisible-character pass

```python
def cleanup_ws(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = CTRL_RE.sub("", s)
    s = ZW_RE.sub("", s)
    s = WS_RE.sub(" ", s)
    s = NL3_RE.sub("\n\n", s)
    return "\n".join(line.strip() for line in s.split("\n")).strip()
```

| Line / construct | What it actually does | What fails if it fails |
|---|---|---|
| `replace("\r\n", "\n").replace("\r", "\n")` | one newline convention (CRLF and lone CR become LF) | lines would keep stray `\r`, breaking line dedup and JSONL readability |
| `CTRL_RE.sub("", s)` | deletes control characters but keeps `\n` and `\t` | NULs and terminal escapes leak into the training text |
| `ZW_RE.sub("", s)` | deletes zero-width joiners, bidi overrides, soft hyphens, BOM | invisible characters survive; identical-looking text hashes differently |
| `WS_RE.sub(" ", s)` | any run of spaces, tabs, NBSP, line/paragraph separators becomes one space | indentation and NBSP noise inflate length and split ratios |
| `NL3_RE.sub("\n\n", s)` | 3+ newlines become exactly one blank line | long blank runs waste tokens and distort line-based checks |
| per-line `.strip()` then whole-string `.strip()` | trims each line and the document | leading/trailing whitespace changes hashes and lengths |

### maybe_fix_mojibake - undo a wrong decoding

```python
MOJIBAKE_MARKERS = ("\u00e0\u00ae", "\u00e0\u00af", "\u00e2\u00ae", "\u00c3\u00a0")

def maybe_fix_mojibake(s: str) -> str:
    """Repair UTF-8 text that was decoded as latin-1/cp1252 (common in scrapes)."""
    if not any(m in s for m in MOJIBAKE_MARKERS):
        return s
    for enc in ("latin-1", "cp1252"):
        try:
            fixed = s.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if tamil_count(fixed) > tamil_count(s):
            s = fixed
    return s
```

It only tries anything when a marker is present - `MOJIBAKE_MARKERS` is `("\u00e0\u00ae", "\u00e0\u00af", "\u00e2\u00ae", "\u00c3\u00a0")`, i.e. the visible sequences `à®`, `à¯`, `â®`, `Ã` + U+00A0. For each of `latin-1` and `cp1252` it re-encodes and decodes as UTF-8; on failure it skips that encoding, and it keeps a candidate only if it contains *more* Tamil characters than the current string. The two attempts are cumulative - a successful `latin-1` repair becomes the input of the `cp1252` attempt.

### normalize_text - the four-step front of the pipeline

```python
def normalize_text(s: str) -> str:
    if "&" in s and ";" in s:
        s = html.unescape(s)
    s = maybe_fix_mojibake(s)
    s = unicodedata.normalize("NFC", s)
    return cleanup_ws(s)
```

`html.unescape` runs only when the string contains both `&` and `;`. That guard is cheap but incomplete: a malformed entity such as `&amp` (no semicolon) is left untouched, while a literal `&` followed much later by any `;` triggers unescaping of the whole string.

### dedupe_lines - line-level dedup with a twist

```python
def dedupe_lines(text: str, max_repeats: int = 3) -> str:
    """Drop consecutive duplicate lines and lines repeated more than max_repeats."""
    seen = {}
    out = []
    prev = None
    for ln in text.split("\n"):
        if ln == prev:
            continue
        seen[ln] = seen.get(ln, 0) + 1
        if ln and seen[ln] > max_repeats:
            prev = ln
            continue
        out.append(ln)
        prev = ln
    return "\n".join(out)
```

Two different rules run at once:

- **Consecutive duplicates** (`ln == prev`) are skipped *before* counting. A run of five identical lines collapses to **one**, not three.
- **Non-consecutive repeats** are counted in `seen`; the 4th and later occurrence of a non-empty line are dropped (`max_repeats=3`). Empty lines are exempt from this cap.

The counter is never decremented, so "more than 3 occurrences anywhere in the document" is the real rule for the second check.

### quality_issue - the filter

```python
def quality_issue(text: str):
    """Return a reason key if the document should be dropped, else None."""
    if len(text) < MIN_CHARS:
        return "short"
    if text.count("\ufffd") > 0.01 * len(text):
        return "decode_errors"
    letters = len(NON_LETTER_RE.sub("", text))
    if letters < 20:
        return "no_letters"
    if tamil_count(text) / letters < MIN_TAMIL_RATIO:
        return "low_tamil"
    lines = [ln for ln in text.split("\n") if len(ln) > 20]
    if len(lines) >= 4 and len(set(lines)) / len(lines) < 0.5:
        return "repetitive"
    return None
```

The checks run in order and the **first match wins** - a later condition is never evaluated once an earlier one returns. `\ufffd` is the Unicode replacement character, what a decoder leaves behind when it could not decode a byte.

### split_for - the hash-based split

```python
def split_for(digest: bytes) -> str:
    r = int.from_bytes(digest[:8], "big") % 10000
    if r < TRAIN_PCT:
        return "train"
    if r < VALID_PCT:
        return "valid"
    return "test"
```

`digest` is the SHA-1 of the whole normalized text (taken in `process_source`). The first 8 bytes read as a big-endian integer, modulo 10000, give `r`:

| `r` | Split | Share |
|---|---|---|
| `0 .. 9799` | `train` | 98% |
| `9800 .. 9899` | `valid` | 1% |
| `9900 .. 9999` | `test` | 1% |

Because `r` depends only on the document text, the split is stable across runs and machines - the same document always lands in the same split.

## The four source readers

| Source | Iterator | One document is | Split | `--limit-mb` applies? |
|---|---|---|---|---|
| `articles` | `iter_articles` | one line of `Tamil_Articles_Corpus.txt` | hash | yes, per file |
| `news` | `iter_news_file` | one CSV row: `(news_title + "\n\n" + news_article).strip()` | hash | yes, per CSV file |
| `docx` | `iter_docx` | one `.docx`: every `w:p` paragraph, joined by `\n` | hash | no |
| `wiki` | `iter_wiki` | one `<doc>...</doc>` block | the file's official split | no |

Paths, exactly as `main()` builds them:

| Source | Path expression | Resolves under `SRC_ROOT` to |
|---|---|---|
| articles | `SRC_ROOT / "Tamil_Articles_Corpus" / "Tamil_Articles_Corpus" / "Tamil_Articles_Corpus.txt"` | `...\Grounding Dataset\Tamil_Articles_Corpus\Tamil_Articles_Corpus\Tamil_Articles_Corpus.txt` |
| news | `SRC_ROOT / "Tamil_News_Corpus" / "Tamil_news_Dataset" / "*.csv"` | `...\Grounding Dataset\Tamil_News_Corpus\Tamil_news_Dataset\*.csv` |
| docx | `SRC_ROOT / "Tamil-Inscriptions-Corpus" / "*.docx"` | `...\Grounding Dataset\Tamil-Inscriptions-Corpus\*.docx` |
| wiki | `SRC_ROOT / "tamil-language-Corpus" / "tamil-language-Corpus"` then `{train,valid,test}/*.txt` | `...\Grounding Dataset\tamil-language-Corpus\tamil-language-Corpus\{train,valid,test}\*.txt` |

Note that the docstring abbreviates the news path as `Tamil_news_Dataset/*.csv` while the code actually globs under `Tamil_News_Corpus\Tamil_news_Dataset\` - the code is the truth.

### iter_news_file - the only reader with columns

```python
with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
    reader = csv.reader(f)
    header = next(reader, None)
    if not header:
        return
    idx = {name.strip(): i for i, name in enumerate(header)}
    ti = idx.get("news_title")
    ai = idx.get("news_article")
```

`utf-8-sig` strips a leading BOM; `errors="replace"` turns undecodable bytes into `\ufffd` (which the quality filter later counts). Column positions come from the header by name, whitespace-stripped. If either column is missing, that field becomes `""`; rows shorter than the header are handled by the `ti < len(row)` guards.

### iter_docx - one document per Word file

```python
with zipfile.ZipFile(path) as z:
    try:
        xml = z.read("word/document.xml")
    except KeyError:
        return
root = ET.fromstring(xml)
paras = []
for p in root.iter(W_NS + "p"):
    parts = [t.text for t in p.iter(W_NS + "t") if t.text]
    paras.append("".join(parts))
yield "\n".join(paras)
```

A `.docx` is a zip archive; the text lives in `word/document.xml`. If that member is missing the generator simply yields nothing - the file is skipped without an error. Every paragraph `w:p` contributes its text runs `w:t`, joined by newlines.

### iter_wiki - the split-carrying reader

```python
for split in ("train", "valid", "test"):
    for p in sorted(glob.glob(str(folder / split / "*.txt"))):
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        for m in WIKI_DOC_RE.finditer(content):
            yield split, m.group(1)
```

It yields `(split, text)` pairs, so `process_source(..., forced_split="from_iter")` can keep Wikipedia's official split instead of hashing.

## ShardWriter - how output files rotate

```python
def write(self, split: str, line: str):
    st = self.state.get(split)
    data = line.encode("utf-8")
    if st is None or st["bytes"] >= self.target:
        if st is not None:
            st["fh"].close()
        d = self.out_root / split
        d.mkdir(parents=True, exist_ok=True)
        existing = len(list(d.glob("shard_*.jsonl")))
        path = d / f"shard_{existing:05d}.jsonl"
        fh = open(path, "w", encoding="utf-8", newline="\n")
        st = {"fh": fh, "idx": existing, "bytes": 0, "path": str(path)}
        self.state[split] = st
        self.files.append(str(path))
    st["fh"].write(line)
    st["bytes"] += len(data)
```

| Line / construct | What it actually does | What fails if it fails |
|---|---|---|
| `st is None or st["bytes"] >= self.target` | rotate *before* writing when the current shard has reached 500 MB | a shard can overshoot 500 MB by one line, since rotation is only checked before a write |
| `existing = len(list(d.glob("shard_*.jsonl")))` | next index = number of shard files already in the split directory | numbering assumes files are contiguous from `00000`; a gap makes the next index collide with an existing file |
| `open(path, "w", ...)` | creates a **new** file, truncating if it exists | a collision silently destroys the existing shard |
| `st["bytes"] += len(data)` | counts UTF-8 bytes actually written | rotation decisions are byte-based, matching `SHARD_BYTES` |

Each split (`train`, `valid`, `test`) has its own independent state and its own shard numbering. `close()` closes every open handle.

## process_source - one document's decision path

```python
for item in docs:
    stats["docs_in"] += 1
    if forced_split == "from_iter":
        split_hint, raw = item
    else:
        split_hint, raw = forced_split, item

    text = dedupe_lines(normalize_text(raw))
    reason = quality_issue(text)
    if reason:
        stats[reason] += 1
    else:
        digest = hashlib.sha1(text.encode("utf-8")).digest()
        if digest in exact:
            stats["dup_exact"] += 1
        else:
            exact.add(digest)
            pdigest = hashlib.sha1(text[:200].encode("utf-8")).digest()
            if pdigest in prefix:
                stats["dup_prefix"] += 1
            else:
                prefix.add(pdigest)
                split = split_hint if split_hint else split_for(digest)
                writer.write(split, json.dumps({"text": text}, ensure_ascii=False) + "\n")
```

(abridged: the stats increments and the progress log are trimmed)

Order matters here: quality filtering happens **before** dedup, so a dropped document never enters the dedup sets. The prefix check only runs after the exact check passes, and the exact digest is added to its set even when the prefix check then rejects the document.

`stats` starts as:

```python
stats = {
    "docs_in": 0, "docs_kept": 0, "chars_kept": 0,
    "short": 0, "decode_errors": 0, "no_letters": 0, "low_tamil": 0,
    "repetitive": 0, "dup_exact": 0, "dup_prefix": 0,
}
```

and `seconds` is added at the end. Both dedup sets (`exact`, `prefix`) are local to one `process_source` call - they are **not** shared across sources.

## The exact filter thresholds

| Reason key | Check order | Condition in code | Threshold |
|---|---|---|---|
| `short` | 1 | `len(text) < MIN_CHARS` | under 100 characters |
| `decode_errors` | 2 | `text.count("\ufffd") > 0.01 * len(text)` | more than 1% replacement characters |
| `no_letters` | 3 | `letters < 20` where `letters = len(NON_LETTER_RE.sub("", text))` | fewer than 20 word characters |
| `low_tamil` | 4 | `tamil_count(text) / letters < MIN_TAMIL_RATIO` | Tamil share under 0.25 |
| `repetitive` | 5 | at least 4 lines longer than 20 chars and unique/lines `< 0.5` | under half of those lines distinct |

One honest quirk: `tamil_count` includes combining vowel signs while `NON_LETTER_RE` strips them from `letters`, so the `low_tamil` ratio can legitimately exceed 1.0 (for example 93 Tamil code points over 55 word characters = 1.69). The check is a minimum, so this only makes it more permissive, never stricter.

## Both dedup checks

| Check | Key | Stat key | Scope |
|---|---|---|---|
| exact | `sha1(text)` over the whole document | `dup_exact` | one `process_source` call |
| prefix | `sha1(text[:200])` over the first 200 characters | `dup_prefix` | one `process_source` call |

The prefix check is a cheap near-duplicate guard: two documents with the same opening 200 characters but different endings are treated as duplicates. It is not a similarity metric - one changed character inside the first 200 defeats it completely.

Because the sets reset per call, `news` gets a fresh set for **every CSV file** (the loop calls `process_source` once per file), while `articles`, `docx` and `wiki` each get one set for the whole source. Cross-file duplicates in the news corpus survive.

## The CLI

```python
ap.add_argument("--sources", nargs="+",
                default=["articles", "news", "docx", "wiki"],
                choices=["articles", "news", "docx", "wiki"])
ap.add_argument("--out", default=str(OUT_ROOT))
ap.add_argument("--limit-mb", type=int, default=None,
                help="only read this many MB from large text/csv sources (testing)")
```

| Option | Default | What it does |
|---|---|---|
| `--sources` | all four | selects which sources run; any subset of `articles news docx wiki` |
| `--out` | `OUT_ROOT` (`E:\...\normalized`) | output root for shards and `manifest.json` |
| `--limit-mb` | `None` | `limit_bytes = args.limit_mb * 1024 * 1024 if args.limit_mb else None`; passed only to `iter_articles` and `iter_news_file` (per CSV file), never to docx or wiki |

`--limit-mb 0` behaves like no limit because `0` is falsy.

## The manifest

`manifest.json` is written with `indent=2` and `ensure_ascii=False`:

| Field | Contents |
|---|---|
| `sources.articles` | stats dict for the article file |
| `sources.news` | stats dict aggregated over all CSV files (numeric fields summed) |
| `sources.docx` | stats dict plus `"files": len(files)` |
| `sources.wiki` | stats dict for the wiki source |
| `config.min_chars` | `100` |
| `config.min_tamil_ratio` | `0.25` |
| `config.shard_bytes` | `524288000` |
| `config.limit_mb` | the CLI value or `null` |
| `config.split` | `"hash-based 98/1/1 (wiki keeps its official split)"` |
| `outputs.train` / `outputs.valid` / `outputs.test` | `{"shards": N, "bytes": N}` counted from every `shard_*.jsonl` in the split directory |

Each stats dict has these keys: `docs_in`, `docs_kept`, `chars_kept`, `short`, `decode_errors`, `no_letters`, `low_tamil`, `repetitive`, `dup_exact`, `dup_prefix`, `seconds` - plus `files` for docx, while `news` is the sum over its CSV files. A split with no documents still appears in `outputs` with zeros: the directory may not exist, and the code guards with `if d.exists()`.

## Worked example: one document end to end

The raw input below is **fake but format-accurate** - I assembled it to exercise each step; it is not a corpus record. It is one article line (the `articles` source), 286 characters:

```text
&nbsp;தமிழ் உரை\x01\u200b\r\n
தமிழ் வரி மீண்டும் மீண்டும் வரும் வரி\r\n   (this line five times)
இது இரண்டாவது வரி, முன்பு வராதது.\r\n\r\n\r\n
மூன்றாவது வரி இங்கே முடிகிறது.␣␣␣
```

(`\x01` is a control character, `\u200b` a zero-width space, `␣` a trailing space. The five repeated lines are identical; the parenthetical annotation in the block is not part of the input.)

| Step | What the code does | Result for this document |
|---|---|---|
| `html.unescape` | `&` and `;` are present, so `&nbsp;` becomes U+00A0 | NBSP at the start |
| `maybe_fix_mojibake` | no mojibake marker present | unchanged |
| NFC | canonical composition | no visible change |
| `cleanup_ws` | CRLF → LF; `\x01` and `\u200b` deleted; NBSP and space runs → one space; `\r\n\r\n\r\n` → one blank line; every line stripped | 265 chars, 9 lines |
| `dedupe_lines` | the five consecutive identical lines collapse to **one** (38 chars each, 152 removed); the single blank line stays | 113 chars, 5 lines |
| `quality_issue` - `short` | `113 < 100` is false | pass |
| `quality_issue` - `decode_errors` | zero `\ufffd` | pass |
| `quality_issue` - `no_letters` | 55 word characters, `55 < 20` false | pass |
| `quality_issue` - `low_tamil` | 93 Tamil chars / 55 = 1.69, not below 0.25 | pass |
| `quality_issue` - `repetitive` | only 3 lines longer than 20 chars, so `len(lines) >= 4` is false | pass |
| exact dedup | `sha1(text)` not seen before | pass, digest stored |
| prefix dedup | `sha1(text[:200])` not seen before | pass, digest stored |
| `split_for` | `int.from_bytes(digest[:8], "big") % 10000 == 4949` | `4949 < 9800` → `train` |
| `ShardWriter.write` | first write for `train` in an empty output root | creates `normalized/train/shard_00000.jsonl` |

The written line is:

```json
{"text": "தமிழ் உரை\nதமிழ் வரி மீண்டும் மீண்டும் வரும் வரி\nஇது இரண்டாவது வரி, முன்பு வராதது.\n\nமூன்றாவது வரி இங்கே முடிகிறது."}
```

Change the example and the outcome changes: drop it below 100 characters and it is counted as `short`; make every long line identical and it becomes `repetitive`; submit the same text twice in one source and the second copy is `dup_exact`.

## What can go wrong

- **CSV field cap.** The `csv` module's default field limit is 128 KB; the script raises it to `2**31 - 1`. Any other script reading the same CSVs without that line will fail on the largest articles.
- **Shard numbering assumes contiguous files.** `existing = len(...)` is used as the next index and the file is opened with `"w"`. If a split directory contains `shard_00000.jsonl` and `shard_00002.jsonl` (a gap), the next shard is `shard_00002.jsonl` and the existing file is truncated. Never delete shards by hand without renumbering.
- **Re-running does not clean up.** Old shards stay in place; the new run starts at index = number of existing shards and appends new files next to them. `manifest.outputs` then counts *all* shards, old and new, so its totals describe the directory, not the last run.
- **Dedup is per source, and per CSV file for news.** Duplicate documents across different sources, or across different news CSVs, are kept.
- **`html.unescape` is guarded, not exact.** It runs on any string containing `&` and `;` and leaves entities without a semicolon alone.
- **`--limit-mb` is partial.** It limits articles and news only, and for news it resets per CSV file, so it is not a global cap.
- **DOCX files can vanish silently.** A `.docx` without `word/document.xml` yields no document and raises nothing.
- **Shards can exceed 500 MB by one line.** Rotation is checked before a write, never mid-line.
- **Hard-coded `E:` paths.** `SRC_ROOT` and `OUT_ROOT` point at the author's machine; only the output root has a CLI override (`--out`).

## Where to next

- [Vocabulary](../00-start-here/vocabulary.md) - every term used here, defined once.
- [Quickstart](../00-start-here/quickstart.md) - the commands that run this script.
- [System map](../01-architecture/system-map.md) - where `normalize.py` sits in the whole repo.
- [Verify](verify.md) - how to check the shards this script writes.
- [Merge PDF](merge-pdf.md) - how the PDF corpus is appended to this output.
- [Handbook index](../index.md) - the full reading order.
