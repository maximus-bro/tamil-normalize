---
title: Verify
description: What verify.py actually proves about a normalized output directory - JSON parse, exactly one "text" key, non-empty text - its default test_out path, and everything it silently does not check.
---

# Verify (verify.py)

> **In one line:** `verify.py` walks one level of subdirectories under a root, parses every `.jsonl` line, and reports how many records are malformed - a quick smoke test of the file format, not a validation of the corpus.

If any word below is new, look it up in the [vocabulary](../00-start-here/vocabulary.md) first.

## Why this page exists

After `normalize.py` writes hundreds of megabytes of JSONL, you want a cheap answer to one question: *is every line even a readable record?* `verify.py` is that answer - 31 lines, no dependencies beyond the standard library, runnable against any output root. It is deliberately small, so this page is equally precise about what it checks and what it does not: treating it as a full corpus validator is the mistake this page exists to prevent.

## What it reads

```python
root = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\akalv\tamil-normalize\test_out"
files = sorted(glob.glob(root + r"\*\*.jsonl"))
```

| Detail | Exact behavior |
|---|---|
| Root | first command-line argument, else the hard-coded default `C:\Users\akalv\tamil-normalize\test_out` |
| File pattern | `root\*\*.jsonl` - exactly **one** directory level below the root, Windows backslash separator |
| Order | `sorted()`, so directories come alphabetically: `test` before `train` before `valid` |
| Missing root | `glob` returns nothing - no error, empty list |

That pattern matches the real layout `normalized\{train,valid,test}\shard_XXXXX.jsonl`, but the default root is `test_out`, a scratch directory in the repo - **not** the real corpus on `E:`.

## Exactly what it checks

```python
for f in files:
    with open(f, encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if set(rec) != {"text"} or not rec["text"]:
                bad += 1
            n += 1
```

| # | Check | Code | Counted as |
|---|---|---|---|
| 1 | The line is valid JSON | `json.loads(line)` | `bad += 1`, line skipped entirely |
| 2 | The object has exactly one key, `text` | `set(rec) != {"text"}` | `bad += 1` |
| 3 | `text` is non-empty (truthy) | `not rec["text"]` | `bad += 1` |
| - | Parsed lines | `n += 1` | `records` in the report |

Three consequences worth remembering:

- **`records` is not the number of valid records.** `n` counts every line that parsed as JSON, including lines that then failed checks 2 or 3. `bad` mixes two kinds of failure: parse failures (which never incremented `n`) and shape failures (which did). So `records - bad` is only a *lower bound* on the valid records - the exact count is `n` minus shape failures, and the script does not print those separately.
- **`bad` can exceed `records`.** Every malformed line is skipped before `n += 1`, so a file of 5 broken lines reports `records: 0  bad: 5`.
- **Check 3 tests truthiness, not type.** `{"text": 5}` passes; `{"text": ""}` fails.

The file is opened with `encoding="utf-8"` and no `errors=` argument, so a byte that is not valid UTF-8 raises `UnicodeDecodeError` and stops the run - it is not counted as `bad`.

## What it prints

```python
print("shards:", [f.replace(root + "\\", "") for f in files])
...
print(f"records: {n:,}  bad: {bad}")
if files:
    with open(files[0], encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= 1:
                break
            t = json.loads(line)["text"]
            print(f"---- sample doc ({len(t)} chars):")
            print(t[:300].replace("\n", " / "))
```

- `shards:` lists every matched file with the root prefix removed.
- `records:` uses a thousands separator (`{n:,}`) and two spaces before `bad:`.
- The sample is the **first line of the first file** - and because of sorting that is usually a `test/` shard, not `train/`. It prints the length in characters and at most 300 characters, with newlines shown as ` / `.

## Worked example

A single file, `test_out\test\shard_00000.jsonl`, containing four lines:

```text
{"text": "தமிழ் ஒரு மொழி"}
not json
{"text": ""}
{"text": "இரண்டாவது ஆவணம்", "id": 3}
```

| Line | Parse | Shape | `n` after | `bad` after |
|---|---|---|---|---|
| 1 | ok | exactly `text`, non-empty | 1 | 0 |
| 2 | `JSONDecodeError` | skipped | 1 | 1 |
| 3 | ok | `text` empty | 2 | 2 |
| 4 | ok | keys are `text` and `id` | 3 | 3 |

Printed:

```text
shards: ['test\\shard_00000.jsonl']
records: 3  bad: 3
---- sample doc (14 chars):
தமிழ் ஒரு மொழி
```

Read it as: three lines parsed, three problems found - only line 1 is a fully valid record (`records - bad` happens to be 0 here, but it is a lower bound, not the valid count).

## What it does not check

- The `manifest.json` - existence, counts, or consistency with the shards.
- Shard naming, numbering, rotation or size.
- Duplicates (exact or prefix).
- The quality filters from `normalize.py` - Tamil ratio, replacement characters, repetition.
- Split proportions between `train`, `valid` and `test`.
- Empty shard files, or JSONL files elsewhere than one level below the root.
- That `text` is a string.
- Whether any file was found at all.

## What can go wrong

- **The default path checks nothing real.** With no argument, `root` is `C:\Users\akalv\tamil-normalize\test_out`; if it does not exist you get `shards: []` and `records: 0  bad: 0` - which looks like a clean bill of health but verified zero files. Always pass the real root: `python verify.py "E:\TamilWorks\Tamil\dataset\Grounding Dataset\normalized"`.
- **The sample can crash after the report.** `json.loads(line)["text"]` assumes the first line is valid JSON, is a dict and has `text`. A malformed first line raises `JSONDecodeError`, a missing key raises `KeyError`, and a JSON array containing the string `"text"` raises `TypeError` - after the `records` line has printed, so you see a report and then a traceback.
- **The shape check can crash on non-dict JSON.** `set(rec)` works on lists and strings; a record like `["text"]` passes the set comparison and then `rec["text"]` raises `TypeError`.
- **The sample is from the alphabetically first split.** `sorted()` puts `test/` first, so the "sample doc" is usually test data, not training data.
- **Windows separators are hard-coded.** `root + r"\*\*.jsonl"` is a Windows glob; on a POSIX path it matches nothing.
- **It is one level deep.** Files directly in the root or two directories down are invisible to it.
- **Bad UTF-8 stops the run** instead of being counted as `bad`.

## Where to next

- [Vocabulary](../00-start-here/vocabulary.md) - JSONL, shard, manifest and the rest, defined once.
- [Quickstart](../00-start-here/quickstart.md) - how to get an output directory to check.
- [System map](../01-architecture/system-map.md) - where the integrity check sits in the pipeline table.
- [Normalize](normalize.md) - what wrote the shards in the first place.
- [Merge PDF](merge-pdf.md) - the step that appends to an already-verified dataset.
- [Handbook index](../index.md) - the full reading order.
