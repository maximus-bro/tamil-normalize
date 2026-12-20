---
title: Merge PDF
description: How merge_pdf.py appends normalized_pdf shards into the main normalized dataset without touching existing shards - ShardWriter numbering, the manifest update, and the real failure modes (double merge, mid-copy crash, shard gaps).
---

# Merge PDF (merge_pdf.py)

> **In one line:** `merge_pdf.py` copies every record from `normalized_pdf/{train,valid,test}` into new shards of `normalized/{train,valid,test}`, then folds the PDF source stats into `normalized/manifest.json` and recounts the outputs.

If any word below is new, look it up in the [vocabulary](../00-start-here/vocabulary.md) first.

## Why this page exists

The PDF branch writes its own normalized corpus (`normalized_pdf/`) instead of writing straight into `normalized/`, so OCR-derived text can be inspected separately before it touches the main training set. `merge_pdf.py` is the one controlled step that closes that gap. It is 48 lines and it is *append-only*: it never edits or deletes an existing shard. This page shows exactly how that guarantee is implemented - and where it is weaker than it looks (running it twice duplicates data; a crash mid-copy leaves a partial shard).

## The two directories

```python
MAIN = Path(r"E:\TamilWorks\Tamil\dataset\Grounding Dataset\normalized")
PDF = Path(r"E:\TamilWorks\Tamil\dataset\Grounding Dataset\normalized_pdf")
```

| Constant | Path | Role |
|---|---|---|
| `MAIN` | `E:\TamilWorks\Tamil\dataset\Grounding Dataset\normalized` | **read** `manifest.json`; **write** new shards and an updated `manifest.json` |
| `PDF` | `E:\TamilWorks\Tamil\dataset\Grounding Dataset\normalized_pdf` | **read** `{train,valid,test}\shard_*.jsonl` and `manifest.json` |

Both are on `E:`; the script itself is on `C:`. It imports the writer from its sibling module:

```python
sys.path.insert(0, str(Path(__file__).parent))
import normalize as N  # noqa: E402
```

so `N.ShardWriter` is literally the class documented in [Normalize](normalize.md), with its default 500 MB rotation target.

## What it does, end to end

```mermaid
flowchart LR
    subgraph PDFS["normalized_pdf (E:)"]
        PT["train/shard_*.jsonl"]
        PV["valid/shard_*.jsonl"]
        PTE["test/shard_*.jsonl"]
        PM["manifest.json<br/>sources.pdf"]
    end
    subgraph MERGE["merge_pdf.py"]
        RD["read each line<br/>json.loads(line)<br/>keep only rec['text']"]
        SW["N.ShardWriter(MAIN)<br/>one new shard per split<br/>rotate at 500 MB"]
        MU["update manifest<br/>copy sources.pdf + note<br/>recompute outputs"]
    end
    subgraph MAINS["normalized (E:)"]
        MT["train/ - existing shards untouched<br/>+ new shard(s)"]
        MV["valid/ - same"]
        MTE["test/ - same"]
        MM["manifest.json (rewritten)"]
    end
    PT --> RD
    PV --> RD
    PTE --> RD
    RD --> SW
    SW --> MT
    SW --> MV
    SW --> MTE
    PM --> MU
    MM --> MU
    MU --> MM
```

The copy loop, in full:

```python
def main():
    writer = N.ShardWriter(MAIN)
    added = {"train": 0, "valid": 0, "test": 0}
    for split in ("train", "valid", "test"):
        for f in sorted((PDF / split).glob("shard_*.jsonl")):
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    rec = json.loads(line)
                    writer.write(split, json.dumps({"text": rec["text"]},
                                                   ensure_ascii=False) + "\n")
                    added[split] += 1
    writer.close()
```

| Line / construct | What it actually does | What fails if it fails |
|---|---|---|
| `N.ShardWriter(MAIN)` | writer with the default 500 MB target, writing under the main corpus | a wrong `MAIN` writes new shards into the wrong dataset |
| `for split in ("train", "valid", "test")` | fixed order, independent state per split | a split absent from `normalized_pdf` is silently skipped (glob finds nothing) |
| `sorted((PDF / split).glob("shard_*.jsonl"))` | reads PDF shards in lexicographic, zero-padded filename order | only `shard_*.jsonl` matches - a differently named JSONL file is silently ignored |
| `json.loads(line)` | every line must be valid JSON | one malformed line aborts the whole merge mid-way |
| `{"text": rec["text"]}` | rebuilds the record, dropping every other key | extra keys in the PDF corpus are discarded; a line without `text` raises `KeyError` |
| `ensure_ascii=False` | Tamil is written as Tamil, not `\uXXXX` escapes | with the default, output would be ASCII-escaped but still valid JSON |
| `writer.write(split, ...)` | same split as the source shard, into `MAIN` | PDF/test records always stay in test |
| `added[split] += 1` | counts records copied, not bytes | the printed `added` does not tell you how much disk was used |

## How ShardWriter numbers the new shards

`ShardWriter` starts with empty state for every split. The first `write()` for a split executes the rotation branch (because `st is None`):

```python
existing = len(list(d.glob("shard_*.jsonl")))
path = d / f"shard_{existing:05d}.jsonl"
fh = open(path, "w", encoding="utf-8", newline="\n")
```

So for each split:

1. Count the `shard_*.jsonl` files already in `MAIN/<split>`.
2. Open `shard_{count:05d}.jsonl` - **a brand-new file**, even if the last existing shard is nearly empty. `merge_pdf.py` never appends to an existing shard.
3. Keep writing into it until its byte count reaches `SHARD_BYTES` (500 MB), then repeat from step 1 for the next shard.

Worked numbering: if `normalized\train\` holds `shard_00000.jsonl` … `shard_00004.jsonl`, the merge writes `shard_00005.jsonl`. If the PDF train portion exceeds 500 MB, the next one is `shard_00006.jsonl`.

Because the count is taken from the directory, the numbering assumes files are contiguous from `00000`. With a gap - say `shard_00000.jsonl` and `shard_00002.jsonl` - the count is 2 and `open(..., "w")` **truncates the existing `shard_00002.jsonl`**. That is the one way this script can destroy existing data.

## The manifest update

After the writer is closed:

```python
manifest_path = MAIN / "manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
pdf_manifest = json.loads((PDF / "manifest.json").read_text(encoding="utf-8"))
manifest["sources"]["pdf"] = pdf_manifest["sources"]["pdf"]
manifest["sources"]["pdf"]["note"] = (
    "text-layer extraction + Tesseract OCR; merged from normalized_pdf/")
manifest["outputs"] = {}
for split in ("train", "valid", "test"):
    files = sorted((MAIN / split).glob("shard_*.jsonl"))
    manifest["outputs"][split] = {
        "shards": len(files),
        "bytes": sum(f.stat().st_size for f in files),
    }
manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                         encoding="utf-8")
```

| Step | Effect |
|---|---|
| copy `sources.pdf` | the PDF stats (from `pdf_normalize.py`) are taken verbatim from the PDF manifest |
| add `note` | records that the text is text-layer extraction + Tesseract OCR, merged from `normalized_pdf/` |
| reset `outputs` | recomputed from the directory, so it includes old **and** new shards |
| rewrite manifest | `indent=2`, `ensure_ascii=False` |

Only the `pdf` source entry is copied; all other source stats stay as they were. `outputs` is the count of everything on disk, not of what this merge added - the merge's own contribution is only the printed `added` dict.

## Worked example

Suppose:

- `normalized\train\` contains five shards, `shard_00000.jsonl` … `shard_00004.jsonl`.
- `normalized_pdf\train\shard_00000.jsonl` holds 3 records and `normalized_pdf\train\shard_00001.jsonl` holds 2.
- `normalized_pdf\valid\` and `normalized_pdf\test\` are empty.
- `normalized_pdf\manifest.json` has `sources.pdf = {"docs_in": 5, "docs_kept": 5, ...}`.

What happens:

| Step | Result |
|---|---|
| first train record | `existing = 5` → opens `normalized\train\shard_00005.jsonl` |
| remaining 4 records | written to the same shard (well under 500 MB) |
| valid, test | no PDF shards → no new files; `added` stays 0 |
| `added` printed | `{'train': 5, 'valid': 0, 'test': 0}` |
| manifest | `sources.pdf` copied with the note; `outputs.train.shards` is now 6 |

Each record is also rewritten, not copied verbatim. A PDF line like:

```json
{"text": "பக்க உரை", "page": 3}
```

becomes:

```json
{"text": "பக்க உரை"}
```

- `json.loads` produces the dict, `rec["text"]` extracts the text, and the new `json.dumps({"text": ...})` drops `page`.

The five old train shards are byte-for-byte untouched.

## What can go wrong

- **Running it twice duplicates every PDF document.** There is no dedup against the main corpus, no marker of what was merged, and no checkpoint. A second run copies the same records into yet another new shard.
- **A crash mid-copy leaves a partial shard.** One malformed line in `normalized_pdf` raises `json.loads`; `writer.close()` is never reached and the manifest is never updated. The partially written shard stays on disk, and the next run starts again from the first PDF shard - duplicating whatever was already copied into it.
- **Manifest failures happen after the copy.** If `MAIN\manifest.json` is missing, or `normalized_pdf\manifest.json` lacks `sources.pdf`, the new shards are already written when the exception fires. The dataset is now larger than the manifest says. Fix the manifest and re-run only if you accept the duplication, or update it by hand.
- **Shard numbering assumes contiguous files.** A gap makes `open(..., "w")` truncate an existing shard (see above).
- **No quality re-check.** The merge trusts `normalized_pdf`; it does not re-run the filters or dedup from `normalize.py`.
- **Empty or missing PDF splits are silent.** `(PDF / split).glob(...)` on a missing directory yields nothing - `added` reports 0 with no warning.
- **Hard-coded `E:` paths.** Both `MAIN` and `PDF` are constants; there is no CLI override.

## Where to next

- [Vocabulary](../00-start-here/vocabulary.md) - shard, manifest, JSONL and the rest, defined once.
- [Quickstart](../00-start-here/quickstart.md) - where the two corpora live on disk.
- [System map](../01-architecture/system-map.md) - the PDF branch from extraction to this merge.
- [Normalize](normalize.md) - the pipeline that wrote the main corpus and the `ShardWriter` reused here.
- [Verify](verify.md) - the smoke test to run on the output directory afterwards.
- [Handbook index](../index.md) - the full reading order.
