#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Normalize the Tamil grounding dataset into Gemma-ready JSONL shards.

Sources
-------
  articles : Tamil_Articles_Corpus.txt   (one article per line, UTF-8)
  news     : Tamil_news_Dataset/*.csv    (news_title + news_article columns)
  docx     : Tamil-Inscriptions-Corpus/*.docx (one document per file)
  wiki     : tamil-language-Corpus/{train,valid,test}/*.txt (<doc> tagged)

Per-document pipeline
---------------------
  html.unescape -> mojibake repair -> NFC -> control/zero-width removal
  -> whitespace collapse -> line dedup -> quality filter -> exact dedup
  -> prefix dedup -> hash-based train/valid/test split -> JSONL shard

Output
------
  normalized/{train,valid,test}/shard_XXXXX.jsonl   ({"text": ...} per line)
  normalized/manifest.json                          (counts + config)

Usage
-----
  python normalize.py                       # full run, all sources
  python normalize.py --sources news wiki    # subset
  python normalize.py --limit-mb 50          # quick test on large files
"""

import argparse
import csv
import glob
import hashlib
import html
import json
import os
import re
import sys
import time
import unicodedata
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

SRC_ROOT = Path(r"E:\TamilWorks\Tamil\dataset\Grounding Dataset")
OUT_ROOT = SRC_ROOT / "normalized"

SHARD_BYTES = 500 * 1024 * 1024      # rotate output shard at ~500 MB
MIN_CHARS = 100                     # minimum document length
MIN_TAMIL_RATIO = 0.25               # tamil chars / letter chars
TRAIN_PCT, VALID_PCT = 9800, 9900    # permille thresholds out of 10000
LOG_EVERY = 100_000                 # docs between progress logs

# --------------------------------------------------------------------------
# Regexes / helpers
# --------------------------------------------------------------------------

TAMIL_RANGE = ("\u0b80", "\u0bff")
NON_TAMIL_RE = re.compile("[^\u0b80-\u0bff]")
NON_LETTER_RE = re.compile(r"[\W\d_]", re.UNICODE)
CTRL_RE = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
ZW_RE = re.compile("[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")
WS_RE = re.compile("[ \t\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+")
NL3_RE = re.compile("\n{3,}")
WIKI_DOC_RE = re.compile(r"<doc[^>]*>(.*?)</doc>", re.S)
W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

# some news articles are far larger than the csv module's default 128 KB field cap
csv.field_size_limit(2**31 - 1)

MOJIBAKE_MARKERS = ("\u00e0\u00ae", "\u00e0\u00af", "\u00e2\u00ae", "\u00c3\u00a0")


def tamil_count(s: str) -> int:
    return len(NON_TAMIL_RE.sub("", s))


def cleanup_ws(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = CTRL_RE.sub("", s)
    s = ZW_RE.sub("", s)
    s = WS_RE.sub(" ", s)
    s = NL3_RE.sub("\n\n", s)
    return "\n".join(line.strip() for line in s.split("\n")).strip()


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


def normalize_text(s: str) -> str:
    if "&" in s and ";" in s:
        s = html.unescape(s)
    s = maybe_fix_mojibake(s)
    s = unicodedata.normalize("NFC", s)
    return cleanup_ws(s)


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


def split_for(digest: bytes) -> str:
    r = int.from_bytes(digest[:8], "big") % 10000
    if r < TRAIN_PCT:
        return "train"
    if r < VALID_PCT:
        return "valid"
    return "test"


# --------------------------------------------------------------------------
# Source iterators
# --------------------------------------------------------------------------

def iter_articles(path: Path, limit_bytes=None):
    consumed = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            yield line
            consumed += len(line.encode("utf-8"))
            if limit_bytes and consumed >= limit_bytes:
                return


def iter_news_file(path: Path, limit_bytes=None):
    consumed = 0
    with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return
        idx = {name.strip(): i for i, name in enumerate(header)}
        ti = idx.get("news_title")
        ai = idx.get("news_article")
        for row in reader:
            if not row:
                continue
            title = row[ti] if ti is not None and ti < len(row) else ""
            body = row[ai] if ai is not None and ai < len(row) else ""
            doc = (title + "\n\n" + body).strip()
            yield doc
            consumed += len(doc.encode("utf-8"))
            if limit_bytes and consumed >= limit_bytes:
                return


def iter_docx(path: Path):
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


def iter_wiki(folder: Path):
    """Yield (forced_split, text) from the pre-split wiki corpus."""
    for split in ("train", "valid", "test"):
        for p in sorted(glob.glob(str(folder / split / "*.txt"))):
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            for m in WIKI_DOC_RE.finditer(content):
                yield split, m.group(1)


# --------------------------------------------------------------------------
# Sharded JSONL writer
# --------------------------------------------------------------------------

class ShardWriter:
    def __init__(self, out_root: Path, target_bytes: int = SHARD_BYTES):
        self.out_root = out_root
        self.target = target_bytes
        self.state = {}  # split -> dict(fh, idx, bytes)
        self.files = []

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

    def close(self):
        for st in self.state.values():
            st["fh"].close()
        self.state.clear()


# --------------------------------------------------------------------------
# Source processing
# --------------------------------------------------------------------------

def process_source(name, docs, writer: ShardWriter, forced_split=None):
    """docs: iterable of text (or (split, text) when forced_split is 'from_iter')."""
    stats = {
        "docs_in": 0, "docs_kept": 0, "chars_kept": 0,
        "short": 0, "decode_errors": 0, "no_letters": 0, "low_tamil": 0,
        "repetitive": 0, "dup_exact": 0, "dup_prefix": 0,
    }
    exact, prefix = set(), set()
    t0 = time.time()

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
                    stats["docs_kept"] += 1
                    stats["chars_kept"] += len(text)

        if stats["docs_in"] % LOG_EVERY == 0:
            el = max(time.time() - t0, 1e-9)
            print(f"  [{name}] {stats['docs_in']:,} docs  "
                  f"kept={stats['docs_kept']:,}  "
                  f"{stats['docs_in']/el:,.0f} docs/s", file=sys.stderr, flush=True)

    stats["seconds"] = round(time.time() - t0, 1)
    print(f"[{name}] done: {stats}", file=sys.stderr, flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+",
                    default=["articles", "news", "docx", "wiki"],
                    choices=["articles", "news", "docx", "wiki"])
    ap.add_argument("--out", default=str(OUT_ROOT))
    ap.add_argument("--limit-mb", type=int, default=None,
                    help="only read this many MB from large text/csv sources (testing)")
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    limit_bytes = args.limit_mb * 1024 * 1024 if args.limit_mb else None
    writer = ShardWriter(out_root)
    manifest = {"sources": {}, "config": {
        "min_chars": MIN_CHARS, "min_tamil_ratio": MIN_TAMIL_RATIO,
        "shard_bytes": SHARD_BYTES, "limit_mb": args.limit_mb,
        "split": "hash-based 98/1/1 (wiki keeps its official split)",
    }}

    if "articles" in args.sources:
        p = SRC_ROOT / "Tamil_Articles_Corpus" / "Tamil_Articles_Corpus" / "Tamil_Articles_Corpus.txt"
        manifest["sources"]["articles"] = process_source(
            "articles", iter_articles(p, limit_bytes), writer)

    if "news" in args.sources:
        agg = None
        for p in sorted(glob.glob(str(SRC_ROOT / "Tamil_News_Corpus" / "Tamil_news_Dataset" / "*.csv"))):
            st = process_source(f"news:{Path(p).name}", iter_news_file(Path(p), limit_bytes),
                                writer)
            if agg is None:
                agg = st
            else:
                for k, v in st.items():
                    agg[k] = agg.get(k, 0) + v if isinstance(v, (int, float)) else v
        manifest["sources"]["news"] = agg

    if "docx" in args.sources:
        files = sorted(glob.glob(str(SRC_ROOT / "Tamil-Inscriptions-Corpus" / "*.docx")))
        docs = (t for p in files for t in iter_docx(Path(p)))
        manifest["sources"]["docx"] = process_source("docx", docs, writer)
        manifest["sources"]["docx"]["files"] = len(files)

    if "wiki" in args.sources:
        folder = SRC_ROOT / "tamil-language-Corpus" / "tamil-language-Corpus"
        manifest["sources"]["wiki"] = process_source(
            "wiki", iter_wiki(folder), writer, forced_split="from_iter")

    writer.close()
    manifest["outputs"] = {}
    for split in ("train", "valid", "test"):
        d = out_root / split
        files = sorted(d.glob("shard_*.jsonl")) if d.exists() else []
        manifest["outputs"][split] = {
            "shards": len(files),
            "bytes": sum(f.stat().st_size for f in files),
        }
    with open(out_root / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print("manifest written:", out_root / "manifest.json", file=sys.stderr)


if __name__ == "__main__":
    main()
