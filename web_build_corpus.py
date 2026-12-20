# -*- coding: utf-8 -*-
"""
Build a Tamil corpus from the InscriptionSearch metadata dumps.

Each record's `remarks` (and `commentary`) contains the inscription text as
printed in the source volumes (sometimes OCR'd, with editorial dots). Records
are cleaned of HTML and kept when they contain enough Tamil.

Output: web_corpora/inscriptionsearch_corpus.jsonl  {"id","source","text"}
"""

import glob
import html
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(r"C:\Users\akalv\tamil-normalize\web_corpora\inscriptionsearch")
OUT = Path(r"C:\Users\akalv\tamil-normalize\web_corpora\inscriptionsearch_corpus.jsonl")
TAMIL = re.compile("[\u0b80-\u0bff]")
TAG = re.compile(r"<[^>]+>")


def clean(v):
    if not isinstance(v, str):
        return ""
    v = TAG.sub(" ", v)
    v = html.unescape(v)
    v = re.sub(r"[ \t]+", " ", v)
    return v.strip()


def main():
    stats = Counter()
    kept = Counter()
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
    print("records read:", dict(stats))
    print("kept (Tamil-rich):", dict(kept))
    print("->", OUT)


if __name__ == "__main__":
    main()
