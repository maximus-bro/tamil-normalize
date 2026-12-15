# -*- coding: utf-8 -*-
"""Quick integrity check of normalized JSONL output."""
import glob
import json
import sys

root = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\akalv\tamil-normalize\test_out"
files = sorted(glob.glob(root + r"\*\*.jsonl"))
print("shards:", [f.replace(root + "\\", "") for f in files])
n = 0
bad = 0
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
print(f"records: {n:,}  bad: {bad}")
if files:
    with open(files[0], encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= 1:
                break
            t = json.loads(line)["text"]
            print(f"---- sample doc ({len(t)} chars):")
            print(t[:300].replace("\n", " / "))
