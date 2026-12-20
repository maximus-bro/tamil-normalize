# -*- coding: utf-8 -*-
"""Scan the inscription corpora for Grantha / Brahmi / other historic scripts."""
import glob
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

SRC = Path(r"E:\TamilWorks\Tamil\dataset\Grounding Dataset")
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

RANGES = {
    "Tamil (main)": (0x0B80, 0x0BFF),
    "Grantha script": (0x11300, 0x1137F),
    "Brahmi": (0x11000, 0x1107F),
    "Tamil Supplement": (0x11FC0, 0x11FFF),
    "Old Persian (noise check)": (0x103A0, 0x103DF),
}
GRANTHA_IN_TAMIL = set("\u0b9c\u0bb6\u0bb7\u0bb8\u0bb9\u0bd0" + "\u0bf0\u0bf1\u0bf2")


def docx_text(path):
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml")
    root = ET.fromstring(xml)
    return "".join(t.text or "" for t in root.iter(W + "t"))


def classify_text(text):
    c = Counter()
    grantha_tamil = Counter()
    for ch in text:
        cp = ord(ch)
        for name, (lo, hi) in RANGES.items():
            if lo <= cp <= hi:
                c[name] += 1
                break
        if ch in GRANTHA_IN_TAMIL:
            grantha_tamil[ch] += 1
    return c, grantha_tamil


def main():
    totals = Counter()
    gt = Counter()
    per_file = {}
    for p in sorted(glob.glob(str(SRC / "Tamil-Inscriptions-Corpus" / "*.docx"))):
        text = docx_text(p)
        c, g = classify_text(text)
        totals.update(c)
        gt.update(g)
        if c["Grantha script"] or c["Brahmi"] or g:
            per_file[Path(p).name] = {
                "tamil_grantha_letters": dict(g),
                "grantha_script": c["Grantha script"],
                "brahmi": c["Brahmi"],
            }
    print("== docx corpus totals ==")
    print(dict(totals))
    print("Grantha letters in Tamil text:", dict(gt))

    print("\n== files containing Grantha/Brahmi ==")
    print(json.dumps(per_file, ensure_ascii=False, indent=1)[:3000])

    # PDF extracted text
    print("\n== PDF text exports ==")
    for f in sorted(glob.glob(r"C:\Users\akalv\tamil-normalize\pdf_work\*.text.txt")):
        text = open(f, encoding="utf-8").read()
        c, g = classify_text(text)
        print(Path(f).name[:60], "| grantha-in-tamil:", sum(g.values()),
              "| grantha script:", c["Grantha script"], "| brahmi:", c["Brahmi"])


if __name__ == "__main__":
    main()
