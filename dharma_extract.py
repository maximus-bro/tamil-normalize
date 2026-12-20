# -*- coding: utf-8 -*-
"""
Extract Chola-period inscriptions from the cloned DHARMA repos into JSONL.

For every TEI XML under dharma/<repo>/:
  - read the header abstract to classify the king (same rules as dharma_classify.py)
  - keep Chola texts
  - extract the edition body (div type="edition"), preserving line breaks
  - convert IAST -> Tamil script with Aksharamukha (Grantha letters kept:
    ś→ஶ, ṣ→ஷ, j→ஜ, h→ஹ)
Output: dharma/chola_inscriptions.jsonl  {"id","source","king","text"}
"""

import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from aksharamukha import transliterate

DHARMA = Path(r"C:\Users\akalv\tamil-normalize\dharma")
OUT = DHARMA / "chola_inscriptions.jsonl"
TEI = "{http://www.tei-c.org/ns/1.0}"

KINGS = [
    ("Rajendra II", r"R[āa]j[ēe]ndra\s+II"),
    ("Rajadhiraja", r"R[āa]j[āa]dhir[āa]ja"),
    ("Virarajendra", r"V[īi]rar[āa]j[ēe]ndra"),
    ("Kulottunga", r"Kul[ōo]ttu[ṅn]ga"),
    ("Vikrama Chola", r"Vikrama\s*[Cc]h[ōo]"),
    ("Rajendra I", r"R[āa]j[ēe]ndra(\s+I\b|[- ]?Ch|[\s,.;)]|$)"),
    ("Rajaraja", r"R[āa]jar[āa]ja"),
    ("Aditya I", r"[ĀA]ditya(\s+I\b|[\s,.;)])"),
    ("Parantaka", r"Par[āa]ntaka"),
    ("Uttama", r"Uttama"),
    ("Arinjaya", r"Ari[ñn]jaya"),
    ("Sundara", r"Sundara\s*[Cc]h[ōo]"),
    ("Rajaditya", r"R[āa]j[āa]ditya"),
]
DYNASTY = re.compile(r"Ch[ōo][ḷl]a|C[ōo]ḻa|Chola")

CAPS = {"T": "ṭ", "N": "ṇ", "M": "ṃ", "Ś": "ś", "R": "ṛ", "L": "ḷ",
        "Ṣ": "ṣ", "H": "ḥ", "G": "ṅ"}
INLINE = {TEI + "hi", TEI + "g", TEI + "supplied", TEI + "unclear",
          TEI + "foreign", TEI + "note", TEI + "label", TEI + "choice",
          TEI + "sic", TEI + "corr", TEI + "ref", TEI + "milestone"}


def header_text(root):
    parts = []
    for el in root.iter():
        if el.tag in (TEI + "p", TEI + "title", TEI + "note") and el.text:
            parts.append(el.text)
    return " ".join(parts)


def edition_text(root):
    """Text of div type='edition', keeping lines; skipping notes/labels."""
    div = None
    for d in root.iter(TEI + "div"):
        if d.get("type") == "edition":
            div = d
            break
    if div is None:
        return ""
    parts = []

    def walk(el):
        if el.tag == TEI + "note" or el.tag == TEI + "label":
            return  # skip editorial notes inside the edition
        if el.text:
            parts.append(el.text)
        for child in el:
            if child.tag == TEI + "lb":
                parts.append("\n")
            else:
                walk(child)
            if child.tail:
                parts.append(child.tail)

    walk(div)
    return "".join(parts)


def clean_iast(s):
    s = re.sub(r"⟨[^⟩]*⟩", " ", s)       # editorial markers
    s = re.sub(r"^\s*\d+\.\s+\w+.*$", " ", s, flags=re.M)  # verse labels
    s = re.sub(r"[|∥⁓§*\[\]{}<>]", " ", s)
    for k, v in CAPS.items():
        s = s.replace(k, v)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def main():
    rows = 0
    kings = Counter()
    with open(OUT, "w", encoding="utf-8") as out:
        for repo in sorted(p for p in DHARMA.iterdir() if p.is_dir()):
            n = 0
            for p in sorted(repo.rglob("*.xml")):
                try:
                    root = ET.parse(p).getroot()
                except ET.ParseError:
                    continue
                h = header_text(root)
                king = next((k for k, pat in KINGS if re.search(pat, h)), "")
                if not (king or DYNASTY.search(h)):
                    continue
                body = edition_text(root)
                iast = clean_iast(body)
                if len(iast) < 40:
                    continue
                tamil = transliterate.process("IAST", "Tamil", iast)
                out.write(json.dumps({
                    "id": p.stem, "source": repo.name,
                    "king": king or "chola-unspecified", "text": tamil,
                }, ensure_ascii=False) + "\n")
                kings[king or "chola-unspecified"] += 1
                rows += 1
                n += 1
            print(f"[{repo.name}] {n} inscriptions", flush=True)
    print(f"\ntotal {rows} -> {OUT}")
    print("by king:", kings.most_common())


if __name__ == "__main__":
    main()
