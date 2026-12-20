# -*- coding: utf-8 -*-
"""
Classify the DHARMA SII texts and select Chola-period inscriptions.

For every TEI XML in SII_B_clean:
  - read the header abstract/summary text
  - match Chola king names (Rajaraja I, Rajendra I, Aditya I, ...)
  - join per-text language/script metadata from meta.tsv (key: volume:page:inscr)
Writes a CSV with id, matched king, language, script class.
"""

import csv
import re
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(r"C:\Users\akalv\tamil-normalize\dharma\south-indian-inscriptions")
CLEAN = ROOT / "SII_B_clean"
META = ROOT / "SII_A_raw" / "3out" / "meta.tsv"
OUT = Path(r"C:\Users\akalv\tamil-normalize\dharma\sii_classified.csv")
TEI = "{http://www.tei-c.org/ns/1.0}"

# Chola kings, most specific names first
KINGS = [
    ("Rajendra II", r"R[āa]j[ēe]ndra\s+II"),
    ("Rajadhiraja", r"R[āa]j[āa]dhir[āa]ja"),
    ("Virarajendra", r"V[īi]rar[āa]j[ēe]ndra"),
    ("Kulottunga", r"Kul[ōo]ttu[ṅn]ga|Kulottunga"),
    ("Vikrama Chola", r"Vikrama\s*[Cc]h[ōo]"),
    ("Rajendra I", r"R[āa]j[ēe]ndra(\s+I\b|[- ]?Ch|[\s,.;)]|$)"),
    ("Rajaraja I", r"R[āa]jar[āa]ja(\s+I\b|[\s,.;)]|$)"),
    ("Aditya I", r"[ĀA]ditya(\s+I\b|[\s,.;)])"),
    ("Parantaka", r"Par[āa]ntaka"),
    ("Uttama", r"Uttama"),
    ("Arinjaya", r"Ari[ñn]jaya"),
    ("Sundara", r"Sundara\s*[Cc]h[ōo]"),
    ("Rajaditya", r"R[āa]j[āa]ditya"),
]
DYNASTY = re.compile(r"Ch[ōo][ḷl]a|C[ōo]ḻa|Chola")


def header_text(root):
    parts = []
    for el in root.iter():
        if not el.tag.startswith(TEI):
            continue
        tag = el.tag.replace(TEI, "")
        if tag in ("p", "title", "note") and el.text:
            parts.append(el.text)
    return " ".join(parts)


def meta_key_from_id(name):
    m = re.search(r"v(\d+)p(\d+)i(\d+)", name)
    if not m:
        return None
    return f"{int(m.group(1))}:{int(m.group(2))}:{int(m.group(3))}"


def main():
    meta = {}
    with open(META, encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            meta[row["volume:page:inscription"]] = (row.get("lang", "?"),
                                                   row.get("script class", "?"))
    rows = []
    files = sorted(CLEAN.rglob("*.xml"))
    print(f"{len(files)} XML files")
    for i, p in enumerate(files):
        try:
            root = ET.parse(p).getroot()
        except ET.ParseError:
            continue
        text = header_text(root)
        king = next((k for k, pat in KINGS if re.search(pat, text)), "")
        dyn = "chola" if (king or DYNASTY.search(text)) else ""
        key = meta_key_from_id(p.name)
        lang, script = meta.get(key, ("?", "?"))
        rows.append({
            "id": p.stem, "volume": p.parent.name, "file": str(p),
            "king": king, "dynasty": dyn, "lang": lang, "script": script,
        })
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(files)}", flush=True)

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    chola = [r for r in rows if r["dynasty"] == "chola"]
    from collections import Counter
    print(f"\ntotal texts: {len(rows)}  chola: {len(chola)}")
    print("by king:", Counter(r["king"] or "(dynasty only)" for r in chola).most_common())
    print("by script:", Counter(r["script"] for r in chola).most_common(8))
    print("csv:", OUT)


if __name__ == "__main__":
    main()
