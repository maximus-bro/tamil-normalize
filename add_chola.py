# -*- coding: utf-8 -*-
"""
Extend the Chola corpus with:
  - the unlabeled SII volume 2 texts (Tanjavur Rajarajesvara temple, Rajaraja I)
  - the Big Temple .docx inscriptions from the user's own corpus
Writes dharma/chola_inscriptions_plus.jsonl (original Chola corpus + additions).
"""

import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from aksharamukha import transliterate

import dharma_extract as DX
import normalize as N

DHARMA = Path(r"C:\Users\akalv\tamil-normalize\dharma")
DOCX_DIR = Path(r"E:\TamilWorks\Tamil\dataset\Grounding Dataset\Tamil-Inscriptions-Corpus")
SRC = DHARMA / "chola_inscriptions.jsonl"
OUT = DHARMA / "chola_inscriptions_plus.jsonl"


def main():
    rows = [json.loads(l) for l in open(SRC, encoding="utf-8")]
    seen = {r["id"] for r in rows}
    added_sii2 = added_docx = 0

    # 1. unlabeled SII02 texts
    meta = list(csv.DictReader(open(DHARMA / "sii_classified.csv", encoding="utf-8")))
    for r in meta:
        if r["volume"] != "SII02" or r["king"]:
            continue
        p = Path(r["file"])
        try:
            root = ET.parse(p).getroot()
        except ET.ParseError:
            continue
        iast = DX.clean_iast(DX.edition_text(root))
        if len(iast) < 40:
            continue
        rows.append({"id": p.stem, "source": "south-indian-inscriptions",
                     "king": "Rajaraja-era (SII02)",
                     "text": transliterate.process("IAST", "Tamil", iast)})
        added_sii2 += 1

    # 2. Big Temple docx transcriptions (Tamil script already)
    for p in sorted(DOCX_DIR.glob("*.docx")):
        text = "\n".join(N.dedupe_lines(N.normalize_text(t)) for t in N.iter_docx(p))
        text = N.dedupe_lines(text)
        if len(text) < 100:
            continue
        doc_id = "DOCX_" + p.stem
        if doc_id in seen:
            continue
        rows.append({"id": doc_id, "source": "big-temple-docx",
                     "king": "Rajaraja", "text": text})
        added_docx += 1

    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    chars = sum(len(r["text"]) for r in rows)
    print(f"added SII02: {added_sii2}, docx: {added_docx}")
    print(f"total: {len(rows)} inscriptions, {chars:,} chars -> {OUT}")


if __name__ == "__main__":
    main()
