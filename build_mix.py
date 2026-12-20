# -*- coding: utf-8 -*-
"""
Build the mixed Chola CPT dataset.

- Chola inscriptions from DHARMA (dharma/chola_inscriptions.jsonl), cleaned and
  repeated twice so the small epigraphic corpus makes an impression
- + a slice of general Tamil from the main normalized dataset (replay, so the
  model does not forget ordinary Tamil)
Writes dharma/mixed/train/mix.jsonl for train_lora.py.
"""

import glob
import json
import re
import unicodedata
from pathlib import Path

DHARMA = Path(r"C:\Users\akalv\tamil-normalize\dharma")
NORMALIZED = Path(r"E:\TamilWorks\Tamil\dataset\Grounding Dataset\normalized")
OUT = DHARMA / "mixed" / "train" / "mix.jsonl"

CHOLA_REPEAT = 1
GENERAL_CHARS = 6_300_000   # ~2.6M tokens of replay

SUPER = dict.fromkeys("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", None)
FIX = {"꞉": ":", "ʼ": "", "·": "", "\u200c": "", "\u200d": "", "\ufeff": ""}


def clean(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = s.translate(SUPER)
    for k, v in FIX.items():
        s = s.replace(k, v)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    src = DHARMA / "chola_inscriptions_plus.jsonl"
    if not src.exists():
        src = DHARMA / "chola_inscriptions.jsonl"
    chola = [json.loads(l) for l in open(src, encoding="utf-8")]
    n_chola = 0
    with open(OUT, "w", encoding="utf-8") as out:
        for _ in range(CHOLA_REPEAT):
            for r in chola:
                t = clean(r["text"])
                if len(t) >= 100:
                    out.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
                    n_chola += len(t)

        general = 0
        files = sorted(glob.glob(str(NORMALIZED / "train" / "*.jsonl")))
        for f in files:
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    t = r["text"]
                    out.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
                    general += len(t)
                    if general >= GENERAL_CHARS:
                        break
            if general >= GENERAL_CHARS:
                break
    print(f"chola chars: {n_chola:,} (x{CHOLA_REPEAT})")
    print(f"general chars: {general:,}")
    print(f"total: {n_chola + general:,} chars -> {OUT}")


if __name__ == "__main__":
    main()
