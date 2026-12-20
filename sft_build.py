# -*- coding: utf-8 -*-
"""
Build a small instruction-tuning set from the Chola inscription corpus.

Task types (all in Tamil, answers drawn from the corpus itself):
  1. script_id    - does the snippet contain Grantha letters (ஜ ஷ ஸ ஹ ஶ)?
  2. list_grantha - which Grantha letters does it contain?
  3. continue     - continue an inscription text
  4. fill_span    - restore a blanked span

Format:  "{question}\n### பதில்:\n{answer}<eos>"
Output:  dharma/chola_sft.jsonl
"""

import json
import random
from pathlib import Path

DHARMA = Path(r"C:\Users\akalv\tamil-normalize\dharma")
OUT = DHARMA / "chola_sft.jsonl"
GRANTHA = set("ஜஷஸஹஶ")
SEED = 42
PROMPT_SUFFIX = "\n### பதில்:\n"


def wrap(q, a):
    return {"text": q + PROMPT_SUFFIX + a}


def main():
    random.seed(SEED)
    rows = [json.loads(l) for l in open(DHARMA / "chola_inscriptions.jsonl", encoding="utf-8")]
    texts = [r["text"] for r in rows if len(r["text"]) >= 300]
    random.shuffle(texts)

    sft = []
    with_g = [t for t in texts if any(c in GRANTHA for c in t)]
    without_g = [t for t in texts if not any(c in GRANTHA for c in t)]

    # 1. script identification (balanced yes/no)
    for t in with_g[:1500]:
        sft.append(wrap(
            "இந்தக் கல்வெட்டு உரையில் கிரந்த எழுத்துகள் உள்ளனவா?\n" + t[:400],
            "ஆம்"))
    for t in without_g[:1500]:
        sft.append(wrap(
            "இந்தக் கல்வெட்டு உரையில் கிரந்த எழுத்துகள் உள்ளனவா?\n" + t[:400],
            "இல்லை"))

    # 2. list the Grantha letters present
    for t in with_g[1500:2500]:
        found = []
        for c in t:
            if c in GRANTHA and c not in found:
                found.append(c)
        sft.append(wrap(
            "இந்த உரையில் உள்ள கிரந்த எழுத்துகளைப் பட்டியலிடு:\n" + t[:300],
            " ".join(found) if found else "எதுவுமில்லை"))

    # 3. continuation
    for t in texts[2500:3500]:
        cut = random.randint(150, len(t) - 150)
        sft.append(wrap("இந்தக் கல்வெட்டு உரையைத் தொடர்:\n" + t[:cut],
                        t[cut:cut + 120]))

    # 4. fill a blanked span
    for t in texts[3500:4500]:
        cut = random.randint(150, len(t) - 150)
        span = t[cut:cut + 40]
        sft.append(wrap("விடுபட்ட பகுதியை நிரப்பு:\n" + t[:cut] + " ____ " + t[cut + 40:cut + 240],
                        span))

    with open(OUT, "w", encoding="utf-8") as f:
        for r in sft:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    chars = sum(len(r["text"]) for r in sft)
    print(f"{len(sft)} instruction pairs, {chars:,} chars -> {OUT}")


if __name__ == "__main__":
    main()
