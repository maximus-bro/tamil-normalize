# -*- coding: utf-8 -*-
"""
Test the Tamil Gemma 4 adapter on an independent Chola inscription edition
(DHARMA / SII 2.1 - the Tanjavur Big Temple inscription of Rajaraja I).

The DHARMA edition is romanized IAST, so it is converted to Tamil script
with Aksharamukha first. Grantha letters (ś ṣ j h) map to ஶ ஷ ஜ ஹ.
"""

import math
import os
import re
import sys

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from aksharamukha import transliterate
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = "google/gemma-4-E2B"
ADAPTER = sys.argv[1] if len(sys.argv) > 1 else \
    r"C:\Users\akalv\tamil-normalize\runs\gemma4-e2b-tamil-qlora-20M"
DHARMA = r"C:\Users\akalv\tamil-normalize\dharma_sii21.txt"
MAX_LEN = 1024

# DHARMA uses capital letters for sandhi/uncertain readings; map to IAST
CAPS = {"T": "ṭ", "N": "ṇ", "M": "ṃ", "Ś": "ś", "R": "ṛ", "L": "ḷ",
        "Ṣ": "ṣ", "H": "ḥ", "G": "ṅ", "K": "kh", "C": "ch", "P": "ph"}


def clean_edition(raw: str) -> str:
    lines = raw.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip() == "## Edition")
    out = []
    for l in lines[start + 1:]:
        if l.startswith("## "):  # next section
            break
        l = re.sub(r"⟨[^⟩]*⟩", " ", l)          # editorial markers
        l = re.sub(r"^\s*\d+\.\s+\w+.*$", " ", l)  # verse labels "1. Anuṣṭubh"
        l = re.sub(r"[|∥⁓§*\[\]{}]", " ", l)
        for k, v in CAPS.items():
            l = l.replace(k, v)
        if l.strip():
            out.append(l.strip())
    return "\n".join(out)


def perplexity(model, blocks):
    total, n = 0.0, 0
    with torch.no_grad():
        for b in blocks:
            ids = torch.tensor([b], device=0)
            loss = model(input_ids=ids, labels=ids).loss
            total += loss.item() * ids.numel()
            n += ids.numel()
    return math.exp(total / n)


def generate(model, tok, prompt, max_new=80):
    ids = tok(prompt, return_tensors="pt").to(0)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=True,
                             temperature=0.7, top_p=0.9, repetition_penalty=1.15)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    raw = open(DHARMA, encoding="utf-8").read()
    iast = clean_edition(raw)
    tamil = transliterate.process("IAST", "Tamil", iast)
    open(r"C:\Users\akalv\tamil-normalize\dharma_sii21_tamil.txt",
         "w", encoding="utf-8").write(tamil)
    print(f"[data] IAST {len(iast):,} chars -> Tamil {len(tamil):,} chars")
    print("---- sample:")
    print(tamil[:280])

    tok = AutoTokenizer.from_pretrained(MODEL)
    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.bfloat16,
                            bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=qc, device_map={"": 0},
        attn_implementation="eager")
    model = PeftModel.from_pretrained(model, ADAPTER)
    model.config.use_cache = True

    ids = tok(tamil, add_special_tokens=False)["input_ids"]
    blocks = [ids[i:i + MAX_LEN] for i in range(0, len(ids) - 32, MAX_LEN)]
    print(f"[eval] {len(blocks)} blocks x {MAX_LEN} tokens from the DHARMA edition")
    with model.disable_adapter():
        ppl_base = perplexity(model, blocks)
    ppl_ft = perplexity(model, blocks)
    print(f"[eval] perplexity  base={ppl_base:.2f}  finetuned={ppl_ft:.2f} "
          f"({100 * (ppl_ft - ppl_base) / ppl_base:+.1f}%)")

    prompt = "ஸ்வஸ்தி ஸ்ரீ திருமகள் பொலப்"
    print("\n---- continuation from inscription formula:")
    with model.disable_adapter():
        print("[base]     ", generate(model, tok, prompt))
    print("[finetuned]", generate(model, tok, prompt))


if __name__ == "__main__":
    main()
