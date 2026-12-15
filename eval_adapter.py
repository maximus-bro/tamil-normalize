# -*- coding: utf-8 -*-
"""
Evaluate a LoRA adapter against its base model.

- Perplexity on held-out Tamil blocks (from the main dataset's valid shards)
- Side-by-side greedy generations for a few Tamil prompts

Loads the base model once (4-bit) and uses PeftModel.disable_adapter() for the
base-model pass, so both numbers come from identical weights + adapter toggle.
"""

import glob
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # avoid hub kernel fetch stalls

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = "google/gemma-4-E2B"
ADAPTER = r"C:\Users\akalv\tamil-normalize\runs\gemma4-e2b-tamil-qlora-20M"
VALID = r"E:\TamilWorks\Tamil\dataset\Grounding Dataset\normalized\valid\*.jsonl"
N_BLOCKS = 40
MAX_LEN = 1024

PROMPTS = [
    "\u0ba4\u0bae\u0bbf\u0bb4\u0bcd\u0ba8\u0bbe\u0b9f\u0bcd\u0b9f\u0bbf\u0ba9\u0bcd \u0ba4\u0bb2\u0bc8\u0ba8\u0b95\u0bb0\u0bcd",  # தமிழ்நாட்டின் தலைநகரம்
    "\u0ba4\u0b9e\u0bcd\u0b9a\u0bc8\u0baa\u0bcd \u0baa\u0bc6\u0bb0\u0bbf\u0baf \u0b95\u0bcb\u0baf\u0bbf\u0bb2\u0bcd",  # தஞ்சைப் பெரிய கோயில்
    "\u0b95\u0bb2\u0bcd\u0bb5\u0bc6\u0b9f\u0bcd\u0b9f\u0bc1 \u0b8e\u0ba9\u0bcd\u0baa\u0ba4\u0bc1",  # கல்வெட்டு என்பது
    "\u0b9a\u0b99\u0bcd\u0b95 \u0b95\u0bbe\u0bb2\u0ba4\u0bcd\u0ba4\u0bbf\u0bb2\u0bcd",  # சங்க காலத்தில்
]


def pack_valid(tok, n_blocks, max_len):
    files = sorted(glob.glob(VALID))
    ds = load_dataset("json", data_files=files, split="train", streaming=True)
    buffer, blocks = [], []
    for rec in ds:
        buffer.extend(tok(rec["text"], add_special_tokens=False)["input_ids"])
        buffer.append(tok.eos_token_id)
        while len(buffer) >= max_len:
            blocks.append(buffer[:max_len])
            buffer = buffer[max_len:]
            if len(blocks) >= n_blocks:
                return blocks
    return blocks


def perplexity(model, blocks):
    total, n = 0.0, 0
    with torch.no_grad():
        for b in blocks:
            ids = torch.tensor([b], device=0)
            loss = model(input_ids=ids, labels=ids).loss
            total += loss.item() * ids.numel()
            n += ids.numel()
    return math.exp(total / n)


def generate(model, tok, prompt, max_new=48):
    ids = tok(prompt, return_tensors="pt").to(0)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.bfloat16,
                            bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=qc, device_map={"": 0},
        attn_implementation="eager")
    model = PeftModel.from_pretrained(model, ADAPTER)
    model.config.use_cache = True

    blocks = pack_valid(tok, N_BLOCKS, MAX_LEN)
    print(f"[eval] {len(blocks)} valid blocks x {MAX_LEN} tokens", flush=True)

    with model.disable_adapter():
        ppl_base = perplexity(model, blocks)
    ppl_ft = perplexity(model, blocks)
    print(f"[eval] perplexity  base={ppl_base:.2f}  finetuned={ppl_ft:.2f} "
          f"({100 * (ppl_ft - ppl_base) / ppl_base:+.1f}%)", flush=True)

    print("\n===== generations =====", flush=True)
    for p in PROMPTS:
        with model.disable_adapter():
            g_base = generate(model, tok, p)
        g_ft = generate(model, tok, p)
        print(f"\n--- prompt: {p}")
        print(f"[base]      {g_base!r}")
        print(f"[finetuned] {g_ft!r}", flush=True)


if __name__ == "__main__":
    main()
