# -*- coding: utf-8 -*-
"""Probe the SFT adapter with held-out-style prompts in the trained format."""
import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = "google/gemma-4-E2B"
ADAPTER = r"C:\Users\akalv\tamil-normalize\runs\gemma4-e2b-chola-sft2"

WITH_GRANTHA = ("ஸ்வஸ்தி ஸ்ரீ ராஜராஜன் தஞ்சாவூர் பெரிய கோயிலில் "
                "ஜயங்கொண்டான் ஸ்ரீ விமானத்தில் ஹரிஹரன்")
WITHOUT_GRANTHA = ("தஞ்சைப் பெரிய கோயில் வடபுறத் திருச்சுற்றில் உள்ள ஒரு தூணில் "
                   "அமைந்த இச்சாசனம் இராஜராஜனின் ஒருபத்தொன்பதாமாண்டுக்கு முன்னதாக")

TESTS = [
    ("script yes", "இந்தக் கல்வெட்டு உரையில் கிரந்த எழுத்துகள் உள்ளனவா?\n" + WITH_GRANTHA),
    ("script no", "இந்தக் கல்வெட்டு உரையில் கிரந்த எழுத்துகள் உள்ளனவா?\n" + WITHOUT_GRANTHA),
    ("list grantha", "இந்த உரையில் உள்ள கிரந்த எழுத்துகளைப் பட்டியலிடு:\n" + WITH_GRANTHA),
    ("continue", "இந்தக் கல்வெட்டு உரையைத் தொடர்:\nஸ்வஸ்தி ஸ்ரீ திருமகள் பொலப்"),
]


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.bfloat16,
                            bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=qc, device_map={"": 0},
        attn_implementation="eager")
    model = PeftModel.from_pretrained(model, ADAPTER)
    model.config.use_cache = True
    for name, q in TESTS:
        prompt = q + "\n### பதில்:\n"
        ids = tok(prompt, return_tensors="pt").to(0)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=40, do_sample=False,
                                 repetition_penalty=1.15,
                                 pad_token_id=tok.eos_token_id)
        ans = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"--- {name}")
        print(ans.strip().replace("\n", " / ")[:200])
        print()


if __name__ == "__main__":
    main()
