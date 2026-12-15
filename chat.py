# -*- coding: utf-8 -*-
"""
Interactive CLI for the Tamil Gemma 4 E2B + LoRA adapter.

Usage
  python chat.py                       # interactive (Ctrl+C or 'exit' to quit)
  python chat.py --prompt "தமிழ்நாட்டின் தலைநகரம்"
  python chat.py --adapter <path>       # use a different adapter
  python chat.py --no-adapter          # talk to the base model instead

Notes
  - The model is a *base* model continued-pretrained on Tamil text: give it
    text to continue, not instructions.
  - 4-bit inference keeps it inside 16 GB VRAM.
"""

import argparse
import os
import sys

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # avoid hub kernel fetch stalls

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = "google/gemma-4-E2B"
DEFAULT_ADAPTER = r"C:\Users\akalv\tamil-normalize\runs\gemma4-e2b-tamil-qlora-20M"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=DEFAULT_ADAPTER)
    ap.add_argument("--no-adapter", action="store_true")
    ap.add_argument("--prompt", default=None, help="one-shot prompt (else interactive)")
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--rep-penalty", type=float, default=1.15)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True),
        device_map={"": 0}, attn_implementation="eager")
    if not args.no_adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.config.use_cache = True
    model.eval()

    def reply(prompt: str) -> str:
        ids = tok(prompt, return_tensors="pt").to(0)
        with torch.no_grad():
            out = model.generate(
                **ids, max_new_tokens=args.max_new,
                do_sample=args.temperature > 0,
                temperature=max(args.temperature, 1e-5),
                top_p=args.top_p,
                repetition_penalty=args.rep_penalty,
                pad_token_id=tok.pad_token_id or tok.eos_token_id)
        return tok.decode(out[0][ids["input_ids"].shape[1]:],
                          skip_special_tokens=True)

    if args.prompt:
        print(reply(args.prompt))
        return

    print("Tamil Gemma 4 E2B + LoRA. Type text to continue; 'exit' to quit.",
          file=sys.stderr)
    while True:
        try:
            prompt = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            break
        if prompt.strip().lower() in ("exit", "quit"):
            break
        if prompt.strip():
            print(reply(prompt))


if __name__ == "__main__":
    main()
