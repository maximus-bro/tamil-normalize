# -*- coding: utf-8 -*-
"""
Proper SFT: one instruction pair per sample, loss masked to the answer only.

Dataset: JSONL with {"text": "<question>\\n### பதில்:\\n<answer>"}
Labels: -100 on the prompt tokens, answer tokens (incl. EOS) trained.
Continues from an existing LoRA adapter (--init-adapter).
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig, Trainer, TrainingArguments)

MODEL = "google/gemma-4-E2B"
SPLIT = "\n### பதில்:\n"


def build_dataset(tok, path: Path, max_len: int):
    rows = []
    for line in open(path, encoding="utf-8"):
        text = json.loads(line)["text"]
        if SPLIT not in text:
            continue
        q, a = text.split(SPLIT, 1)
        p_ids = tok(q + SPLIT, add_special_tokens=False)["input_ids"]
        a_ids = tok(a, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        ids = (p_ids + a_ids)[:max_len]
        labels = ([-100] * len(p_ids) + a_ids)[:max_len]
        if any(l != -100 for l in labels):
            rows.append({"input_ids": ids, "labels": labels})
    return Dataset.from_list(rows)


class PadCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids, labels, attn = [], [], []
        for b in batch:
            pad = n - len(b["input_ids"])
            ids.append(b["input_ids"] + [self.pad_id] * pad)
            labels.append(b["labels"] + [-100] * pad)
            attn.append([1] * len(b["input_ids"]) + [0] * pad)
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(attn)}


def lora_targets(model):
    suffixes = ("q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj")
    hits = [n for n, _ in model.named_modules() if n.endswith(suffixes)]
    lm = [n for n in hits if "language_model" in n]
    return lm or hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"C:\Users\akalv\tamil-normalize\dharma\sft\train\sft.jsonl")
    ap.add_argument("--init-adapter", default=r"C:\Users\akalv\tamil-normalize\runs\gemma4-e2b-chola-cpt")
    ap.add_argument("--out", default=r"C:\Users\akalv\tamil-normalize\runs\gemma4-e2b-chola-sft2")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=110)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--save-steps", type=int, default=30)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)
    ds = build_dataset(tok, Path(args.data), args.max_len)
    print(f"[data] {len(ds)} samples, avg {sum(len(x) for x in ds['input_ids'])/len(ds):.0f} tokens",
          flush=True)

    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.bfloat16,
                            bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=qc, device_map={"": 0},
        attn_implementation="eager")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=args.out, max_steps=args.steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_steps=max(5, args.steps // 20),
        logging_steps=5, save_steps=args.save_steps, save_total_limit=3,
        bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0, report_to=[], seed=42)
    trainer = Trainer(model=model, args=targs, train_dataset=ds,
                      data_collator=PadCollator(tok.pad_token_id or tok.eos_token_id))
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print("[done]", args.out, flush=True)


if __name__ == "__main__":
    main()
