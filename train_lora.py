# -*- coding: utf-8 -*-
"""
LoRA continued-pretraining of Gemma 3 1B on the normalized Tamil corpus.

Stages
  1. Stream the JSONL shards, tokenize with the model's tokenizer, append EOS
     after every document, pack into fixed-length blocks (max_len), and cache
     the packed dataset to disk (reused on later runs).
  2. Attach a LoRA adapter to all linear layers and train with bf16 + gradient
     accumulation on the RTX 2000 Ada (16 GB).

Usage
  python train_lora.py --max-tokens 20000000 --steps 1250
  python train_lora.py --max-tokens 20000000 --steps 300 --out runs/smoke
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig,
                          DataCollatorForLanguageModeling, Trainer,
                          TrainingArguments)

DATA = Path(r"E:\TamilWorks\Tamil\dataset\Grounding Dataset\normalized")
CACHE = Path(r"C:\Users\akalv\tamil-normalize\data_cache")


def build_packed_dataset(tok, data_dir: Path, max_tokens: int, max_len: int,
                         cache_name: str) -> Dataset:
    cache_path = CACHE / cache_name
    if (cache_path / "dataset_info.json").exists():
        print(f"[data] reusing cached packed dataset {cache_path}", flush=True)
        return Dataset.load_from_disk(str(cache_path))

    files = sorted(str(p) for p in (data_dir / "train").glob("*.jsonl"))
    print(f"[data] tokenizing shards ({len(files)} files), budget {max_tokens:,} tokens",
          flush=True)
    ds = load_dataset("json", data_files=files, split="train", streaming=True)

    eos = tok.eos_token_id
    buffer, blocks, n_tok = [], [], 0
    for rec in ds:
        ids = tok(rec["text"], add_special_tokens=False)["input_ids"]
        buffer.extend(ids)
        buffer.append(eos)
        while len(buffer) >= max_len:
            blocks.append(buffer[:max_len])
            buffer = buffer[max_len:]
            n_tok += max_len
        if n_tok >= max_tokens:
            break
        if len(blocks) % 2000 == 0 and blocks:
            print(f"  {n_tok:,} tokens packed", flush=True)

    packed = Dataset.from_dict({"input_ids": blocks})
    CACHE.mkdir(parents=True, exist_ok=True)
    packed.save_to_disk(str(cache_path))
    with open(cache_path / "summary.json", "w") as f:
        json.dump({"blocks": len(blocks), "tokens": n_tok, "max_len": max_len}, f)
    print(f"[data] packed {len(blocks):,} blocks = {n_tok:,} tokens -> {cache_path}",
          flush=True)
    return packed


def lora_targets(model):
    """All linear projections, restricted to the language model when the
    checkpoint is multimodal (Gemma 4 has vision/audio towers with the same
    layer names)."""
    suffixes = ("q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj")
    hits = [n for n, _ in model.named_modules() if n.endswith(suffixes)]
    lm = [n for n in hits if "language_model" in n]
    targets = lm or hits
    print(f"[lora] targeting {len(targets)} modules "
          f"(language_model only: {bool(lm)})", flush=True)
    return targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-3-1b-pt")
    ap.add_argument("--data-dir", default=str(DATA))
    ap.add_argument("--max-tokens", type=int, default=20_000_000)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--out", default="runs/gemma3-1b-tamil-lora")
    ap.add_argument("--attn", default="sdpa",
                    choices=["eager", "sdpa", "flash_attention_2"])
    ap.add_argument("--load-4bit", action="store_true",
                    help="QLoRA: load base model in 4-bit NF4")
    ap.add_argument("--pack-only", action="store_true",
                    help="only tokenize/pack the dataset, no training")
    ap.add_argument("--resume", action="store_true",
                    help="resume from the latest checkpoint in --out")
    ap.add_argument("--save-steps", type=int, default=None,
                    help="checkpoint interval in optimizer steps (default: steps//4, min 100)")
    ap.add_argument("--save-limit", type=int, default=2,
                    help="max checkpoints kept on disk")
    ap.add_argument("--init-adapter", default=None,
                    help="continue training from an existing LoRA adapter")
    args = ap.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("USE_HUB_KERNELS", "NO")  # avoid hub kernel fetch stalls
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    cache_name = f"packed_{args.model.replace('/', '_')}_{args.max_len}_{args.max_tokens}"
    train_ds = build_packed_dataset(tok, Path(args.data_dir), args.max_tokens,
                                   args.max_len, cache_name)
    if args.pack_only:
        print("[done] packing only", flush=True)
        return

    print(f"[model] loading {args.model}", flush=True)
    model_kwargs = {}
    cfg = AutoConfig.from_pretrained(args.model)
    multimodal = hasattr(cfg, "text_config") and hasattr(cfg, "audio_config")
    if multimodal and args.attn != "eager":
        # Gemma 4: audio/vision towers only support eager; language model can use sdpa
        cfg.text_config._attn_implementation_internal = args.attn
        for sub in ("audio_config", "vision_config"):
            getattr(cfg, sub)._attn_implementation_internal = "eager"
        model_kwargs["config"] = cfg
    else:
        model_kwargs["attn_implementation"] = args.attn
    if args.load_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        model_kwargs["device_map"] = {"": 0}
    else:
        model_kwargs["dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    if args.load_4bit:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False

    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM",
        target_modules=lora_targets(model),
    )
    if args.init_adapter:
        from peft import PeftModel
        print(f"[lora] continuing from adapter {args.init_adapter}", flush=True)
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, lora)
    model.enable_input_require_grads()  # required for gradient checkpointing + PEFT
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=args.out,
        max_steps=args.steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(10, args.steps // 20),
        logging_steps=10,
        save_steps=args.save_steps or max(100, args.steps // 4),
        save_total_limit=args.save_limit,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0,
        report_to=[],
        seed=42,
    )
    trainer = Trainer(
        model=model, args=targs, train_dataset=train_ds,
        data_collator=DataCollatorForLanguageModeling(tok, mlm=False),
    )
    trainer.train(resume_from_checkpoint=args.resume or None)
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print("[done] adapter saved to", args.out, flush=True)


if __name__ == "__main__":
    main()
