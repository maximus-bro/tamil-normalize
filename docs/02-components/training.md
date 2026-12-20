---
title: Training
description: How tamil-normalize trains adapters - LoRA continued pretraining on packed Tamil blocks with train_lora.py, masked-loss instruction tuning with train_sft.py, the data builders behind them, every flag and default, and how to reproduce or resume a run.
---

# Training

> **In one line:** `train_lora.py` packs Tamil documents into fixed-length token blocks and trains a LoRA adapter (optionally on a 4-bit base model) by plain next-token prediction - continued pretraining - while `train_sft.py` continues that adapter on prompt/answer pairs with the prompt masked out of the loss - instruction tuning.

This page assumes the words *token*, *LoRA*, *4-bit quantization*, *QLoRA*, *checkpoint* and *answer masking* already mean something to you; if not, read the [vocabulary](../00-start-here/vocabulary.md) first. Training is the GPU-heavy end of the pipeline: everything upstream (normalization, DHARMA extraction, mixing, SFT building) exists to produce the JSONL files these two scripts consume. The exact scripts are `train_lora.py` for continued pretraining (CPT) and `train_sft.py` for supervised fine-tuning (SFT).

## Two trainings, two objectives

Both scripts optimize the same mathematical objective - cross-entropy of the next token given the previous ones - but on different targets, and that difference is the whole story:

| | Continued pretraining | Instruction tuning |
|---|---|---|
| Script | `train_lora.py` | `train_sft.py` |
| Training data | Packed raw documents: `normalized/train/*.jsonl` or `dharma/mixed/train/mix.jsonl` | Prompt/answer pairs: `dharma/sft/train/sft.jsonl` by default |
| Tokens that contribute to the loss | Every token in every packed block (`mlm=False` - nothing is masked out) | Only the answer tokens, including the EOS after them |
| What it optimizes for | Predicting the next Tamil token well - the model absorbs the corpus's language, spelling and style | Producing the answer that follows the prompt - the model learns the question → answer behaviour |
| Output | `runs/gemma3-1b-tamil-lora` by default | `runs/gemma4-e2b-chola-sft2` by default |

In plain English: continued pretraining asks "given this text, what comes next?" on everything, so the adapter learns what Tamil text looks like. Instruction tuning asks the same question but only scores the reply, so the adapter learns what a good reply looks like given a question. Both are LoRA runs on a frozen base model, and SFT normally starts from a CPT adapter (`--init-adapter`).

## The training flow

Continued pretraining, as implemented by `train_lora.py`:

```mermaid
flowchart TD
    J["JSONL documents<br/>normalized/train/*.jsonl<br/>or dharma/mixed/train/mix.jsonl"] --> TOK["tokenize each document<br/>add_special_tokens=False"]
    TOK --> EOS["append EOS<br/>one per document"]
    EOS --> BUF["append ids to the token buffer"]
    BUF --> CUT{"buffer >= max_len?"}
    CUT -->|"yes"| BLOCK["cut one max_len block<br/>n_tok += max_len"]
    BLOCK --> CUT
    CUT -->|"no"| BUDGET{"n_tok >= max_tokens?"}
    BUDGET -->|"no, next document"| TOK
    BUDGET -->|"yes"| CACHE["save packed dataset<br/>data_cache/packed_* + summary.json"]
    CACHE --> BASE["load base model<br/>bf16, or 4-bit NF4 with --load-4bit"]
    BASE --> LORA["attach LoRA to q/k/v/o/gate/up/down<br/>or continue an existing adapter"]
    LORA --> TR["Trainer<br/>bf16, gradient accumulation,<br/>gradient checkpointing, cosine LR"]
    TR --> CKPT["checkpoints<br/>runs/OUT/checkpoint-*<br/>save_steps, save_total_limit"]
    TR --> ADAPTER["final adapter<br/>runs/OUT/adapter_model.safetensors"]
```

Instruction tuning replaces the packing stages with prompt/answer splitting and masking:

```mermaid
flowchart LR
    S["JSONL rows<br/>question + ### பதில்: + answer"] --> SP["split on the prompt suffix"]
    SP --> P["prompt ids<br/>labels = -100"]
    SP --> A["answer ids + EOS<br/>labels kept"]
    P --> CAT["concatenate<br/>truncate to max_len"]
    A --> CAT
    CAT --> PAD["PadCollator<br/>pad ids, -100 labels, attention mask"]
    PAD --> SFT["Trainer<br/>loss on answer tokens only"]
    SFT --> AD2["final adapter<br/>runs/gemma4-e2b-chola-sft2"]
```

## Where the training data comes from

Two builders feed the trainers:

**`build_mix.py`** builds the Chola continued-pretraining set (`dharma/mixed/train/mix.jsonl`) from the Chola inscriptions plus a replay slice of ordinary Tamil, so the model does not forget everyday Tamil while specializing on epigraphy. It reads `dharma/chola_inscriptions_plus.jsonl` if present, else `chola_inscriptions.jsonl`, cleans each text (NFC, superscript digits removed, a few punctuation fixes, whitespace collapsed), keeps inscriptions of at least 100 characters, repeats the Chola set `CHOLA_REPEAT = 1` times (the docstring says twice - the constant is the truth), and appends general Tamil documents until `GENERAL_CHARS = 6_300_000` characters (the comment estimates ~2.6M tokens) have been written.

**`sft_build.py`** builds the instruction set (`dharma/chola_sft.jsonl`) from `dharma/chola_inscriptions.jsonl`, with `SEED = 42`, `PROMPT_SUFFIX = "\n### பதில்:\n"` and `GRANTHA = set("ஜஷஸஹஶ")`. Four task types, all in Tamil, answers drawn from the corpus itself:

| # | Task | Prompt asks | Answer |
|---|---|---|---|
| 1 | `script_id` | does this snippet contain Grantha letters? (first 400 chars) | "ஆம்" or "இல்லை", balanced yes/no |
| 2 | `list_grantha` | list the Grantha letters in the text (first 300 chars) | the distinct letters found, or "எதுவுமில்லை" |
| 3 | `continue` | continue the inscription text (cut at a random point) | the next 120 chars |
| 4 | `fill_span` | restore a blanked span (`____` in the middle) | the missing 40 chars |

Note the path drift: `sft_build.py` writes `dharma/chola_sft.jsonl`, but `train_sft.py` defaults `--data` to `dharma/sft/train/sft.jsonl` (which exists on this machine). Pass `--data` explicitly if you want the Chola set.

## Continued pretraining: `train_lora.py`

The module docstring calls it "LoRA continued-pretraining of Gemma 3 1B on the normalized Tamil corpus", and describes the two stages: pack the JSONL shards into fixed-length blocks and cache them, then attach LoRA and train. Two module constants hold the default locations:

| Constant | Value |
|---|---|
| `DATA` | `E:\TamilWorks\Tamil\dataset\Grounding Dataset\normalized` |
| `CACHE` | `C:\Users\akalv\tamil-normalize\data_cache` |

### Every CLI flag

| Flag | Default | What it does |
|---|---|---|
| `--model` | `google/gemma-3-1b-pt` | Hugging Face checkpoint to load; the app's CPT job passes `google/gemma-4-E2B` |
| `--data-dir` | `E:\TamilWorks\Tamil\dataset\Grounding Dataset\normalized` | Corpus root; the packer reads `<data-dir>/train/*.jsonl` |
| `--max-tokens` | `20000000` | Token budget for packing (20M) |
| `--max-len` | `2048` | Length of each packed block |
| `--steps` | `1000` | `max_steps` - optimizer steps, not epochs |
| `--batch-size` | `2` | Per-device train batch size (blocks per micro-batch) |
| `--grad-accum` | `8` | Gradient accumulation steps |
| `--lr` | `1e-4` | Learning rate |
| `--lora-r` | `16` | LoRA rank |
| `--lora-alpha` | `32` | LoRA alpha |
| `--out` | `runs/gemma3-1b-tamil-lora` | Output directory for checkpoints and the final adapter |
| `--attn` | `sdpa` | Attention implementation: `eager`, `sdpa` or `flash_attention_2` |
| `--load-4bit` | off (`store_true`) | QLoRA: load the base in 4-bit NF4 |
| `--pack-only` | off (`store_true`) | Only tokenize/pack/cache, no training |
| `--resume` | off (`store_true`) | Resume from the latest checkpoint in `--out` |
| `--save-steps` | `None` | Checkpoint interval in optimizer steps; effective value is `max(100, steps // 4)` |
| `--save-limit` | `2` | Maximum checkpoints kept on disk (`save_total_limit`) |
| `--init-adapter` | `None` | Continue training from an existing LoRA adapter instead of a fresh one |

The docstring's usage examples are:

```text
python train_lora.py --max-tokens 20000000 --steps 1250
python train_lora.py --max-tokens 20000000 --steps 300 --out runs/smoke
```

Both rely on the defaults, including `--max-len 2048` and `--model google/gemma-3-1b-pt`.

### Stage 1: tokenize, append EOS, pack, cache

The cache is checked first, keyed by model name, block length and token budget:

```python
cache_path = CACHE / cache_name
if (cache_path / "dataset_info.json").exists():
    print(f"[data] reusing cached packed dataset {cache_path}", flush=True)
    return Dataset.load_from_disk(str(cache_path))

files = sorted(str(p) for p in (data_dir / "train").glob("*.jsonl"))
print(f"[data] tokenizing shards ({len(files)} files), budget {max_tokens:,} tokens",
      flush=True)
ds = load_dataset("json", data_files=files, split="train", streaming=True)
```

and the packing loop itself:

```python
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
```

| Lines (train_lora.py) | What happens |
|---|---|
| 37-40 | If `dataset_info.json` exists in the cache directory, load the saved dataset and skip packing entirely |
| 42 | Collect every `*.jsonl` shard under `<data-dir>/train`, sorted |
| 43-44 | Log how many shards and the token budget |
| 45 | Load them as a streaming dataset - documents are read one at a time, never all in RAM |
| 47 | Take the EOS id from the tokenizer |
| 48 | `buffer` holds leftover tokens, `blocks` holds finished blocks, `n_tok` counts packed tokens |
| 49-52 | For each document: tokenize without special tokens, append the ids, then append one EOS |
| 53-56 | While the buffer holds at least `max_len` tokens, cut off one block and count it |
| 57-58 | After each document, stop if the budget is reached |

Three details worth knowing:

- **EOS after every document.** Documents are concatenated into blocks, so the EOS is the only boundary marker; the model learns that a document ends there.
- **Packing wastes nothing.** Blocks are exactly `max_len` tokens, so there is no padding; a document can be split across two blocks. The leftover buffer at the end (shorter than `max_len`) is simply dropped.
- **The budget is checked per document**, not per token, so `n_tok` can overshoot `--max-tokens` by up to a document's worth of blocks.

After packing, the dataset is saved with `save_to_disk`, and a human-readable `summary.json` is written next to it with `{"blocks", "tokens", "max_len"}` - no code reads that summary back; it is for you.

The cache name is built at line 121:

```python
cache_name = f"packed_{args.model.replace('/', '_')}_{args.max_len}_{args.max_tokens}"
```

Notice what is *not* in the key: the data directory and the data itself. See [What can go wrong](#what-can-go-wrong).

### LoRA targets

Every linear projection is a target, but on a multimodal checkpoint only the language model's copies:

```python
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
```

| Lines | What happens |
|---|---|
| 72-75 | The function and its docstring: Gemma 4's vision and audio towers reuse the same layer names, hence the restriction |
| 76-77 | The seven linear-projection suffixes |
| 78 | Every module whose name ends with one of them |
| 79 | Keep only names containing `language_model` |
| 80 | Fall back to all hits if none matched - `lm or hits` |
| 81-82 | Log how many modules and whether the filter applied |
| 83 | Return the list |

| Suffix | Where it sits in a transformer block | Role |
|---|---|---|
| `q_proj` | attention | query projection |
| `k_proj` | attention | key projection |
| `v_proj` | attention | value projection |
| `o_proj` | attention | output projection |
| `gate_proj` | feed-forward (MLP) | gate branch |
| `up_proj` | feed-forward (MLP) | up projection |
| `down_proj` | feed-forward (MLP) | down projection |

The LoRA config itself is `LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=lora_targets(model))` - rank 16 and alpha 32 by default, dropout 0.05, no bias adapters.

### Why 4-bit + LoRA fits a 16 GB card

With `--load-4bit`, the base model is loaded like this:

```python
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
```

| Field | Value | What it does |
|---|---|---|
| `load_in_4bit` | `True` | Store the base weights in 4 bits instead of bf16's 16 |
| `bnb_4bit_quant_type` | `"nf4"` | NormalFloat-4 - a 4-bit grid tuned for normally distributed weights |
| `bnb_4bit_compute_dtype` | `torch.bfloat16` | Matmuls run in bf16 even though the weights are 4-bit |
| `bnb_4bit_use_double_quant` | `True` | Quantize the quantization constants too, saving more memory |
| `device_map` | `{"": 0}` | Pin the whole model to GPU 0 (not a `BitsAndBytesConfig` field, set next to it) |

Why that fits in 16 GB (the card the project targets, per the README):

- **4-bit weights.** The base model takes roughly a quarter of the memory it would in bf16, and double quantization shrinks the per-block constants as well.
- **Frozen base.** Only LoRA matrices get gradients and optimizer state; the base has none. If the whole model were trained in bf16, Adam's per-parameter state would multiply memory.
- **Small adapter.** Rank 16 adapters on seven projection types are a tiny fraction of the base's parameters - `model.print_trainable_parameters()` prints the exact ratio at runtime.
- **Gradient checkpointing.** `prepare_model_for_kbit_training(..., use_gradient_checkpointing=True)` (and `gradient_checkpointing=True` in the arguments) stores only a few activations and recomputes the rest during the backward pass - less memory, more compute. `model.enable_input_require_grads()` is required so gradients flow through a frozen, quantized model with checkpointing.
- **Small micro-batches.** Batch 1-2 with 8-16 accumulation steps gives an effective batch of 16 without holding 16 samples' activations at once.

`train_sft.py` uses the same quantization settings and also pins `device_map={"": 0}`.

### Trainer settings

```python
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
```

| Lines | Argument | Value |
|---|---|---|
| 168 | `output_dir` | `--out` - where checkpoints and the final adapter go |
| 169 | `max_steps` | `--steps` |
| 170 | `per_device_train_batch_size` | `--batch-size` |
| 171 | `gradient_accumulation_steps` | `--grad-accum` |
| 172 | `learning_rate` | `--lr` |
| 173 | `lr_scheduler_type` | `"cosine"` |
| 174 | `warmup_steps` | `max(10, steps // 20)` |
| 175 | `logging_steps` | `10` |
| 176 | `save_steps` | `--save-steps`, else `max(100, steps // 4)` |
| 177 | `save_total_limit` | `--save-limit` (default 2) |
| 178 | `bf16` | mixed-precision training |
| 179-180 | `gradient_checkpointing` | on, with the non-reentrant implementation |
| 181 | `dataloader_num_workers` | `0` (no worker processes) |
| 182 | `report_to` | `[]` (no experiment trackers) |
| 183 | `seed` | `42` |

Before training, `model.config.use_cache = False` disables the generation cache, which is incompatible with gradient checkpointing. The collator is `DataCollatorForLanguageModeling(tok, mlm=False)` - the standard causal-LM next-token loss, with no masking.

### Checkpoints and resume

- Checkpoints are written under `--out` every `save_steps` optimizer steps; `save_total_limit` keeps only the newest ones, so older checkpoints are deleted.
- `--resume` calls `trainer.train(resume_from_checkpoint=args.resume or None)`, i.e. it restores the latest checkpoint from `--out` (weights, optimizer state, step counter). Without it, training starts from the freshly loaded model and adapter.
- After training, `trainer.save_model(args.out)` writes the final adapter (`adapter_model.safetensors`, `adapter_config.json`) plus tokenizer files into `--out`.

## Instruction tuning: `train_sft.py`

Its docstring: "Proper SFT: one instruction pair per sample, loss masked to the answer only." Two constants drive it: `MODEL = "google/gemma-4-E2B"` and `SPLIT = "\n### பதில்:\n"`.

### Every CLI flag

| Flag | Default | What it does |
|---|---|---|
| `--data` | `C:\Users\akalv\tamil-normalize\dharma\sft\train\sft.jsonl` | JSONL with `{"text": "<question>\n### பதில்:\n<answer>"}` |
| `--init-adapter` | `C:\Users\akalv\tamil-normalize\runs\gemma4-e2b-chola-cpt` | Adapter to continue |
| `--out` | `C:\Users\akalv\tamil-normalize\runs\gemma4-e2b-chola-sft2` | Output directory |
| `--max-len` | `1024` | Truncation length for prompt + answer |
| `--steps` | `110` | `max_steps` |
| `--lr` | `2e-5` | Learning rate |
| `--batch-size` | `4` | Per-device train batch size |
| `--grad-accum` | `4` | Gradient accumulation steps |
| `--save-steps` | `30` | Checkpoint interval |

There are no LoRA shape flags here: `train_sft.py` imports `LoraConfig` but never builds one - it continues the adapter at `--init-adapter`, so rank, alpha and targets come from that adapter's `adapter_config.json`.

### Answer masking

This function turns each instruction pair into ids and labels:

```python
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
```

| Lines | What happens |
|---|---|
| 28-29 | Start an empty row list |
| 30-31 | Read the file line by line, parse `text` |
| 32-33 | Skip rows that do not contain the prompt suffix |
| 34 | Split into question and answer on the first suffix only (`maxsplit=1`) |
| 35 | Tokenize the prompt **including** the suffix, so the model sees `### பதில்:` before the answer |
| 36 | Tokenize the answer and append EOS |
| 37 | Concatenate and truncate to `max_len` |
| 38 | Labels: `-100` for every prompt token, real ids for the answer |
| 39-40 | Keep the row only if at least one label survived truncation |
| 41 | Build a dataset from the rows |

The masked-label rule, token region by token region:

| Token region | Label | Contributes to the loss? |
|---|---|---|
| Prompt `q` and the suffix `\n### பதில்:\n` | `-100` | No |
| Answer `a` | the token ids | Yes |
| EOS after the answer | `eos_token_id` | Yes |
| Padding added by `PadCollator` | `-100` | No |

`-100` is the value PyTorch's cross-entropy ignores, so the prompt still conditions the model (it is in `input_ids`, and causally visible), but no gradient flows from predicting it. The model is only rewarded for the answer, and for emitting EOS at the end.

One subtlety: truncation is a single left-to-right cut of `p_ids + a_ids`. If the prompt alone fills `max_len`, the answer is entirely cut and the row is dropped; if it is partially cut, the tail - possibly including EOS - disappears. Long prompts silently lose their ending.

### Padding

Variable-length samples are batched by `PadCollator`:

```python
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
```

| Lines | What happens |
|---|---|
| 45-46 | The collator is constructed with one pad id |
| 49 | Longest sequence in the batch |
| 52-55 | Pad ids with `pad_id`, labels with `-100`, attention mask with `0` |
| 56-57 | Return tensors |

The pad id is `tok.pad_token_id or tok.eos_token_id` (line 109). Unlike `train_lora.py`, `train_sft.py` does not set `tok.pad_token` when it is missing; it just falls back to EOS for padding.

### Hard-coded settings

| Setting | Value | Where |
|---|---|---|
| Base model | `google/gemma-4-E2B` | line 24 |
| Attention | `attn_implementation="eager"` | line 91 |
| Quantization | 4-bit NF4, bf16 compute, double quant | lines 86-88 |
| Device | `device_map={"": 0}` | line 90 |
| Gradient checkpointing | `prepare_model_for_kbit_training(..., use_gradient_checkpointing=True)` | line 92 |
| Adapter | `PeftModel.from_pretrained(..., is_trainable=True)` | line 93 |
| Cache | `use_cache = False` | line 95 |
| Warmup | `max(5, steps // 20)` | line 103 |
| Logging / checkpoint limit | every 5 steps, keep 3 | line 104 |
| Seed | `42` | line 107 |
| Resume | none - `trainer.train()` always starts fresh | line 110 |

## Reproduce a run

`tamil_app.py` launches training through `TRAIN_JOBS`, with `{steps}` and `{lr}` filled from the job defaults (or edited in the UI). These are the exact commands, with the defaults substituted:

```powershell
# Pack only - writes or reuses data_cache/packed_google_gemma-4-E2B_1024_20000000
python -X utf8 train_lora.py --model google/gemma-4-E2B --max-len 1024 --max-tokens 20000000 --pack-only

# The docstring's two examples (defaults: gemma-3-1b-pt, max-len 2048)
python train_lora.py --max-tokens 20000000 --steps 1250
python train_lora.py --max-tokens 20000000 --steps 300 --out runs/smoke

# cpt-extended - exactly what the app's "CPT: extended Chola corpus" job runs
python -X utf8 train_lora.py --model google/gemma-4-E2B --load-4bit --attn eager --max-len 1024 --max-tokens 4300000 --steps 260 --batch-size 1 --grad-accum 16 --lr 3e-5 --lora-r 16 --save-steps 50 --save-limit 4 --init-adapter runs/gemma4-e2b-chola-cpt --data-dir dharma/mixed --out runs/gemma4-e2b-chola-cpt2

# SFT - exactly what the app's "SFT: instruction tuning" job runs
python -X utf8 train_sft.py --steps 110 --lr 2e-5

# Resume the cpt2 run from its latest checkpoint in --out
python -X utf8 train_lora.py --model google/gemma-4-E2B --load-4bit --attn eager --max-len 1024 --max-tokens 4300000 --steps 260 --batch-size 1 --grad-accum 16 --lr 3e-5 --lora-r 16 --save-steps 50 --save-limit 4 --init-adapter runs/gemma4-e2b-chola-cpt --data-dir dharma/mixed --out runs/gemma4-e2b-chola-cpt2 --resume
```

`-X utf8` is the repo's convention for Windows consoles, so Tamil paths and log text are not mangled. For resume, keep every flag that affects the cache key and `--out` identical to the original run; `--resume` reads checkpoints from `--out`.

## The numbers this project measured

Only artifacts are stated here, no scores:

- Adapter directories exist under `runs/` on this machine: `gemma4-e2b-tamil-qlora-20M`, `gemma4-e2b-chola-cpt`, `gemma4-e2b-chola-cpt2`, `gemma4-e2b-chola-sft2` (smoke and benchmark directories also exist).
- Each holds checkpoint folders plus a final adapter (`adapter_model.safetensors`, `adapter_config.json`, tokenizer files, `training_args.bin`). For example `gemma4-e2b-chola-sft2` has `checkpoint-60`, `checkpoint-90`, `checkpoint-110` - the three newest from `--save-steps 30`, `--steps 110` and `save_total_limit=3` - and `gemma4-e2b-chola-cpt2` has `checkpoint-150`, `checkpoint-200`, `checkpoint-250`, `checkpoint-260` - the four newest from `--save-steps 50`, `--steps 260` and `--save-limit 4`.
- `data_cache/` holds packed datasets such as `packed_google_gemma-4-E2B_1024_20000000` and `packed_google_gemma-4-E2B_1024_4300000` - the same cache keys the commands above produce.

No perplexity or loss number is quoted on this page. Evaluation numbers are produced by `eval_adapter.py` and will be documented in the evaluation page (planned: `02-components/evaluation.md`).

## What can go wrong

### VRAM spill at long sequences

`--max-len` defaults to `2048` in `train_lora.py`, with `--batch-size 2`. The project's notes (README, restated in the [vocabulary](../00-start-here/vocabulary.md)) say 4-bit Gemma at sequence length 1024 with batch 1 fits the 16 GB card comfortably, while 2048 spills to shared memory on Windows and becomes about 20x slower. The app's CPT job avoids it by passing `--max-len 1024 --batch-size 1` (and `train_sft.py` defaults to `--max-len 1024`). If a run suddenly crawls with no error, check sequence length and batch size first.

### Two trainings on one GPU

Both trainers pin the model to GPU 0 (`device_map={"": 0}` in the 4-bit path, always in `train_sft.py`), and nothing in the scripts checks whether another process is already using it. The workbench records each job's process id in `app_jobs.json` and shows a running/idle badge, but it does not block a second launch. Two 4-bit trainings on one 16 GB card will compete for the same memory - OOM or spill. Check the badge (or `nvidia-smi`) and wait for idle.

### Wrong LoRA targets on multimodal checkpoints

Gemma 4 has audio and vision towers whose layers reuse the names `q_proj`, `k_proj`, ... - that is exactly why `lora_targets()` filters on `language_model`. But the fallback is `targets = lm or hits`: if a checkpoint's module names do not contain the string `language_model`, the filter silently matches nothing and *every* matching module, towers included, becomes a LoRA target. The log line `[lora] targeting N modules (language_model only: ...)` is the only warning you get - read it. Related: multimodal loading forces `eager` attention on the audio/vision towers (lines 132-137), and `train_sft.py` hard-codes eager attention everywhere.

### Stale packed cache

The cache key is only `packed_<model>_<max_len>_<max_tokens>` (line 121), and any existing `dataset_info.json` wins. Changing `--data-dir` (for example to `dharma/mixed`), re-normalizing the corpus, or rebuilding `mix.jsonl` reuses the old blocks unless the model name, `--max-len` or `--max-tokens` also change. The symptom is nasty because nothing fails: training loss looks normal, but the model never sees the new data. Delete the matching `data_cache/packed_*` directory (or change `--max-tokens`) to force a rebuild.

## Where to next

- [Vocabulary](../00-start-here/vocabulary.md) - every training term used here, defined once.
- [Quickstart](../00-start-here/quickstart.md) - the shortest path to running the workbench and the chat.
- [System map](../01-architecture/system-map.md) - how training connects to the rest of the repo.
- [Handbook index](../index.md) - the full reading order.
