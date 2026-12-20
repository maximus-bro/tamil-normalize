---
title: Evaluation and Chat
description: The three test scripts (eval_adapter.py, test_dharma.py, test_sft.py) and the chat CLI - what each measures, how perplexity is computed and compared base-vs-adapter on identical weights, the exact generation settings, how to reproduce every check, and how to read the results honestly.
---

# Evaluation and Chat

> **In one line:** Four inference-side scripts that answer four different questions about an adapter - is it better than the base model on held-out text, does that hold on an independent inscription edition, does it answer in the format it was trained on, and can I talk to it - and how to read each answer without fooling yourself.

This page covers `eval_adapter.py`, `test_dharma.py`, `test_sft.py` and `chat.py`. None of them trains anything: each loads `google/gemma-4-E2B` in 4-bit, attaches a LoRA adapter, and looks at what comes out. The words used here - **perplexity**, **adapter**, **base model**, **LoRA**, **4-bit quantization**, **token**, **Grantha letters**, **IAST transliteration** - are all defined in the [vocabulary](../00-start-here/vocabulary.md). This page assumes you have read that one; it shows how the terms turn into actual code.

One important framing before the details: the three "test" scripts contain no assertions and no pass/fail verdict. They print numbers and text for a human to read. Judging them is your job, so the last half of this page is about how to do that honestly.

## Shared shape of the four scripts

All four scripts do the same setup, so it is worth seeing it once instead of four times:

- `os.environ.setdefault("USE_HUB_KERNELS", "NO")` is set **before** importing transformers - it avoids stalls while fetching Hugging Face hub kernels.
- The model is always `google/gemma-4-E2B` (the `MODEL` constant in each script).
- The tokenizer comes from `AutoTokenizer.from_pretrained(MODEL)`.
- The base model is loaded 4-bit with `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)`, pinned to the first GPU with `device_map={"": 0}` and `attn_implementation="eager"`.
- The adapter is attached with `PeftModel.from_pretrained(...)` - except in `chat.py --no-adapter`.
- `model.config.use_cache = True` is set after loading, which speeds up generation (the KV cache stores attention keys and values so they are not recomputed for every new token).

That means every script needs a CUDA GPU with enough VRAM for 4-bit Gemma, and every script assumes the model and adapter are already on disk (or cached).

## The three test scripts at a glance

| Script | What it measures | Adapter source | Data used | Output | Command |
|---|---|---|---|---|---|
| `eval_adapter.py` | Perplexity of base vs adapter on held-out Tamil text, plus side-by-side greedy generations | Hard-coded constant `ADAPTER` = `runs\gemma4-e2b-tamil-qlora-20M` | `E:\TamilWorks\Tamil\dataset\Grounding Dataset\normalized\valid\*.jsonl` - up to 40 packed blocks of 1024 tokens - plus 4 built-in Tamil prompts | Console: block count, the `perplexity base=... finetuned=... (+/-%)` line, then base and finetuned text for each prompt | `python eval_adapter.py` |
| `test_dharma.py` | The same perplexity comparison and a continuation, on one independent Chola inscription edition (DHARMA / SII 2.1 - the Tanjavur Big Temple inscription of Rajaraja I) | `sys.argv[1]` if you pass one, else `runs\gemma4-e2b-tamil-qlora-20M` | `dharma_sii21.txt` (IAST romanization), cleaned, converted to Tamil script with Aksharamukha, cut into 1024-token blocks | Console: character counts, a 280-character sample, the perplexity line, base and finetuned continuation. Also **writes** `dharma_sii21_tamil.txt` into the repo root | `python test_dharma.py [adapter-path]` |
| `test_sft.py` | Qualitative probes of an SFT adapter: Grantha detection (yes/no), Grantha listing and inscription continuation, in the exact answer format used during training | Hard-coded constant `ADAPTER` = `runs\gemma4-e2b-chola-sft2` | Four built-in prompts over two built-in snippets (`WITH_GRANTHA`, `WITHOUT_GRANTHA`) | Console: one answer per probe, first 200 characters, newlines shown as ` / ` | `python test_sft.py` |

Note the two different kinds of adapter being tested: `eval_adapter.py` and `test_dharma.py` point by default at a **continued-pretraining** adapter (it learned to continue Tamil text), while `test_sft.py` points at an **instruction-tuned** adapter (it learned to answer after the `### பதில்:` marker). You cannot judge them by the same standard.

## `eval_adapter.py` - is the adapter better than the base?

The module docstring states the contract exactly:

> - Perplexity on held-out Tamil blocks (from the main dataset's valid shards)
> - Side-by-side greedy generations for a few Tamil prompts

and explains the key design decision:

> Loads the base model once (4-bit) and uses `PeftModel.disable_adapter()` for the base-model pass, so both numbers come from identical weights + adapter toggle.

### Step 1 - pack held-out text into blocks

`pack_valid` streams the valid shards (via `load_dataset("json", data_files=files, split="train", streaming=True)`), tokenizes each record's `text` with `add_special_tokens=False`, appends one EOS token after each record, and cuts the running buffer into fixed `MAX_LEN = 1024`-token blocks until it has `N_BLOCKS = 40`. Every block is exactly the same length, which matters for the averaging below.

### Step 2 - the perplexity math

This is the whole function (`eval_adapter.py`, lines 55-63):

```python
def perplexity(model, blocks):
    total, n = 0.0, 0
    with torch.no_grad():
        for b in blocks:
            ids = torch.tensor([b], device=0)
            loss = model(input_ids=ids, labels=ids).loss
            total += loss.item() * ids.numel()
            n += ids.numel()
    return math.exp(total / n)
```

| Line | Code | What it does |
|---|---|---|
| 55 | `def perplexity(model, blocks):` | Takes any model and a list of token-id blocks. |
| 56 | `total, n = 0.0, 0` | Running sum of losses and running count of tokens. |
| 57 | `with torch.no_grad():` | Inference only - no gradients are recorded, which saves memory. |
| 58 | `for b in blocks:` | One block at a time. |
| 59 | `ids = torch.tensor([b], device=0)` | Turns the list of ids into a 1 x 1024 batch tensor on GPU 0. |
| 60 | `loss = model(input_ids=ids, labels=ids).loss` | Feeds the block to the model with the block itself as the labels, so it returns the standard next-token cross-entropy loss. |
| 61 | `total += loss.item() * ids.numel()` | Converts the tensor loss to a Python float and weights it by the number of tokens in the block. |
| 62 | `n += ids.numel()` | Adds those tokens to the denominator. |
| 63 | `return math.exp(total / n)` | Exponentiates the token-weighted average loss. |

In plain English: the loss is the average of `-log p(token)` over the tokens - how surprised the model was, on average, by each next token. Perplexity is `exp` of that average:

```
perplexity = exp( (1 / N) * sum over tokens of -log p(token) )
```

It is the "effective number of equally likely tokens" the model feels it is choosing between. Lower is better; a perfect model would have perplexity 1. Because the blocks are equally long in this script, the weighting changes nothing here - but it is why a short final block in `test_dharma.py` counts proportionally less.

### Step 3 - base vs finetuned on identical weights

The comparison is only a few lines (`eval_adapter.py`, lines 87-91):

```python
    with model.disable_adapter():
        ppl_base = perplexity(model, blocks)
    ppl_ft = perplexity(model, blocks)
    print(f"[eval] perplexity  base={ppl_base:.2f}  finetuned={ppl_ft:.2f} "
          f"({100 * (ppl_ft - ppl_base) / ppl_base:+.1f}%)", flush=True)
```

| Line | Code | What it does |
|---|---|---|
| 87 | `with model.disable_adapter():` | A PEFT context manager: inside the block, the LoRA weights are switched off and the model behaves as the base model. |
| 88 | `ppl_base = perplexity(model, blocks)` | Perplexity of the base model on the blocks. |
| 89 | `ppl_ft = perplexity(model, blocks)` | Adapter is active again (the context has ended) - same weights, same blocks, adapter on. |
| 90-91 | `print(...)` | Prints both values and the percent change relative to the base. |

```mermaid
flowchart LR
    W["one loaded 4-bit model<br/>on GPU 0"] --> OFF["disable_adapter()<br/>base pass = ppl_base"]
    W --> ON["adapter enabled<br/>finetuned pass = ppl_ft"]
```

Why not just load the base model separately? Because two loads could differ in small ways (quantization kernels, device placement, cached weights) and then a difference in perplexity could not be blamed on the adapter. Toggling the adapter on the *same object* removes that doubt: the only thing that changes between the two numbers is the adapter.

The printed percentage is `100 * (ppl_ft - ppl_base) / ppl_base` with a `+` sign forced. So a **negative** percentage means the adapter lowered perplexity - it improved on the base. A positive percentage means it made things worse.

### Step 4 - side-by-side generations

For each of the four built-in prompts (`PROMPTS`, lines 32-37 - bare fragments like `தமிழ்நாட்டின் தலைநகரம்`, "the capital of Tamil Nadu"), the script generates once with the adapter disabled and once with it enabled, and prints both. The prompts are fragments on purpose: this is a base model, so it continues text rather than answering questions.

Generation is greedy: `max_new=48`, `do_sample=False` (lines 66-70). Only the newly generated tokens are decoded (`out[0][ids["input_ids"].shape[1]:]`), with special tokens skipped.

### Reproduce

```powershell
python eval_adapter.py
```

There are no CLI options - adapter and data paths are module constants, so to evaluate a different adapter or dataset you edit `ADAPTER` / `VALID` at the top of the file.

## `test_dharma.py` - does it hold on a new inscription edition?

Where `eval_adapter.py` uses the general Tamil valid split, this script uses a single separate text: a DHARMA edition of the Tanjavur Big Temple inscription, romanized in IAST. "Independent" means a separate text file - not necessarily out-of-domain: the adapter was trained on Chola inscription material, so expect this edition to be in-domain. Its pipeline is: read IAST -> clean it -> transliterate to Tamil script -> perplexity and continuation, base vs adapter.

### Step 1 - clean the DHARMA edition

The edition is not plain text: it has section headings, editorial brackets and capital letters that encode sandhi/uncertain readings. `clean_edition` (lines 33-47) turns it into a clean IAST string:

```python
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
```

| Line | Code | What it does |
|---|---|---|
| 34 | `lines = raw.splitlines()` | Split the file into lines. |
| 35 | `start = next(... "## Edition")` | Find the line that is exactly the `## Edition` heading. If the file has no such heading this raises `StopIteration` - a real failure mode. |
| 37 | `for l in lines[start + 1:]:` | Only the edition body, after the heading. |
| 38-39 | `if l.startswith("## "): break` | Stop at the next section heading. |
| 40 | removes `⟨...⟩` | Editorial marks such as lacunae or supplied readings. |
| 41 | removes verse labels | Lines like `1. Anuṣṭubh` (number, dot, word...) are dropped entirely. |
| 42 | `re.sub(r"[|∥⁓§*\[\]{}]", " ", l)` | Inscription punctuation - pipe, double pipe `∥`, `⁓`, `§`, asterisks, brackets and braces - becomes spaces. |
| 43-44 | `for k, v in CAPS.items(): l = l.replace(k, v)` | Capital letters are DHARMA's encoding of sandhi/uncertain readings; `CAPS` maps them to IAST, e.g. `T` -> `ṭ`, `N` -> `ṇ`, `Ś` -> `ś`, `K` -> `kh`, `C` -> `ch`, `P` -> `ph`. |
| 45-46 | `if l.strip(): out.append(l.strip())` | Drop empty lines and keep the rest. |
| 47 | `return "\n".join(out)` | One cleaned IAST string. |

Note that the capital-letter mapping is applied *after* the punctuation cleanup and blindly to every character - it works because the edition is written in a romanization where capitals carry meaning.

### Step 2 - IAST to Tamil script

```python
    tamil = transliterate.process("IAST", "Tamil", iast)
    open(r"C:\Users\akalv\tamil-normalize\dharma_sii21_tamil.txt",
         "w", encoding="utf-8").write(tamil)
```

Aksharamukha converts the cleaned IAST into Tamil script, and the result is written to `dharma_sii21_tamil.txt` in the repo root - so running the script has a side effect, and you can inspect the converted text afterwards. The script prints the IAST and Tamil character counts and the first 280 Tamil characters as a sanity sample.

### Step 3 - blocks, perplexity, continuation

```python
    ids = tok(tamil, add_special_tokens=False)["input_ids"]
    blocks = [ids[i:i + MAX_LEN] for i in range(0, len(ids) - 32, MAX_LEN)]
```

The whole edition is tokenized once and cut into 1024-token blocks. The `len(ids) - 32` stop margin discards the last few tokens instead of making a tiny final block; the final block can still be shorter than 1024. Then the script reuses the *same* `perplexity` function as `eval_adapter.py` (identical code, lines 50-58), computes base and finetuned values with `disable_adapter()`, and prints the same `base=... finetuned=... (+/-%)` line.

Finally it continues a real inscription formula, `ஸ்வஸ்தி ஸ்ரீ திருமகள் பொலப்`, once with the base and once with the adapter. Unlike `eval_adapter.py`, this generation **samples** (`do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.15`, `max_new=80`) - so two runs can produce different text, and base vs finetuned differences partly reflect random draws, not only the adapter. Keep that in mind when comparing the two outputs.

### Reproduce

```powershell
python test_dharma.py
python test_dharma.py "C:\Users\akalv\tamil-normalize\runs\gemma4-e2b-chola-cpt"
```

`sys.argv[1]`, when present, replaces the default adapter path. Requires `dharma_sii21.txt` in the repo root.

## `test_sft.py` - does the SFT adapter answer in the trained format?

This script probes an instruction-tuned adapter with four prompts and prints the answers. There is no base-model comparison and no perplexity - it is a qualitative check.

### The probes

Two snippets are defined at the top (lines 14-17). `WITH_GRANTHA` is dense with Grantha letters (ஸ, ஜ and ஹ all appear in it); `WITHOUT_GRANTHA` is the plain-text control - with one honest caveat: the royal name இராஜராஜன் in it contains ஜ, which this repo counts as Grantha, so the "no" probe is not perfectly clean:

- `WITH_GRANTHA`: `ஸ்வஸ்தி ஸ்ரீ ராஜராஜன் தஞ்சாவூர் பெரிய கோயிலில் ஜயங்கொண்டான் ஸ்ரீ விமானத்தில் ஹரிஹரன்`
- `WITHOUT_GRANTHA`: `தஞ்சைப் பெரிய கோயில் வடபுறத் திருச்சுற்றில் உள்ள ஒரு தூணில் அமைந்த இச்சாசனம் இராஜராஜனின் ஒருபத்தொன்பதாமாண்டுக்கு முன்னதாக`

The four tests (lines 19-24) are:

| Name | Question asked | Text shown |
|---|---|---|
| `script yes` | `இந்தக் கல்வெட்டு உரையில் கிரந்த எழுத்துகள் உள்ளனவா?` (does this inscription text contain Grantha letters?) | `WITH_GRANTHA` |
| `script no` | the same question | `WITHOUT_GRANTHA` |
| `list grantha` | `இந்த உரையில் உள்ள கிரந்த எழுத்துகளைப் பட்டியலிடு:` (list the Grantha letters in this text) | `WITH_GRANTHA` |
| `continue` | `இந்தக் கல்வெட்டு உரையைத் தொடர்:` (continue this inscription text) | the formula `ஸ்வஸ்தி ஸ்ரீ திருமகள் பொலப்` |

The first two are meant as a matched pair - the same question over a Grantha-heavy text and a plainer one - but they are not a minimal pair: the sentences differ, and the "no" text still contains ஜ. A differing answer is encouraging, not proof; an identical answer is still a red flag.

### Answer masking: why the probe ends with `### பதில்:`

Here is the generation loop (`test_sft.py`, lines 37-46):

```python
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
```

| Line | Code | What it does |
|---|---|---|
| 37 | `for name, q in TESTS:` | Each probe is a label plus a question. |
| 38 | `prompt = q + "\n### பதில்:\n"` | Appends the exact answer marker used in training (`பதில்` = "answer"). |
| 39 | `ids = tok(prompt, return_tensors="pt").to(0)` | Tokenize and move to GPU 0. |
| 40 | `with torch.no_grad():` | Inference only. |
| 41-43 | `model.generate(...)` | Greedy decoding, 40 new tokens, repetition penalty 1.15, EOS as padding. |
| 44 | `tok.decode(out[0][ids["input_ids"].shape[1]:], ...)` | Decode only the new tokens - the prompt is sliced off. |
| 45-46 | `print(...)` | Print the probe name and the answer, stripped, newlines shown as ` / `, truncated to 200 characters. |

The `### பதில்:` marker is not arbitrary. In `train_sft.py` the same string is the separator, and the loss is masked to the answer:

```python
SPLIT = "\n### பதில்:\n"
...
        p_ids = tok(q + SPLIT, add_special_tokens=False)["input_ids"]
        a_ids = tok(a, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        ids = (p_ids + a_ids)[:max_len]
        labels = ([-100] * len(p_ids) + a_ids)[:max_len]
```

`-100` is the value PyTorch's cross-entropy ignores, so prompt tokens contribute nothing to the training loss - only the answer tokens (and the final EOS) are trained. The probe mirrors that setup exactly: same question, same separator, and only the answer side is read back. If the adapter learned the task, the tokens after `### பதில்:` are the answer; if it only learned to copy the prompt, that is immediately visible.

There is one hard-coded path to be aware of: `ADAPTER` is a constant (line 12) and this script has no `--adapter` option. To probe a different adapter, edit the file.

### Reproduce

```powershell
python test_sft.py
```

## `chat.py` - talk to the model

`chat.py` is the interactive counterpart of the probes: the same 4-bit Gemma load, but with a prompt loop instead of fixed tests.

### One-shot vs interactive

- **One-shot:** if `--prompt` is given, the script prints one reply and exits (`if args.prompt: print(reply(args.prompt)); return`).
- **Interactive:** otherwise it prints a banner to *stderr* and loops: read a line with the `\n> ` prompt, generate a reply, repeat. `exit` or `quit` ends the loop, as do Ctrl+C and end-of-file (the `except (EOFError, KeyboardInterrupt): break`).

Despite the name, there is **no conversation memory**: `reply(prompt)` receives only the current line, so each exchange starts fresh. The module docstring is explicit about the model's nature:

> The model is a *base* model continued-pretrained on Tamil text: give it text to continue, not instructions.

With the default adapter that is exactly right. If you point `--adapter` at an SFT adapter, you can get instruction-style answers - but still with no memory of earlier turns.

### All CLI options

| Option | Default | Effect |
|---|---|---|
| `--adapter` | `runs\gemma4-e2b-tamil-qlora-20M` | PEFT adapter directory to load. |
| `--no-adapter` | off | Do not load any adapter - talk to the base Gemma 4 E2B. |
| `--prompt` | `None` | One-shot prompt; when omitted, the interactive loop starts. |
| `--max-new` | `120` | `max_new_tokens`. |
| `--temperature` | `0.7` | Passed as `max(temperature, 1e-5)`; also decides `do_sample = args.temperature > 0`. |
| `--top-p` | `0.9` | Nucleus sampling cutoff. |
| `--rep-penalty` | `1.15` | `repetition_penalty`. |

(`-h` / `--help` is provided by `argparse` automatically.)

### Sampling settings

The generation call (lines 58-64) uses `do_sample=args.temperature > 0`, so the default `0.7` means sampling; `--temperature 0` switches to greedy decoding. `temperature=max(args.temperature, 1e-5)` guarantees a non-zero temperature even when you pass `0`. When sampling is off, `temperature` and `top_p` have no effect, but `repetition_penalty` still applies to greedy decoding. Padding is `tok.pad_token_id or tok.eos_token_id` - note that Python's `or` also treats a pad id of `0` as missing, in which case EOS is used instead.

### Reproduce

```powershell
python chat.py
python chat.py --prompt "தமிழ்நாட்டின் தலைநகரம்"
python chat.py --no-adapter --prompt "தமிழ்நாட்டின் தலைநகரம்"
python chat.py --adapter "C:\Users\akalv\tamil-normalize\runs\gemma4-e2b-chola-sft2" --prompt "இந்த உரையில் உள்ள கிரந்த எழுத்துகளைப் பட்டியலிடு: ஸ்வஸ்தி ஸ்ரீ"
python chat.py --prompt "தமிழ்நாட்டின் தலைநகரம்" --temperature 0 --max-new 60
```

## Generation settings side by side

Every value below is copied from the four scripts. "Not set" means the argument is not passed, so the Hugging Face `generate` default applies.

| Script | Function | `do_sample` | `temperature` | `top_p` | `repetition_penalty` | `max_new_tokens` | Other |
|---|---|---|---|---|---|---|---|
| `eval_adapter.py` | `generate` (lines 66-70) | `False` (greedy) | not set (default 1.0; unused) | not set (default 1.0; unused) | not set (default 1.0) | `48` | Decodes only new tokens, skips specials |
| `test_dharma.py` | `generate` (lines 61-66) | `True` | `0.7` | `0.9` | `1.15` | `80` | Decodes only new tokens, skips specials |
| `test_sft.py` | `model.generate` (lines 41-43) | `False` (greedy) | not set (default 1.0; unused) | not set (default 1.0; unused) | `1.15` | `40` | `pad_token_id=tok.eos_token_id` |
| `chat.py` | `reply` (lines 58-64) | `args.temperature > 0` (True at the default 0.7) | `max(args.temperature, 1e-5)` (0.7 by default) | `args.top_p` (0.9) | `args.rep_penalty` (1.15) | `args.max_new` (120) | `pad_token_id=tok.pad_token_id or tok.eos_token_id` |

## How to read the results honestly

Perplexity is **comparative**. The only meaningful comparison is base vs adapter, computed on the same blocks, by the same script, in the same process:

- Do **not** compare `eval_adapter.py`'s perplexity with `test_dharma.py`'s - different text, different block counts.
- Do **not** compare against numbers from papers or other models - the tokenizer, the 4-bit quantization and the corpus all differ.
- There is no threshold that means "good". The useful signal is the sign and rough size of the percent change, and whether it agrees across the two checks. A lower finetuned perplexity means the adapter predicts this Tamil text better; it says nothing about whether generations are more useful.

The probe outputs are qualitative, and each one is a single sample:

- `test_sft.py` and `eval_adapter.py` are greedy, so with the same weights and prompt they are deterministic - an identical answer across *different* prompts is meaningful evidence of collapse.
- `test_dharma.py` samples (`temperature=0.7`), so its outputs differ between runs; a base-vs-finetuned difference is partly chance.
- One generation per prompt is not evidence on its own - read all four probes together.

**The collapse lesson.** An SFT round can produce the *same* short answer for every probe - the model learns the shape of the reply rather than the task. That happened in this project, and it was fixed by answer masking: training on the full prompt+answer sequence lets the prompt dominate, while masking the prompt (the `-100` labels in `train_sft.py`) makes the model optimize the answer tokens only. If you see every probe answered identically, look for a masking bug before blaming the data.

Finally, this is a base model under the default adapter: odd grammar or a refusal-looking continuation is not necessarily a bug, it is what continued pretraining produces. Judge the adapter against the base output for the same prompt, not against your idea of a chatbot.

### Good vs bad, without numbers

| Check | Good sign | Bad sign |
|---|---|---|
| `eval_adapter.py` perplexity | Finetuned lower than base (negative percent) | Finetuned equal to base (adapter not actually applied), higher, or `nan` |
| `eval_adapter.py` generations | Finetuned Tamil differs from base and follows the prompt's topic | Identical to base on every prompt, empty, or a token repeated forever |
| `test_dharma.py` perplexity | Same as above, on the independent edition | Same as above |
| `test_dharma.py` continuation | Tamil epigraphic continuation in the formula's style | English, empty, or the prompt echoed back |
| `test_sft.py` `script yes` vs `script no` | The two answers differ (yes for the Grantha text, no for the plain one) | The same answer for both - the matched pair is the whole point |
| `test_sft.py` `list grantha` | Lists Grantha letters that actually occur in `WITH_GRANTHA` | Generic prose, or letters that are not in the text |
| `test_sft.py` `continue` | Continues the formula in Tamil | Repeats the prompt, or answers a question nobody asked |
| `chat.py` | A coherent continuation of what you typed | Empty reply, or the same reply regardless of input |

## What can go wrong

### Out of VRAM

4-bit Gemma 4 E2B fits in the 16 GB card comfortably - **one copy at a time**. Each of these scripts loads a full model plus the KV cache for generation. If a training job (or the Streamlit app's chat tab) is already holding the GPU, you get a CUDA out-of-memory error. Close the other job first. The scripts pin everything to GPU 0 with `device_map={"": 0}`, so a second GPU would not help even if you had one. Lowering `--max-new` for `chat.py` reduces the cache slightly; the model itself is the bulk.

Also note that all four scripts assume a CUDA GPU: they request 4-bit bitsandbytes quantization and pin tensors to device 0, so there is no CPU path.

### Adapter path wrong or missing

`eval_adapter.py` and `test_sft.py` take the adapter from a hard-coded constant, `test_dharma.py` from `sys.argv[1]`, and `chat.py` from `--adapter`. If the path does not point at a PEFT adapter directory (the kind that contains `adapter_config.json` and `adapter_model.safetensors`), `PeftModel.from_pretrained` fails at load time. Symptoms: an OSError/HF error mentioning the adapter files, or - worse - a run that loads an old checkpoint you forgot about. Check the path before reading any results; a stale adapter makes every number meaningless.

### Console mangles Tamil

On Windows PowerShell, Tamil printed to the console often comes out as `?` or raises `UnicodeEncodeError` - this project's captured `.log` files show exactly that, question marks where Tamil should be. The text is not corrupted in the model or in files written with `encoding="utf-8"` (like `dharma_sii21_tamil.txt`); only the display/capture is lossy. Fixes that help: run with UTF-8 mode (`python -X utf8 script.py`), set the code page (`chcp 65001`), and use a terminal and font that have Tamil glyphs (Windows Terminal with Nirmala UI or Noto Sans Tamil). If a log looks like `????`, re-run with UTF-8 rather than assuming the model produced garbage.

### Zero blocks - a division by zero, not a bad score

`pack_valid` returns an empty list if the valid glob matches nothing (wrong `E:` path, unmounted drive, empty shards), and `test_dharma.py` produces no blocks if the converted edition is shorter than 32 tokens. `perplexity` then does `math.exp(total / n)` with `n = 0` and raises `ZeroDivisionError`. The warning sign is the block-count line printing `[eval] 0 valid blocks x 1024 tokens` (or `[eval] 0 blocks x 1024 tokens from the DHARMA edition`) - fix the data path, don't read it as a score.

### DHARMA source missing or malformed

`test_dharma.py` opens `dharma_sii21.txt` directly (`FileNotFoundError` if absent), and `clean_edition`'s `next(...)` raises `StopIteration` if the file has no `## Edition` heading. Both fail before any model work - check the input file first.

## Where to next

- [Vocabulary](../00-start-here/vocabulary.md) - every term used here, defined once in plain English.
- [Quickstart](../00-start-here/quickstart.md) - the shortest path to running things.
- [System map](../01-architecture/system-map.md) - how these scripts fit into the whole repo.
- [Handbook index](../index.md) - the full reading order.
