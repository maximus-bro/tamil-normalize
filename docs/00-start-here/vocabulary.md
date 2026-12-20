---
title: Vocabulary
description: Every term this handbook uses - text and Unicode, corpus, epigraphy, machine learning, and this repo's own machinery - defined once in plain English with a real example from tamil-normalize.
---

# Vocabulary

> **In one line:** Every term used anywhere in this handbook, defined once, in the order you need it - no machine learning or Tamil epigraphy knowledge assumed.

This page is organized in five layers that build on each other. Each term is defined *before* it is used inside another definition, so you can read top to bottom. If a later page uses a word you don't know, it is defined here.

## Layer 1 - Text, Unicode and scripts

**Unicode** - the international standard that gives every character of every writing system a number, so two programs on two machines agree on what a character is.
*Analogy: a worldwide phone book with exactly one entry per character.*
In this repo: `normalize.py` treats all text as Unicode strings and expresses the Tamil script as a Unicode range: `TAMIL_RANGE = ("\u0b80", "\u0bff")`.

**Code point** - one of those numbers; written `U+0B85`, it identifies one character position in Unicode.
In this repo: `normalize.py` writes its regexes as code-point ranges - `CTRL_RE` targets control code points `\x00-\x08`, `\x0b`, `\x0c`, `\x0e-\x1f`, `\x7f-\x9f`, while `ZW_RE` targets invisible formatting ones.

**Tamil script** - the writing system used for Tamil; its characters occupy one contiguous Unicode block, U+0B80 to U+0BFF.
In this repo: `normalize.py` counts Tamil characters by keeping only code points in `TAMIL_RANGE` (`tamil_count()` is `NON_TAMIL_RE.sub("", s)`).

**Brahmi** - the ancient Indian script family from which Tamil writing descends; the oldest surviving Tamil writing is Tamil-Brahmi.
In this repo: `scan_scripts.py` scans the project's text files for Brahmi code points (Unicode range `0x11000-0x1107F`) and reports what it finds.

**Grantha letters** - letters of the Grantha script, used in South India for Sanskrit, that appear inside Tamil text for sounds Tamil lacks; this repo counts ஜ ஷ ஸ ஹ ஶ as Grantha.
In this repo: `sft_build.py` defines `GRANTHA = set("ஜஷஸஹஶ")` and builds training pairs like "does this snippet contain Grantha letters?"; `scan_scripts.py` tallies Grantha letters found inside Tamil text.

**NFC normalization** - "Normalization Form C": the canonical spelling of text, chosen so that a character which can be encoded several ways (one code point, or a base plus combining marks) is stored one standard way and equal-looking text compares equal.
*Analogy: everyone agreeing to write "é" the same way instead of two different spellings.*
In this repo: `normalize.py` applies `unicodedata.normalize("NFC", s)` to every document inside `normalize_text()`.

**IAST transliteration** - the International Alphabet of Sanskrit Transliteration: a convention that writes Indic sounds with Latin letters plus diacritics (ā, ī, ṣ, ś, ...) so the text can be displayed in a Western alphabet.
In this repo: `dharma_extract.py` receives text in IAST and converts it to Tamil script with the Aksharamukha library, keeping Grantha letters where the sound needs them.

**Mojibake** - garbled text produced when bytes are decoded with the wrong encoding - typically UTF-8 Tamil read as latin-1/cp1252, which shows Tamil letters as sequences like "à®..." because Tamil UTF-8 bytes start with 0xE0 followed by 0xAE or 0xAF.
*Analogy: reading a letter in one language with a dictionary for another.*
In this repo: `normalize.py`'s `maybe_fix_mojibake()` looks for exactly those markers (`MOJIBAKE_MARKERS = ("à®", "à¯", "â®", "\u00c3\u00a0")`), re-decodes as UTF-8, and keeps the repair only if it yields more Tamil characters.

**Zero-width characters** - code points that take no visible space but can change how text joins or displays (zero-width space, soft hyphen, bidirectional overrides, byte-order mark).
In this repo: `normalize.py`'s `ZW_RE` strips them in `cleanup_ws()`, covering U+00AD, U+200B-U+200F, U+202A-U+202E, U+2060-U+2064, U+2066-U+2069 and U+FEFF.

## Layer 2 - Corpus and data

**Corpus** - a large body of text collected for one purpose (here: text to learn Tamil from).
In this repo: the "Grounding Dataset" is the corpus - articles, news, docx, wiki text and PDFs under `E:\TamilWorks\Tamil\dataset\Grounding Dataset` (see `SRC_ROOT` in `normalize.py`).

**Document** - one unit of text inside a corpus: an article, a news story, one Word document, one wiki page.
In this repo: `normalize.py` treats one line of the article file, one row of the news CSV (comma-separated values), one `.docx` file and one `<doc>...</doc>` block as one document each (`iter_articles`, `iter_news_file`, `iter_docx`, `iter_wiki`).

**JSONL** - "JSON Lines": a file format where every line is one complete JSON object (JSON being a text format of key-value data), so records can be streamed and appended one at a time.
In this repo: `normalize.py` writes one record per line - `{"text": "..."}` - through `ShardWriter.write()`.

**Shard** - one of several files a large dataset is split into so that no single file grows unmanageable.
In this repo: `normalize.py`'s `ShardWriter` rotates to a new `shard_XXXXX.jsonl` once the current file reaches `SHARD_BYTES` (500 MB), inside `normalized/{train,valid,test}/`.

**Manifest** - a small index file recording what a run produced and how it was configured, so completeness can be checked without opening every shard.
In this repo: `normalize.py` writes `normalized/manifest.json` with per-source statistics, the config (minimum length, Tamil ratio, shard size, split rule) and per-split shard counts and byte totals.

**Dedup** - "deduplication": removing repeated text from a corpus. *Exact* dedup drops documents that are identical; *near* dedup drops documents that are merely very similar.
In this repo: `normalize.py` first does exact dedup on the SHA-1 (a hash - a short fixed-length fingerprint) of the whole document, then a cheap near-dup check on the SHA-1 of the first 200 characters (counted as `dup_exact` and `dup_prefix`).

**Split** - dividing a corpus into *train* (what you learn from), *valid* (what you check progress against during development) and *test* (what you hold back for a final honest measurement).
In this repo: `normalize.py` assigns each document by hash - a number out of 10000 from its SHA-1 decides train below 9800, valid below 9900, test otherwise (`TRAIN_PCT, VALID_PCT = 9800, 9900`); the wiki source keeps its official split instead (`forced_split="from_iter"`).

## Layer 3 - Epigraphy

**Inscription** - text engraved on a durable surface (stone wall, pillar, copper plate) and, by extension, its transcription.
In this repo: inscriptions arrive as Word documents (`Tamil-Inscriptions-Corpus/*.docx`), scanned books (`Tamil-Inscriptions-PDF-Corpus/*.pdf`) and XML editions (XML being a tagged text format; `dharma/south-indian-inscriptions/*.xml`), and leave as text in `dharma/chola_inscriptions.jsonl`.

**Estampage** - an ink impression of an inscription, made by pressing damp paper onto the carved stone and inking it, which scholars then read and transcribe.
In this repo: no script mentions estampages - inscription material arrives already transcribed (docx, XML) or as scans of printed books (PDF read by OCR, optical character recognition - software that turns page images into text).

**DHARMA project** - a research project that digitizes South Indian inscriptions and publishes them as XML editions.
In this repo: its files live under `dharma/south-indian-inscriptions/` - the input glob of several commands in `tamil_app.py` - and `dharma_extract.py` converts their IAST text to Tamil script.

**Chola period** - the era of the Chola dynasty, a Tamil empire of South India flourishing roughly from the 9th to the 13th century CE, which left a very large number of Tamil inscriptions.
In this repo: the Chola focus is explicit - a command titled "DHARMA: extract Chola inscriptions (IAST)" in `tamil_app.py`, scripts `add_chola.py` and `build_mix.py` ("Mix Chola + general Tamil replay"), and training runs named `gemma4-e2b-chola-cpt`.

**Rajaraja I** - the Chola king who ruled 985-1014 CE and commissioned the Brihadisvara temple at Thanjavur, the "Big Temple" (தஞ்சைப் பெரிய கோயில்).
In this repo: the corpus includes `THF_TanjoreBigTemple (1).pdf` (listed in `pdf_ocr.py`), the default prompt in `tamil_app.py` is `தஞ்சைப் பெரிய கோயில்`, and `test_sft.py` contains inscription text beginning `ஸ்வஸ்தி ஸ்ரீ ராஜராஜன் ...`.

**SII** - "South Indian Inscriptions", the printed multi-volume series of transcribed South Indian inscriptions, still a standard reference.
In this repo: SII material appears as downloaded HTML (`web_corpora/inscriptionsearch/SII-Inscriptions.html`), an index (`sii_index.json`), an archive.org scan (`archive_org_pdfs/SII_Vol2_Tamil_1916.pdf`) and as the output file `dharma/sii_classified.csv` written by `dharma_classify.py`.

## Layer 4 - Machine learning

**Model** - a mathematical function that turns an input into an output using many adjustable numbers; here a neural network (a network of simple math operations), specifically a large language model of the Gemma family, which reads text and predicts what comes next.
In this repo: `train_lora.py` loads one with `AutoModelForCausalLM.from_pretrained(...)`, defaulting to `google/gemma-3-1b-pt`; the app and `chat.py` use `google/gemma-4-E2B`.

**Parameters** - the adjustable numbers inside a model; "training" means finding good values for them.
In this repo: `train_lora.py` calls `model.print_trainable_parameters()` so you can see how few parameters LoRA actually trains compared to the whole model.

**Token** - one small piece of text - a character, a word, or part of a word - that a model reads as a unit.
In this repo: `train_lora.py` tokenizes each document, appends the end-of-sequence token (`EOS`) after it, and packs the resulting ids into fixed-length blocks.

**Tokenizer** - the tool that cuts raw text into tokens.
In this repo: `train_lora.py` and `chat.py` both build one with `AutoTokenizer.from_pretrained(...)`; `train_lora.py` also sets the padding token to the EOS token if none exists.

**Vocabulary size** - the number of distinct tokens a tokenizer can produce; each token has an integer id in `0 .. vocabulary size - 1`.
In this repo: nothing hardcodes it - `train_lora.py` and `chat.py` take whatever vocabulary the tokenizer checkpoint ships with.

**Batch size** - how many training examples are processed together in one go; here one example is a fixed-length block of tokens.
In this repo: `train_lora.py --batch-size` (default 2) sets `per_device_train_batch_size`.

**Gradient accumulation** - processing several batches one after another and adding up their gradients (the direction in which each parameter should move) before applying a single update - it simulates a larger batch without needing more memory.
In this repo: `train_lora.py --grad-accum` (default 8) maps to `gradient_accumulation_steps`.

**Step** - one parameter update; with batch size `b` and gradient accumulation `g`, one step consumes `b × g` examples.
In this repo: `train_lora.py` trains for exactly `--steps` steps (`max_steps=args.steps`) - with the defaults that is 2 × 8 = 16 blocks per step.

**Learning rate** - the size of the parameter change applied at each step; too large overshoots, too small crawls.
In this repo: `train_lora.py --lr` (default `1e-4`) is passed to `TrainingArguments(learning_rate=...)`, with a cosine schedule and a warmup of `max(10, steps // 20)`.

**Loss** - a single number measuring how wrong the model's predictions are; training adjusts parameters to make it smaller.
In this repo: `train_lora.py` uses `DataCollatorForLanguageModeling(tok, mlm=False)`, i.e. the standard next-token prediction loss; `train_sft.py` uses a masked variant (see *answer masking* below).

**Epoch** - one complete pass over the whole training set.
In this repo: `train_lora.py` counts `--steps`, not epochs (`max_steps=args.steps`), so a run is a fixed number of updates rather than a fixed number of passes.

**Checkpoint** - a saved snapshot of a model's parameters (plus optimizer state) at a moment during training, so you can resume or compare.
In this repo: `train_lora.py` saves every `--save-steps` optimizer steps (default: a quarter of the run, at least 100) and keeps at most `--save-limit` of them; `tamil_app.py` lists `runs/*/checkpoint-*` folders in the Training tab.

**Adapter** - a small set of extra parameters attached to a frozen copy of a big model, so that training only touches the adapter.
In this repo: adapters are PEFT checkpoints under `runs/`; the Chat tab offers any folder containing `adapter_model.safetensors` and loads it with `PeftModel.from_pretrained(...)`.

**LoRA** - "Low-Rank Adaptation": the most common adapter recipe - freeze the original weights and add two small matrices whose product is a low-rank change to a chosen weight matrix.
In this repo: `train_lora.py` attaches LoRA to all linear projections found by `lora_targets()` (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), restricting to the language model when the checkpoint is multimodal (also has vision/audio towers).

**4-bit quantization** - storing each parameter in 4 bits instead of the usual 16 or 32, cutting memory roughly 4-8x at a small cost in numerical precision.
In this repo: `train_lora.py --load-4bit` loads the base model with `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", ...)`; `chat.py` and the Chat tab do the same for inference (generating text from a trained model).

**QLoRA** - LoRA applied on top of a base model loaded in 4-bit quantization: adapter training with a tiny memory footprint.
In this repo: `train_lora.py --load-4bit` together with the LoRA setup is the QLoRA path, and it prepares the quantized model with `prepare_model_for_kbit_training(...)`.

**VRAM** - video random-access memory: the memory on the GPU (graphics card) where model weights and data must fit during training or inference.
In this repo: the README targets an RTX 2000 Ada with 16 GB; 4-bit Gemma at sequence length 1024 with batch 1 fits comfortably, while 2048 makes Windows spill to shared memory (about 20x slower).

**Perplexity** - `exp(loss)`: roughly how many equally likely tokens the model feels it is choosing between; lower is better, and 1 would mean perfect prediction.
In this repo: `eval_adapter.py` computes perplexity on held-out blocks (text the model did not train on) from `normalized/valid/*.jsonl` for both the base model and the fine-tuned adapter.

**Continued pretraining (CPT)** - taking an already trained model and continuing the same next-token prediction training on more (here Tamil) raw text.
In this repo: `train_lora.py` is exactly this - its docstring calls it "LoRA continued-pretraining", and it trains on packed documents, not question-answer pairs.

**Instruction tuning (SFT)** - "supervised fine-tuning": training a model on prompt → answer pairs (the input text and the reply it should produce) so it learns to respond, not merely continue text.
In this repo: `sft_build.py` builds the instruction pairs and `train_sft.py` trains on them; `tamil_app.py` offers the job titled "SFT: instruction tuning (masked loss)".

**Answer masking** - in an SFT example, scoring only the answer tokens in the loss and masking out (ignoring) the prompt tokens.
In this repo: `train_sft.py` sets labels to `-100` on prompt tokens, so only answer tokens (including EOS) contribute to the loss.

## Layer 5 - This repo's machinery

**Pipeline** - a chain of processing steps where each step's output feeds the next.
In this repo: `normalize.py` runs one per document - `html.unescape -> mojibake repair -> NFC -> control/zero-width removal -> whitespace collapse -> line dedup -> quality filter -> exact dedup -> prefix dedup -> split -> shard` - and the Pipeline tab of `tamil_app.py` runs the data-side one.

**Stage** - one step of a pipeline: here one command together with the files it reads and writes.
In this repo: `tamil_app.py` defines nine of them in `STAGES` (e.g. `pdf-ocr` runs `pdf_ocr.py`, reading the PDF corpus and writing `pdf_work/*.ocr.jsonl`).

**DAG** - "directed acyclic graph": nodes joined by one-way arrows with no cycles, the standard way to describe which stage depends on which.
In this repo: the Pipeline tab calls its stage list a "mini-DAG" - each stage declares `inputs` and `outputs` globs, and the app uses them to decide what to re-run; it is a flat list, not a full scheduler.

**Staleness** - the condition of a stage whose outputs are older than its inputs (or missing), meaning it should run again.
In this repo: `stage_status()` in `tamil_app.py` returns `never` (no output), `stale` (no inputs at all, or `max(input mtimes) > min(output mtimes)`) or `fresh`, and the UI badges each stage accordingly.

**Streamlit** - a Python library that turns a script into an interactive web page: each widget call adds a control.
In this repo: `tamil_app.py` is a Streamlit app (`st.tabs`, `st.columns`, `st.button`, ...), started as `streamlit run tamil_app.py`.

## Where to next

- [Quickstart](quickstart.md) - put the vocabulary to work with the shortest real path.
- System map (planned: `01-architecture/system-map.md`) - see how all the pieces described above connect.
