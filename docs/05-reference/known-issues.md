---
title: Known Issues
description: Every real problem this project hit - reboots and shutdowns during training, GPU thrash and VRAM spill, SDPA on multimodal Gemma, HF rate limits and gated repos, CSV field limits, shard overwrites, duplicate PDF merges, PowerShell exit codes, Tamil console mangling, OCR limits, SFT collapse and stale packed caches - each with symptom, cause and fix.
---

# Known Issues

> **In one line:** The complete list of things that actually went wrong in this project - each with the symptom you see, the cause behind it, and the fix that worked.

This is a field guide, not a bug tracker: every row below is a failure this project actually hit. If you hit something that is not here, check the log's last line first, then the [environment](../04-operations/environment.md) and [GPU](../04-operations/gpu-notes.md) pages - most failures are memory, network or console, in that order.

## The table

| Issue | Symptom | Cause | Fix |
|---|---|---|---|
| **Training - Windows Update reboot** | The run disappears mid-progress bar; no traceback (`real_train.log` stops at step 378/1221) | Windows Update restarted the machine; nothing protects the process | Checkpoints are written every `--save-steps` (explicit `50` in the app's jobs; default `max(100, steps//4)`). Rerun the same command with `--resume`: it restores the latest checkpoint from `--out` (weights, optimizer, step). Keep `--out`, model, `--max-len` and `--max-tokens` identical, or you resume into a different setup. `--resume` exists only in `train_lora.py`; `train_sft.py` always starts fresh |
| **Training - unexpected shutdown / power loss** | Log ends abruptly, machine restarted | Crash, power cut or manual shutdown | Same resume path for CPT. `--save-limit` keeps several checkpoints (the app uses 4), so if the newest is unreadable, delete it and resume from the previous one. Never delete `--out` itself. An SFT run has no resume - its checkpoints are for inspection and re-running from scratch |
| **GPU - two trainings at once** | Both runs crawl, or one dies with OOM; `s/it` jumps from tens to hundreds | Both processes pin GPU 0; 16 GB is shared; nothing in the scripts checks | One GPU job at a time - check `nvidia-smi` or the app's running/idle badge and wait for idle. Kill zombie `python.exe` processes after an unclean stop |
| **GPU - VRAM spill at 2048** | No error, but ~20x slower: ~27 s/step becomes ~495-615 s/step; `nvidia-smi` shows shared memory in use | WDDM pages VRAM overflow into system RAM instead of raising OOM | Use `--max-len 1024 --batch-size 1`. Watch `s/it`, not just "it runs". Restart Python after a spill to free reserved memory |
| **GPU - SDPA on multimodal Gemma 4** | Either loading fails with a message that a tower does not support `sdpa` (the audio tower), or the run is ~20x slower | Gemma 4's audio/vision towers only implement eager attention; passing `attn_implementation="sdpa"` at load applies to every sub-config | Use `--attn eager` - what the app's CPT job, all inference scripts and `train_sft.py` do. `train_lora.py` (lines 132-139) can keep `sdpa` for the language model by forcing eager on the towers, but eager is the reliable choice on this card |
| **Network - HF hub kernel fetch 429** | Model load stalls retrying: `HTTP Error 429 ... Rate limited. Waiting 165.0s before retry`; or `ValueError: Kernel repository 'kernels-community/activation' could not verify publisher trust status` | transformers tries to fetch optimized kernels from the HF hub at load; unauthenticated requests are rate-limited, and the kernel repo needs trust | Set `USE_HUB_KERNELS=NO` - every GPU script already does `os.environ.setdefault`. Optionally set `HF_TOKEN` for higher rate limits. Only set `trust_remote_code=True` if you trust the kernel repo |
| **Network - gated Gemma repos** | HTTP 403 / "not authorized" / gated-repo error when downloading `google/gemma-*` | Gemma checkpoints are gated: the Hugging Face account must accept the license | Open the model page on huggingface.co, accept the terms, then `hf auth login` (or set `HF_TOKEN`). Retry the download |
| **Setup - pip kept the CPU torch build** | `torch.cuda.is_available()` is `False`, or the cu128 install prints `Requirement already satisfied: torch ... (2.15.0)` | PyPI's newer CPU build outranks the cu128 index's `2.11.0+cu128` by version number, so pip installs nothing | `pip install --force-reinstall "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128`, then verify `torch.__version__` ends in `+cu128` (evidence: `torch_cuda_install.log`) |
| **Data - CSV 128 KB field limit** | `csv.Error: field larger than field limit (131072)` while reading the news CSVs | Python's `csv` module caps a field at 128 KB by default; news articles exceed it | Call `csv.field_size_limit(2**31 - 1)` before reading - `normalize.py` does; any new CSV reader must too |
| **Data - shard numbering truncation** | A newly written shard silently replaces an old one; the dataset loses documents | `ShardWriter` names the next shard by counting existing `shard_*.jsonl` files and opens it with mode `w`; delete one shard and the count reuses an existing index | Never delete shards in place. If you must remove one, renumber the rest contiguously first, or rebuild from scratch. Keep a backup and cross-check with `verify.py` and the manifest |
| **Data - double PDF merge duplicates** | PDF documents appear twice in `normalized/`; counts in the manifest grow more than expected | `merge_pdf.py` appends `normalized_pdf/` into the main dataset every time it runs; nothing records that it already ran | Run it once per corpus. Back up before merging. If you duplicated, rebuild from a clean copy - the dedupe in `normalize.py` runs per invocation and does not remove documents duplicated across merged files |
| **Windows - PowerShell exit code 1 for stderr** | A red `NativeCommandError` block, yet the log ends `[done] adapter saved ...` and the adapter exists | PowerShell turns anything a native program writes to stderr into an error record; Python warnings (triton, FutureWarning) go to stderr | Judge success by the log's last line and the output files, not the red text or `$LASTEXITCODE`. Or run through `cmd /c`, or redirect `2>&1` into the log |
| **Windows - Tamil mangled in console** | `?` or boxes instead of Tamil; sometimes `UnicodeEncodeError` when printing | The console code page (cp1252) is not UTF-8 | Run `python -X utf8 script.py`, set `chcp 65001`, and use a Tamil-capable font/terminal. Files written as UTF-8 are fine - only the display is lossy |
| **OCR - no Grantha/Brahmi models** | Inscription OCR returns forced Tamil shapes or junk | The installed tessdata has only `eng`, `osd`, `tam`, `tam_best`, `tam_fast`; there is no Grantha or Brahmi model in the project | Use Tesseract for printed Tamil books, not estampages or stone inscriptions. Historic scripts need transcription or a different model (`scan_scripts.py` found 0 Grantha-script/Brahmi characters in this corpus anyway) |
| **OCR - Tamil-only OCR hallucinates Tamil on English pages** | An English page comes back as Tamil-looking words | A single Tamil model tries to map Latin glyphs onto Tamil | Set `OCR_LANG=eng+tam` (or `eng`) for mixed books, or skip `non_tamil` pages using `pdf_extract.py`'s classification. `pdf_ocr.py` OCRs every page of a given PDF regardless of classification |
| **OCR - legacy CID fonts decode to garbage** | Text layer is nonsense (`/CIDFont+F1` in `report.json`); pages classify as `garbage` | Old embedded subset fonts whose character codes are not Unicode | OCR the book instead. `pdf_normalize.py` prefers OCR when both files exist - its comment: `# OCR output wins: legacy-font text layers decode to garbage` |
| **SFT - collapse without answer masking** | After SFT, every prompt gets the same short answer | Training on prompt+answer without masking lets prompt tokens dominate; the model learns the reply shape instead of the task | Mask the prompt labels to `-100` and train only answer tokens + EOS (`train_sft.py`'s `build_dataset`) |
| **Training - packed cache staleness** | Loss looks normal, but the model never sees the new data | The cache key is only `packed_<model>_<max_len>_<max_tokens>`; an existing `dataset_info.json` wins, regardless of `--data-dir` or corpus changes | Delete the matching `data_cache/packed_*` directory (or change `--max-tokens`) after changing data, `--data-dir` or re-normalizing |

## Warnings that are noise, not failures

These appear in almost every run and do not break anything:

| Warning | What it means | Do |
|---|---|---|
| `triton not found; flop counting will not work` | the optional triton package is missing; only FLOP *counting* is affected | ignore - training kernels are unaffected |
| `expandable_segments not supported on this platform` | Windows does not support the allocator flag the scripts set | ignore - the allocator falls back |
| `` `gradient_checkpointing` is deprecated `` / same for `gradient_checkpointing_kwargs` | transformers 5.x renamed the arguments | ignore until the scripts are updated to `activation_checkpointing` |
| `Warning: You are sending unauthenticated requests to the HF Hub` | no `HF_TOKEN` set | set one if you hit rate limits |

## Where the evidence lives

The repo root keeps the original logs; each row above can be traced there:

| Log | Shows |
|---|---|
| `real_train.log`, `real_train_resume*.log` | the interrupted run and three resumes, ~26 s/step |
| `bench_a.log` ... `bench_e.log` | the memory-pressure benchmarks, the 429 kernel failure, `bench_e` at 26.7 s/step |
| `smoke_train.log` | 429 retries during a smoke run |
| `torch_cuda_install.log` | pip saying torch 2.15.0 is "already satisfied" from the cu128 index |
| `chola_cpt.log`, `chola_cpt2.log`, `chola_sft.log`, `sft2.log` | completed runs and their final loss lines |

## Where to next

- [Environment setup](../04-operations/environment.md) - the versions and install commands behind these issues.
- [GPU notes](../04-operations/gpu-notes.md) - the VRAM limits in detail.
- [Training](../02-components/training.md) - the flags mentioned here (`--resume`, `--max-len`, `--save-steps`).
- [PDF pipeline](../02-components/pdf-pipeline.md) - the OCR issues in context.
- [Handbook index](../index.md) - the full reading order.
