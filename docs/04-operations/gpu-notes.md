---
title: GPU Notes
description: The one GPU in this machine - an NVIDIA RTX 2000 Ada with 16 GB - what was measured to fit, why Windows slows to ~20x instead of erroring when VRAM runs out, bf16 support, and the one-GPU rules that keep training fast.
---

# GPU Notes

> **In one line:** One 16 GB RTX 2000 Ada: 4-bit Gemma 4 E2B fits at sequence 1024 / batch 1 (~27 s per step), but at 2048 Windows spills into shared memory and a step takes ~10 minutes - no error, just a ~20x slowdown.

If **VRAM**, **4-bit**, **bf16** or **gradient checkpointing** are new, the [vocabulary](../00-start-here/vocabulary.md) defines the training terms; this page explains the memory behavior they cause.

## The hardware

| Property | Value |
|---|---|
| GPU | NVIDIA RTX 2000 Ada Generation |
| VRAM | 16 GB (16,380 MiB reported by `nvidia-smi`) |
| Compute capability | 8.9 (Ada Lovelace) |
| Driver | 621.47, CUDA 13.5 capable |
| CUDA runtime in torch | 12.8 (`torch 2.11.0+cu128`) |
| CPU | 28 cores |
| RAM | 31.7 GB |
| Disks | `C:` 477 GB NVMe SSD, `E:` 2 TB HDD |

Verified with:

```powershell
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv
python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), torch.cuda.is_bf16_supported())"
```

The second command prints `NVIDIA RTX 2000 Ada Generation (8, 9) True`.

## What was measured

| Setup | Result | Evidence |
|---|---|---|
| 4-bit Gemma 4 E2B, loaded | 6.28 GB VRAM | measured on this machine |
| Sequence 1024, batch 1, eager attention | ~27 s/step (26.7 average over 10 steps) | `bench_e.log` |
| Sequence 2048, batch 1-2 | ~495-615 s/step | `bench_a.log`, `bench_c.log` |
| Sequence 1024 packed cache, slower configuration | ~580 s/step | `bench_b.log` |
| Real continued-pretraining at 1024 / batch 1 | ~26 s/step | `real_train*.log` |
| bf16 | supported | `torch.cuda.is_bf16_supported()` → `True` |

The 2048 numbers are not errors - same model, same adapter, same optimizer, just spilling. 585 s/step ÷ 27 s/step ≈ 21x, which is the README's "~20x slower". The `bench_b` row is the honest warning: it reused the 1024-token packed cache and was still ~580 s/step, so sequence length alone is not a guarantee - what matters is total memory pressure (sequence length × batch size × activations).

Why the model fits at all: the 4-bit base is 6.28 GB, leaving roughly 9-10 GB of the 16 GB for activations, LoRA gradients and optimizer state, CUDA context and the Windows desktop. At 1024 / batch 1 that fits with headroom; at 2048 the activations grow and the card runs out.

## Why it slows instead of failing: WDDM

Normally an allocation that does not fit in VRAM raises a CUDA out-of-memory error. On Windows it often does not, because the display driver (WDDM) can back GPU allocations with ordinary system RAM - "shared memory" - instead of refusing them. The kernels still run, but every access to a spilled tensor crosses PCIe, which is roughly two orders of magnitude slower than VRAM.

The symptoms together are unmistakable:

| Symptom | What you see |
|---|---|
| No exception | the run keeps going, loss keeps printing |
| Step time explodes | `s/it` jumps from ~27 to hundreds or thousands |
| VRAM full | `nvidia-smi` shows dedicated memory near 16 GB |
| Shared memory in use | `nvidia-smi`'s memory block shows a large "Shared" figure |
| GPU looks busy | utilization is high - it is busy waiting on memory, not computing |

Check with plain `nvidia-smi` (the memory block shows dedicated and shared) or from torch:

```powershell
python -c "import torch; print('allocated', round(torch.cuda.memory_allocated()/2**30, 2), 'reserved', round(torch.cuda.memory_reserved()/2**30, 2), 'GB')"
```

The fix is always to reduce memory, not to wait: halve the sequence length, drop the batch size to 1, close other GPU processes, or restart Python to release a fragmented allocator.

## bf16

The card supports bfloat16 natively (compute capability 8.9). bf16 has the same exponent range as fp32, so training does not need loss scaling. That is why `train_lora.py` and `train_sft.py` use `bf16=True` and `bnb_4bit_compute_dtype=torch.bfloat16`. Do not switch to fp16 on this card without a reason - fp16 has a narrow exponent range and can overflow during training.

## The one-GPU rule

There is exactly one GPU, and every GPU script pins to it: `device_map={"": 0}` in the 4-bit loading paths of `train_lora.py`, `train_sft.py`, `chat.py` and `eval_adapter.py`, and nothing checks whether another process already owns the card. Two processes each holding a 6.28 GB model plus activations on a 16 GB card will fight - both spill, both crawl, or one dies.

- **One training at a time.** Check `nvidia-smi` or the workbench's running/idle badge before launching; wait for idle.
- **Close the chat before training.** The Chat tab (and `chat.py`) load the model into VRAM and keep it there while the page is open. A chat session plus a training run is two models on one card.
- **After an unclean kill**, check `nvidia-smi` for a zombie `python.exe` still holding memory, and kill it before relaunching.
- **Wait between launches** - memory is released when the process exits, but the app's job runner is detached and may still be finishing a checkpoint write.

## Practical rules

| Rule | Why |
|---|---|
| Prefer `--max-len 1024 --batch-size 1` | measured to fit at ~27 s/step |
| Never "just try" 2048 with batch 2 | spills silently and runs ~20x slower |
| Keep 4-bit loading and gradient checkpointing | that is what makes Gemma 4 E2B fit at all |
| One GPU job at a time | 16 GB is shared by every process |
| Close chat / other model tabs during training | each loaded model costs GB |
| Judge a run by `s/it`, not by "it runs" | spill produces no error |
| Leave 1-2 GB headroom | the desktop and CUDA context use VRAM too |
| Restart Python after an OOM or a spilled run | the allocator keeps reserved memory |

## Honest notes

- **The step times are per-step averages** from real logs; the first step includes warmup and is slower, so single-step numbers (`bench_a`'s 585 s) are noisier than the 10-step average in `bench_e`.
- **`expandable_segments:True` is unsupported on Windows** - the training scripts set it, but every run warns and the allocator falls back. Do not count on it to avoid fragmentation.
- **`nvidia-smi`'s "16 GB" is 16,380 MiB**, and not all of it is free for CUDA while the desktop is using the card.

## Where to next

- [Environment setup](environment.md) - install the CUDA stack this page assumes.
- [Training](../02-components/training.md) - the flags (`--max-len`, `--batch-size`, `--load-4bit`) that determine memory use.
- [Known issues](../05-reference/known-issues.md) - the spill, the thrash and the other failures in context.
- [Handbook index](../index.md) - the full reading order.
