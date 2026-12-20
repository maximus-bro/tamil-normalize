---
title: Workbench app (tamil_app.py)
description: Line-by-line walkthrough of tamil_app.py - the Streamlit workbench over the whole pipeline: the 9-stage mini-DAG and its mtime staleness rule, the 2 GPU training jobs, detached process launching and pid tracking, the 4-bit chat tab, and every way it can fail.
---

# Workbench app (tamil_app.py)

> **In one line:** `tamil_app.py` is a thin Streamlit front end over the repo's existing scripts - it declares 9 data stages and 2 GPU training jobs as commands with input/output globs, shows each stage as fresh/stale/never from file timestamps, launches commands as detached background processes whose logs and pids it tracks on disk, and loads a 4-bit base model plus any LoRA adapter for chat.

If any word below is new, look it up in the [vocabulary](../00-start-here/vocabulary.md) first - this page uses its terms exactly as defined there: *LoRA*, *adapter*, *checkpoint*, *4-bit quantization*, *JSONL*, *manifest*, *token*.

## What the app is - and is not

`tamil_app.py` implements **no** pipeline logic. Every stage and every training job is a command line for a script that already exists (`dharma_classify.py`, `pdf_extract.py`, `train_lora.py`, ...). The app only:

- declares those command lines together with the input/output files they read and write (`STAGES`, `TRAIN_JOBS`),
- compares file modification times to label each stage **fresh / stale / never**,
- starts the commands as background processes and shows their logs,
- keeps a small JSON file of the last launched job pid per training job,
- and, in the chat tab, loads the base model (or a trained adapter) for generation.

All state that matters lives on disk - inputs, outputs, `app_jobs.json`, `app_logs/*.log`, `runs/`. The Streamlit process itself is disposable: kill it and the detached jobs keep running (see [Launching detached jobs](#launching-detached-jobs)).

## How to run it

```powershell
python -m streamlit run tamil_app.py
```

Then open **http://localhost:8501** - the app was verified working there. The module docstring shows the shorter form `streamlit run tamil_app.py`, which is equivalent when the `streamlit` executable is on `PATH`. Run it on the machine the paths point at: the file hard-codes `ROOT` and `DATA` (see [What can go wrong](#what-can-go-wrong)).

Dependencies: `streamlit` to start. The chat tab imports `torch`, `transformers`, `peft` and `bitsandbytes` lazily - only when you press **Load model** - so the pipeline and training tabs work without them, but 4-bit loading needs a CUDA GPU.

The first lines fix where everything lives:

```python
ROOT = Path(r"C:\Users\akalv\tamil-normalize")
DATA = Path(r"E:\TamilWorks\Tamil\dataset\Grounding Dataset")
MODEL = "google/gemma-4-E2B"
PY = sys.executable
JOBS_FILE = ROOT / "app_jobs.json"
```

| Name | Value in code | Used for |
|---|---|---|
| `ROOT` | `C:\Users\akalv\tamil-normalize` | working directory of every launched command; base of every relative glob; where logs and `app_jobs.json` are written |
| `DATA` | `E:\TamilWorks\Tamil\dataset\Grounding Dataset` | inputs of the PDF stages and the output directory of `pdf-normalize` |
| `MODEL` | `google/gemma-4-E2B` | base model in the chat tab, and `--model` for the CPT job |
| `PY` | `sys.executable` | the same Python interpreter that runs Streamlit - so launched scripts see the same installed packages |
| `JOBS_FILE` | `ROOT / "app_jobs.json"` | pid/log/cmd/started record of the last launch of each training job |

The header caption shows all three paths: `root: ... | data: ... | model: ...`.

## Architecture

```mermaid
flowchart TD
    UI["Streamlit UI<br/>Pipeline / Training / Chat tabs"] --> CFG["STAGES (9) and TRAIN_JOBS (2)<br/>cmd lists + input/output globs"]
    CFG --> STATUS["stage_status()<br/>glob files, compare mtimes"]
    STATUS --> UI
    UI --> LAUNCH["launch(cmd, log_path)<br/>subprocess.Popen"]
    LAUNCH --> CHILD["detached child process<br/>DETACHED_PROCESS + CREATE_NEW_PROCESS_GROUP"]
    LAUNCH --> PID["proc.pid"]
    PID --> JOBS["app_jobs.json<br/>pid, log, cmd, started"]
    JOBS --> ALIVE["pid_alive()<br/>OpenProcess"]
    ALIVE --> UI
    CHILD --> LOGS["app_logs/&lt;id&gt;_&lt;timestamp&gt;.log<br/>stdout + stderr"]
    CHILD --> RUNS["runs/<br/>checkpoints and adapters"]
    LOGS --> TAIL["tail() shown in the UI"]
    TAIL --> UI
    RUNS --> CHAT["Chat tab<br/>adapter list, 4-bit load"]
    CHAT --> UI
```

Three tabs are created in one line - `st.tabs(["\u2699\ufe0f Pipeline", "\U0001F3CB\ufe0f Training", "\U0001F4AC Chat"])` - and everything after it runs top to bottom on **every** interaction (that is how Streamlit works, and it shapes the whole design; see [What can go wrong](#what-can-go-wrong)).

## The nine data stages

`STAGES` (lines 39-76) is a list of dicts. Each has an `id`, a `group` (`Data` or `PDFs`), a human `title`, a `cmd`, and `inputs`/`outputs` glob lists. Every `cmd` starts with `[PY, "-X", "utf8", ...]` - the same interpreter, UTF-8 mode, then the script name.

| id | group | script | inputs (glob) | outputs (glob) |
|---|---|---|---|---|
| `dharma-classify` | Data | `dharma_classify.py` | `dharma/south-indian-inscriptions/**/*.xml` | `dharma/sii_classified.csv` |
| `dharma-extract` | Data | `dharma_extract.py` | `dharma/south-indian-inscriptions/**/*.xml` | `dharma/chola_inscriptions.jsonl` |
| `add-chola` | Data | `add_chola.py` | `dharma/chola_inscriptions.jsonl`, `dharma/sii_classified.csv` | `dharma/chola_inscriptions_plus.jsonl` |
| `build-mix` | Data | `build_mix.py` | `dharma/chola_inscriptions_plus.jsonl` | `dharma/mixed/train/mix.jsonl` |
| `sft-build` | Data | `sft_build.py` | `dharma/chola_inscriptions.jsonl` | `dharma/chola_sft.jsonl` |
| `web-corpus` | Data | `web_build_corpus.py` | `web_corpora/inscriptionsearch/**/*.json` | `web_corpora/inscriptionsearch_corpus.jsonl` |
| `pdf-extract` | PDFs | `pdf_extract.py` | `E:\TamilWorks\Tamil\dataset\Grounding Dataset\Tamil-Inscriptions-PDF-Corpus\*.pdf` | `pdf_work/report.json` |
| `pdf-ocr` | PDFs | `pdf_ocr.py` | same PDF glob | `pdf_work/*.ocr.jsonl` |
| `pdf-normalize` | PDFs | `pdf_normalize.py` | `pdf_work/*.pages.jsonl`, `pdf_work/*.ocr.jsonl` | `E:\TamilWorks\Tamil\dataset\Grounding Dataset\normalized_pdf\manifest.json` |

Notes, all from the code:

- Relative globs are joined onto `ROOT`; the PDF input glob and the `pdf-normalize` output are absolute because they are built from `DATA` (`str(DATA / "Tamil-Inscriptions-PDF-Corpus" / "*.pdf")`, `str(DATA / "normalized_pdf" / "manifest.json")`).
- Globbing is `recursive=True`, so `**` spans subdirectories; only files are kept, never directories.
- The titles are captions, not behaviour: `pdf-ocr`'s title says "OCR scanned pages (tam_best)", `pdf-extract`'s says "per-page analysis".

### The dependencies the globs imply

The app never declares "stage B depends on stage A". But the globs line up, so the mini-DAG is readable from them:

| Stage | Consumes output of |
|---|---|
| `add-chola` | `dharma-extract` (`chola_inscriptions.jsonl`) and `dharma-classify` (`sii_classified.csv`) |
| `build-mix` | `add-chola` (`chola_inscriptions_plus.jsonl`) |
| `sft-build` | `dharma-extract` (`chola_inscriptions.jsonl`) |
| `pdf-normalize` | `pdf-extract` (`pdf_work/*.pages.jsonl`) and `pdf-ocr` (`pdf_work/*.ocr.jsonl`) |

One honest mismatch: `pdf-extract` declares only `pdf_work/report.json` as its output, yet `pdf-normalize` consumes `pdf_work/*.pages.jsonl`. A pages file that `pdf-extract` writes is therefore not tracked as one of its outputs, so its staleness badge says nothing about it.

## The two training jobs

`TRAIN_JOBS` (lines 78-94) maps an id to a title, a `cmd` template containing `{steps}` and `{lr}` placeholders, and default values for those placeholders. The UI substitutes the numbers from the two number inputs before launching.

| id | script | key flags the app passes | `steps` | `lr` |
|---|---|---|---|---|
| `cpt-extended` | `train_lora.py` | `--model google/gemma-4-E2B --load-4bit --attn eager --max-len 1024 --max-tokens 4300000 --batch-size 1 --grad-accum 16 --lora-r 16 --save-steps 50 --save-limit 4 --init-adapter runs/gemma4-e2b-chola-cpt --data-dir dharma/mixed --out runs/gemma4-e2b-chola-cpt2` | `260` | `3e-5` |
| `sft` | `train_sft.py` | none beyond the placeholders - `--steps {steps} --lr {lr}` | `110` | `2e-5` |

Titles: "CPT: extended Chola corpus (continue from chola-cpt)" and "SFT: instruction tuning (masked loss)". `--data-dir dharma/mixed` is relative, and it resolves correctly because `launch` runs the child with `cwd=ROOT`. For what the scripts do with these flags, see [Training](training.md).

## How staleness is decided

Two functions, lines 100-115:

```python
def glob_files(pattern: str):
    if os.path.isabs(pattern):
        pat = pattern
    else:
        pat = str(ROOT / pattern)
    return [Path(p) for p in glob.glob(pat, recursive=True) if Path(p).is_file()]


def stage_status(stage):
    ins = [f.stat().st_mtime for pat in stage["inputs"] for f in glob_files(pat)]
    outs = [f.stat().st_mtime for pat in stage["outputs"] for f in glob_files(pat)]
    if not outs:
        return "never"
    if not ins or max(ins) > min(outs):
        return "stale"
    return "fresh"
```

| Line | What it actually does | What fails if it fails |
|---|---|---|
| `if os.path.isabs(pattern)` | absolute globs (`E:\...`) are used as-is, everything else is joined onto `ROOT` | a relative glob would silently search the process's launch directory instead of the repo |
| `glob.glob(pat, recursive=True)` | shell-style match, `**` enabled | an invalid pattern raises `OSError`/`re.error` from `glob` and the tab crashes |
| `if Path(p).is_file()` | drops directories and broken entries | a directory named like an output would otherwise count as an output |
| `f.stat().st_mtime` | seconds since epoch of last modification | a file deleted between glob and stat raises `FileNotFoundError` - the tab crashes |
| `if not outs: return "never"` | no output file matched *any* output glob | - |
| `if not ins or max(ins) > min(outs): return "stale"` | fresh requires inputs to exist and the newest input to be no newer than the oldest output | a stage with outputs but no discoverable inputs can never be fresh |
| `return "fresh"` | every output is at least as new as every input | - |

The rule spelled out exactly:

- **never** - no file matches the output globs. (Whether inputs exist is irrelevant.)
- **stale** - outputs exist, but either no input matches the input globs, or `max(input mtimes) > min(output mtimes)`.
- **fresh** - outputs exist, at least one input exists, and `max(input mtimes) <= min(output mtimes)`.

Two details matter. First, it compares the **newest input** against the **oldest output**: with several outputs, the weakest (oldest) one decides, so a single stale output marks the whole stage stale; a single touched input does the same. Second, equal timestamps count as fresh (`>` is strict). And this is purely file timestamps - content is never hashed, so rewriting a file without changing its mtime is invisible, and a half-written output from a crashed run is "fresh" as long as it is newer than the inputs.

The badges are `{"fresh": "\u2705 fresh", "stale": "\u26a0\ufe0f stale", "never": "\u2b55 never run"}` - note the third reads **never run** even though the status string is `never`.

## Launching detached jobs

Every launch - stage or training - goes through one function (lines 141-147):

```python
def launch(cmd, log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log_path, "w", encoding="utf-8")
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT,
                            creationflags=flags, close_fds=True)
    return proc.pid
```

| Line | What it actually does | What fails if it fails |
|---|---|---|
| `log_path.parent.mkdir(..., exist_ok=True)` | creates `app_logs/` on first launch | - |
| `open(log_path, "w", ...)` | truncates/creates the log and passes the handle to the child, which inherits its own copy and writes to it for its whole life | two launches in the same second share a filename and the second truncates the first log |
| `subprocess.DETACHED_PROCESS` | Windows: the child gets **no console at all** and is not attached to the parent's | the child cannot be stopped by Ctrl+C in the terminal the app runs in |
| `subprocess.CREATE_NEW_PROCESS_GROUP` | the child gets its own process group | console Ctrl+C events in the parent's group would otherwise reach it |
| `cwd=str(ROOT)` | every relative script path and `--data-dir` resolves against the repo root | launching from another directory would break all relative paths |
| `stdout=fh, stderr=subprocess.STDOUT` | both streams go to the one log file | tracebacks are only visible in the log, never in the app |
| `close_fds=True` | other inherited handles are closed | - |

The consequence is the design goal stated in the docstring - "Jobs survive closing the app": the child has no console and no parent-child console relationship, so closing Streamlit, the shell, or the terminal leaves the training process running. The app keeps no live handle to it either; the only record is the pid.

Liveness is checked with Win32 `OpenProcess` (lines 131-138):

```python
def pid_alive(pid):
    if not pid:
        return False
    h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
    if h:
        ctypes.windll.kernel32.CloseHandle(h)
        return True
    return False
```

`0x1000` is `PROCESS_QUERY_LIMITED_INFORMATION`: if the handle opens, a process with that pid exists and is accessible; the handle is closed immediately. It cannot tell *which* process it is - a recycled pid counts as alive.

Training jobs persist `{"pid", "log", "cmd", "started"}` per job id in `app_jobs.json` (`save_jobs` writes `json.dumps(jobs, ensure_ascii=False, indent=1)`; `load_jobs` returns `{}` when the file is missing **or** unparsable as JSON).

## The Pipeline tab

For each group (`Data`, `PDFs`) and each stage, three columns: title, status badge, and a **Run** button keyed `run-<id>`. Pressing it builds a timestamped log path and calls `launch`:

```python
log = ROOT / "app_logs" / f"{s['id']}_{datetime.now():%Y%m%d_%H%M%S}.log"
pid = launch(s["cmd"], log)
st.toast(f"started {s['id']} (pid {pid})")
```

Below the stages sits the batch button (lines 188-194):

```python
if st.button("\u25b6 Run all stale stages"):
    for s in STAGES:
        if statuses[s["id"]] != "fresh":
            log = ROOT / "app_logs" / f"{s['id']}_{datetime.now():%Y%m%d_%H%M%S}.log"
            pid = launch(s["cmd"], log)
            st.toast(f"started {s['id']} (pid {pid})")
            break  # one at a time; rerun to launch the next
```

| Line | What it actually does | What fails if it fails |
|---|---|---|
| `statuses[s["id"]] != "fresh"` | selects both `stale` **and** `never` stages, despite the button saying "stale" | never-run stages are launched too - usually what you want, but the label is imprecise |
| `break` | stops after the first launch | one stage per click; the next click can launch the next stage while the first still runs, so stages can overlap |
| `statuses` | computed once at the top of the tab, before any launch | the badge does not change in the same render; it updates on the next rerun |

Finally, the first 30 of `sorted(app_logs/*.log, reverse=True)` are offered in a selectbox, and the last 60 lines are shown with `st.code(tail(...))`. Sorting is by filename, and filenames embed `%Y%m%d_%H%M%S` - so within one stage id the newest log is first, while across ids the order is alphabetical by id, not chronological.

`tail(path, n=40)` reads the file with `errors="replace"`, splits lines, joins the last `n`; a missing file returns `""`. The UI calls it with `60` for stage logs and `25` for training logs.

## The Training tab

`jobs = load_jobs()` runs on every rerun. For each training job the tab shows:

- a **steps** number input: `st.number_input("steps", 10, 20000, spec["steps"], ...)` - min 10, max 20000, default from `TRAIN_JOBS`,
- a **learning rate** number input: `st.number_input("learning rate", 1e-6, 1e-3, spec["lr"], format="%.0e", ...)` - min `1e-6`, max `1e-3`,
- a running/idle marker: `pid_alive(job.get("pid"))` -> `"\U0001F7E2 running"` or `"\u26aa idle"`,
- a **Launch** button.

Launching substitutes the placeholders and records the job:

```python
cmd = [str(steps) if x == "{steps}" else str(lr) if x == "{lr}" else x
       for x in spec["cmd"]]
log = ROOT / "app_logs" / f"{jid}_{datetime.now():%Y%m%d_%H%M%S}.log"
pid = launch(cmd, log)
jobs[jid] = {"pid": pid, "log": str(log), "cmd": cmd,
             "started": datetime.now().isoformat(timespec="seconds")}
save_jobs(jobs)
```

| Line | What it actually does | What fails if it fails |
|---|---|---|
| the list comprehension | replaces every exact `"{steps}"` / `"{lr}"` element with the widget values as strings | values containing weird formats are impossible - they are numbers |
| `jobs[jid] = {...}` | overwrites the previous record for that id | the pid of an earlier still-running job of the same id is forgotten |
| `save_jobs(jobs)` | rewrites `app_jobs.json` | a write error (file locked) raises; the already-started job is simply not recorded |

Below each job, `st.caption` shows the last job's pid and start time and `st.code(tail(Path(job["log"]), 25))` shows the last 25 log lines.

An expander, **Adapter checkpoints on disk**, lists every directory in `runs/` with its `checkpoint-*` subdirectories (only names whose last `-` segment is a number - `if p.name.split("-")[-1].isdigit()`); a run with no matching checkpoint prints "final only".

Note what is *absent*: there is no **Stop** button, even though the module docstring says the tab can "stop them". Stopping means killing the pid yourself (e.g. `taskkill /PID <pid> /T /F`) - and the pid is only in `app_jobs.json` or Task Manager.

## The Chat tab

The adapter dropdown is built from `runs/`: every directory that contains `adapter_model.safetensors`, plus `(base model)`:

```python
adapters = ["(base model)"] + sorted(
    d.name for d in runs.iterdir()
    if d.is_dir() and (d / "adapter_model.safetensors").exists()) if runs.exists() else ["(base model)"]
```

A checkpoint subdirectory does **not** appear - only a finished adapter does.

Generation is controlled by three sliders (plus one fixed value):

| Control | Range | Default | Step |
|---|---|---|---|
| max new tokens | 16 - 512 | 120 | 8 |
| temperature | 0.0 - 1.5 | 0.7 | 0.05 |
| repetition penalty | 1.0 - 1.5 | 1.15 | 0.05 |
| `top_p` | fixed `0.9` | - | not in the UI |

Loading (lines 246-268):

```python
if st.button("Load model") or st.session_state.get("chat_model"):
    key = (adapter,)
    if st.session_state.get("chat_key") != key:
        with st.spinner(f"loading {MODEL} + {adapter} ... (1-2 min)"):
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
            os.environ.setdefault("USE_HUB_KERNELS", "NO")
            tok = AutoTokenizer.from_pretrained(MODEL)
            model = AutoModelForCausalLM.from_pretrained(
                MODEL,
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True),
                device_map={"": 0}, attn_implementation="eager")
            if adapter != "(base model)":
                model = PeftModel.from_pretrained(model, str(runs / adapter))
            model.config.use_cache = True
            model.eval()
            st.session_state["chat_model"] = (model, tok)
            st.session_state["chat_key"] = key
    model, tok = st.session_state["chat_model"]
```

| Line | What it actually does | What fails if it fails |
|---|---|---|
| `st.button(...) or st.session_state.get("chat_model")` | once a model is loaded, this block re-enters on every rerun | with nothing loaded, nothing happens until the button is pressed |
| `key = (adapter,)` + `chat_key` comparison | reloads when (and only when) the adapter selection changes | there is no unload: switching adapters loads a new model over the old one |
| `os.environ.setdefault("USE_HUB_KERNELS", "NO")` | opts out of hub kernels unless already set | if the environment already says `YES`, the app does not override it |
| `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)` | 4-bit NF4 weights, bf16 compute, double quantization | needs CUDA + `bitsandbytes`; without a GPU the load raises |
| `device_map={"": 0}` | forces everything onto GPU 0 | on a machine whose GPU is not `cuda:0` this is wrong |
| `attn_implementation="eager"` | plain attention implementation (same choice as the CPT job's `--attn eager`) | slower than sdpa, but avoids flash-attention install issues |
| `PeftModel.from_pretrained(model, str(runs / adapter))` | wraps the 4-bit base with the LoRA adapter from `runs/<adapter>` | a half-saved adapter raises here |
| `model.config.use_cache = True` | enables the KV cache | generation is much slower with it off |
| `st.session_state["chat_model"] = (model, tok)` | caches the loaded pair per browser session | a page refresh loses it and you load again (1-2 min) |

`session_state` is the answer to Streamlit's rerun model: the whole script re-executes on every interaction, and without that cache the model would reload each time.

Generation (lines 269-278):

```python
prompt = st.text_area("Prompt", "தஞ்சைப் பெரிய கோயில்")
if st.button("Generate") and prompt.strip():
    import torch
    ids = tok(prompt, return_tensors="pt").to(0)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new,
                             do_sample=temp > 0, temperature=max(temp, 1e-5),
                             top_p=0.9, repetition_penalty=rep,
                             pad_token_id=tok.eos_token_id)
    st.write(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
```

| Line | What it actually does | What fails if it fails |
|---|---|---|
| `prompt.strip()` | refuses empty prompts | whitespace-only prompts are ignored |
| `.to(0)` | moves the ids to GPU 0 | must match `device_map={"": 0}` |
| `do_sample=temp > 0` | temperature 0 means greedy decoding | at 0, `top_p` and the temperature itself have no effect |
| `temperature=max(temp, 1e-5)` | never passes 0 to the sampler | a no-op guard in greedy mode, but avoids a divide-by-zero if you later force sampling |
| `top_p=0.9` | nucleus sampling at 90% | not adjustable in the UI |
| `pad_token_id=tok.eos_token_id` | supplies a pad id when the tokenizer has none | without it, models with no pad token warn or misbehave |
| `out[0][ids["input_ids"].shape[1]:]` | decodes only the newly generated tokens | no truncation of the prompt: a long prompt plus `max_new_tokens` can exceed the context window and raise |

## What can go wrong

- **Two trainings on one GPU.** The running marker is just a `st.write` badge; the **Launch** button is never disabled. Clicking Launch on `sft` while `cpt-extended` runs starts a second CUDA process - both compete for VRAM and one typically dies with CUDA out of memory. Worse, `jobs[jid]` is overwritten, so the first job's pid is lost from `app_jobs.json`.
- **"Run all stale stages" launches one stage per click.** The `break` (line 194) stops the loop after the first launch; the comment says "one at a time; rerun to launch the next". It also does not wait for that job - the next click can start the next stage while the first is still running.
- **Hard-coded paths.** `ROOT` and `DATA` are machine-specific constants. On another machine every glob misses, so every stage shows `never` (no outputs found); a stage whose outputs happen to exist but whose inputs do not shows `stale` instead (`not ins`) - never `fresh`. The PDF stages point at an `E:` drive that may not exist. Nothing warns you - the tabs just look empty or perpetually stale.
- **Streamlit reruns the script on every interaction.** Widgets, statuses and `load_jobs()` are recomputed each time. That is why the chat model is cached in `st.session_state` (keyed by adapter) - and why that cache is per browser session: refresh and you reload the model. The statuses shown in a render were computed *before* the buttons in that same render ran, so a launch never updates its own badge.
- **Killed parent shells leave the detached job running.** `DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP` deliberately severs the job from the app's console. Closing the app or the terminal does not stop training - and the app has no Stop button (despite the docstring's "stop them"), so the only way is to kill the pid from `app_jobs.json` yourself.
- **A corrupt `app_jobs.json` looks like "nothing running".** `load_jobs` swallows `JSONDecodeError` and returns `{}`; every training job then shows idle even while it runs.
- **`pid_alive` cannot identify the process.** It only checks that *some* process with that pid exists. Windows reuses pids; after a job ends, the badge can say running for an unrelated process. Conversely, if the process runs under another user/privilege level, `OpenProcess` can fail and the badge says idle while it runs.
- **Log filenames collide within a second.** Timestamps have one-second resolution and the log is opened with `"w"`; two launches of the same id in the same second truncate the first log.
- **Staleness is mtime-only.** Content edits that preserve mtime are invisible; a crashed stage that wrote partial output is "fresh" if the partial file is newer than the inputs; a stage whose output glob matches an old file stays fresh forever.
- **Windows-only.** `ctypes.windll` and `subprocess.DETACHED_PROCESS`/`CREATE_NEW_PROCESS_GROUP` do not exist on Linux or macOS - the app is written for this Windows machine.
- **The chat tab needs a CUDA GPU and extra packages.** `torch`, `transformers`, `peft` and `bitsandbytes` are imported only at load time, so failures surface inside the spinner, and 4-bit loading requires CUDA. There is no unload button and no CPU fallback.

## Where to next

- [Vocabulary](../00-start-here/vocabulary.md) - every term used here, defined once.
- [Quickstart](../00-start-here/quickstart.md) - the commands this app wraps.
- [System map](../01-architecture/system-map.md) - where the app sits in the whole repo.
- [Training](training.md) - what the two GPU jobs actually train.
- [Handbook index](../index.md) - the full reading order.
