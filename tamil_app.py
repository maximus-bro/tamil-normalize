# -*- coding: utf-8 -*-
"""
Tamil epigraphy workbench - one place to run the whole pipeline.

  streamlit run tamil_app.py

Tabs
  Pipeline - data stages as a mini-DAG: each stage knows its inputs/outputs,
             so the UI shows fresh/stale/never-run and "Run stale" re-runs
             only what is out of date.
  Training - launch long GPU jobs in the background (detached), tail their
             logs, stop them. Jobs survive closing the app.
  Chat     - talk to the base model or any trained LoRA adapter.
"""

import ctypes
import glob
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

ROOT = Path(r"C:\Users\akalv\tamil-normalize")
DATA = Path(r"E:\TamilWorks\Tamil\dataset\Grounding Dataset")
MODEL = "google/gemma-4-E2B"
PY = sys.executable
JOBS_FILE = ROOT / "app_jobs.json"

st.set_page_config(page_title="Tamil Epigraphy Workbench", page_icon="\U0001F3DB", layout="wide")

# --------------------------------------------------------------------------
# Mini-DAG: stages with input/output globs (relative to ROOT, recursive)
# --------------------------------------------------------------------------
STAGES = [
    {"id": "dharma-classify", "group": "Data", "title": "DHARMA: classify SII texts",
     "cmd": [PY, "-X", "utf8", "dharma_classify.py"],
     "inputs": ["dharma/south-indian-inscriptions/**/*.xml"],
     "outputs": ["dharma/sii_classified.csv"]},
    {"id": "dharma-extract", "group": "Data", "title": "DHARMA: extract Chola inscriptions (IAST)",
     "cmd": [PY, "-X", "utf8", "dharma_extract.py"],
     "inputs": ["dharma/south-indian-inscriptions/**/*.xml"],
     "outputs": ["dharma/chola_inscriptions.jsonl"]},
    {"id": "add-chola", "group": "Data", "title": "Extend corpus (SII-2 + Big Temple docx)",
     "cmd": [PY, "-X", "utf8", "add_chola.py"],
     "inputs": ["dharma/chola_inscriptions.jsonl", "dharma/sii_classified.csv"],
     "outputs": ["dharma/chola_inscriptions_plus.jsonl"]},
    {"id": "build-mix", "group": "Data", "title": "Mix Chola + general Tamil replay",
     "cmd": [PY, "-X", "utf8", "build_mix.py"],
     "inputs": ["dharma/chola_inscriptions_plus.jsonl"],
     "outputs": ["dharma/mixed/train/mix.jsonl"]},
    {"id": "sft-build", "group": "Data", "title": "Build instruction pairs (SFT)",
     "cmd": [PY, "-X", "utf8", "sft_build.py"],
     "inputs": ["dharma/chola_inscriptions.jsonl"],
     "outputs": ["dharma/chola_sft.jsonl"]},
    {"id": "web-corpus", "group": "Data", "title": "InscriptionSearch: Tamil text corpus",
     "cmd": [PY, "-X", "utf8", "web_build_corpus.py"],
     "inputs": ["web_corpora/inscriptionsearch/**/*.json"],
     "outputs": ["web_corpora/inscriptionsearch_corpus.jsonl"]},
    {"id": "pdf-extract", "group": "PDFs", "title": "PDFs: per-page analysis",
     "cmd": [PY, "-X", "utf8", "pdf_extract.py"],
     "inputs": [str(DATA / "Tamil-Inscriptions-PDF-Corpus" / "*.pdf")],
     "outputs": ["pdf_work/report.json"]},
    {"id": "pdf-ocr", "group": "PDFs", "title": "PDFs: OCR scanned pages (tam_best)",
     "cmd": [PY, "-X", "utf8", "pdf_ocr.py"],
     "inputs": [str(DATA / "Tamil-Inscriptions-PDF-Corpus" / "*.pdf")],
     "outputs": ["pdf_work/*.ocr.jsonl"]},
    {"id": "pdf-normalize", "group": "PDFs", "title": "PDFs: normalize into JSONL corpus",
     "cmd": [PY, "-X", "utf8", "pdf_normalize.py"],
     "inputs": ["pdf_work/*.pages.jsonl", "pdf_work/*.ocr.jsonl"],
     "outputs": [str(DATA / "normalized_pdf" / "manifest.json")]},
]

TRAIN_JOBS = {
    "cpt-extended": {
        "title": "CPT: extended Chola corpus (continue from chola-cpt)",
        "cmd": [PY, "-X", "utf8", "train_lora.py", "--model", MODEL, "--load-4bit",
                "--attn", "eager", "--max-len", "1024", "--max-tokens", "4300000",
                "--steps", "{steps}", "--batch-size", "1", "--grad-accum", "16",
                "--lr", "{lr}", "--lora-r", "16", "--save-steps", "50", "--save-limit", "4",
                "--init-adapter", "runs/gemma4-e2b-chola-cpt",
                "--data-dir", "dharma/mixed", "--out", "runs/gemma4-e2b-chola-cpt2"],
        "steps": 260, "lr": 3e-5,
    },
    "sft": {
        "title": "SFT: instruction tuning (masked loss)",
        "cmd": [PY, "-X", "utf8", "train_sft.py", "--steps", "{steps}", "--lr", "{lr}"],
        "steps": 110, "lr": 2e-5,
    },
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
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


def load_jobs():
    if JOBS_FILE.exists():
        try:
            return json.loads(JOBS_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def save_jobs(jobs):
    JOBS_FILE.write_text(json.dumps(jobs, ensure_ascii=False, indent=1), encoding="utf-8")


def pid_alive(pid):
    if not pid:
        return False
    h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
    if h:
        ctypes.windll.kernel32.CloseHandle(h)
        return True
    return False


def launch(cmd, log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log_path, "w", encoding="utf-8")
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT,
                            creationflags=flags, close_fds=True)
    return proc.pid


def tail(path: Path, n=40):
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except FileNotFoundError:
        return ""


def status_badge(s):
    return {"fresh": "\u2705 fresh", "stale": "\u26a0\ufe0f stale",
            "never": "\u2b55 never run"}[s]


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
st.title("\U0001F3DB Tamil Epigraphy Workbench")
st.caption(f"root: {ROOT}  |  data: {DATA}  |  model: {MODEL}")

tab_pipe, tab_train, tab_chat = st.tabs(["\u2699\ufe0f Pipeline", "\U0001F3CB\ufe0f Training", "\U0001F4AC Chat"])

# ---------------- Pipeline tab ----------------
with tab_pipe:
    st.subheader("Data stages (mini-DAG)")
    st.caption("A stage re-runs only when its inputs are newer than its outputs - "
               "that dependency tracking is what a DAG orchestrator does.")
    statuses = {s["id"]: stage_status(s) for s in STAGES}
    for group in ("Data", "PDFs"):
        st.markdown(f"**{group}**")
        for s in [x for x in STAGES if x["group"] == group]:
            c1, c2, c3 = st.columns([5, 2, 2])
            c1.write(s["title"])
            c2.write(status_badge(statuses[s["id"]]))
            if c3.button("Run", key=f"run-{s['id']}"):
                log = ROOT / "app_logs" / f"{s['id']}_{datetime.now():%Y%m%d_%H%M%S}.log"
                pid = launch(s["cmd"], log)
                st.toast(f"started {s['id']} (pid {pid})")
                st.code(f"log: {log}")
    if st.button("\u25b6 Run all stale stages"):
        for s in STAGES:
            if statuses[s["id"]] != "fresh":
                log = ROOT / "app_logs" / f"{s['id']}_{datetime.now():%Y%m%d_%H%M%S}.log"
                pid = launch(s["cmd"], log)
                st.toast(f"started {s['id']} (pid {pid})")
                break  # one at a time; rerun to launch the next
    logs = sorted((ROOT / "app_logs").glob("*.log"), reverse=True) if (ROOT / "app_logs").exists() else []
    if logs:
        sel = st.selectbox("Recent stage log", [l.name for l in logs[:30]])
        st.code(tail(ROOT / "app_logs" / sel, 60) or "(empty)", language=None)

# ---------------- Training tab ----------------
with tab_train:
    st.subheader("GPU jobs")
    jobs = load_jobs()
    for jid, spec in TRAIN_JOBS.items():
        st.markdown(f"**{spec['title']}**")
        c1, c2, c3, c4 = st.columns([2, 2, 2, 3])
        steps = c1.number_input("steps", 10, 20000, spec["steps"], key=f"steps-{jid}")
        lr = c2.number_input("learning rate", 1e-6, 1e-3, spec["lr"], format="%.0e", key=f"lr-{jid}")
        job = jobs.get(jid, {})
        running = pid_alive(job.get("pid"))
        c3.write("\U0001F7E2 running" if running else "\u26aa idle")
        if c4.button("Launch", key=f"launch-{jid}"):
            cmd = [str(steps) if x == "{steps}" else str(lr) if x == "{lr}" else x
                   for x in spec["cmd"]]
            log = ROOT / "app_logs" / f"{jid}_{datetime.now():%Y%m%d_%H%M%S}.log"
            pid = launch(cmd, log)
            jobs[jid] = {"pid": pid, "log": str(log), "cmd": cmd,
                         "started": datetime.now().isoformat(timespec="seconds")}
            save_jobs(jobs)
            st.toast(f"launched {jid} (pid {pid})")
        if job.get("log"):
            st.caption(f"last job: pid {job.get('pid')} - {job.get('started')}")
            st.code(tail(Path(job["log"]), 25) or "(no output yet)", language=None)
    with st.expander("Adapter checkpoints on disk"):
        runs = ROOT / "runs"
        if runs.exists():
            for d in sorted(runs.iterdir()):
                if d.is_dir():
                    ckpts = sorted(p.name for p in d.glob("checkpoint-*")
                                   if p.name.split("-")[-1].isdigit())
                    st.write(f"{d.name}  -  checkpoints: {', '.join(ckpts) or 'final only'}")

# ---------------- Chat tab ----------------
with tab_chat:
    st.subheader("Talk to the model")
    runs = ROOT / "runs"
    adapters = ["(base model)"] + sorted(
        d.name for d in runs.iterdir()
        if d.is_dir() and (d / "adapter_model.safetensors").exists()) if runs.exists() else ["(base model)"]
    c1, c2, c3, c4 = st.columns([4, 2, 2, 2])
    adapter = c1.selectbox("Adapter", adapters)
    max_new = c2.slider("max new tokens", 16, 512, 120, 8)
    temp = c3.slider("temperature", 0.0, 1.5, 0.7, 0.05)
    rep = c4.slider("repetition penalty", 1.0, 1.5, 1.15, 0.05)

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
