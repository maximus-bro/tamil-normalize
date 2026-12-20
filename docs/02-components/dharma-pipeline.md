---
title: DHARMA Pipeline
description: How four small scripts turn DHARMA's TEI XML editions of South Indian inscriptions into a Tamil-script Chola corpus - king matching, the meta.tsv join, edition extraction, IAST cleanup with Aksharamukha - plus what the script scan actually found in the source corpora.
---

# DHARMA Pipeline

> **In one line:** `dharma_classify.py` labels each inscription by dynasty and king, `dharma_extract.py` pulls the edition text out of the XML, converts IAST to Tamil script and keeps the Chola records, `add_chola.py` extends that corpus with unlabeled SII volume 2 texts and the Big Temple Word documents, and `scan_scripts.py` checks which historic scripts the source corpora really contain.

This page follows one branch of the repository: the [DHARMA](../00-start-here/vocabulary.md) XML editions of South Indian inscriptions. DHARMA is the research project that digitizes these inscriptions and publishes them as TEI XML, and the editions are written in [IAST](../00-start-here/vocabulary.md) - Latin letters with diacritics (`ā`, `ī`, `ṣ`, `ś`, ...) - because that is how Sanskrit and Prakrit sounds are written in a Western alphabet. The goal of the branch is the opposite: produce Tamil script JSONL that a language model can train on. Read [Vocabulary](../00-start-here/vocabulary.md) first if any term here is new; it defines every word used below.

## The branch on one page

Solid arrows are data flow performed by code. `sii_classified.csv` feeds `add_chola.py`, and `chola_inscriptions.jsonl` feeds both `add_chola.py` (as the corpus being extended) and the SFT builder later.

```mermaid
flowchart LR
    XML["dharma/**/*.xml<br/>TEI editions"] --> DC["dharma_classify.py<br/>king regex + meta join"]
    META["SII_A_raw/3out/meta.tsv<br/>volume:page:inscription"] --> DC
    DC --> CSV["dharma/sii_classified.csv<br/>id, volume, file, king,<br/>dynasty, lang, script"]
    XML --> DE["dharma_extract.py<br/>keep Chola, walk div edition"]
    DE --> CLEAN["clean_iast()<br/>markers, verse labels, caps"]
    CLEAN --> AK["Aksharamukha<br/>IAST to Tamil"]
    AK --> CI["dharma/chola_inscriptions.jsonl<br/>id, source, king, text"]
    CSV --> AC["add_chola.py"]
    CI --> AC
    DOCX["E: Tamil-Inscriptions-Corpus/*.docx<br/>Tamil already"] --> AC
    AC --> CIP["dharma/chola_inscriptions_plus.jsonl"]
    DOCX --> SS["scan_scripts.py"]
    PDFT["pdf_work/*.text.txt"] --> SS
```

## Where the data comes from

Everything lives under `dharma/` in the repo (`C:\Users\akalv\tamil-normalize\dharma`):

| Path | What it is | Read by |
|---|---|---|
| `south-indian-inscriptions/SII_B_clean/**/*.xml` | Cleaned TEI editions of the SII volumes | `dharma_classify.py` |
| `south-indian-inscriptions/SII_A_raw/3out/meta.tsv` | Tab-separated metadata: one row per text, header `volume:page:inscription  lang  script class  script maturity` | `dharma_classify.py` |
| `south-indian-inscriptions/**/*.xml` plus eight `tfa-*` repos | All TEI editions on disk | `dharma_extract.py` |
| `sii_classified.csv` | Output of `dharma_classify.py` - the king/dynasty/script table | `add_chola.py` |
| `chola_inscriptions.jsonl` | Output of `dharma_extract.py` - the Chola corpus | `add_chola.py`, SFT builder |
| `chola_inscriptions_plus.jsonl` | Output of `add_chola.py` - corpus plus SII02 and docx additions | `build_mix.py` |

A TEI file has two halves that matter here: the **header** (`teiHeader`, containing paragraphs, titles and notes that describe the inscription) and the **body**, where `div type="edition"` holds the actual transcribed text. The king is inferred from header prose; the training text comes from the edition div.

## 1. `dharma_classify.py` - label every text with dynasty and king

The script walks every XML under `SII_B_clean`, reads the header text, and matches Chola king names. It writes one CSV row per file. The king list is ordered "most specific names first", and the first matching pattern wins:

| Label | Regex (exact, from `dharma_classify.py:24-38`) |
|---|---|
| `Rajendra II` | `R[āa]j[ēe]ndra\s+II` |
| `Rajadhiraja` | `R[āa]j[āa]dhir[āa]ja` |
| `Virarajendra` | `V[īi]rar[āa]j[ēe]ndra` |
| `Kulottunga` | `Kul[ōo]ttu[ṅn]ga\|Kulottunga` |
| `Vikrama Chola` | `Vikrama\s*[Cc]h[ōo]` |
| `Rajendra I` | `R[āa]j[ēe]ndra(\s+I\b\|[- ]?Ch\|[\s,.;)]\|$)` |
| `Rajaraja I` | `R[āa]jar[āa]ja(\s+I\b\|[\s,.;)]\|$)` |
| `Aditya I` | `[ĀA]ditya(\s+I\b\|[\s,.;)])` |
| `Parantaka` | `Par[āa]ntaka` |
| `Uttama` | `Uttama` |
| `Arinjaya` | `Ari[ñn]jaya` |
| `Sundara` | `Sundara\s*[Cc]h[ōo]` |
| `Rajaditya` | `R[āa]j[āa]ditya` |

The bracket expressions are there because the source spellings vary: `R[āa]j` matches both `Rāj` and `Raj`, `[ñn]` matches `ñ` or `n`. The trailing groups on `Rajendra I`, `Rajaraja I` and `Aditya I` stop the pattern from matching a longer name - `Rajendra I` must be followed by whitespace, a comma, a parenthesis or end of string (or be `Rajendra Chola`), so `Rajendra II` cannot be mistaken for it. `Rajendra II` is still tested first, because the list order decides ties.

A second regex decides "this is a Chola text even if no king matched":

```python
# dharma_classify.py:39
DYNASTY = re.compile(r"Ch[ōo][ḷl]a|C[ōo]ḻa|Chola")
```

Header prose is collected with a deliberately simple rule - every TEI `<p>`, `<title>` and `<note>` with text, joined by spaces (`header_text`, lines 42-50). No parsing of the header's structure, no distinction between abstract and bibliography.

### The meta.tsv join

Each file name encodes volume, page and inscription number in a pattern like `~DHARMA_INSSIIv01p0i0039`, and `meta_key_from_id` turns that into the key format `meta.tsv` uses:

```python
# dharma_classify.py:53-57
def meta_key_from_id(name):
    m = re.search(r"v(\d+)p(\d+)i(\d+)", name)
    if not m:
        return None
    return f"{int(m.group(1))}:{int(m.group(2))}:{int(m.group(3))}"
```

`v01p0i0039` becomes `1:0:39` - the integers are stripped of leading zeros so they match the `1:24:31` style of `meta.tsv`. The join is an exact dictionary lookup by that string; a miss falls back to `("?", "?")`.

### Output CSV fields

| Column | Source | Meaning |
|---|---|---|
| `id` | `p.stem` | File name without `.xml` |
| `volume` | `p.parent.name` | Parent folder - the volume directory |
| `file` | `str(p)` | Full path, so later scripts can re-open the XML |
| `king` | first matching `KINGS` regex, else `""` | Chola king label |
| `dynasty` | `"chola"` if a king matched or `DYNASTY` matched | Coarse dynasty flag |
| `lang` | `meta.tsv` `lang`, else `"?"` | Language code |
| `script` | `meta.tsv` `script class`, else `"?"` | Script class |

### What the run actually produced

Counted from `dharma/sii_classified.csv` (6,682 data rows plus header):

- **654 of 6,682 texts are Chola** (`dynasty == chola`); the rest are other dynasties.
- Chola rows by king: Kulottunga 189, Parantaka 117, Rajaraja I 116, *(dynasty only, empty king)* 80, Rajendra I 55, Rajadhiraja 25, Vikrama Chola 19, Virarajendra 16, Rajendra II 14, Uttama 13, Aditya I 7, Rajaditya 3.

The honest finding is the metadata join: **6,677 of 6,682 rows have script class `?`** (3 `tamil`, 1 `grantha`, 1 `telugu`), and 6,678 have language `?`. The keys in `meta.tsv` simply do not line up with most file names - for example many names carry `p0` (page 0), and a large part of the XML tree has no row in `meta.tsv` at all. The CSV is therefore good for king labels and almost useless for script metadata. `meta.tsv` is also read with `errors="replace"`, so its own damaged bytes surface as replacement characters (a row can read `n�?gar��` instead of `nāgarī`).

## 2. `dharma_extract.py` - from XML edition to Tamil JSONL

For every XML under every repo directory in `dharma/`, this script repeats the king classification, keeps the text if it is Chola, extracts the edition body, cleans the IAST, and converts it to Tamil script with the [Aksharamukha](https://aksharamukha.appspot.com/) transliteration library. Four conditions must all hold before a record is written:

1. The header matches a king regex **or** the `DYNASTY` regex (`dharma_extract.py:107-110`).
2. The file contains a `div type="edition"` - otherwise `edition_text` returns `""`.
3. The cleaned IAST is at least **40 characters** (`if len(iast) < 40: continue`).
4. Aksharamukha can convert it.

### Extracting the edition body

`edition_text` finds the first edition div, then walks its children recursively, keeping text and tails in document order:

```python
# dharma_extract.py:69-83
    def walk(el):
        if el.tag == TEI + "note" or el.tag == TEI + "label":
            return  # skip editorial notes inside the edition
        if el.text:
            parts.append(el.text)
        for child in el:
            if child.tag == TEI + "lb":
                parts.append("\n")
            else:
                walk(child)
            if child.tail:
                parts.append(child.tail)

    walk(div)
    return "".join(parts)
```

| Line(s) | Code | What it does |
|---|---|---|
| 70-71 | `if el.tag == TEI + "note" ... return` | Drops editorial notes and labels (their *tails* are still kept by the parent loop, lines 79-80) |
| 72-73 | `if el.text: parts.append(el.text)` | Keeps the element's own text |
| 74-78 | `for child in el: ... walk(child)` | Recurses into every child element |
| 75-76 | `if child.tag == TEI + "lb": parts.append("\n")` | A line break in the XML becomes a real newline in the text |
| 79-80 | `if child.tail: parts.append(child.tail)` | Keeps text that follows a child (including after a skipped note) |

### Cleaning the IAST

```python
# dharma_extract.py:86-93
def clean_iast(s):
    s = re.sub(r"⟨[^⟩]*⟩", " ", s)       # editorial markers
    s = re.sub(r"^\s*\d+\.\s+\w+.*$", " ", s, flags=re.M)  # verse labels
    s = re.sub(r"[|∥⁓§*\[\]{}<>]", " ", s)
    for k, v in CAPS.items():
        s = s.replace(k, v)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()
```

| Line(s) | What it removes or changes | Why |
|---|---|---|
| 87 | `⟨...⟩` editorial markers | They are the editors' additions, not the inscription |
| 88 | Lines starting `12. word ...` | Verse labels from the printed edition |
| 89 | `\| ∥ ⁓ § * [ ] { } < >` | Edition punctuation and bracket residue |
| 90-91 | Capital letters via `CAPS` | The edition's ASCII convention for diacritics |
| 92 | Repeated spaces and tabs | Tidy output; **newlines are kept** |

The `CAPS` map is the interesting part - the DHARMA editions write some IAST letters as capital ASCII, and this table restores the diacritic:

| Capital | Becomes | Example |
|---|---|---|
| `T` | `ṭ` | retroflex t |
| `N` | `ṇ` | retroflex n |
| `M` | `ṃ` | anusvara |
| `Ś` | `ś` | palatal sibilant |
| `R` | `ṛ` | vocalic r |
| `L` | `ḷ` | retroflex l |
| `Ṣ` | `ṣ` | retroflex sibilant |
| `H` | `ḥ` | visarga |
| `G` | `ṅ` | velar nasal |

Replacement is character by character over the whole string, so `TH` becomes `ṭḥ` - the table assumes each capital is one independent sound marker.

### IAST to Tamil script

```python
# dharma_extract.py:115
tamil = transliterate.process("IAST", "Tamil", iast)
```

Aksharamukha's Tamil target keeps the letters Tamil otherwise lacks - the module docstring names `ś→ஶ, ṣ→ஷ, j→ஜ, h→ஹ` - because they are the standard Grantha borrowings inside Tamil writing. The code does not configure this; it is the library's Tamil mapping. You can see it in the output: the first record begins `ஶ்ரீதா⁴ம்ன꞉ புருஷோத்தமஸ்ய ...`.

### Output record fields

`dharma/chola_inscriptions.jsonl`, one JSON object per line:

| Field | Value | Example |
|---|---|---|
| `id` | XML file stem | `~DHARMA_INSSIIv01p0i0039` |
| `source` | Repo directory name | `south-indian-inscriptions` |
| `king` | King label, or `"chola-unspecified"` when only the dynasty matched | `Rajaraja` |
| `text` | Tamil-script text after `clean_iast` and Aksharamukha | `ஶ்ரீதா⁴ம்ன꞉ ...` |

### What the run actually produced

From `dharma_extract.log` (a full run of `dharma_extract.py`):

| Repo | Records kept |
|---|---|
| `south-indian-inscriptions` | 1,819 |
| `tfa-tamilnadu-epigraphy` | 110 |
| `tfa-sii-epigraphy` | 65 |
| `tfa-melappaluvur-kilappaluvur-epigraphy` | 36 |
| `tfa-cirkali-epigraphy` | 20 |
| `tfa-tiruvavatuturai-epigraphy` | 12 |
| `tfa-uttiramerur-epigraphy` | 10 |
| `tfa-kotumpalur-epigraphy` | 6 |
| `tfa-pandya-epigraphy` | 5 |
| **Total** | **2,083** |

By king, also from the log: Kulottunga 548, Rajaraja 450, Parantaka 291, Rajendra I 201, chola-unspecified 188, Rajadhiraja 100, Uttama 100, Virarajendra 63, Vikrama Chola 60, Rajendra II 39, Aditya I 22, Sundara 10, Rajaditya 8, Arinjaya 3.

Reading the JSONL itself: 2,083 lines, **3,210,536 Tamil-script characters**, median record 777 characters, longest 52,662.

Two honest notes on the output:

- **Tamil script does not mean Tamil language.** Many editions are Sanskrit, so the Tamil-script output is full of superscript digits standing in for Sanskrit aspirates - `தா⁴` for `dhā`, `ப³` for `ba` - and the visarga is written as `꞉` (U+A789). 1,063 of the 2,083 records contain superscripts (7,592 such characters), and 190 contain the visarga colon.
- **The king label is a header heuristic.** A word like `Uttama` ("best") can occur in a header for other reasons, and a text mentioning two kings gets whichever label is earlier in the list. Treat labels as approximate.

## 3. `add_chola.py` - extend the corpus

`add_chola.py` reads `chola_inscriptions.jsonl`, appends two kinds of records, and writes `chola_inscriptions_plus.jsonl`:

1. **Unlabeled SII volume 2 texts.** It reads `sii_classified.csv`, keeps rows with `volume == "SII02"` and an empty `king`, re-parses each XML, runs the same `edition_text` + `clean_iast`, skips anything under 40 characters, converts to Tamil and labels the record `"Rajaraja-era (SII02)"`. This is a *volume-level* claim: SII volume 2 is the Tanjavur Rajarajesvara temple material of Rajaraja I (the docstring says so), not a per-text header match. The CSV has exactly 84 such unlabeled SII02 rows, and 84 records were added - every one passed the 40-character filter.
2. **Big Temple Word documents.** The user's own Tamil-script transcriptions in `E:\TamilWorks\Tamil\dataset\Grounding Dataset\Tamil-Inscriptions-Corpus\*.docx`, labelled `"Rajaraja"`.

The docx path is where `normalize.py` is reused:

```python
# add_chola.py:49-59
    for p in sorted(DOCX_DIR.glob("*.docx")):
        text = "\n".join(N.dedupe_lines(N.normalize_text(t)) for t in N.iter_docx(p))
        text = N.dedupe_lines(text)
        if len(text) < 100:
            continue
        doc_id = "DOCX_" + p.stem
        if doc_id in seen:
            continue
        rows.append({"id": doc_id, "source": "big-temple-docx",
                     "king": "Rajaraja", "text": text})
        added_docx += 1
```

| Line(s) | What it does |
|---|---|
| 49 | One pass per `.docx` file in the directory |
| 50 | `iter_docx` yields one string per file (all paragraphs joined); `normalize_text` does HTML unescape, mojibake repair, NFC and whitespace cleanup; `dedupe_lines` drops repeated lines |
| 51 | Deduplicates again across the joined result - a second pass can remove lines that became adjacent after the first |
| 52-53 | Skips documents shorter than 100 characters (all 73 files passed) |
| 54-56 | Stable id `DOCX_<stem>`; skips anything already in the corpus |
| 57-58 | Appends with `source: big-temple-docx`, `king: Rajaraja` |

The resulting file has **2,240 records** - 2,083 original + 84 SII02 + 73 docx - and the arithmetic checks out. By source: `south-indian-inscriptions` 1,903 (1,819 + 84), `big-temple-docx` 73, and the eight `tfa-*` repos unchanged (110, 65, 36, 20, 12, 10, 6, 5).

## 4. `scan_scripts.py` - what scripts are really in the corpus

This script does not build training data; it is a measurement. It scans the docx inscription corpus and the PDF text exports in `pdf_work/` and counts characters in five Unicode blocks plus a hand-picked set of "Grantha letters used inside Tamil".

```python
# scan_scripts.py:14-21
RANGES = {
    "Tamil (main)": (0x0B80, 0x0BFF),
    "Grantha script": (0x11300, 0x1137F),
    "Brahmi": (0x11000, 0x1107F),
    "Tamil Supplement": (0x11FC0, 0x11FFF),
    "Old Persian (noise check)": (0x103A0, 0x103DF),
}
GRANTHA_IN_TAMIL = set("\u0b9c\u0bb6\u0bb7\u0bb8\u0bb9\u0bd0" + "\u0bf0\u0bf1\u0bf2")
```

| Range name | Unicode range | What lives there |
|---|---|---|
| Tamil (main) | U+0B80-U+0BFF | The Tamil block - vowels, consonants, vowel signs, and the Grantha letters borrowed into Tamil |
| Grantha script | U+11300-U+1137F | The separate Grantha script block (used for Sanskrit manuscripts in the Tamil country) |
| Brahmi | U+11000-U+1107F | Brahmi, the ancestor script - outside the Basic Multilingual Plane, so 4 bytes per character in UTF-8 |
| Tamil Supplement | U+11FC0-U+11FFF | Symbols such as the Tamil fractions and number signs added later to Unicode |
| Old Persian (noise check) | U+103A0-U+103DF | Deliberately unrelated block - any hit would indicate garbage |

`GRANTHA_IN_TAMIL` is worth reading in full: `ஜ` `ஶ` `ஷ` `ஸ` `ஹ` `ௐ` plus `௰` `௱` `௲`. It is not only the five letters - it also includes the Tamil Om sign and the ten/hundred/thousand number signs, because those are the other non-core characters that appear in Tamil inscriptions.

`classify_text` counts each character in the *first* matching range and separately tallies membership in `GRANTHA_IN_TAMIL` - the two counters are independent, because a Grantha letter inside Tamil text is still a Tamil-block character.

### What the scan actually found

A run of `scan_scripts.py` on this machine, over the 73 `.docx` files and 5 PDF text exports:

| Measure | Result |
|---|---|
| Tamil (main) characters in the docx corpus | 264,954 |
| Grantha letters inside Tamil text | `ஜ` 955, `ஸ` 931, `ஹ` 170, `ஷ` 114 (no `ஶ`, `ௐ`, `௰`, `௱`, `௲`) |
| Characters in the Grantha script block | **0** |
| Characters in the Brahmi block | **0** |
| Characters in the Tamil Supplement block | **0** |
| PDF text exports | `TVA_BOK_0002443` 3,188 grantha-in-Tamil; `TVA_BOK_0011128` 1,768; `கல்வெட்டுச் சொல்லகராதி VVV` 2,615; the other two files are empty; Grantha script and Brahmi 0 everywhere |

So the honest answer to "did the corpus contain historic scripts?" is: **Grantha letters yes, Grantha script no, Brahmi no.** The letters are the borrowed ஜ/ஷ/ஸ/ஹ/ஶ that Tamil writing uses for sounds it lacks; no passage written in the separate Grantha or Brahmi scripts was found. That is consistent with the rest of the toolchain: `pdf_ocr.py` only ever runs Tesseract with `tam_best` (`LANG = os.environ.get("OCR_LANG", "tam_best")`), and the installed tessdata on this machine holds only `eng`, `osd`, `tam`, `tam_best` and `tam_fast` - there is no Grantha or Brahmi OCR model in the project. And the tokenizer used by the Chola training run (`runs/gemma4-e2b-chola-cpt/tokenizer.json`, 262,144 pieces) contains **no token with a Brahmi-block or Grantha-block character**: even if such text arrived it would have no meaningful script token and would degrade to byte-level pieces (U+11000 is 4 UTF-8 bytes) or unknown tokens, never to real letters.

## What can go wrong

- **Tamil characters crash a non-UTF-8 console.** Running `scan_scripts.py` with the Windows default `cp1252` output encoding raises `UnicodeEncodeError: 'charmap' codec can't encode character '\u0b9c'` when it prints the Grantha counts. Set `PYTHONIOENCODING=utf-8` first. The counts themselves are fine - the crash is in printing.
- **Broken XML is skipped silently.** Both `dharma_classify.py` and `dharma_extract.py` catch `ET.ParseError` and `continue`; a malformed edition simply disappears from the output with no count of how many were lost.
- **The meta join almost never hits.** 6,677 of 6,682 CSV rows have `script == "?"` - do not read that column as evidence that almost all inscriptions are in an unknown script. It means `meta.tsv` has no row for that key.
- **Header-based king labels are guesses.** They depend on the prose the editors wrote, not on archaeological dating; `Uttama` in particular is a common word.
- **Volume-level labels are guesses too.** `"Rajaraja-era (SII02)"` and the docx `"Rajaraja"` come from the volume and the file location, not from each text.
- **Hard-coded absolute paths.** `ROOT` is `C:\Users\akalv\tamil-normalize\dharma\...` and `DOCX_DIR` is on `E:` - moving the repo or the dataset breaks the scripts until the constants are edited.
- **Aksharamukha is a third-party dependency.** Without it installed, `dharma_extract.py` fails at import; its IAST-to-Tamil mapping (including Grantha letters) is whatever the installed version does.

## Where to next

- [Vocabulary](../00-start-here/vocabulary.md) - IAST, Grantha letters, JSONL, DHARMA, SII and the rest, defined once.
- [System map](../01-architecture/system-map.md) - where this branch sits in the whole repository.
- [Web corpora](web-corpora.md) - the sibling branch: what was collected from the InscriptionSearch dumps.
- [Quickstart](../00-start-here/quickstart.md) - the shortest path to running something.
- [Handbook index](../index.md) - the full reading order.
