# LN-Audiobook: Build Spec for a Coding Agent

You are a coding agent building a local, modular pipeline that turns an English light-novel PDF or EPUB into Vietnamese audiobook chapters.

**Pipeline:** PDF/EPUB → page images → OCR (VLM) → clean text → chapters → glossary → EN→VI translation → speech-ready text → Vietnamese TTS with voice cloning → chapter audio files.

Read this whole file before doing anything. Work in the milestones in section 11, in order. Do not skip ahead.

---

## 0. Rules of engagement

1. **Ask before assuming.** Section 12 lists questions. Ask them at the start, in one message, and wait for answers.
2. **Verify, don't invent.** Library APIs, model names, CLI flags and runtime support change. Before using any tool, read its current README or `--help`, or run a 10-line smoke test. If something in this spec conflicts with reality, trust reality, tell the user, and adapt.
3. **Tell the user before:** downloading more than 2 GB in total, using `sudo`, installing system packages, or deleting anything.
4. **Pin versions.** Record exact versions in lockfiles (`conda env export --from-history` plus `pip freeze`) and in `docs/ENVIRONMENT.md`.
5. **Commit at the end of every milestone** with a clear message. `models/`, `work/`, audio and book files must be in `.gitignore`. Never commit book content or reference voice clips.
6. **Everything must be resumable and idempotent.** Re-running a stage on unchanged input must be a no-op (see section 5).
7. **Test as you go.** Each stage gets at least one unit test with a tiny fixture, plus the milestone acceptance check in section 11.
8. **Keep it simple.** Plain Python, a CLI first, and no web framework until the milestone that needs it. Do not add dependencies without a reason.
9. **Scope and ethics.** This is for the user's personal listening. Only clone voices the user owns or has consent to use. Do not add features for impersonating real people.

---

## 1. Target machine (verify in Phase 0, do not trust blindly)

- Home server. 32 GB RAM. NVIDIA RTX 5060 Ti with 16 GB VRAM.
- 50-series (Blackwell) GPUs need recent CUDA and a PyTorch build that supports them. Check `nvidia-smi`, the driver version, and which PyTorch CUDA wheel works. Do not assume older wheels will run.
- Only one heavy GPU model should be loaded at a time unless you measure that two fit.

**Phase 0 probe.** Run and report: `nvidia-smi`, `nvcc --version` if present, `lscpu`, `free -h`, `df -h` (free disk where models and work files will live), OS and kernel, `conda --version`, `ffmpeg -version`, `git --version`. Then summarize the findings and ask the user about anything missing. Ask the user before installing anything system-wide.

---

## 2. Architecture

**Principle:** every heavy model runs as its own **local HTTP service** with an OpenAI-compatible API, in its own **conda environment**. The orchestrator is plain Python and talks to the services over HTTP. This avoids dependency conflicts between PyTorch, vLLM, llama.cpp and the TTS library, and lets you swap models by changing a config line.

```
┌──────────────────────── orchestrator (env: lnab) ───────────────────────┐
│ CLI · stage runner · state DB · glossary · checks · audio post-process │
└───────┬───────────────────────┬───────────────────────┬─────────────────┘
        │ HTTP                  │ HTTP                  │ HTTP
  [LLM/VLM server]        (same server, or         [TTS server]
  env: lnab-llm           swapped sequentially)    env: lnab-tts
  Qwen3.5 4B/9B           OCR + glossary +         VieNeu-TTS v3 Turbo
  4-bit GGUF or AWQ       translation + tagging    OpenAI-style /v1/audio/speech
```

**Conda environments** (names are suggestions):
- `lnab`: orchestrator. Python 3.11 or 3.12, `pymupdf`, `ebooklib`, `beautifulsoup4`, `pydantic`, `pyyaml`, `typer`, `httpx`, `rich`, `pytest`, `pydub` or direct `ffmpeg` calls.
- `lnab-llm`: serves Qwen3.5 (OCR and text). Choose the runtime in Phase 0.
- `lnab-tts`: VieNeu-TTS and its own dependencies.

**Runtime choice for the LLM/VLM server.** Candidates: llama.cpp `llama-server` (GGUF, plus the multimodal projector for vision), vLLM, or Ollama. Qwen3.5 uses a hybrid architecture, so **verify that the runtime version you install supports Qwen3.5 text and vision**. Pick the one that works with the least friction. Report the choice and why.

**Model sizes.** Default to Qwen3.5-9B at about 4-bit (roughly 6 GB) for translation quality. Fall back to Qwen3.5-4B if VRAM or speed is a problem. Use the same family for OCR, which is natively multimodal. If OCR quality or speed disappoints, evaluate a dedicated OCR model as an alternative and report numbers.

**Model manager.** A small module that starts and stops a service, waits for `/health`, and confirms VRAM is free (via `nvidia-smi`) before starting the next one. The stage runner declares which service each stage needs, and the manager serializes GPU use. Stages that don't need the GPU (ingest, cleanup, glossary merge, audio post-processing) run without any model loaded.

---

## 3. Repository layout

```
ln-audiobook/
├─ AGENTS.md                  # short copy of the rules in section 0
├─ README.md
├─ pyproject.toml
├─ environment/
│  ├─ lnab.yml  lnab-llm.yml  lnab-tts.yml
│  └─ setup.sh                # idempotent env creation
├─ config/
│  ├─ default.yaml
│  └─ prompts/
│     ├─ ocr.md  glossary_extract.md  glossary_propose.md
│     ├─ translate.md  speaker_tag.md  summarize.md
├─ src/lnab/
│  ├─ cli.py
│  ├─ config.py  state.py  models.py          # pydantic schemas + sqlite state
│  ├─ services/  llm_client.py  tts_client.py  manager.py
│  ├─ stages/
│  │  ├─ s1_ingest.py  s2_ocr.py  s3_clean.py  s4_structure.py
│  │  ├─ s5_glossary.py  s6_translate.py  s7_speech_prep.py
│  │  └─ s8_tts.py  s9_export.py
│  ├─ glossary/  store.py  extract.py  propose.py  check.py
│  └─ audio/  normalize.py  stitch.py
├─ tests/  (with tiny fixtures, no copyrighted text)
├─ docs/  ENVIRONMENT.md  DECISIONS.md
├─ models/        # gitignored
└─ work/          # gitignored, one folder per book
```

---

## 4. Per-book working directory (the data contract)

```
work/<book_id>/
├─ state.db                      # sqlite
├─ source/                       # copy of input file
├─ pages/0001.png ...            # only if OCR is needed
├─ ocr/0001.json                 # per-page OCR output
├─ text/ch001.en.md              # cleaned English chapter
├─ segments/ch001.json           # segmented, tagged, translated (see below)
├─ glossary/glossary.yaml        # the source of truth, versioned
├─ glossary/candidates.jsonl     # auto-extracted, pending review
├─ summaries/ch001.md            # rolling story summary
├─ tts/ch001/seg0001.wav ...     # per-segment audio (cache)
└─ out/ch001.mp3  book.m4b  ch001.srt
```

**`segments/chNNN.json`** is the central record:

```json
{
  "chapter": 1,
  "title_en": "...",
  "segments": [
    {
      "id": "c001-s0001",
      "kind": "narration | dialogue | thought | heading | scene_break",
      "speaker": "narrator | <glossary character id>",
      "text_en": "...",
      "text_vi": "...",
      "tts_text": "...",
      "flags": []
    }
  ]
}
```

Rules for the contract: segment ids are stable across re-runs, and every downstream stage keys on ids, never on list position.

---

## 5. State and resumability

`state.db` has a `jobs` table: `book, chapter, stage, status (pending/running/done/failed), input_hash, config_hash, output_path, error, updated_at`.

- A stage is skipped if the stored `input_hash` and `config_hash` match the current ones and the output exists.
- Changing a prompt file, a model name or a glossary entry changes the relevant hash, so only affected stages re-run.
- Failures are recorded and do not stop other chapters. `lnab status` shows a table of chapters × stages.

---

## 6. Stage specifications

### S1 Ingest
- Input: PDF or EPUB.
- **EPUB:** extract text and chapter structure from the spine and TOC. No OCR needed. Skip to S3.
- **PDF:** use PyMuPDF to check for a text layer per page. If most pages have real text, extract it with block order preserved. Otherwise render pages to PNG at about 200 DPI (configurable) and go to S2. Mixed PDFs are handled per page.
- Detect and record cover and illustration pages (mostly image, little text).
- **Done when:** `lnab ingest book.pdf` prints page counts split into text-layer, needs-OCR and illustration.

### S2 OCR (VLM)
- For each page image, call the VLM with `config/prompts/ocr.md`: transcribe faithfully, in reading order, output JSON blocks (`paragraph`, `heading`, `page_number`, `running_header`, `illustration`, `footnote`), preserve paragraph breaks, do **not** translate, summarize or correct spelling.
- Temperature 0. Retry with a smaller crop or higher DPI if output is empty or malformed.
- Cache per page. Log pages with suspiciously short or empty output into `flags`.
- **Done when:** a 10-page sample scan produces `ocr/*.json` where a human spot-check finds text accuracy acceptable. Report a rough character error rate on 3 pages the user can eyeball.

### S3 Clean and reflow
- Remove page numbers and running headers. Join hyphenated line breaks. Merge paragraphs that continue across pages. Normalize quotes and dashes. Drop illustration placeholders (keep a marker).
- Deterministic code first. Use the LLM only for ambiguous cases, and keep those optional.
- **Done when:** a unit test on a synthetic multi-page fixture reproduces the expected paragraphs.

### S4 Structure
- Split into chapters from headings or TOC patterns (configurable regex plus LLM fallback).
- Split into segments: paragraphs, then sentences if longer than `max_chars`. Classify each as narration, dialogue, thought or scene break.
- Optional speaker tagging (milestone M6): the LLM assigns `speaker` per dialogue segment using the glossary's character list and context. Default is `narrator` for everything.

### S5 Glossary (see section 7 for detail)
- Pass A: extract candidate terms per chapter. Pass B: merge and dedupe. Pass C: propose Vietnamese renderings. Pass D: **human review step** using a CLI (`lnab glossary review`). Entries become `approved` or `locked`.
- Translation does not start for a book until the user has reviewed at least the first-pass glossary (can be overridden with `--no-review` for experiments).

### S6 Translate EN→VI
- Chunk by consecutive segments, about 800–1500 tokens, with the previous 1–2 segments as context only (not re-translated) and the rolling summary.
- Prompt includes: style guide (see section 7), the **relevant glossary entries only** (matched by string against the chunk), and the pronoun/address matrix for characters present.
- Output strict JSON keyed by segment id. Validate: all ids present, no extras, valid JSON, otherwise retry.
- Disable "thinking" mode for translation if the model has one. Temperature low (0.2–0.3). Verify the correct switch for the runtime you use.
- **Automatic checks** (write failures into `flags`, retry the chunk up to N times, then keep best attempt and flag):
  - length ratio vs. source within sane bounds,
  - leftover English words outside the allowed list (names, terms the glossary says to keep),
  - every source glossary term appears in its approved Vietnamese form,
  - quotation marks, numbers and ellipses preserved,
  - no content added or omitted. A cheap check is a back-translation similarity score on sampled chunks, optional.
- After each chapter, generate `summaries/chNNN.md` (about 150 words, characters present and key events) for the next chapter's context.

### S7 Speech prep
- Produce `tts_text` from `text_vi`: expand numbers, dates, units and abbreviations into Vietnamese words (evaluate existing Vietnamese text-normalization libraries first, otherwise rule-based), apply glossary `tts_hint` respellings for foreign names, strip markup, remove or convert sound effects, and split to `max_tts_chars` at sentence boundaries.
- Encode pauses from punctuation and structure (sentence, paragraph, scene break) as metadata, not text.

### S8 TTS
- **VieNeu-TTS v3 Turbo** (Apache-2.0 code; check the model-weights license on its Hugging Face card and report it). Install per its current README (it was `pip install vieneu`, default `Vieneu(mode="v3turbo")`, with an OpenAI-compatible server and Docker profiles). Run it in `lnab-tts`.
- Voice cloning uses a 3–8 s clean reference clip per voice. Store clips in `voices/<voice_id>.wav` (gitignored) and map `speaker → voice_id` in config. **Always reuse the same reference clip** for a given voice to keep consistency across the book.
- Synthesize per segment, write `tts/chNNN/segNNNN.wav`, cache by hash of `(tts_text, voice_id, model_version, settings)`.
- Gates per segment: not silent, duration plausible for the character count (configurable chars-per-second band), no clipping. Re-synthesize up to N times, then flag.
- Note: audiobook features of VieNeu are in its paid app, not the open repo, so chunking, stitching and export are done here.

### S9 Export
- Stitch segments with pauses (defaults: 250 ms sentence, 600 ms paragraph, 1200 ms scene break; configurable). Loudness-normalize with `ffmpeg loudnorm` (target about −16 LUFS for spoken word). Encode `chNNN.mp3` or opus. Optionally build `book.m4b` with chapter marks and a simple `.srt` from segment durations.
- Output goes to `work/<book_id>/out/`, and optionally copied to a user-chosen folder.

---

## 7. Glossary module (high priority)

**File:** `glossary/glossary.yaml`, versioned (keep previous versions). **Entry schema:**

```yaml
- id: char_kirito           # stable key
  type: character | place | skill | item | organization | honorific | term | phrase
  source: ["Kirito", "Kiri"]      # surface forms and aliases
  vi: "Kirito"                    # approved Vietnamese rendering
  vi_alt: []                      # allowed variants
  tts_hint: "Ki-ri-tô"            # respelling for TTS, optional
  gender: m | f | other | unknown # needed for pronouns
  first_seen: 1
  notes: "protagonist, 17, blunt"
  status: auto | proposed | approved | locked
  voice: voice_id                 # optional, for multi-voice
```

**Address matrix** (`glossary/address.yaml`): for each ordered pair of characters, how A addresses B and refers to self, for example `{from: char_a, to: char_b, self: "tôi", other: "cậu"}`, plus a default per register (narration, formal, close friends). Vietnamese translation quality depends heavily on this, so the translator must receive the pairs relevant to the characters present in each chunk.

**Style policy** (`config/style.yaml`, user decides, ask in section 12): which categories are transliterated, kept in English, or translated (Hán-Việt allowed or not for skills and titles), honorific handling, how to render sound effects, formality of narration.

**Extraction flow:**
1. Per chapter, ask the LLM for candidates as JSON (`term`, `type`, `evidence` sentence, `gender_hint`). In parallel, run a cheap frequency scan of capitalized n-grams and repeated bracketed terms, and union the two lists.
2. Merge across chapters: group aliases and nicknames, normalize case, count occurrences, record first_seen.
3. Propose Vietnamese renderings **for all entries in one batch** so choices are mutually consistent, following the style policy.
4. `lnab glossary review` opens an interactive terminal loop: show entry, evidence and proposed rendering, user accepts, edits, or skips. Approved entries are locked from automatic edits.
5. During translation, new terms discovered by the translator are appended as `proposed` and reported, never silently invented.
6. `glossary check` verifies compliance on translated chapters and prints violations.

**Reuse beyond translation:** fuzzy-match garbled names in OCR output back to glossary sources (a cheap fix for OCR name errors) and feed `tts_hint` to S7.

---

## 8. Config (`config/default.yaml`) sketch

```yaml
paths: {models: ./models, work: ./work, voices: ./voices}
ocr:   {dpi: 200, model: qwen3.5-9b, service: llm}
llm:   {runtime: auto, model: qwen3.5-9b, quant: q4, ctx: 8192, thinking: false}
translate: {chunk_tokens: 1200, context_segments: 2, temperature: 0.25, max_retries: 3}
tts:   {backend: vieneu-v3turbo, max_chars: 220, voices: {narrator: voice_a}}
audio: {sentence_pause_ms: 250, paragraph_pause_ms: 600, scene_pause_ms: 1200, lufs: -16, format: mp3}
```

All values are overridable by CLI flags.

---

## 9. CLI

```
lnab doctor                         # hardware + env + service smoke tests
lnab ingest <file> --book <id>
lnab run <id> --chapters 1-3 --from ocr --to export
lnab glossary extract|merge|propose|review|check <id>
lnab translate <id> --chapters 1
lnab tts <id> --chapters 1
lnab export <id> --m4b
lnab status <id>
lnab resume <id>
```

---

## 10. Quality and diagnostics

- Every stage writes counts, durations and flagged items to a per-chapter report (`work/<id>/reports/chNNN.md`).
- `lnab status` shows flags. The user should be able to spot where a chapter went wrong without reading logs.
- Keep a `DECISIONS.md` for every non-obvious choice, with measured numbers (VRAM, tokens/s, real-time factor).

---

## 11. Milestones (do in order; stop and report after each)

**M0: Environment and smoke tests.** Phase 0 probe. Create the three conda envs. Prove each model works alone:
- the VLM reads text from one sample page image,
- the LLM translates one English paragraph to Vietnamese,
- VieNeu-TTS clones a user-provided reference clip and speaks one Vietnamese sentence to a wav.
Record VRAM use and speed for each. Write `lnab doctor`. *Accept:* three passing smoke tests and a short report with measured numbers.

**M1: Vertical slice on one chapter, text-layer input.** EPUB or text-layer PDF → clean → segment → translate (hard-coded mini-glossary) → speech prep → TTS → one stitched mp3. *Accept:* the user listens to a real chapter.

**M2: OCR path and caching.** S2 with per-page cache and flags, mixed PDFs, illustrations. *Accept:* the scanned 10-page sample flows through to text.

**M3: Glossary module.** Extraction, merge, proposal, review CLI, compliance check, address matrix. *Accept:* run on 3 chapters, user reviews the entries, glossary is reused in translation.

**M4: Translation hardening.** JSON validation, retries, checks, rolling summary, resumability and `lnab status`. *Accept:* a full 5-chapter run that survives a killed process and resumes correctly.

**M5: Audio polish and export.** Normalization, pauses, quality gates, m4b with chapters, srt. *Accept:* the user listens to one chapter in a podcast or audiobook app.

**M6: Multi-voice (optional).** Speaker tagging, per-character voices, narration versus dialogue. *Accept:* a dialogue-heavy chapter sounds distinct per speaker.

**M7: Review UI (optional).** A small local web UI (Gradio or similar): page image, OCR text, English segment, Vietnamese segment, play audio, edit, and re-run only that segment.

**Separate track, not part of v1: translation fine-tuning.** Only after M4 gives a measured baseline. Make the pipeline log what a fine-tune would need: for each translated chunk, store source, glossary context, output, flags, and any user edits made in the review UI. Later work (planned with the user): build preference pairs from multiple samples ranked by a quality-estimation metric and an LLM judge, then LoRA/QLoRA preference training (CPO/DPO) or GRPO with programmatic rewards such as glossary compliance, no leftover English and length ratio. Do not start this track unless the user asks.

---

## 12. Questions to ask the user first (one message)

1. Confirm the hardware (RTX 5060 Ti 16 GB, 32 GB RAM), OS, and where there is free disk for models (suggest at least 40 GB) and work files.
2. Path to a **sample of the book**: about 10 pages as PDF, plus whether the full PDF is scanned images or has selectable text.
3. Path to a **reference voice clip** (3–8 s, clean, a voice the user owns or has consent to use) for the narrator.
4. Genre and tone of the novel (isekai/game-style, romance, slice-of-life), which sets how many skill, spell and title terms appear.
5. **Style policy:** names kept as-is or localized? Skills and titles translated, Hán-Việt, or kept in English? Honorifics kept, dropped or translated? Narration voice: first or third person, formal or casual?
6. Preferred LLM runtime if they have one (llama.cpp, vLLM, Ollama), otherwise choose and justify.
7. Do they also want the Vietnamese text exported (for reading along)?

When the answers are in, begin M0.
