# LN-Audiobook — A2 and Translation v2 foundations

Local English novel → reviewed Vietnamese reading text → optional audiobook.
**M0/A1 and A2 are implemented:** text-layer PDF/EPUB import, chunk-checkpointed
translation, revision-aware review/approval, speech prep, cached single-preset
TTS, chapter MP3, and a durable queue/worker. OCR production stages, series
relationship extraction and advanced exports remain deferred. A [local web UI](#web-ui)
covers reading, review, jobs and settings.
Real-book audio acceptance is pending the user's review; the real draft is
deliberately unapproved. See `docs/DECISIONS.md` and [A2 usage/contracts](docs/A2.md).

Translation v2 **V1 and V5 are complete**: [rich ingest/scoped migration](docs/V1.md)
and [text-only context measurements](docs/V5.md). The measured v2 profile is 32k,
thinking off; legacy A2 defaults remain 8k. Scenes/E1 and the new translation
candidates are not implemented yet. Migrated chapters cannot be passed back into
the legacy translator; wait for V3. OCR remains postponed.

## Run

From this repository:

```bash
conda activate lnab
lnab ingest "/server/books" --file "your-book.epub" --book novel-v01 --series novel --volume 1
lnab status
lnab status novel-v01
lnab status novel-v01 --json
lnab translate novel-v01 --chapters 1
lnab review show novel-v01 1
# Review/edit text/ch001.vi.md (keep the HTML-comment segment markers).
lnab review import novel-v01 1
lnab approve novel-v01 1
# Set tts.voice explicitly in private configuration before requesting audio.
lnab tts novel-v01 --chapters 1
lnab export novel-v01 --chapters 1
pytest -q
ruff check src tests
```

V5's isolated synthetic benchmark is `lnab benchmark-context-window`; unchanged
reruns reuse checkpoints without model calls. Use `--fresh` explicitly for a new
measurement. No book revision or approval is changed by benchmarking.

Pass a file directly instead of a folder if convenient. A folder with exactly one
PDF/EPUB needs no `--file`; ambiguous folders require it. Imports **copy**, never
move/delete originals. IDs are safe ASCII identifiers, not filesystem paths.
Use `--work /private/library` consistently on commands to override storage.

English chapters live in `work/books/<id>/text/chNNN.en.md`, structured records in
`segments/chNNN.json`, and front matter in `metadata/front_matter.json`.
HTML comments such as `<!-- c001-s0001 -->` retain segment identities without
cluttering rendered Markdown. Afterwords are normal reading chapters.

Re-running `ingest` resumes A1 work; after A2 revisions exist, original structure
is frozen rather than overwriting reviewed text. Marked English/Vietnamese edits
are imported as revisions, not overwritten. Invalid/missing/duplicate markers or
competing JSON changes cause explicit conflicts. Generated originals are retained.
Do not edit SQLite checkpoints to force a rerun. A1 historical behavior/contracts
are in [docs/A1.md](docs/A1.md); A2 amendments are in [docs/A2.md](docs/A2.md).

Vietnamese reading files are available before approval at
`text/chNNN.vi.md` and `.vi.txt`. Audio requires approval of the exact current
revision. An approved earlier edit marks later translations/summaries **STALE**.
`resume` never regenerates STALE work; use an explicit `translate`/`tts` request
or `run --regenerate` after reviewing the reason.

### Background jobs

```bash
lnab run novel-v01 --chapters 1 --queue --request-id reading-pass-1
lnab worker                       # Separate terminal/process; Ctrl-C to stop
# Or: lnab worker --once / lnab worker --drain
lnab status novel-v01
lnab cancel <queue-job-id>
```

The worker persists independently of browser/UI lifetime. `run` stops at the
approval gate instead of approving text. Stage-major batches keep one service
resident; doctor/CLI/worker share a GPU lock independent of library paths.

Image-only reading pages are flagged as incomplete/awaiting OCR (Phase B).
Their original images remain in the immutable PDF/EPUB; A1 does not render them,
load models or pretend they have been transcribed.

### Web UI

```bash
pip install -e '.[ui]'
lnab ui                 # http://127.0.0.1:8765, this machine only
```

- **Đọc và nghe:** English and Vietnamese side by side, word highlight that follows
  the audio, in-place edits, comparison with another library, approval, sentence speed.
- **Nhân vật:** who addresses whom and how, taken from the analyzed chapters and shown with
  translated lines; approve, change or reject characters, forms of address and glossary terms.
  Decisions are written into the private series files, apply to later translation, and are
  refused while a translation runs.
- **Sản xuất:** translate and make audio for chosen chapters, progress, cost, pause/resume.
  API models need consent and a cost cap before anything is queued.
- **Cài đặt:** voice, reading speed, pauses, loudness, subtitle length, model per role, API keys.
  Written to the ignored `config/local.yaml` and `config/local.secrets.yaml`.

Books are still added with `lnab ingest`. Every action goes through `application.py`, so the CLI and the
page can be used together. Jobs run in a separate worker: closing the page or the server
does not stop them. Speed and pause changes only re-export; cached speech is reused.
Editing marks a chapter unapproved. Later chapters stay valid: they were translated from the
saved translation, not from the edited text. (Only the older single-pass `lnab translate` flow
marks later chapters STALE.) A chapter is offered a replacement only when a newer translation exists.

## Diagnostics

```bash
lnab doctor --help
lnab doctor --probe-only
lnab doctor --pdf "/absolute/path/to/book.pdf" --page 11 --voice-consent
pytest -q
```

`--page` is the **physical 1-based PDF page**, not its printed page number.
Doctor uses an installed preset (`--voice` optionally selects it); no reference
clip is needed. Production has **no default narrator**: `tts.voice: null`
refuses S8 until a preset is explicitly selected. One voice reads every segment,
without character/gender routing. Local cloning remains opt-in only; see
[T1c configuration and pronunciation](docs/T1C.md).

Every invocation creates a new ignored `work/m0/<UTC-run-id>/` containing the
page image, extracted reference, OCR/translation JSON, synthesized WAVs, logs,
and `report.json`. These contain private book/voice material: **never commit or
upload them**. Probe-only also writes a report, but performs no inference.
Models and diagnostics do not auto-download during doctor.

Doctor runs Qwen3.5-9B text/vision over loopback HTTP, stops it and waits for VRAM
to return near baseline, then starts VieNeu-TTS v3 Turbo in `lnab-tts`.
An exclusive file lock prevents concurrent doctor runs. Existing desktop/GPU
processes are never stopped. Ports 18081/18082 must be free.

The M0 TTS adapter is a small standard-library HTTP server, not the upstream
streaming/web application. It implements `/health`, `/v1/models` and the
OpenAI-shaped `/v1/audio/speech` request for one explicitly selected preset and WAV only.
It loads pinned local assets offline; it is not a public production service.

## Acceptance and measurement

- OCR: full rendered sample page → validated JSON blocks; whitespace-normalized
  character error rate against the PDF text layer ≤15%. This is a **proxy**, not
  human-annotated OCR ground truth.
- Translation: one paragraph → Vietnamese JSON under the exact segment id;
  nonempty, plausible length, Vietnamese diacritics, no reasoning leakage.
  This does not certify literary quality or absence of semantic omissions.
- TTS: freshly enroll the reference, synthesize one original Vietnamese sentence;
  mono PCM16, non-silent, finite raw waveform, no clipping, plausible duration.
  Human listening and voice-similarity approval are separate.
- One first request plus three warm requests per test. Report cold service startup,
  per-request wall time, server decode/prompt tokens/s where exposed, client
  output tokens/wall second, and TTS inference/HTTP real-time factor.
- VRAM is sampled through `nvidia-smi` at a 100 ms target interval (plus query
  overhead). Total includes the desktop; service PID memory is reported separately.
  TTS also reports PyTorch allocated/reserved high-water marks.

## Literary candidates (V3)

After the explicitly completed P1/E1/P2 analysis:

```bash
lnab translate-v2 BOOK_ID --chapters 1-3
```

This reads **effective** saved P2 quote/span attribution and approved private
knowledge, then assembles P3 context, drafts, checks, repairs and proposes memory (a second
refining pass is optional: `translate.refine`).
It stores separate versioned Markdown/JSON candidates under the book's ignored
`analysis/v2/p{3..7}_*/` directories. Current reading revisions, approvals, legacy
translation and summaries are untouched. No upstream analysis or audio is run.
Model roles/budgets come from `config/models.yaml`, not A2's frozen 8k defaults.

Changed inputs become STALE; use `--explicit` only when regeneration is intended.
Each hard-flagged segment gets at most **one** targeted repair request. Preserve
the original on a tie, or keep the draft when it has fewer deterministic errors.
Remaining flags need human review: lexical pronoun/name checks cannot certify
coreference, free indirect discourse, semantic fidelity or literary quality.
Pronoun omission is permitted. P7 writes evidence-bound proposals to the private
series review queue; it never approves knowledge or merges identities.

Frozen legacy baselines and offline blind comparisons are separate evaluation
artifacts, not reading-head replacements. V3 does not authorize V4 learning,
training, ablations, paid fallback or chapter approval.

## Setup / reproducibility

The initial M0 download budget was approved at **14 GB aggregate**. That budget
does not authorize future downloads. Ask before downloads over 2 GB aggregate,
sudo, system packages or deletion. A2 adds only pinned dev lint tooling:
`ruff==0.14.2`; no new runtime dependency or model download.

`bash environment/setup.sh` creates missing `lnab`, `lnab-llm`, `lnab-tts` conda
environments; add `--install` to replay their pinned pip dependencies. Exact conda
and pip locks are in `environment/`.
`environment/fetch_assets.py` downloads revision-pinned weights/runtime archives
and checks sizes and upstream SHA256 values. It can resume partial downloads.
Existing TTS/codec assets were hardlinked from the user's cache into `models/`
to avoid redundant downloads. Do not edit those weight files in place.

See `docs/ENVIRONMENT.md`, `docs/DECISIONS.md`, and the original
`docs/BUILD_SPEC.md` for measured results, exact assets/licenses and limitations.
