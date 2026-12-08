# LN-Audiobook — A1

Local English novel → Vietnamese reading text → optional audiobook. **M0
diagnostics and A1 English import** are implemented: text-layer PDF/EPUB →
clean chapters → hand-editable English Markdown. Vietnamese chapter translation,
review/approval, audio export, persistent worker and UI are not implemented yet.
M0 smoke tests remain available. The approved scope is in `docs/DECISIONS.md`.

## Run

From this repository:

```bash
conda activate lnab
lnab ingest "/server/books" --file "your-book.epub" --book novel-v01 --series novel --volume 1
lnab status
lnab status novel-v01
lnab status novel-v01 --json
pytest -q
```

Pass a file directly instead of a folder if convenient. A folder with exactly one
PDF/EPUB needs no `--file`; ambiguous folders require it. Imports **copy**, never
move/delete originals. IDs are safe ASCII identifiers, not filesystem paths.
Use `--work /private/library` on both commands to override storage.

English chapters live in `work/books/<id>/text/chNNN.en.md`, structured records in
`segments/chNNN.json`, and front matter in `metadata/front_matter.json`.
HTML comments such as `<!-- c001-s0001 -->` retain segment identities without
cluttering rendered Markdown. Afterwords are normal reading chapters.

Re-running `ingest` on the same source resumes failed/interrupted stages and
reuses valid completed output. **Edited artifacts cause a conflict, not an
overwrite**; revision-aware Markdown import is deferred to A2. Generated versions
replaced by configuration changes are archived under `revisions/generated/`.
Do not edit SQLite checkpoints to force a rerun. See [A1 contracts and checks](docs/A1.md).

Image-only reading pages are flagged as incomplete/awaiting OCR (Phase B).
Their original images remain in the immutable PDF/EPUB; A1 does not render them,
load models or pretend they have been transcribed.

## M0 diagnostics (unchanged)

```bash
lnab doctor --help
lnab doctor --probe-only
lnab doctor --pdf "/absolute/path/to/book.pdf" --page 11 --voice-consent
pytest -q
```

`--page` is the **physical 1-based PDF page**, not its printed page number.
The default narrator is `voices/narrator.wav`; use `--reference` to override it.
Only use `--voice-consent` for a voice you own or have permission to clone.
The first supplied reference was copied locally after the user confirmed permission.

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
OpenAI-shaped `/v1/audio/speech` request for one consented narrator and WAV only.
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

## Setup / reproducibility

The initial M0 download budget was approved at **14 GB aggregate**. That budget
does not authorize future downloads. Ask before downloads over 2 GB aggregate,
sudo, system packages or deletion. A1 adds no dependencies.

`bash environment/setup.sh` creates missing `lnab`, `lnab-llm`, `lnab-tts` conda
environments; add `--install` to replay their pinned pip dependencies. Exact conda
and pip locks are in `environment/`.
`environment/fetch_assets.py` downloads revision-pinned weights/runtime archives
and checks sizes and upstream SHA256 values. It can resume partial downloads.
Existing TTS/codec assets were hardlinked from the user's cache into `models/`
to avoid redundant downloads. Do not edit those weight files in place.

See `docs/ENVIRONMENT.md`, `docs/DECISIONS.md`, and the original
`docs/BUILD_SPEC.md` for measured results, exact assets/licenses and limitations.
