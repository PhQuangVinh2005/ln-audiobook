# T1c — single-preset narration and validated speech pronunciation

## Scope and configuration

Translation V3.2 is frozen. No translation calls, reading edits, chapter approvals,
production audio, promotion or another volume. Auditions stay in ignored
`work/t1c/`. One preset reads all dialogue and narration; no speaker/gender routes.
The final narrator remains the user's choice.

- `tts.voice: null` is intentional. S8 refuses before touching approvals/services
  until a voice is explicitly configured. `tts.reference` is optional.
- The service starts **25 presets, zero enrolled clones**. No reference clip is
  accessed in preset mode. Doctor uses an installed preset, optionally `--voice`.
- Compatibility cloning requires both `tts.enable_clone: true` and an explicit
  local reference; production clone requests also require an explicit clone
  `voice_spec`. No uploads or remote references.
- Audio identity v2 includes model/codec revisions, selected voice, SDK version,
  settings and speech text. The service verifies the installed SDK version.
  Legacy clone caches remain on disk but are unreachable with these identities.
- The one discovered `voices/` clip was inventoried and moved intact into ignored
  `work/retired-voices/`; no clip was deleted. A second configured reference was
  not found. Unrelated upstream examples were not moved.

## TTS-only pronunciation

`speech_pron.py` runs through S7 speech normalization **before chunking**.
It never changes translated/reading strings or translation prompts.
Generic rules live at `config/pronunciation/romaji_vi.yaml`. Private generated
records are `work/<series>/pronunciation.auto.yaml`; optional
`pronunciation.override.yaml` values win but cannot bypass validation.
Overrides can map a name to itself to retain the original.

Candidates must fully parse Hepburn (morae, final n, doubled/macron long vowels,
gemination and supported honorifics). They must be attested E1 name components,
or capitalized uncommon English tokens. **wordfreq 3.1.1 English Zipf <2.5**
is the documented conservative uncommon threshold (about <0.32 occurrences per
million words); it is a filter, not proof of Japanese origin.
E1 evidence sentences are not name lists: only complete capitalized name-shaped
values, up to four fully parsed components, attest names. Common short forms
also need actual E1 evidence and a rare full-name prefix. English skills/titles
are not phoneticized just because they occur in evidence.

The editable table uses Vietnamese vowels/onsets, c/k and g/gh spelling,
long-vowel collapse, gemination dropping, final-n preservation, hyphen joining,
and explicit alternatives. Invalid outputs retain the original and are flagged.
Uppercase technical runs with glued digits/extensions normalize generically,
e.g. `NEURAL ENGINE2040.EXE` → `Neural Engine 2040 chấm exe`; known acronyms stay.
The shared normalization applies equally to both audition variants.

### Native language validation (not IPA heuristics)

Installed sea-g2p **0.9.1** has no Vietnamese route-audit API. `speech_g2p.py`
reads its own installed read-only SEAP dictionary (validated v1/v2 layout):
tagged English entries, Vietnamese-only entries and shared VI/EN pairs.
It aligns **actual native pipeline output** to these exact dictionary readings.
The verified dictionary SHA256 is
`4346e690d0711ebc5231e7a42c5c88aaf6e40377e894b4617c018fd81c6f4096`,
identical in orchestration and TTS environments.

Every respelled syllable needs a Vietnamese dictionary reading with a syllabic
nucleus, and the complete name must actually produce that exact sequence.
Validation is repeated at the exact occurrence in the surrounding text (including
repeated names). Thus a shared word that switches
to English is rejected even if it sounds superficially compatible. Bare
consonant-only dictionary fragments are rejected too. Unknown versions/formats,
OOV spellings, output-alignment failures or invalid overrides fail closed.
Generated rows are versioned by rules/dictionary/E1/override identity and
revalidated before use. No dictionary or third-party book mapping is committed.

## Director and synthesis contracts

The B-small director still gets at most one retry, then the unchanged deterministic
fallback. Reject reasons are preserved:

- changed words or added markup;
- punctuation/break insertion inside a Vietnamese multi-syllable word identified
  by **PyVi 0.1.1 on the source**, not on the punctuated proposal;
- new punctuation adjacent to existing punctuation;
- newly created fragments under three words, unless that exact source fragment
  already exists.

PyVi is a statistical segmenter, not a complete Vietnamese dictionary. Its
coverage is not a claim of linguistically perfect boundaries.
Audition retries keep the **same cell seed**, never borrowing the next seed.
Input/model/voice identity and WAV hashes prevent stale eval-cache reuse;
explicit model/codec revisions and SDK metadata are mandatory for eval caching.
Pause metadata survives cached runs. Final and per-attempt failures are separate,
and successful chunks retain their original indices even if another chunk fails.

## Isolated protocol

- Twenty name-heavy V3.4 sentences favor name diversity, long names,
  post-punctuation positions and attribution; source IDs/hashes are private.
- Exact T1b montage: 14 B-small chunks, indices `[75:89]`, 623 source characters.
  This is not a contiguous scene. Boundaries are unchanged; pre-existing short
  chunks are reported rather than silently repaired.
- New sentences get the existing local Qwen2.5-1.5B B-small director with the
  stricter contract. Each directed input is shared by both pronunciation variants.
- Five presets: Thiện Minh, Ngọc Huyền, Xuân Vĩnh, Quỳnh Anh, Quốc Tuấn.
  Original and respelled × seeds **42/43/44**, **temperature 0.8**, 350 ms
  inter-chunk pauses. Same duration/clipping/empty gates for every cell.
- Desktop-aware preflight before each launch; one owned GPU service at a time;
  detached systemd user job, timestamped logs/events, release TTS before ASR.
  faster-whisper **small**, CPU int8, word timestamps, beam 5, VAD, cached weights.
  No system packages, new model download, deletion or external process signaling.
- Listening: `work/t1c/excerpt/<voice>.mp3` (respelled seed 42) and
  `work/t1c/pairs/<NN>_<voice>_{orig,respelled}.mp3` (six sentences, seed 42).
  Two-pass loudnorm −16 LUFS / −1.5 dBTP / LRA 11, 128k MP3.

## Metrics and limits

`tts_metrics.py` returns masked non-name CER and word-timestamp pause proxies.
A bounded minimum-edit word alignment masks lexicon-derived names on both
reference and hypothesis sides. Other ASR insertions/substitutions remain.
Chosen masks and immediate exact-anchor confidence are retained privately.
Missing/unanchored names are counted; no synthetic name timestamps are invented.
Pause-before-name excludes sentence-initial names without a preceding word;
within-name and maximum sentence-internal word gaps are reported separately.
Means/p90s pool observations across the three seeds; CER is a sentence-level mean.
Primary A/B tables use only paired-valid voice/seed/sentence cells; all-valid
summaries and explicit failures are also retained, never silently imputed.
The exact excerpt is summarized separately, not pooled with the twenty sentences.

These are **ASR/alignment proxies**, not manually verified pronunciation accuracy,
nor a blind listener preference score. Wildcard masking can hide an adjacent
error and timestamp gaps are approximate. Listen to the pairs before choosing.

## Results

Engineering: **476 tests pass**, Ruff **0.14.2**, dependency checks pass.
The three real-GPU-lock tests were rerun after releasing the audition GPU service;
no lock was bypassed. Final hardening produces exactly the same 34 frozen
audition texts (zero differences).

Synthesis: **1,016/1,020 chunks accepted**, 30 voice/variant/seed cells.
There were **12 failed attempts, 8 retry calls, 4 exhausted chunks**. No
duration-band or client-side empty/silent failures were recorded; all accepted
WAVs are unclipped.
Four original HTTP 500 failures remain failed: three diagnostic replays reproduced
raw clipping (peaks 1.0293, 1.0420, 1.0575); one did not reproduce on a fresh
service. Replays are diagnostic only, not replacement audition audio.

| Voice | Original accepted/planned | Respelled accepted/planned |
|---|---:|---:|
| Thiện Minh | 101/102 | 100/102 |
| Ngọc Huyền | 102/102 | 102/102 |
| Xuân Vĩnh | 102/102 | 101/102 |
| Quỳnh Anh | 102/102 | 102/102 |
| Quốc Tuấn | 102/102 | 102/102 |

All **5 excerpts + 60 pair files** are available: their chunk indices are outside
the failures. The exact excerpt preserves **two pre-existing short chunks**.

Director: **25 calls, 15/20 accepted, 5 fallbacks**. Rejected attempts: 6 changed
words, 2 adjacent punctuation, 2 new short fragments; real-sample word-break
rejections 0 (synthetic guard tests pass). Net added breaks: **0**; mean added
breaks/sentence **0.0**. The layer generated **34 validated spellings**, with
**2 context-route fallbacks** retaining original names in the audition.

GPU-service wall time: director **9.05 s**, TTS **557.82 s**, diagnostic
**10.65 s** = **577.52 s** total. Accepted synthesis inference **491.13 s**
for **6,461.52 s** of raw audio (RTF **0.0760**).
ASR uses T1/T1b's ffmpeg 16k PCM input path: the installed PyAV `open()` does not
accept faster-whisper's `metadata_errors` argument. No package upgrade/download.

### Paired-valid ASR summary

All **1,016 accepted WAVs** were transcribed, with **zero empty ASR results**.
CPU ASR wall time: **1,297.74 s (21.63 min)**. No additional inference is planned.
Below, `n` is the matched sentence/seed count per variant out of 60.
CER is masked non-name CER; pause values are milliseconds. Each entry is
**mean / p90**. The maximum-gap columns summarize per-name/per-sentence maxima.

| Voice | Variant | n | CER % | Before name ms | Within-name max ms | Sentence max ms |
|---|---|---:|---:|---:|---:|---:|
| Thiện Minh | Original | 58 | 5.4 / 11.7 | 56.6 / 280 | 10.1 / 0 | 350.0 / 500 |
| Thiện Minh | Respelled | 58 | 4.8 / 8.9 | 49.4 / 260 | 7.8 / 0 | 335.5 / 420 |
| Ngọc Huyền | Original | 60 | 5.7 / 11.8 | 55.8 / 288 | 8.6 / 0 | 362.7 / 522 |
| Ngọc Huyền | Respelled | 60 | 5.4 / 11.6 | 62.4 / 306 | 12.1 / 0 | 339.0 / 480 |
| Xuân Vĩnh | Original | 59 | 7.8 / 12.6 | 102.2 / 556 | 15.7 / 0 | 627.8 / 820 |
| Xuân Vĩnh | Respelled | 59 | 8.0 / 15.3 | 110.7 / 598 | 11.2 / 0 | 630.5 / 788 |
| Quỳnh Anh | Original | 60 | 4.3 / 7.3 | 55.9 / 320 | 10.1 / 0 | 390.0 / 560 |
| Quỳnh Anh | Respelled | 60 | 4.3 / 8.6 | 63.0 / 320 | 8.5 / 0 | 369.7 / 500 |
| Quốc Tuấn | Original | 60 | 5.5 / 9.3 | 55.3 / 286 | 14.1 / 0 | 386.0 / 560 |
| Quốc Tuấn | Respelled | 60 | 5.0 / 10.4 | 53.2 / 320 | 20.7 / 0 | 369.0 / 500 |

Respelling is **not a universal pause improvement**: mean before-name pauses improve
for two voices and worsen for three; mean CER improves for three, is effectively
flat for one and worsens for one. Within-name p90 is zero because most aligned
name spans have no positive word-timestamp gap; means reflect uncommon outliers.
Original and respelled names can have different ASR tokenizations, so these
within-name gaps are not a direct acoustic continuity measurement.
There are **10–21 unanchored names per table cell**, excluded from name-pause
statistics but counted in the detailed report. These are noisy ASR proxies,
not a narrator ranking or proof of correct pronunciation. Human listening remains
necessary; no final voice or production audio is selected.

**Preservation:** SHA256 checks passed for **8,229** snapshotted source/state,
series and export artifacts, **zero differences**. GPU returned to desktop-only
**372 MiB used / 15,536 MiB free**; all T1c units are inactive.
Listening index: `work/t1c/listen.md`. Full private report (including the complete
34-entry lexicon and separate exact-excerpt summaries): `work/t1c/report.md`.
Detailed private inputs, full lexicon, director receipts, gates, ASR alignments,
timings and preservation receipts remain under `work/t1c/`.
