# T2b authorization and persistent configuration — 2026-12-18

The user supersedes env-only API-key handling: use ignored
`config/local.secrets.yaml` (0600), reloaded local-store > env fallback. Hidden
CLI prompts / stdin, masked status objects, atomic owner-only writes, shared
CLI/UI application operations. Persistent non-secret settings go in ignored
`config/local.yaml`, not tracked defaults/registry; apply changes on the next
render without restarting servers. Cloud consent and hard budgets still apply.

T2 listening decisions: retire VieNeu without deleting history or references;
keep all five F5 profiles. Prefer F5 original-Romaji A; author-demo A is the
leading baseline, not a locked production narrator. One narrator for the book,
no character/gender routing. Approve configurable T2 rhythm; no S8 switch.

T2b authorizes generic opt-in OpenAI speech, synthetic-only minimal FPT smoke
(2 calls / 300 chars / $0.01 absolute cap), isolated CPU Piper and comparison
against copied F5 anchors. No cloud book text. FPT remains disabled by default.
All five documented IDs were found by public HTTP reads, no voice probing.

Pinned Piper inventory is 625,640,767 bytes, **9 ONNX / 5 sample-only**, not the
expected 10/4. Châu Anh is ONNX-marked in the card but has no ONNX file in the
actual pinned revision. User-confirmed author consent/gated terms remain valid;
HF token visibility is an authentication issue, not a new consent requirement.
Runtime and model licences differ (GPL-3.0-or-later vs card MIT). See `docs/T2B.md`.

Live smoke/download/render results remain pending credential availability.
Production V3.2, approvals, frozen artifacts and STALE policy remain unchanged.

The first FPT synthetic attempt (84 characters) returned 401 at the specified
Marketplace gateway. The user then clarified their key belongs to **neo.fpt.ai**.
Public official migration/API docs confirm Neo's `https://token-api.fpt.ai`
gateway and separate keys. The user explicitly approved using the last allowed
84-character synthetic request there. Preserve both attempt reservations
(maximum 168 characters / $0.002772), no third request. Record the Neo URL in
ignored local overrides; the tracked Marketplace placeholder stays disabled.
The user also corrected the authenticated HF token's missing public-gated-repo
permission; author consent is not re-requested.

The Neo smoke passed: HTTP 200, audio/mpeg, 22,050 Hz mono, 3.794603 s, with
successful rhythm/normalization. Exactly two total requests / 168 characters /
$0.002772 conservatively reserved; no further cloud calls permitted.
HF fresh requests still report missing fine-grained public-gated access despite
the user's permission update; no ONNX downloaded yet. The user then explicitly
requested **pause for safe PC shutdown**. No commit/push or active T2b worker;
saved resume checkpoint `work/t2b/PAUSED.md`. Resume only on a new user request.

## T2b completed after resume — 2026-12-21

The user resumed and updated the exact stored HF token. Gated asset access now
works without a server restart or new author-consent request. Pinned revision
`ac466f27429985d3444febcb9ecc13d3cec32fd5`: **25 allowed files /
625,640,767 bytes**, SHA256-verified, no CKPT. Dynamic inventory confirms
**9 runnable ONNX / 5 sample-only**; every runnable model synthesized at 22,050 Hz.

Packet: **30 MP3s**, including 18 Piper names A/B, 9 passage A, 2 byte-identical
F5 anchor copies and the already completed FPT synthetic smoke. **261** unique
Piper chunks, **zero failures/retries**, one persistent model load per speaker.
RTF ≈.063–.065 for eight voices, **.489** for the larger Nhật model. Peak owned
worker RSS **361.7–470.6 MiB**, GPU use **0 MiB**. No F5/VieNeu load or rerun.

Piper passage mean pauses **334–392 ms**, versus copied F5 anchor **310 ms**:
the ~200 ms goal remains unmet. No objective Romaji failure was established,
so no passage B. Optional ASR was skipped; human name fluency/narrator selection
is still pending. See `docs/T2B.md` / private `work/t2b/{listen,report}.md`.

Approved two-pass −16 LUFS / −1.5 dBTP targets were applied. Post-codec passage
measurements are **−16.50 to −16.38 LUFS** (same-protocol F5 anchor −16.50);
all 30 MP3s including short names/smoke span **−17.14 to −16.37 LUFS** and
**−2.36 to −1.60 dBTP**. Report actual meters rather than equating targets with
lossy output. Existing T2 anchors were not altered to hide that difference.

The FPT ledger remains sealed at **2 requests / 168 chars / $0.002772** reserved;
no new cloud speech request on resume. SecretStore and private runtime overrides
are UI-ready, while both cloud profiles/defaults remain disabled. VieNeu is
retired without deletion, all five F5 profiles and four clean refs retained.
**12,983 protected files unchanged**, matching existing environment freezes,
no new T2/clone files. No production S8 change, approvals or STALE auto-run.
Commit/push verified generic changes, then **STOP for user review**.

Final validation: **536 tests**, Ruff **0.14.2**, orchestrator/Piper/read-only TTS
dependency checks, **214-file staged privacy audit**, and the **12,983-file**
preservation check pass. All owned T2b services/workers are stopped.

# M0 decisions and acceptance — 2026-12-08

**Result: all three automated smoke tests passed. No M1 work started.**

Acceptance run: `20261208T080623167678Z`.
Private evidence: `work/m0/20261208T080623167678Z/report.json`, logs, rendered page,
reference text, OCR/translation JSON and cloned WAVs. None is committed.

## 1. Runtime: llama.cpp first, not vLLM or ONNX conversion

Use official **b13069 CUDA 12.8** binaries with **Qwen3.5-9B Q4_K_M**, matching
F16 projector, **8,192 context**, one slot, GPU layers 99, loopback HTTP.
This avoids installing nvcc/build tools and a separate PyTorch LLM dependency tree.
The user preferred the simplest first candidate and deferred vLLM/ONNX wrapping.
No claim is made that vLLM necessarily consumes less VRAM.

Support was established through the current source/help, actual multimodal model
load, image transcription and text translation—not inferred from generic “Qwen”
support. A generic multimodal model list alone was insufficient evidence.

Thinking was disabled with the installed runtime's **`--reasoning off`**, plus
`enable_thinking=false` template kwargs in the measured run and requests.
The runtime warns that the latter CLI method is deprecated; it is redundant with
the current switch. Likewise `--no-webui` is accepted but superseded by `--no-ui`.
These compatibility aliases are retained in this measured M0 implementation;
they must not be mistaken for the preferred current interface.

## 2. Measured performance

One first request and **three warm requests** per smoke test. Prompt cache reuse
was disabled (`cache_prompt=false`; server reports cached_tokens=0).
Image encoding/HTTP time is included in OCR wall time. Server token rates exclude
some HTTP/vision overhead; both rate definitions are reported.

| Smoke test | First request | Median warm wall time | Median server decode | Median output / wall time | Peak service PID VRAM |
|---|---:|---:|---:|---:|---:|
| OCR: physical PDF page 11, rendered at 200 DPI | 6.296 s | **6.186 s/page** | **71.55 tokens/s** | **57.55 tokens/s** | **6,684 MiB** |
| EN→VI: one 314-character paragraph | 1.268 s | **1.223 s** | **72.32 tokens/s** | **65.43 tokens/s** | **6,684 MiB** |
| VieNeu v3 Turbo: cloned reference, original Vietnamese sentence | 0.849 s inference | **0.300 s inference** | N/A (audio codec frames, not text tokens) | N/A; use RTF below | **924 MiB** |

OCR warm prompt processing median: **1,587.92 tokens/s** (includes image-token
representation in prompt accounting). Translation warm prompt processing median:
**1,383.64 tokens/s**. OCR output 356 tokens; translation output 80 tokens.

| TTS metric | First request | Warm median |
|---|---:|---:|
| Generated audio | 3.60 s | **4.08 s** |
| Inference time | 0.8488 s | **0.2999 s** |
| HTTP wall time | 0.8517 s | **0.3019 s** |
| Inference real-time factor | 0.2358 | **0.07351** (~13.6× real time) |
| End-to-end HTTP RTF | 0.2366 | **0.07399** |
| PyTorch peak allocated | 401.66 MiB | **409.78 MiB** |
| PyTorch peak reserved | 684 MiB | **646 MiB** |

Service startup to health: **Qwen 1.525 s**, **TTS 6.274 s**, the latter including
reference enrollment (model/enrollment internal time **5.300 s**).
These are process-start timings with warm filesystem caches, **not a cold-boot
benchmark**. A separate initial TTS compatibility preflight took 22.32 s to start.
The first TTS generation includes lazy CUDA-graph initialization; its output differs
slightly from the three identical warmed outputs despite the fixed seed.

### VRAM measurement

Target 100 ms sampling plus two `nvidia-smi` query latencies; therefore these are
**sampled peaks**, not guaranteed instantaneous peaks. Per-request sampling has
overhead. TTS additionally records allocator high-water marks.

| Service lifetime | Baseline total | Peak total | Increase over desktop |
|---|---:|---:|---:|
| Qwen text + vision, same process | 417 MiB | **7,106 MiB** | **6,689 MiB** |
| VieNeu alone | 417 MiB | **1,346 MiB** | **929 MiB** |

Services never overlapped. After **each** service shutdown, total GPU memory
returned to **417 MiB**. Existing desktop processes were left intact.
The model manager refuses an occupied port, owns only its child process group,
holds an exclusive GPU lock, and waits for memory release before the next model.

## 3. Quality / acceptance evidence

- OCR: all four requests returned valid paragraph/page blocks. Proxy CER was
  **0.0081699 (0.817%)** against the same page's text layer after removing whitespace.
  The reference is not manually corrected ground truth, and this does not certify
  other pages, illustrations, mixed PDFs, or the later ten-page OCR acceptance.
- Translation: exact segment id, valid JSON, Vietnamese output, name preserved,
  no reasoning text, plausible length. Manual inspection shows that literary
  phrasing and pronoun consistency **still need work**: passing this test proves
  execution and basic contract compliance, not reading-ready translation quality.
  The reading-first priority and deferred relationship glossary are recorded in
  `config/style.yaml`; no chapter translation was attempted.
- TTS: the reference was **freshly enrolled** from the consented six-second clip,
  not merely loaded from an old exported speaker embedding. Output was 48 kHz,
  mono PCM16, non-silent, finite, with **zero clipped samples**. Warm output RMS
  **−19.14 dBFS**, raw peak **0.6745**. No normalization masked clipping.
  Human listening/voice-similarity approval remains the user's task; no ASR,
  speaker-similarity or whole-book quality claims are made.
- **12 synthetic unit tests pass**; Ruff and dependency checks pass.

## 4. Deviations, issues and verification findings

1. There was no supplied `AGENTS.md`; its section-0 rules were created in the new
   repository, with the original spec preserved verbatim as `docs/BUILD_SPEC.md`.
2. Neither nvcc nor ffmpeg was initially on PATH. Precompiled llama.cpp/PyTorch
   required no toolkit; ffmpeg was installed **inside lnab**, never system-wide.
3. VieNeu 3.8.5 now defaults to v3 Turbo. Plain `pip install vieneu` is a
   torch-free CPU installation, not proof of GPU support. Explicit cu128 torch /
   torchaudio and transformers 4.57.6 were installed and tested on **sm_120**.
4. The existing uv environment overrides NCCL to 2.30.4. Copying this constraint
   caused a resolver conflict; following torch 2.8's exact NCCL 2.27.3 dependency
   resolved it. Exact working versions are locked.
5. The public model card documents SDK 3.7.1/23 preset voices, while README/installed
   SDK are 3.8.5/25 voices. Use actual installed behavior; no preset was substituted
   for the user's reference. v4 is proprietary and was **not used**.
6. Current v3 Turbo cloning does **not** require the clip transcript. Its `style`
   parameter is deprecated/ignored. Reference speech determines reading character.
7. Rather than start the upstream Gradio/streaming application, M0 uses a minimal
   standard-library local HTTP speech adapter. This satisfies model-service
   isolation without a UI/web framework; streaming, uploads, batching and serving
   multiple users are deliberately not implemented.
8. TTS/codec snapshots were already cached. Hardlinks put them under local
   `models/` without redownloading or modifying the original checkout/cache.
   Model revisions and every reused asset's checksum are recorded.
9. Harness background jobs initially hit their 120-second timeout. Model fetching
   resumed from the preserved partial file with a longer timeout; no partial was
   deleted or full model re-downloaded. A `conda run` stdin wrapper also swallowed
   an initial preflight script; executing the environment interpreter directly
   fixed that, with no false-positive test result retained.
10. The generic VLM warns about a default image-token cap (2,116, versus model
    maximum 4,096) and grounding minimums. Defaults passed this page; larger-page
    accuracy, context/VRAM scaling and alternative OCR models remain unverified.
11. The CPU lacks VNNI; do **not** assume the VieNeu ONNX int8 path is safe.
    It was not installed/evaluated as a fallback; no ONNX conversion was attempted.
12. No automated length/back-translation rule can prove “nothing added or omitted.”
    Single-page/paragraph/sentence measurements must not be extrapolated into
    whole-book quality or throughput guarantees.

Model licenses: **Qwen3.5-9B Apache-2.0; VieNeu-TTS v3 Turbo weights Apache-2.0**.
See `ENVIRONMENT.md` for revision-specific card links, software details and budget.

**Stop here. M1 and later milestones require a new user instruction.**

---

# Approved post-M0 scope — 2026-12-08

The M0 section above is historical and is preserved unchanged. The user approved
the following amendments to BUILD_SPEC and authorized **A1 only** for execution.

- **A1:** storage, catalog/library.db, per-book state.db, models, runner, S1/S3/S4,
  English chapter Markdown, `lnab ingest|status`. Stop, commit and report.
- **A2:** translation with basic reviewed glossary; revision-aware edit/approval;
  speech prep, TTS, Markdown/MP3 export; persistent queue/worker and remaining CLI.
  Stop, commit and report separately.
- **B:** per-page OCR and real/synthetic-scan distinction.
- **C:** series glossary, temporal relationships and translation hardening.
- **D:** localhost Streamlit, thin shared-library client; jobs outside UI script.
- Commit at internal checkpoints as well as completion. Never commit private data.
- Work layout is `work/library.db`, `work/books/<id>/`, and future
  `work/series/<id>/`; source imports are copies, never moves.
- Markdown segment markers are HTML comments (`<!-- c001-s0001 -->`).
  Manual edits must never be silently overwritten. Revision-aware import is A2.
- Reading takes priority; audio requires current chapter approval.
- Approved chapter-N edits mark later dependent translations and summaries
  **STALE**, showing the range. Re-translation requires explicit user request;
  ordinary resume must not automatically schedule stale translations.
- Glossary is series-wide and incremental, with chronological context snapshots.
  Graph-shaped SQLite + editable JSON behind a future `RelationshipStore`
  interface replaces the dedicated graph-server idea. Evidence-backed proposals
  require review and cannot overwrite approved knowledge or leak future volumes.
- Keep front matter as metadata; include afterwords as normal reading content.
- Preserve names, English skills/titles, honorifics pending glossary review,
  original viewpoint and the novel's tone; policy is in style.yaml and prompts.
- Use existing Qwen Q4_K_M. Q6_K download and co-residency evaluation are deferred
  until **after C**, with separate permission. The M0 download budget is expired.
- Future translation failures block context-dependent later chapters.

A1 adds no model inference, OCR, translation, audio, queue, worker or UI.

## A1 implementation and acceptance

**A1 complete; stopped before A2.** Two intermediate commits preserve the scope/
storage foundation (`60abc8f`) and initial working pipeline (`787dade`); the final
A1 commit adds crash-boundary hardening, expanded tests and documentation.

Implemented shared `application.py`, catalog, private storage, strict JSON models,
state/checkpoints, runner, S1/S3/S4 and `lnab ingest|status`. English Markdown uses
hidden HTML-comment segment markers. Source files are copied and hash-verified.
Series membership/order is recorded without implementing glossary/graph logic.
Stage reports include counts, warnings, duration and dependency hashes.

Checkpoint decisions:

- Cache validity includes source/config/code/dependency hashes and all expected
  output digests; no-op imports do not rewrite chapter files.
- A pending-write journal closes the atomic-file-replacement/checkpoint crash
  window. Interrupted stages resume through `ingest`; `resume` remains A2.
- External edits cause explicit conflicts. Valid generated versions replaced on
  a configuration rerun are retained by content hash. Markdown import/edit/
  approval is not implemented prematurely.
- Preserve IDs for exact matches and parent lineage across re-segmentation;
  refuse chapter-boundary/title migration that could reuse unrelated IDs.
- EPUB uses stdlib ZIP/XML with spine order, EPUB3 nav and EPUB2 NCX, fragment
  destinations, inline text and recognized non-linear afterwords. No added
  dependency; this is not a full EPUB browser/layout engine.
- Unknown image-only reading pages are explicitly incomplete/awaiting OCR.
  Cover/front images are referenced in metadata and remain in the source.

Validation:

- **36 original synthetic tests pass**, including all 12 M0 tests; Ruff 0.14.2
  passes and `pip check` reports no broken requirements. Ruff was reused from an
  existing cache executable, not installed or downloaded.
- Tests cover PDF/EPUB structure, metadata/afterword routing, CLI, stable IDs and
  lineage, cache repair, interruption (including replacement before checkpoint),
  manual-edit preservation, generated revisions, unsafe paths and XML entities.
- Real local PDF imported from its server folder: **267 pages** → **242 text-layer,
  10 front-matter illustration, 15 unknown image-only reading pages**.
- Produced **9 chapters + Afterword**, **1,934 segments**, with **10 front-matter
  pages** stored as metadata. Afterword contains 61 segments.
- A second identical import was entirely cached; chapter hashes and mtimes were
  unchanged. Original and managed source hashes matched; original was untouched.
- **Not whole-book completion:** the image-only Commentary destination has no text
  layer (`p0255`), and the 15 unknown image-only pages still require Phase B
  OCR/review. Flags are visible in status; no text was invented for them.
- No real EPUB sample was supplied: EPUB validation is synthetic, not a claim of
  coverage for every publisher's formatting.

Private acceptance artifacts remain under `work/books/<book_id>/`; no book,
page image, voice, generated text/audio, model or work file is committed.
No model was loaded, no package/model was downloaded, and no sudo, system package
installation, source move/deletion or GPU residency experiment was performed.

Reproduce/view with `lnab status <book_id>`; see `docs/A1.md` for public contracts,
acceptance commands, recovery behavior and remaining parser limitations.

---

# A2 authorization — 2026-12-08

The user reviewed and approved A1 and authorized **A2 only**. M0/A1 history above
remains intact. A2 adds translation/basic config glossary, revision-aware marked
Markdown imports, approval, speech prep, segment-cached cloned narrator TTS,
Vietnamese Markdown/TXT and chapter MP3, persistent queue/worker/cancel.
All user operations are exposed through application.py for later UI reuse.

Required fixes: expensive identities use explicit semantic STAGE_VERSION, model
revision/quantization, prompt hashes, settings, glossary and context/input hashes,
not Python file hashes. Changed completed work becomes STALE with a reason and
requires explicit regeneration. Integrity and approval are chapter-scoped;
translation checkpoints chunks, TTS checkpoints speech chunks/segments. Imported
valid edits create immutable revision history. Invalid markers change nothing.
Later chapter translations need the preceding translated revision and summary.
An approved earlier edit marks later dependent translations/summaries STALE.
Image-only pages are warnings until B; no OCR implementation is authorized.

Commit checkpoints: (a) foundation fixes/tests, (b) real chapter translation,
(c) review/approval, (d) TTS/export, (e) durable worker. Pin Ruff in a dev extra.
Real chapter audio still requires the user's review and explicit approval.

## A2(b) real chapter translation checkpoint

Chapter 1 completed: **130 segments / 7 chunks**, **10,095 completion tokens**,
**148.052 s** total translation HTTP time across the interrupted and resumed runs,
**68.185 output tokens/s** including HTTP/prompt processing, and **70.48 decode
tokens/s** from accumulated server prediction timings. Summary compression took
three requests and produced 177 English words. Two segment warning entries flag
possible leftover English; these are heuristic warnings, not literary approval.

Budgeting uses the installed server's `/apply-template` then `/tokenize`, not a
character-count estimate. Chunk source JSON totaled 8,508 tokens; observed output/
source-JSON ratio was 1.187 (not a language-only tokenizer ratio). Reserving 1.5×
plus JSON overhead and a 512-token safety margin fit every request inside 8,192;
the largest measured prompt + output allowance + safety was 5,043 tokens.

A real **SIGKILL** was sent to the orchestrator after chunk 2 was committed.
Resume started from those two durable chunks, generated only chunks 3–7, and
asserted that both saved chunk mtimes were unchanged. Linux parent-death SIGTERM
prevents owned model children from surviving a killed orchestrator; the next
service started successfully without terminating unrelated GPU processes.
An initial harness invocation had an accidentally short one-second timeout and
was restarted with a 20-minute allowance; it is not counted as the hard-kill test.

Reading files and private chunk/budget/provenance reports remain under ignored
work/books storage. The chapter is **not approved** and no real-book TTS has run.

## A2(c) review and approval checkpoint

Shared application/CLI operations expose review show/import and approve. Both
marked English and Vietnamese files are validated before a revision is prepared;
unknown/duplicate/missing/reordered markers and competing JSON changes are
conflicts, not an arbitrary choice of an authoritative side. A human edit
rebaselines accepted source text only, never silently accepts changed prompts or
model settings. Reverting to old wording creates another historical revision.

Approval binds the exact revision and is idempotent. Synthetic tests verify that
an approved chapter-1 edit marks existing chapter-2 translation/summary STALE and
prints range 2–2; unapproved edits and stale translations cannot pass the audio
gate. No human review/approval of the real chapter is claimed by these tests.

## A2(d) speech, TTS and export checkpoint

Speech prep preserves reading text and emits a separate chunk/pause manifest.
Existing normalizers were checked before choosing a small explicit rule set:
vinorm 2.0.7 documents dictionary/case rewriting and has a 40 MB wheel/unclear
`AILAB` license metadata; vietnam-number 1.0.6 declares GPL-3.0-or-later and covers
number conversion rather than the whole speech-prep contract. Neither was
installed. Local rules cover integers, decimal/grouped numbers, DMY dates, clock
times, common units, markup and manually supplied pronunciation hints. This is
not a general Vietnamese linguistic normalizer; ambiguous notation needs review.

TTS uses the existing PyTorch VieNeu service and narrator, with semantic
text/reference/model/settings cache identities, bounded seed-varied retries and
silence/clipping/duration gates. MP3 export streams PCM/pauses and uses measured
two-pass ffmpeg loudnorm. Tests cover changed-segment-only synthesis and stale
audio refusal; reading text never acquires speech-only normalizations.

The user explicitly chose **Keep it unapproved** for the real chapter. Its
approval remains null and no real-book MP3 was created. Human edit/import,
approval, full real-chapter audio timing/RTF and listening acceptance are pending.

A separate **authored original synthetic fixture**, not a real-book substitute,
passed live GPU TTS and ffmpeg export through the worker: 3 speech chunks,
**13.120 s** speech, **14.920 s** stitched duration including pauses, aggregate
inference RTF **0.14618**, **zero gate failures**, 239,682-byte chapter MP3.
This RTF includes first-generation overhead and excludes model service startup;
it is not a warm whole-chapter performance claim. Source/translation were
explicitly authored test data, not misreported as model-generated prose.
Synthetic export/audio artifacts remain private under work/.

## A2(e) durable worker and final implementation checkpoint

The persistent library.db queue now supports idempotent submission, transactional
single-job claim, heartbeat, cancellation and dead-worker recovery with PID/start
ticks. A live owner is not stolen solely on timeout. One separate worker process
holds a library worker lock; shared application dispatch handles the same
chapter-stage operations as CLI. Stage-major batches retain the appropriate
model and release it on stage switch/CPU export/empty queue. CLI doctor also
dispatches through application.py and shares the same GPU lock.

All requested CLI commands are present. A real cached chapter-1 run completed via
`lnab worker --once` and stopped at approval. A real queued job was cancelled
through `lnab cancel`; running cancellation/heartbeat and actual dead-claimant
recovery are covered by original synthetic tests. Repeat real translation/run and
synthetic TTS/export were guarded against any service load and made **zero model
calls**. Completed inference caches with missing output require explicit repair;
partial interrupted chapters still reuse their finished chunk checkpoints.

**Implementation complete; human real-book acceptance pending by explicit user
choice.** Chapter 1 remains unapproved and has no MP3. No edits/approval were
fabricated and no synthetic audio metric is presented as real-book performance.
The next human step is review/edit → import → approve, then real audio acceptance
within A2. Do not start Phase B. Usage/contracts and limitations are in A2.md.

Final checks: **70 original synthetic tests pass**, pinned Ruff passes, dependency
checks pass, and all requested CLI help pages are exercised. Durable unit progress
is stored in state.db, including partial translated chunk/segment counts. Queue
requests bind policy/stage-version fingerprints and audio target approvals, so an
old queued explicit request cannot silently authorize changed policy/source/audio.
An inherited GPU-lock descriptor keeps ownership until an exiting owned child
has closed it, even if its orchestrator was killed; this is tested without models.

The final CLI test processed three cached jobs through `worker --once` (real
reading run, synthetic TTS, synthetic export) with service loading guarded to
raise if invoked: **zero model/service calls**. Real chapter approval remained
null and no real MP3 existed. The original PDF hash still matched. The real
summary requests totaled **14.005 s**, in addition to 148.052 s translation
requests; neither figure includes service startup, token-budget HTTP calls or
time spent interrupted. Private audit evidence is in the book's reports folder.

# Translation v2 authorization — 2026-12-09

The user approved V1 -> V5 -> V2 -> V3 -> V4. This supersedes the old A2-only
authorization and remaining Phase C scope. Phase B OCR is postponed. Implement
one phase, run full tests, pinned Ruff 0.14.2, dependency checks and privacy audit,
commit implementation then acceptance/report, and STOP until "continue".

Migration and v2 translation cover the selected volume's chapters 1-3 only.
Whole-volume E1 enrichment later reads extracted English only, using bounded
processing, evidence/temporal visibility and proposed knowledge. Proposed entries
are explicitly PROVISIONAL prompt context; P6 enforces only approved entries.
Address overrides are proposals only; repeated names are a soft style preference.

No gold files, dev/held-out splits or numerical promotion gate. The user decides
components by reading, imported-edit distance, violation counts/coverage, blind
files with separate key and per-pass timings. All edit pairs are recorded later,
but only currently approved parent chapters make them retrieval-eligible.
Before V4 ablations give time estimates; default to chapter 1, with separate
permission needed for chapters 2/3. No OCR, UI, multi-voice, fine-tuning, Q6_K,
ModernBookNLP, co-residency, automatic approval or real-book audio.

## V1 implementation checkpoint

Rich source ranges retain plain-text offsets, source anchors and PDF font/tag
evidence through reflow and segmentation. English reading views render emphasis;
original extraction/structure remain untouched during scoped migration.
Explicit dry-run/apply and a narrow source-snapshot rollback preserve IDs,
Vietnamese edits and history. Conflicting later English edits stop rollback
without any overwrite. Recovery journals block ordinary processing mid-migration;
applied rich sources cannot accidentally use the legacy draft dispatcher.

The original design/review notes were preserved privately before replacing the
public real-book diagnostic examples with synthetic ones. Accepted A2 code/config
and effective settings are frozen privately for later isolated baselines;
no chapters 2/3 baseline inference was run in V1.

Implementation validation: **96 synthetic tests passed**, pinned Ruff **0.14.2**
passed, and pip dependency checks passed in lnab, lnab-llm and lnab-tts.
The staged privacy audit passed for all 92 public files, including private
12-word phrase-overlap checks; staged diff/whitespace review passed. No work/,
book-derived text, voice, audio, model or private knowledge files are staged.
Real dry-run aligned all
592 IDs (130/272/190) without conflicts, recovering 17/56/37 styled segments
and 33/104/78 style ranges. Real migration apply and page-sample acceptance
follow the implementation commit. No source or Vietnamese chapter file was
changed by the dry-run, and no model service was loaded.

## V1 real acceptance and phase stop

Implementation commit: **4bfe7c0**. The explicit application migration applied
only chapters 1-3. All **592/592 segment IDs** and all plain English/Vietnamese
segment values were preserved; chapter source schemas now carry rich ranges.

| Chapter | IDs preserved | Styled segments | Style ranges |
|---|---:|---:|---:|
| 1 | 130/130 | 17 | 33 |
| 2 | 272/272 | 56 | 104 |
| 3 | 190/190 | 37 | 78 |

The dry-run had no alignment conflicts. Source range **1-3** is recorded in
STALE reasons with the dependent range (1 onward). Actual existing invalidated
jobs are chapter **1-1**, stages **translate and summary**. No translation jobs
were manufactured for chapters 2/3 and no later chapter was migrated.

All **33 protected-file hashes** were unchanged: original PDF, original
extraction/clean/structure, chapters 4-10 source views, chapter-1 Vietnamese
Markdown/TXT, original A2 revision snapshot, draft chunks and summaries.
The original chapter-1 A2 revision remains archived exactly; its current source
head is a new, unapproved migration revision. Chapters 2/3 still have no
Vietnamese output. Baseline generation is deferred to the later comparison work.

Private evidence (not committed):

- `work/books/accel-world-v01/reports/v1-acceptance.json`
- `work/books/accel-world-v01/reports/v1-acceptance.before.json`
- `work/books/accel-world-v01/metadata/rich-migration.json` identifies snapshot
  `e9fef78f3b7c383a7ab5efd515b47943ed745758d10315aa0d98c6a263c79e00`.
- Under that book's `migrations/<snapshot>/`: `plan.json`, `before/`,
  `journal.json`, and `samples/index.json` with nine page PNGs.
- Visual sample inspection covered physical pages 12, 30 and 66, one per chapter,
  including partial-inline italics. Font/style evidence and Markdown are retained
  privately; no book quotations or images are included in this report.
- `legacy-a2/manifest.json` indexes frozen A2 code/config/effective settings.

The real acceptance harness guarded both service loading and model chat:
**zero model calls and zero service loads**. Repeated apply was cached and
preserved all sampled file mtimes. Both resume and explicit legacy translation
were refused for rich-source chapters. Chapter status reports no integrity
conflicts. No approval was issued and no real-book audio was produced.

Rollback was verified with synthetic fixtures, not by inventing real user edits:
it restores source/style snapshots, retains later imported Vietnamese edits and
history, stops on later conflicting English edits or unimported file changes,
and resumes after publication/pointer interruptions. No generic undo was added.

Final phase validation: **96 tests pass**, pinned **Ruff 0.14.2** passes;
dependency checks pass in all three environments; staged privacy/phrase-overlap
audit and diff/whitespace review pass. No installs, downloads, deletion, GPU
inference, OCR, E1, UI or V5 benchmark was run.

**V1 complete. STOP. Await the user's "continue" before V5.**

# V5 authorization and implementation checkpoint — 2026-12-09

The user said "Continue", authorizing V5 only. V1 stays complete and V2 remains
blocked until the next "continue". Installed llama.cpp help/version were inspected:
build 13069, aace1f594; all required context/reasoning/batch/KV/overflow controls
are available. No runtime/library/model change or download is required.

V5 adds explicit text-only service profiles, profile-aware pool residency,
separated analysis reasoning, actual-free-VRAM/RAM telemetry and a resumable
synthetic fixed/near-capacity benchmark behind application.py/CLI. The harness
keeps production book state and legacy 8192-context defaults untouched.
See V5.md for workloads, exact controls, cache identity and measurement caveats.

Pre-measurement implementation checks: **109 synthetic tests pass**, Ruff
**0.14.2** passes, pip checks pass in lnab/lnab-llm/lnab-tts, and the staged
97-file privacy audit (including private phrase matching) and whitespace review
pass. Measurements and selected budgets follow in the acceptance checkpoint.

## V5 runtime integration and recovery checkpoint

Live admission identified the desktop's remote-display, terminal and browser as
NVIDIA C+G contexts. Their exact executables are now verified and preserved,
including Chromium's flattened process title; unknown compute processes still
block the benchmark. No desktop/unrelated process was terminated and no file
was deleted.

An initial plain-JSON trial exposed ambiguous map/marker formatting. Its private
checkpoints/logs remain diagnostic evidence; a short harness deadline interrupted
that trial. No failed trial measurements are pooled into the accepted comparison.
The corrected workload explicitly specifies keyed maps and uses the runtime's
documented JSON-schema response format. The schema constrains shape, not marker
values or meaning. Workload/benchmark semantic versions advanced to 2.

Interrupted service attempts now reserve distinct startup records and retain
pre-interruption memory peaks; synthetic interruption tests confirm that finished
requests are not repeated. Explicit profile selection stores measured provenance,
validated pass budgets and modeled chapter costs without changing legacy defaults
or any book revision. Completed unchanged real benchmark rerun was guarded:
zero service loads and zero inference calls.

Full integration validation: **114 synthetic tests pass**, Ruff 0.14.2 passes,
and dependency checks pass in all three environments. The accepted live comparison,
selection and sanitized measurement tables are recorded in the acceptance report
below; private outputs remain ignored.

## V5 acceptance — selected 32k text-only; STOP before V2

Implementation checkpoints: **7f26123**, **47c3a5a**. Authoritative run:
`d25705cfa6bd4f02200c5c1bd7490d81ff67b4ad82055a63eb80b9c27bf17bae`.
All numbers below are from the corrected version-2 synthetic workload, not
the diagnostic trial or private book inference.

| Context | Peak service / total VRAM (MiB) | Minimum free (MiB) | Startup (s) | Failed requests |
|---|---:|---:|---:|---:|
| 8,192 | 5,442 / 6,142 | 9,706 | 1.344 | 0/18 |
| 16,384 | 5,706 / 6,406 | 9,442 | 1.351 | 0/18 |
| 32,768 | 6,234 / 6,934 | 8,914 | 1.352 | 0/18 |

| Context | Fixed prompt / decode (tokens/s) | Near-capacity prompt / decode (tokens/s) | Near input tokens |
|---|---:|---:|---:|
| 8,192 | 2,481 / 66.57 | 3,141 / 64.23 | 7,132–7,162 |
| 16,384 | 2,450 / 66.38 | 3,077 / 61.29 | 15,332–15,352 |
| 32,768 | 2,437 / 66.58 | 2,889 / 56.45 | 31,709–31,728 |

Speeds are medians of warm requests across analysis/draft/refine; first requests
are retained separately. Fixed inputs/output settings are identical across sizes,
verified by workload hashes. Near inputs deliberately grow, so their increased
latency is not a fixed-workload regression. Memory includes the active desktop;
reported free memory accounts for driver reservation. Sampled peaks are not
allocator high-water marks.

All **54/54** comparison requests passed structural/retrieval smoke gates with
zero prompt-cache use and no unexpected reasoning. Actual slot contexts matched
requested sizes. Each over-context probe returned HTTP **400**, with no silent
context shift. Process RSS peaks were about 1.34–1.36 GiB and available host RAM
stayed above 24 GiB. Startup included native warmup; these are not cold-disk tests.

Select **32k**: it comfortably exceeds the 3 GiB free-VRAM margin and fixed
workload speed is essentially unchanged. Do not fill the window unnecessarily.
Future v2 uses the validated private selection; legacy production config remains
8192 and no existing translation identity, source or revision was changed.

### Selected pass ceilings (tokens)

| Pass | Input ceiling | Output ceiling | Safety reserve |
|---|---:|---:|---:|
| E1 | 23,552 | 7,168 | 2,048 |
| P2 | 23,552 | 7,168 | 2,048 |
| P4 draft | 22,528 | 8,192 | 2,048 |
| P5 refine/repair | 22,528 | 8,192 | 2,048 |
| P7 memory | 26,624 | 4,096 | 2,048 |
| P8 proposals | 26,624 | 4,096 | 2,048 |

Input includes all template/context/source material. Start around **2,400 source
tokens per draft chunk**, shrinking to fit both draft and refine; ceilings are
not targets. Structured outputs/windows also remain bounded. Thinking, if later
enabled for analysis, consumes output allowance rather than extra space.

### Updated chapter cost projection

For the already measured chapter-1 scale (130 segments, 8,508 source-JSON tokens,
10,095 Vietnamese completion tokens), modeled from measured throughput:

| Future pass | Projected minutes |
|---|---:|
| P2 analysis | 1.49–1.86 |
| P4 draft | 2.70–3.24 |
| P5 refine | 2.75–3.08 |
| P7 memory | 0.69–0.90 |
| Combined modeled work | 7.64–9.08 |
| Working chapter allowance | **8–13** |

These are **projections, not actual timings of unimplemented V2/V3 passes**.
Assumptions: five analysis/memory windows, four draft/refine chunks, bounded
knowledge/prompt overhead, 40 analysis tokens per segment and 384 memory output
tokens per window; P7 uses structured-analysis throughput as a proxy. The
allowance adds 30% plus one minute to the upper model. Longer chapters scale
with source/output length, number of scenes and repairs.

**Whole-volume E1 is additional**, not folded into chapter minutes: an illustrative
18k-input / 2k–4k-output extraction window models about 0.65–1.4 minutes, plus
bounded merge calls. Window count/output density are not yet measured; V2 must
report actual whole-volume E1 time. Imported-edit P8, newly generated legacy
baselines, ablations and human review are also excluded.

### Reasoning probe, provenance and safety

The separate sequential 32k thinking-on analysis profile passed **3/3** requests.
Its warm wall time was **5.607 s**, versus **2.171 s** off, with **377 versus 119**
completion tokens. All three final synthetic answers were identical; reasoning
was separated from JSON. This is not evidence of a real-book quality benefit.
Keep thinking off by default; no per-request toggle under an off-only server is
assumed. Startup deprecation/disabled-cache notices are documented in ENVIRONMENT.

Private evidence, never committed:

- `work/v5/context/<authoritative-run>/report.json` and its immutable ledger,
  request/workload checkpoints, per-service startup/memory records and logs.
- `work/v5/context/selection.json`: accepted translation profile, semantic key,
  measured-report checksum, pass budgets and chapter projection assumptions.
- `work/v5/acceptance-measurement.json`, `acceptance-final.json` and
  `acceptance.before.json`.
- The earlier contract-diagnostic run remains under `work/v5/context/`; its
  failed/incomplete outputs are not included in the accepted tables.

All **138 protected book files** (including state, source, revisions, chapter
views, frozen A2 files and reports) are byte-identical. An unchanged benchmark
rerun was guarded against both service loading and inference: **zero calls**.
No approval, real-book translation/audio, E1/OCR, new model, install, package
change, UI or co-residency experiment occurred.

Final validation: **114 tests pass**, pinned **Ruff 0.14.2** passes, all three
environment dependency checks pass, staged 97-file privacy/phrase-overlap audit
and diff review pass. Full synthetic reasoning/overflow/resume/caching tests are
included. Synthetic benchmark success does not certify literary faithfulness.

**V5 complete. STOP. Await the user's "continue" before V2.**

# V2 authorization and fixed-model decisions — 2026-12-09

The user explicitly authorized V2 only: P1 scenes (chapters 1-3 plus an auxiliary
whole-volume index), E1 over the entire extracted English volume, then P2 scene
analysis for chapters 1-3. Stop after validation, commits and report; do not begin
V3. No translation, audio or approval is authorized in V2.

**Model is fixed: Qwen3.5-9B Q4_K_M.** Drop any model-comparison phase and all
fine-tuning/DPO/CPO/training tracks, superseding older deferred-track wording.
V4 edit learning remains in-context retrieval of user edit examples from currently
approved parent chapters, not training. All v2 inference (E1, P2, later P4/P5/P7)
uses the accepted **32k text-only profile with thinking off**. A2 legacy retains
its frozen 8k configuration; do not change A2 defaults.

E1 uses bounded windows with small overlap, evidence-preserving merge, stable
character IDs and per-fact evidence/valid_from with within-chapter cutoffs.
Emphasis is evidence, never proof of thought/message kind. Generic Vietnamese
address guidance is committed in config/prompts/address_rubric.md, obeying
config/style.yaml; proposed narration/address choices are not source facts.
Private characters/address/relations are proposed, and reruns preserve user edits
and approvals. Review list is work/series/accel-world/review/characters.md.
P2 validates IDs/evidence and preserves unknown/low-confidence attribution.

At the phase stop report whole-volume E1 extract/merge time, window count,
failures/retries, character/address proposal counts and review path; P2 chapter
timings, unknown speaker/addressee rates, low-confidence counts and a short
sampled-label audit. Unchanged reruns must make zero model calls; changed
dependencies become STALE with reason/range, never automatic regeneration.

## V2 implementation checkpoint

P1 adds source-anchor-aligned rich auxiliary data and evidence/confidence scene
sidecars without rewriting canonical chapter views. E1 uses chapter-bounded
opening/overlap windows, native token ceilings, grounded claim rejection,
conservative within-chapter visibility and a deterministic evidence-preserving
merge (no LLM rewriting or retroactive identity union). New private YAML/JSON
entries are proposed; append-only publication preserves existing entries/comments
and approvals, with changed proposals separated for review. RelationshipStore
keeps editable JSON authoritative behind a derived SQLite graph.

P2 uses the same accepted 32k/off service sequentially, exact IDs/evidence,
time-filtered provisional/approved knowledge and explicit unknown/low-confidence
labels. Window summaries are not story memory. Chapter-scoped result sidecars
and a 20-segment private audit never replace translations or approve chapters.

Implementation checks before real-book inference: **131 synthetic tests pass**,
Ruff **0.14.2** passes, and dependency checks pass in all three environments.
Tests include zero-call unchanged reruns, interrupted call/publication recovery,
output splitting, malformed-output retries, future-fact exclusion, preserved
human edits/approvals and approved-pair precedence. No model weights, package,
system dependency or A2 default changed. Real acceptance follows this checkpoint.

## V2 pause/restart checkpoint — 2026-12-10

The user requested a stop before shutting down, then explicitly requested resume.
The owned V2 orchestrator/model were stopped; no unrelated process was stopped.
Persisted state: E1 extraction/merge complete (29 window/call checkpoints),
P2 chapter 1 complete, chapter 2 interrupted after three completed windows;
chapter 3 has not started. Resume must reuse saved work, not regenerate it.

Additional safety checks reject incomplete/changed evidence hashes and validate
merged append payloads before touching editable knowledge. Existing entries remain
append-only/preserved. **133 synthetic tests pass**, pinned Ruff 0.14.2 passes.
V2 remains the only authorized phase; no V3, translation, audio or approval.

### V2 review/snapshot hardening during resumed work

Completed E1 has 29 windows covering 1,934 extracted-English segments, 13 proposed
character cards and 38 proposed directional address pairs. Its completed model
requests total 986.310 seconds, with zero failed requests/retries. Ninety
unsupported/unresolved candidate claims were rejected rather than published;
these are validation exclusions, not transport failures. P2 is still pending.

The generated review now names both parties, shows short fact evidence IDs, and
counts overlapping aliases once per text span. Chapter analysis uses a frozen
knowledge snapshot for both its cache identity and every window; intervening
relevant human edits mark the output STALE and require explicit regeneration,
rather than mixing policies. Targeted V2 tests: **21 pass**, pinned lint passes.
No inference prompt/profile/source data changes are required for unchanged saved
work. Existing completed checkpoints remain eligible for reuse.

### V2 local-service failure recovery — 2026-12-10

During resumed chapter-2 P2 window 10 the owned llama-server aborted with CUDA
"launch timed out"; the kernel recorded NVIDIA watchdog Xid 8. Its request ended
with a disconnect followed by two refused connections. Completed windows and all
three failed-attempt records were retained. This is not evidence of an OOM or a
model-quality failure. No driver, system package, model, profile or GPU setting
was changed.

A transport-only failed batch can now be retried on a later explicit invocation
after a fresh local service starts, without overwriting old attempts/outcomes.
Each invocation remains bounded to three attempts; valid completed inference
and deterministic output failures are still reused, not discarded. Regression
tests verify recovery, retained failed-attempt hashes/mtimes and zero-call
completed reruns. Full suite **136 passes**, pinned Ruff 0.14.2 passes.

## V2 execution/engineering acceptance — 2026-12-10

P1, whole-extracted-volume E1 and chapters 1-3 P2 are complete. All seven scoped
jobs are DONE. This accepts execution, preservation and resumability checks,
**not semantic accuracy or user approval**. V2 stops here; V3 is not authorized.

### Whole-volume E1

- Coverage: **1,934 extracted English segments**, chapters 1-10 including the
  imported afterword; 15 unavailable image-only pages remain untranscribed.
- **29 windows / 29 requests**, zero failed requests/retries or output splits.
- Extraction: **986.310 seconds** cumulative request time (16.44 minutes);
  **989.381 seconds** extraction wall time. Deterministic final merge:
  **0.002429 seconds**, with no merge-model request.
- **13 character cards / 38 directional address proposals**, all still proposed
  (PROVISIONAL); 90 unsupported/unresolved candidate claims were rejected.
- Private review: `work/series/accel-world/review/characters.md`. Editable
  character/address/relationship data remain private and unapproved.

### Chapter P2

Times below are cumulative persisted request seconds, including failed requests
and output-exhaustion attempts, not elapsed time across shutdown/restart pauses.
Unknown rates use eligible kinds assigned by the model, so are descriptive
diagnostics, not accuracy measurements. Speaker eligibility is dialogue, message,
thought or unknown; addressee eligibility is dialogue/message.

| Chapter | Segments | Request time | Unknown speaker | Unknown addressee | Low confidence |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 130 | 533.534 s / 8.89 min | 6/21 (28.57%) | 7/20 (35.00%) | 5/130 |
| 2 | 272 | 1,428.934 s / 23.82 min | 10/126 (7.94%) | 9/115 (7.83%) | 13/272 |
| 3 | 190 | 1,164.216 s / 19.40 min | 5/87 (5.75%) | 5/84 (5.95%) | 24/190 |

Total **592/592** segments; 21/234 eligible unknown speakers, 21/219 eligible
unknown addressees and 42 low-confidence segments. All-segment unknown
speaker/addressee counts are respectively 6/7, 10/9 and 5/7; chapter 3 includes two
unknown addressees outside the addressed-kind denominator. Five chapter-2
addressed segments use none rather than unknown.

Persisted P2 request counts are 8/21/16 by chapter. Eleven failed attempts comprise
eight output-exhaustion attempts (handled by eight deterministic window splits)
and the three retained transport failures from the NVIDIA watchdog/server exit.
Chapter 2 records three retries; chapters 1/3 record zero. No failed window
remains unresolved. Successful output windows: 7/15/12 by chapter.

Private 20-segment sampled-label audit:
`work/books/accel-world-v01/analysis/v2/audits/89966026fd74f865146be96225d8ee8e5bd5415f1f673963965e6285d71345e6/segments.md`.
Private review findings: `work/v2/review-findings.md`.

### Sampled semantic findings — not a quality pass

The targeted audit is not random, not a gold set and not a basis for an accuracy
percentage. Inspection found confidently incorrect speaker/addressee labels and
mixed narration/dialogue kind errors. Some earlier literal identities are
conservatively withheld because their matching card name becomes visible only
at a later producing-window cutoff. This increases unknown counts.

The E1 review also exposes full-sentence mention surfaces stored as alias facts:
literal evidence validation does not establish that a surface is a true alias.
These can contaminate registry/cast hints and name-frequency rankings. Some
address proposals contain ambiguous alternatives, third-person forms or English
terms rather than a resolved Vietnamese directional pair. None were approved,
silently edited, dropped or retrospectively merged during acceptance. A semantic
fix would require appropriate stage-version changes and explicit regeneration
authorization; the completed saved outputs are retained for the user's review.

### Final engineering checks and stop

`work/v2/acceptance-final.json` records protected-file/head preservation, **107
unchanged protected files**, **208 saved checkpoints preserved by hash and
mtime**, no real-book audio and a guarded unchanged rerun with **zero model
calls**. Completed E1 and chapter-1 P2 were reused. The final invocation took
1,577.276 seconds including service startup and remaining work; this is not a
fresh whole-pipeline benchmark.

Final full suite: **136 tests pass**. **Ruff 0.14.2** passes; pip checks pass
in lnab, lnab-llm and lnab-tts. The 112-file public index privacy/phrase audit
passes. No book-derived prose, knowledge, analyses, weights, voices or work/
files are committed. No package/model/driver/A2-default changes, translation,
audio or chapter/knowledge approvals were made. The owned model service is no
longer resident; unrelated desktop GPU processes remain untouched.

Implementation/recovery commits precede this acceptance/report commit. Stop at
V2 with the semantic caveats above; await the user's separate instruction before
any V3 work or regeneration.

## V2.1 authorization — 2026-12-10

The user reviewed V2 and explicitly authorized F1-F6 corrections and fresh
whole-volume E1 / chapters 1-3 P2 with bumped STAGE_VERSIONs. Preserve old V2
checkpoints and knowledge/review snapshots for comparison; never delete them.
Separate short mentions from evidence-backed aliases; use registry ID refs and
user-only same_as links; broaden time-safe cast; add unlisted and literal cues;
support manual/approved and cross-volume knowledge; flag hash mismatches;
compact narration and measure output to choose windows; feed validation failures
into retries. Generate a 40-item checkbox attribution audit with a scoring
command. Eight minutes per chapter is a performance target, not permission to
change model/profile or claim unmeasured success.

Fixed Qwen3.5-9B Q4_K_M / 32k / thinking off and all privacy, preservation,
single-service and no-translation/audio/approval rules remain unchanged.
Commit implementation checkpoints and final measured results; STOP after V2.1.
V3 remains unauthorized.

### V2.1 implementation checkpoint

E1 extraction/merge and P2 semantic versions are bumped to 2. Synthetic tests
cover short mention versus alias handling and rejection counts, registry-ID
reuse and alias direction resolution, manual/approved and cross-volume
visibility, same_as/duplicate evidence, cast composition, compact narration,
unlisted and cue caps, reason-bearing greedy retries, protected engine refresh,
retirement without deletion, versioned-output preservation and tick scoring.
Old knowledge is snapshotted before explicit regeneration; only demonstrably
unchanged unapproved engine records are refreshed, with archived prior bytes.
Manual/approved/edited/commented records are not overwritten.

The P2 planner starts with 16 calibration segments, then uses measured output
tokens / native speech-row token counts with conservative headroom. This is an
implementation checkpoint, not a claim that the eight-minute target is met.
Final live measurements and user-scored accuracy remain pending. Full synthetic
suite **151 tests pass**, Ruff **0.14.2** passes. No new package or system change.

### V2.1 post-run review hardening

Review-only duplicate detection also flags conservative short-form/spelling
variants and direct literal identity statements, with evidence IDs; it never
creates aliases or joins identities. Explicit same_as views retain the source
fact's approval label and cannot expose a later-volume target label early.
Comment protection includes inline comments in unchanged generated YAML blocks.
These fixes leave the actual run's unlinked knowledge contexts unchanged; a
guarded fresh-process cached rerun confirms **zero model calls**.
Full suite after hardening: **154 tests pass**; Ruff 0.14.2 and all three
environment dependency checks pass.

## V2.1 execution/engineering acceptance — 2026-12-10

Completed the explicitly authorized fresh whole-volume E1 and chapters 1-3 P2
using **E1 extraction/merge/P2 STAGE_VERSION 2**, fixed Qwen3.5-9B Q4_K_M,
accepted 32k text-only profile, thinking OFF. No translation/audio or approvals.
All seven scoped jobs are DONE. Stop here; **V3 remains unauthorized**.

### E1 actual results

- **1,934 extracted English segments** covered across chapters 1-10. Fifteen
  unavailable image-only pages remain untranscribed; no OCR was attempted.
- **30 successful windows**, **1 split**, **41 request attempts**. Eleven
  failed attempts comprise ten registry-ref validation failures and one output
  exhaustion; ten retries carried validation reasons. No transport/GPU failure.
- Cumulative request time **1,196.261 s / 19.94 min**; extraction wall time
  **1,200.037 s / 20.00 min**. Deterministic merge **0.002187 s**, no merge model.
- **23 rejected surfaces**, within **90 total rejected candidate claims**.
- Active knowledge: **16 character cards / 21 address proposals**, all
  PROVISIONAL/proposed. No sentence aliases appear in the regenerated review.
- **2 possible duplicate pairs**, now covering conservative short-form/spelling
  variants with evidence. These are candidates only: no identities were joined.
- **0 entries marked for source-hash review** in this unchanged-source run.
  Manual/approved and cross-volume/hash-change behavior is covered synthetically.

### P2 actual results

All **592/592** requested segments were covered. The planner calibrated on
16 segments per chapter and selected subsequent windows from measured output
tokens and native speech-row token counts. Actual successful windows: **6/10/7**;
all **23 requests passed**, with **zero retries and zero splits**.

| Chapter | Segments | Request seconds | Chapter wall time | Cast min / mean / max | Unlisted speaker / addressee | Inferred / invalid cues |
| --- | ---: | ---: | ---: | --- | --- | --- |
| 1 | 130 | 202.625 | 203.035 s / **3.38 min** | 2 / 3.00 / 4 | 0 / 0 | 0 / 8 |
| 2 | 272 | 488.211 | 489.009 s / **8.15 min** | 3 / 3.60 / 5 | 0 / 0 | 48 / 20 |
| 3 | 190 | 345.500 | 346.100 s / **5.77 min** | 2 / 3.57 / 5 | 0 / 0 | 19 / 5 |

Chapter 2 is **9.009 seconds over a strict eight-minute wall-time target**;
do not claim every chapter finished below eight minutes. These chapter wall
measurements exclude whole-volume E1 and shared service startup. The full fresh
acceptance invocation took **2,279.486 s / 37.99 min**, with **64 model requests**.

Totals: **0 unlisted speakers/addressees**, **67 inferred cues / 33 invalid
cues**. All inferred/invalid cue rows are at most medium confidence; temporal
checks can reduce them to low. `unlisted` is available and tested, but the real
model chose unknown rather than unlisted in this run.

Eligible unknown speaker rates: **12/21 (57.14%)**, **20/119 (16.81%)**,
**5/88 (5.68%)**. Eligible unknown addressee rates: **9/16 (56.25%)**,
**13/103 (12.62%)**, **4/85 (4.71%)**. Low-confidence segment counts: **1/44/5**.
These are model-kind-dependent diagnostics, not semantic accuracy estimates or
proof of improvement. Attribution uncertainty and questionable policy proposals
remain for human review; no boxes were ticked by the agent.

### Review paths and scoring

- Character/duplicate review:
  `work/series/accel-world/review/characters.md`.
- User attribution review: **40** full-text speech/thought/message items
  (**14/13/13** by chapter), speaker/addressee/cue and blank correct checkboxes:
  `work/v2/attribution-check.md`.
- Score command, run from the repository with the lnab environment:
  `lnab attribution-score work/v2/attribution-check.md`.
  After reviewing every item, add **`--complete`** to treat blanks as incorrect
  and compute joint speaker/addressee sample accuracy. Before that, accuracy is
  null. Current state: **0 ticks, not reviewed**, not a zero-accuracy score.
- Original live acceptance: `work/v2.1/acceptance-final.json`. Final reviewed
  diagnostics after zero-call review hardening:
  `work/v2.1/acceptance-reviewed.json`.

### Preservation, final checks and stop

**285 old V2 files** are retained in their original pass directories with
unchanged hashes AND mtimes. Old editable knowledge/reviews and a consistent
job-state database snapshot are under **`work/v2.1/before/`** with a manifest.
Prior regenerated file bytes also remain under series `versions/files/`.
Unchanged old engine proposals absent from this run are retired from the active
view, not deleted from YAML/JSON: **2 cards / 38 addresses / 51 relations**.
Human edits/approvals/manual entries and comments remain protected; same_as is
user-directed, not an automated merge.

**107 protected source/translation/revision/default files** and all chapter
heads are unchanged; no chapter or knowledge approvals, audio, training, model
comparison, new weights/packages or system/driver/A2-default changes. The owned
model service exited cleanly; unrelated desktop GPU processes were preserved.
Both the live acceptance's unchanged rerun and a fresh-process guarded final
rerun made **zero model calls**.

Final suite: **155 synthetic tests pass**; pinned **Ruff 0.14.2** passes;
dependency checks pass in lnab/lnab-llm/lnab-tts. The **114-file staged
privacy/phrase-overlap audit passes**; no book data or work/ outputs are committed.
Implementation/review fixes are committed before this acceptance/report.
**V2.1 is complete as an engineering run; semantic accuracy awaits the user's
40-item review. STOP before V3.**

## V2.2 authorization and Step-0 diagnosis — 2026-12-10

The user reports roughly 25/40 V2.1 attributions correct (chapter 1 roughly
6/14) and explicitly authorizes G1-G10, private corrected regression scoring,
fresh whole-volume E1 plus consolidation and chapter 1-3 P2 with bumped
semantic versions. Preserve V2/V2.1 outputs. No V3, translation, audio, training
or approval. Optional thinking-on A/B is not required and is skipped initially.

Before implementation, the original target payload was reconstructed under
work/v2.2/diagnosis/ and verified against all three original chapter knowledge
fingerprints and its saved request schema. The original wire payload had not
been archived. The explicitly named speaker was in the allowed enum: unknown
was returned by the model itself, not substituted by the validator. There was
no deterministic speech-tag candidate or disagreement warning. The other
participant was absent, preceding context covered only two segments, and
nearby emphasis was supplied only as offsets alongside plain text.

All 16 active cards had zero alias facts. A conservative audited name-part
check found 3/23 target windows with 4 missing character/window cases when
only short person names occurred. One case was lexical filtering alone;
three also involved temporal name visibility. Generic color/title words and
windows containing the canonical full name were excluded. Counts are diagnostic
lower bounds, not a gold accuracy score. Implementation starts after this report.

### V2.2 implementation checkpoint

Implemented inline style rendering and exact italic-span inventory/schema,
scene POV with labelled fallback, literal speech-tag/vocative candidates,
same-scene identity look-ahead with reveal gates, whole-scene bounded context and
ten previous labels, cue-type/optional splice-quote validation, proper-name-part
aliases and proposed nicknames, persona/known_by records and groups, chapter-sized
E1 planning, non-applying volume E1b, and direct-address rejection/deduplication.
Version identities: source 1, P1 2, E1/merge/P2 3, new E1b 1.

Exact payloads/prompts/schemas/settings are checkpointed. Updated human checks
exclude previous IDs and expose strata; private regression data is never loaded
by inference. User gold excludes one ambiguous item and scores V2.1 at **25/39
(64.10%)**, chapter 1 **5/13**, chapters 2/3 **10/13** each. This is a known
regression set, not held-out accuracy, a training set or a promotion threshold.
Optional thinking-on A/B is skipped; all live work stays on the accepted off
profile. Final actual accuracy, semantic span labels, review strata and times
remain pending the explicitly authorized fresh run.
Implementation checks: **168 synthetic tests pass**, pinned Ruff **0.14.2**
passes, and dependency checks pass in all three environments.

### V2.2 long-window validation recovery

The fresh run completed two extraction windows, then exhausted three attempts
on an existing registry character incorrectly emitted as ref:new. No GPU or
transport failure occurred. Inspection showed system-prefix-only feedback was
ignored near the long input ceiling. Retain the successful windows and all
failed request/attempt evidence. Retry temperature is now 0.15 (first attempt
still 0), with the failure reason and registry reminder repeated after source
data. Explicit resume may create one new bounded three-attempt batch while
preserving the old exhausted batch. No automatic ref repair/identity merge.

### V2.2 channel/schema and retry-headroom correction

E1 extraction, merge and E1b completed; P2 chapters 1/2 completed and chapter 3
stopped at a missing dialogue channel after three attempts. This was an
implementation error: semantic validation required channel while the generation
schema still made it optional. All inspected P2 failed attempts were missing
channels, not output exhaustion. Near-capacity context then left insufficient
room for feedback and caused unnecessary recursive splits.

Dialogue now has its own required-channel schema branch. New P2 input planning
reserves 1,024 tokens for feedback within the unchanged 23,552 accepted ceiling.
Legacy split decisions are recovered from child checkpoints; prior failed
responses/outcome reasons are immutable and are not rewritten under corrected
schemas. Successful E1/E1b and chapter 1/2 P2 remain cached; resume only unfinished
chapter-3 work. Regression tests reproduce both a partial failed batch and the
legacy child-only split history. **172 tests pass**, pinned Ruff 0.14.2 passes.

## V2.2 measured stop — 2026-12-10

The authorized regeneration completed with source version 1, P1 version 2,
E1/merge/P2 versions 3 and E1b version 1. All eight scoped jobs are DONE.
**Engineering preservation/coverage checks pass; semantic accuracy is not a
quality pass.** Stop before V3. No output was manually corrected or approved.

### Step-0 recap and gold comparison

Diagnosis was reported before coding. All **16/16** V2.1 active cards had zero
aliases. An audited lower-bound check found **3/23** short-name-only target
windows with four missing character/window cases: one lexical-only and three
also affected by temporal visibility. For the user's explicit-tag example,
the correct speaker was allowed by the original enum; unknown was the model's
raw answer, not a validator substitution. Only two earlier context segments
were provided, the other participant was absent and nearby emphasis was
offset-only. Reconstructed payload/schema and fingerprints remain private
under `work/v2.2/diagnosis/`.

The user-corrected private gold excludes one ambiguous item: **39** scored
items. Uncorrected items retain the user's accepted original predictions.
The unchanged gold was never supplied to inference.

| Known-regression metric | V2.1 | V2.2 |
| --- | ---: | ---: |
| Joint speaker AND addressee | **25/39 (64.10%)** | **26/39 (66.67%)** |
| Joint attribution plus expected kind/channel | 25/39 (64.10%) | 25/39 (64.10%) |
| Chapter 1 attribution | 5/13 | 8/13 |
| Chapter 2 attribution | 10/13 | 9/13 |
| Chapter 3 attribution | 10/13 | 9/13 |

Six attribution errors were fixed but five previously accepted pairs regressed:
net **one** additional correct pair. Fewer unknowns did not imply reliably
correct attribution. This is a known regression diagnostic, not held-out
accuracy, a training set, a promotion threshold or a chapter approval.
Optional thinking-on A/B was **not run**; all live inference stayed thinking OFF.

### E1 / E1b times and knowledge

E1 covers **1,934 extracted segments** across the whole imported volume. Fifteen
image-only pages remain unavailable; no OCR. It completed **24 output windows /
45 request attempts**, with **4 splits**, **21 failed attempts** and **17 retries**.
The failures were nineteen registry-ref validation failures and two output
exhaustions; two additional input-budget splits account for the four total.

Cumulative E1 request time, including failed attempts across invocations:
**2,091.794 s / 34.86 min**. The completing invocation's extraction wall field is
**1,763.722 s / 29.40 min** because it reused earlier windows; it is not a fresh
end-to-end extraction time. Final deterministic merge: **0.032189 s**.
E1b: **121.916 s / 2.03 min** request time, **125.017 s** wall time, three
requests/shards, zero splits/failures/retries. It retained **14 review-only
proposals**, rejected 23 unsupported claims and applied **zero** suggestions.

E1 rejected **105 candidate claims**, including **35 surfaces** and **9 address
pairs** (four third-person-only other terms, five lacking literal support).
Another **13 address duplicates** were suppressed deterministically. Active
knowledge contains **15 entities**, **25 distinct entity/alias surfaces**,
**22 address proposals**, **4 personas**, **2 groups**, **8 duplicate candidates**
and **0 source-hash review mismatches**. Three cards still have zero aliases.
All cards/address entries remain proposed; no automatic identity union.

There are three proposed persona_of records and one unlinked persona. Exact
labels, IDs, revealed_at, known_by, evidence and per-link concerns are in the
private character review and `work/v2.2/semantic-review.md`. Important limitations:
one extracted link mistakes a suspected identity for an established reveal;
another has a later-than-appropriate revealed_at after later-window replacement.
The school-net avatars and recurring parent requested in G8/G9 were **not**
successfully extracted as entities in this run. E1b also confuses person/persona
same_as and some registry IDs. These requests are supported by the contracts
and prompts, but **real output completeness/correctness remains unmet**.
Do not approve or silently repair these saved proposals.

### P2 request times, unknowns and span coverage

All **592/592** chapter 1-3 segments completed. The times below are cumulative
persisted request time including failed attempts and previous invocations,
excluding shutdown/debug pauses, E1/E1b and model startup.

| Chapter | Segments | Request seconds / minutes | Unknown speaker | Unknown addressee | Splits | Cast |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 130 | 212.325 / **3.54 min** | 1/27 (3.70%) | 0/17 | 0 | 4 |
| 2 | 272 | 787.856 / **13.13 min** | 1/127 (0.79%) | 0/109 | 4 | 5 |
| 3 | 190 | 662.922 / **11.05 min** | 6/88 (6.82%) | 6/82 (7.32%) | 1 | 7 |

Overall eligible unknown rates: **8/242 (3.31%) speakers**, **6/208 (2.88%)
addressees**. Eligibility is model-kind-dependent and changed between versions.
V2.1 was 37/228 and 26/204 respectively, not directly interchangeable
denominators. Some reduced unknowns are demonstrably wrong named guesses.

P2 used **49 request attempts / 31 successful output windows**: six/sixteen/nine
successful windows by chapter. All **18 failed attempts** were the required-
channel schema mismatch, with thirteen recorded retries and five input-budget
splits, not GPU failures or P2 output exhaustion. The final corrected mandatory-
channel requests completed without further channel omission. Completing-invocation
wall fields are 214.100 / 794.334 / 263.482 seconds; the last reuses interrupted
work. Do not report the last 4.39-minute wall field as a fresh chapter-3 time.

No P2 window could fit the entire scene together with marked/plain source and
knowledge; bounded same-scene context was used, with 85-117 / 74-108 / 44-78
read-only context segments by chapter. Target windows were planned at 24-32,
with explicit smaller remainders and retained legacy splits. The last resume
used 22,528 planned input tokens to reserve retry headroom inside the accepted
23,552 ceiling. Only the unfinished work used the corrected planner/schema;
valid earlier windows were preserved, not rerun for cosmetic uniformity.

**215/215 italic ranges labelled (100% structural coverage)**:

| Label | Count |
| --- | ---: |
| thought | 118 |
| neurospeak | 66 |
| recorded_message | 6 |
| recalled_speech | 0 |
| dream_voice | 0 |
| sfx | 10 |
| emphasis | 7 |
| term_or_title | 8 |

Per-chapter coverage: **33/33, 104/104, 78/78**. Dialogue channels: **175 spoken,
33 neurospeak**, zero message/recalled. Inferred cues: **112**; invalid supplied
cue quotes: **2**. unlisted speakers/addressees: **0/0**. Coverage is not label
accuracy: inspection found dream speech labelled thought and an overbroad POV
fallback, as well as wrong avatar participants and mixed-kind errors. Zero
dream/recalled labels does not prove those phenomena absent.

### New review and reproducible scoring

- Whole-volume character/alias/persona/consolidation review, with inline source
  emphasis: `work/series/accel-world/review/characters.md` (spoilers).
- New `work/v2/attribution-check.md`: **40 different IDs**, no overlap with the
  prior 40. Strata overlap: **30 italic items** across six labelled types,
  **14 untagged-dialogue**, **9 neurospeak**, **7 avatar/persona-context** items.
  All required strata pass. All checkboxes remain blank.
- Complete per-span labels:
  `work/books/accel-world-v01/analysis/v2/audits/27a7ebf5ff3146e2725e7de91f8a2be903d6e629074902ea15f22792c59e5b9c/italic-spans.md`.
- Private gold: `work/v2/attribution-gold.yaml`; exact comparison and per-item
  outcomes: `work/v2.2/gold-comparison.json`. Score current P2 without inference
  using `lnab attribution-regression accel-world-v01`.
- Human ticks: `lnab attribution-score work/v2/attribution-check.md --complete`
  only after reviewing every item. Before that, accuracy remains null.
- Run evidence: `work/v2.2/acceptance-final.json`, `work/v2.2/run.log`;
  candid semantic findings: `work/v2.2/semantic-review.md`.

### Final preservation / checks / STOP

**589 old V2/V2.1 files** retain original hashes AND mtimes. The channel-fix
resume also preserved **972 pre-resume files**, including completed V2.2 work
and failed attempts. Old editable knowledge, reviews, original 40-item check
and job-state snapshot remain under `work/v2.2/before/`; no old files deleted.
All **107 protected files**, revision heads and the gold file remain unchanged.
The final unchanged rerun made **zero model calls** under model-loading/request
guards. No translation, audio, training, model comparison, knowledge/chapter
approvals, package/driver changes or A2-default changes. Owned model service
is stopped; unrelated desktop GPU processes remain untouched.

Final **172 synthetic tests pass**, **Ruff 0.14.2** passes, dependency checks
pass in lnab/lnab-llm/lnab-tts. The **121-file staged privacy/phrase audit**
passes; book-derived output, gold, knowledge, models and work/ stay uncommitted.
Implementation/recovery commits precede this final acceptance/report commit.
**Stop V2.2 here with unresolved semantic gaps; do not begin V3.**

## V2.4 authorization — 2026-12-11

The user authorizes attribution fixes A1-A4, configuration-swappable model roles
and a common provider interface, then a Qwen-only chapter 1-3 P2 rerun with a
bumped semantic version. Qwen3.5-9B Q4_K_M remains the default for every role.
API fallback is optional and OFF; no paid calls, translation, audio or approvals
are authorized. Provider first use must require consent and cost limits.
Preserve prior results, test synthetically, commit at checkpoints and STOP.

A4 initial inspection: one cited regression is only a short/full-name ID
mismatch, supported by the full card's high-confidence nickname evidence.
The other cited case is an actual kind/attribution error, not an ID mismatch.
Canonical evaluation will correct the former without changing inference,
manually merging knowledge or editing the frozen gold.

### V2.4 implementation checkpoint

P2 is version 4; E1/merge remain 3, E1b 1 and P1 2. Named model speakers are
retained, POV filling is unknown-only and excludes protected voice types, italic
proportion no longer changes kind, and all detected quotations require separate
speaker/addressee/channel labels, including nonitalic/mixed segments. The new
review also samples mixed quotation segments. Quote coverage is structural, not
proof of semantic correctness.

All production text calls use the role/provider interface. Every role defaults
to local Qwen; fallback is off. Registry-derived budgets, capability adaptation,
provider/model/version/profile/route identities and actual call provenance are
implemented. Old unchanged E1/E1b can use a tightly checked compatibility bridge;
new P2 always uses provider-aware identities. A2 keeps its 8k runtime/default
generation, but its new provider-aware identity requires explicit regeneration
if an older identity is inspected. V2.4 never executes that translation path.

API adapters are tested with mock HTTP only, not live-provider certification.
They require environment-only keys, explicit provider/data-policy consent,
verified metadata/prices and a durable run cap. Reservations precede requests,
uncertain charges remain reserved, changing the stored cap is rejected and
inconsistent usage blocks the run. Automatic fallback additionally requires
an explicit cumulative allowance. No API provider has been authorized or called.

Canonical evaluation changes exactly one old V2.2 item: an evidence-backed
short/full-name ID mismatch. Corrected V2.2: **27/39 joint attribution**,
**26/39 including kind/channel**, chapters **8/13, 10/13, 9/13**.
Original V2.2 reports and gold are preserved. The separate real regression is
not relabelled as an ID-only mismatch. This correction does not merge identities.

Pre-acceptance full suite: **210 synthetic tests pass**; pinned Ruff 0.14.2 and
all three environment dependency checks pass. Private snapshots and corrected
baseline are prepared under `work/v2.4/`; live P2 execution/results follow.

### V2.4 review-sampling correction

The local P2 run completed, then its review-sample assertion failed: only seven
legacy untagged whole-dialogue candidates remained outside the preceding sample.
Review version 2 now also counts inferred-cue individual quoted speech within
narration, consistent with A3. The original sample exclusion set is preserved
on a same-run review upgrade; the failed check/manifest are archived, not deleted.
This changes review selection only, not any inference identity or prediction.
The final 40-item check has 15 quote-aware untagged-speech items, including six
legacy whole-dialogue items. It must not be described as ten legacy whole-dialogue
items. Synthetic upgrade/exclusion/archive coverage is added; **211 tests pass**.
Review refresh and guarded unchanged analysis both made **zero model calls**.

## V2.4 execution/engineering acceptance — 2026-12-11

Completed P2 chapters 1-3 with **version 4**, local **Qwen3.5-9B Q4_K_M**,
accepted 32k text-only profile, thinking OFF and fallback OFF. All **592/592**
segments completed in **26 successful requests / 26 output windows**, with
**zero failures, retries or splits**. All 26 request provenance records match
the default local model/profile. E1/merge/E1b jobs and artifacts were reused
unchanged: **zero new E1/E1b calls**. Their historical timing fields in the
returned report are not new execution time.

### Corrected frozen-gold agreement

| Metric | Corrected V2.2 | V2.4 |
| --- | ---: | ---: |
| Joint speaker AND addressee | **27/39 (69.23%)** | **28/39 (71.79%)** |
| Joint plus expected kind/channel | 26/39 (66.67%) | **28/39 (71.79%)** |
| Chapter 1 attribution | 8/13 | **11/13** |
| Chapter 2 attribution | 10/13 | **9/13** |
| Chapter 3 attribution | 9/13 | **8/13** |

Five fixes and four regressions give a net one-pair gain. Chapter 1 improved;
chapters 2 and 3 regressed. This is known user-regression agreement, not held-out
accuracy, a quality promotion or an approval. The 39-item gold remains unchanged
and was never sent to inference. Corrected and original V2.2 outcomes coexist
under `work/v2.4/gold-v2.2-corrected.json`; the original V2.2 report is untouched.

### Coverage, mixed cases and semantic limitations

**320/320 detected quotes** have individual speaker/addressee/channel labels:
30/30, 159/159 and 131/131 by chapter. **215/215 italic spans** are labelled:
33/33, 104/104 and 78/78. All **62** formerly narration-only segments containing
quotes now retain quote-level attributions. The new representation covers
**114** narration-with-quotes or multi-quote segments. These are structural
coverage counts, not 62/114 verified semantic fixes. No real multi-quote segment
assigned different speakers to its quotes; that capability is tested
synthetically but not demonstrated semantically by this run.

The cited mixed regression `c002-s0250` has a correct quote-level pair, but its
parent is still narration/narrator/none. Frozen segment-level scoring continues
to mark it wrong; it is not silently rescored using its quotation. Another
mixed example recovers the quoted speaker but still has a questionable addressee.
The detailed comparison is private in `work/v2.4/semantic-review.md`.

No named raw model speaker is overwritten in this run. One previously
POV-defaulted span is now dream_voice, but its narration parent has no separate
dream-speaker attribution: that semantic case is not fully solved. The six
previous recorded_message spans are all thought in the new **raw model output**;
the removed italic-ratio rule did not cause that relabelling. There are zero
recorded_message/recalled_speech labels now. Coverage is not type accuracy.
Old E1 entity omissions, questionable persona links and reveal positions remain
unchanged and unapproved. No claim of overall semantic acceptance is made.

### Unknowns and actual P2 time

| Chapter | Segments | Request seconds | Chapter wall seconds | Eligible unknown speaker | Eligible unknown addressee |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 130 | 206.840 | 213.210 / 3.55 min | 1/21 (4.76%) | 0/15 |
| 2 | 272 | 695.653 | 700.115 / 11.67 min | 0/112 | 0/102 |
| 3 | 190 | 517.401 | 520.213 / 8.67 min | 18/81 (22.22%) | 16/81 (19.75%) |

Total request time **1,419.894 seconds / 23.66 minutes**. Recorded chapter wall
timers sum to **1,433.538 seconds / 23.89 minutes**, not a whole-pipeline wall
benchmark. Overall eligible unknowns: **19/214 (8.88%) speakers**, **16/198
(8.08%) addressees**. Denominators depend on model-assigned kinds; chapter-3
unknowns worsened materially. Quote-only unknown counts are **34/320 speakers**
and **24/320 addressees**. Unknown counts are not accuracy scores.

### Human review and reproducible evidence

- `work/v2/attribution-check.md`: **40 items**, no overlap with the immediately
  preceding V2.2 sample; earlier V2.1 items may recur. Overlapping strata:
  **19 italic**, five labelled types, **12 neurospeak**, **6 persona-context**,
  **14 mixed-quote**, **30 quoted**, **21 nonitalic-quoted**, and **15 quote-aware
  untagged-speech** items (six legacy whole-dialogue items). All boxes are blank;
  unreviewed accuracy is null, not zero. The prior failed sample is archived.
- `lnab attribution-score work/v2/attribution-check.md --complete` only after
  the user reviews every item; never tick or approve on the user's behalf.
- Complete span/quote reviews are under the private audit directory
  `work/books/accel-world-v01/analysis/v2/audits/5de733b5bc8296a984875696dd2c62a51147740a9f6b398373874add840c98cf/`
  as `italic-spans.md` and `quoted-spans.md`.
- `work/v2.4/acceptance-final.json`, `diagnostics.json`, `gold-comparison.json`,
  `semantic-review.md` and `run.log` retain acceptance, numerical comparisons,
  caveats and the initial post-inference sampling assertion failure.

### Preservation, final checks and STOP

**1,006 old analysis files** and **31 old V2.2 acceptance files** retain hashes
AND mtimes. All **107 protected files**, all chapter heads, frozen gold and
E1/E1b jobs are unchanged. All **15 existing series files**, including knowledge
and reviews, retain their original bytes. Before snapshots remain private under
`work/v2.4/before/`; no old outputs were deleted. Review refresh and final guarded
analysis made **zero model calls**. All new saved inference results remain intact.

Final **211 synthetic tests pass**; **Ruff 0.14.2** passes, dependency checks
pass in lnab/lnab-llm/lnab-tts, and the **129-file staged privacy/phrase audit**
passes. No book-derived prose, gold, generated analyses, credentials, models,
voices or work/ files are committed. The owned model service has stopped;
unrelated desktop GPU processes are preserved. No paid call, provider consent,
translation, audio, training, identity merge, knowledge/chapter approval, package
or driver change occurred. Qwen remains every role's default; fallback stays OFF.

Implementation and review-selection checkpoints precede this acceptance/report.
**V2.4 is complete as an engineering run, with the semantic limitations above.
STOP before V3; await a separate user instruction.** No push was requested.

## V2.3 follow-up authorization and Step 0

After accepting V2.4 engineering, the user explicitly names this follow-up
**V2.3** (not a rollback). Their new 40-item review is approximately **21/38
correct**, with chapter 3 the main failure. This approximate review report is
not silently converted into exact ticks or edits to the frozen 39-item gold.

Scope: diagnose exact archived payloads/enums before coding; write only the
explicitly supplied approved manual character/address/narration knowledge and
P2 override; keep contradictory engine proposals rejected for history and
exclude them from prompts/checks. Present source-backed reader/POV persona
reveal points for confirmation before writing temporal links. Implement the
requested generic cast/cue/unnamed-speaker/quote-type/channel/address/alias
fixes with synthetic tests. Bump P2 and run chapters 1-3 **once** using local
Qwen/32k/thinking OFF/fallback OFF, reusing E1/E1b. Manual overrides must not
inflate gold scoring. New check quotas: at least ten chapter-3, eight neurospeak
and five unnamed-speaker items. Preserve all older outputs and stop after V2.3;
no V3, translation, audio or additional approvals.

Step 0 exports byte-identical archived requests/responses/schemas for both
affected windows, with hashes/mtimes and per-target cast, visible names, enums,
persona visibility and raw/final predictions under `work/v2.3/step0/`.
No inference, production-code change or knowledge edit was made for diagnosis.

All **18/81** chapter-3 unknown speakers originate in the raw model responses;
none was changed from a named speaker to unknown by postprocessing. Twelve of
the eighteen cluster in one neurospeak window. Both relevant named participants
were allowed by the exact enums with visible names and unredacted local context.
Missing cast entries therefore do not explain those particular unknowns.
Supporting defects include missing/late persona links, over-broad chapter-scene
name look-ahead and reveal-evidence exclusions, a false narration vocative hint,
missing action-context hints and contaminated provisional knowledge. Their
individual causal contributions are not established by the saved evidence.

The private diagnosis and proposed reveal table distinguish inference from
explicit confirmation and already-known backstory. Temporal cutoffs await user
confirmation; **zero V2.3 P2 reruns have occurred**. Private book-specific
instructions, names, source excerpts, payloads and knowledge remain under work/.

### V2.3 confirmed lean scope and implementation checkpoint

The user reviewed Step 0 and confirmed the private reveal policies. The latest
instruction supersedes the earlier review quotas: **no new 40-item check**, no
ablations, one explicit chapter 1-3 P2 rerun and then stop before V3.

Attribution is now person-only. Personas are optional `as_persona` metadata,
never separate speaker/addressee enum choices; known ownership is available for
attribution independently of reader revelations. Naming/address visibility
retains the user's confirmed persona/title cutoffs. Approved ordinary facts and
address policies are volume-wide. Chapter-relevant approved people remain in
every window's cast; approved speech cues are hints, not hard identity rules.

The shared prompt is shortened to essential rules and four generic examples.
Quoted spans distinguish speech from scare quotes, terms, titles and quoted
text; only speech needs participants/channel. Thought has no channel; dialogue
and messages have consistent channel constraints. The speech-verb list is wider
and vocatives must be inside quotes. Conservative postprocessing fills unknown
untagged quotes only after two people have spoken, records medium-confidence
turn-taking provenance, and stops at tags, new participants, scene/channel
boundaries or ambiguous multi-quote continuation. Named identities are retained.

Rejected cards/facts/links/address proposals are preserved in private history
and excluded from active views. Descriptive aliases and fuzzy/prefix-only
duplicate candidates are disallowed; overlap must be real name tokens. Address
validation rejects English placeholders, bare-name self terms, self-address and
third-person-only terms while permitting approved honorifics.

The explicitly supplied manual knowledge, speech hints, recurring unnamed
entities, eleven directional address pairs and recorded-message override are
written only under work/. No other chapter/knowledge approval is inferred.
Immutable E1/E1b artifacts retain their original style/bootstrap provenance;
P2-only reuse checks unchanged source, model/profile and extraction prompts.
P2 is **STAGE_VERSION 5**; E1/merge remain 3, E1b 1. The new P2 identity includes
current style, active knowledge and manual overrides. Frozen-gold predictions
and unknown metrics use the generic pipeline view before manual overrides,
never manual corrections as model credit.

**244 synthetic tests pass**, **Ruff 0.14.2** passes, and dependency checks pass
in lnab/lnab-llm/lnab-tts. A guarded preflight reused E1/E1b and stopped at STALE
P2 with zero model loads/calls. Implementation is ready for the single explicit
local-Qwen rerun; no live V2.3 inference has occurred at this checkpoint.

## V2.3 one-pass execution/engineering acceptance — 2026-12-11

Completed exactly **ONE explicit P2 chapters 1-3 invocation**, version **5**,
using local Qwen3.5-9B Q4_K_M, accepted 32k text-only profile, thinking OFF,
fallback OFF. No ablations, new E1/E1b inference or new 40-item check. Completed
E1/merge/E1b jobs and artifacts retain their original identities and bytes.
All **592/592** segments, **320/320** quoted ranges and **215/215** italic ranges
are covered. All 29 request provenance records match the permitted model/profile.

### Frozen gold, without manual-override credit

| Metric | V2.4 | V2.3 |
| --- | ---: | ---: |
| Joint speaker AND addressee | 28/39 (71.79%) | **30/39 (76.92%)** |
| Including expected kind/channel | 28/39 (71.79%) | **29/39 (74.36%)** |
| Chapter 1 attribution | 11/13 | **9/13** |
| Chapter 2 attribution | 9/13 | **9/13** |
| Chapter 3 attribution | 8/13 | **12/13** |

Five fixes and three regressions produce a net **two** correct-pair gain.
Chapter 3 improves by four; chapter 1 regresses by two. The three newly regressed
inner-thought items have narration parents despite thought-labelled spans.
The full-score discrepancy includes a remaining channel disagreement. This is
known user-regression agreement, not held-out accuracy or semantic approval.
Gold and its original equivalences remain unchanged and were never model input.

The recorded-message manual override is applied with explicit provenance in
the effective result. Raw model output still calls its six spans thought.
The scorer reads the saved pre-override pipeline view, not manual corrections.
The override is not among the 39 gold items; all 39 are still evaluated.

### Unknown rates, quote recovery and residual failures

Rates below are from the generic pipeline BEFORE manual overrides. Eligibility
depends on model-assigned parent kinds; many quoted-speech parents are narration.

| Chapter | Eligible unknown speaker | Eligible unknown addressee | Request seconds | Chapter wall seconds |
| --- | ---: | ---: | ---: | ---: |
| 1 | **0/14 (0%)** | 0/14 | 291.987 | 296.786 / 4.95 min |
| 2 | **0/102 (0%)** | 0/100 | 980.850 | 990.146 / 16.50 min |
| 3 | **0/72 (0%)** | 0/72 | 642.206 | 646.989 / 10.78 min |

Overall: zero eligible unknown parent speakers/addressees, **0/188** and
**0/186** respectively. However, **3/307 speech-quote speakers remain unknown**:
the unnamed-spectator cases are still unresolved and have questionable
confidence/cue/channel labels. Zero parent unknowns is not perfect attribution,
and reduced denominators must not be hidden.

The requested neurospeak exchange now has the intended person pairs in its
individual quotes. Its quote-only turns still have narration parents. The
action-adjacent target now has the correct person/no-addressee pair but an
incorrect neurospeak channel. Another unnamed one-off speaker is still assigned
to a nearby named character despite the generic unlisted instructions.
These are explicit residual semantic failures, not silently repaired or approved.

Accepted raw segment outputs have zero unknown speakers. The deterministic
literal-tag repair and conservative two-person alternation filled **zero** quotes
in this real run. Their correctness is covered synthetically; the observed
improvement cannot be credited to those repairs. No ablations isolated the
effect of individual changes. Generality is tested with synthetic stories, not
claimed as a live cross-series quality benchmark.

Quote-type counts: **307 speech, 13 term, zero scare_quote/title/quoted_text**.
Non-speech quotes correctly need no participants structurally. Type correctness
has not been independently scored. Italic coverage includes the explicitly
manual recorded-message correction, not a model-classification success.

### Requests and actual elapsed time

**29 request attempts / 27 successful windows**. Chapter 2 has one output-limit
failure and one saved split; chapter 3 has one missing-unlisted-description
validation failure and one bounded retry. No transport/GPU failure or fallback.

Cumulative request time: **1,915.042 seconds / 31.92 minutes**. Chapter wall
timers sum to **1,933.922 seconds / 32.23 minutes**. The explicit invocation took
**2,213.237 seconds / 36.89 minutes**, including shared setup, identity/context
work and audits. Historical returned E1/E1b timings are reused metadata, not
new execution. This is **slower** than V2.4's 1,419.894-second request total;
no speed improvement is claimed from the shorter prompt.

### Approved knowledge and private review deliverables

The explicitly supplied approvals cover **10 people, 7 personas and 11
directional address pairs**. **76 rejected/superseded knowledge records** remain
in private history; **14 E1b review suggestions** are separately retained as
rejected/superseded without changing immutable E1b output. Original IDs remain
present; no automatic identity union or other knowledge/chapter approval.

- Approved-first review: `work/series/accel-world/review/characters.md`.
- One-page policy table:
  `work/series/accel-world/review/approved-address-narration.md`.
- Explicit override: `work/series/accel-world/p2-overrides.yaml`.
- Candid semantic findings: `work/v2.3/semantic-review.md`.
- Exact metrics/comparisons: `work/v2.3/acceptance-final.json`,
  `diagnostics.json`, `gold-comparison.json`, `target-comparison.json`, `run.log`.
- No new 40-item check: the old check and all human ticks retain original bytes.

Review-only final polishing removes duplicate summary values and duplicate
persona suggestions for explicitly approved different owners. Address validation
also closes the old name-calling exception for bare self names. These do not
change saved P2 predictions; the guarded review refresh loads no model and
makes **zero calls**. No additional P2 inference was performed.

### Preservation, checks and STOP

**1,142 old analysis files**, **62 old acceptance/support files** and all **107
protected source/translation/revision/default files** retain hashes AND mtimes.
All chapter heads, frozen gold, old review check and E1/E1b jobs are unchanged.
Approved knowledge files were not modified by inference. The guarded cached
check preserved all **148 new analysis files** and made **zero model calls**.
Before snapshots, raw model responses and both pre-override/effective views
remain private; no prior results were deleted.

Final **245 synthetic tests pass**, pinned **Ruff 0.14.2** passes, dependency
checks pass in lnab/lnab-llm/lnab-tts and the **134-file public privacy/phrase
audit passes**. Private source, prompts with book content, knowledge, override,
gold and generated outputs remain under ignored work/, never in public Git.
Owned inference service is stopped; unrelated desktop GPU processes remain.

Implementation checkpoint precedes this acceptance/report. No ablation, API
consent/call, translation, audio, training, package/driver change, chapter
approval or V3 work. **STOP after V2.3; another rerun or V3 needs a separate
user instruction.** Commits are local; no new push was requested.

## V3 authorization and implementation checkpoint — 2026-12-14

The separate user authorization now permits chapters 1-3 P3 context, P4 draft,
P5 refine, P6 checks/one targeted repair and P7 proposed memory. No new P2/E1
inference, ablation, paid call, chapter approval, audio or V4 work is authorized.
The explicitly approved private knowledge corrections were applied without
inference, retaining rejected history and all original IDs.

`lnab translate-v2` uses registry translation/refine roles (32k, thinking OFF,
fallback OFF by default), not A2's frozen 8k compatibility router. P3 loads
effective saved P2 segments, honors manual overrides, builds per-quote/span
voice units and records conservative literal-English corrections separately.
Present character policy, persona naming/knowledge gates, directional pairs,
style, matched glossary, eight recent actual bilingual sentences and available
scene/chapter memory are budgeted explicitly. No rejected context or scoring
gold enters inference.

Inline source IDs preserve distinct style/voice ranges through draft/refine;
candidate Markdown and every request/response remain private. P6 preserves
the least hard-flagged draft/refine/repair candidate, with one semantic repair
request per hard-flagged segment, including failed attempts. Natural subject/
pronoun omission is permitted. Lexical coverage is reported rather than
claiming complete address/coreference/meaning validation. P7 summaries and
evidence-bound proposals cannot approve policy, merge identities or alter heads.
V3 invalidation is downstream-only and cannot mark saved P2 stale.

Synthetic validation: **262 tests pass**, **Ruff 0.14.2** passes, three conda
environment dependency checks pass, CLI help is verified. The private P3 dry
check made **zero** model requests. It verifies mixed narration/thought spans,
recorded-message overrides, direct/unnamed speech, dialogue knowledge gates and
the specified contradictory P2 cases without rewriting P2. Frozen A2 chapter
2/3 execution will use the archived translator/config in an isolated private
state; chapter 1's original baseline and all reading revisions stay protected.
Actual translation execution, comparisons and acceptance remain pending.

### V3 interrupted-run recovery checkpoint

Chapter 1 candidates completed. The isolated frozen A2 chapter-2 baseline
completed without changing original reading heads; a copied-source ownership
bookkeeping failure recovered from all existing translation chunks with zero
repeat chapter-2 translation calls. Chapter-3 frozen A2 stopped after three
valid chunks: its fourth chunk emitted extra IDs on three attempts and again
on one bounded same-settings resume. This is an explicitly **partial baseline**,
not a successful full chapter. No sampler/prompt/code changes or output trimming
were used to force the frozen comparison to pass. Valid partial-baseline passages
may be reviewed; unavailable text is excluded from blind A/B sampling.

Chapter-2 V3 then paused on optional P7 discoveries: three structurally valid
responses cited proper nouns absent from their claimed English evidence.
A separate **versioned deterministic claim-filter receipt** now records rejected
optional discoveries, including VI spellings absent from actual translation.
The first schema-valid saved response can supply its bilingual summary while
unsupported claims are rejected; negative historical inference outcomes remain
negative and immutable. This does not certify summary/proposal truth. Evidence
binding is literal, not semantic fact checking, and approved policy still wins.
Completed P7 results are not silently reprocessed. Model prompt, schema, input
identity and expensive-stage version are unchanged; the new deterministic
projection has its own explicit filter version. Existing draft/refine/repair
calls remain cached, and this recovery does not authorize more P6 repairs.

Recovery tests cover optional-claim rejection, unchanged negative receipts,
zero-request recovery and excluding unavailable baseline placeholders from blind
review. **265 tests pass** and Ruff passes. Execution/acceptance is still pending.

Storage-only follow-up: P6's initial JSON report reused `segments` for the final
map and the count, overwriting the map field. Published candidate Markdown,
P5 text and all accepted-repair/draft choices were intact. A read-only loader
reconstructs only those recorded choices and requires an exact match to the
published Markdown; it never rewrites the original result. New storage uses an
`output` map and a separate count. The source chapter's recorded final Markdown
was verified for every segment without requests. Synthetic tests also reject
reconstruction if the published Markdown differs. **21 V3 tests pass**; full
suite rerun is deferred until the active batch releases the real GPU lock.
An interim concurrent run had three expected lock-contention test failures,
not three translation/model failures. No lock protection was bypassed.

## V3 measured stop — 2026-12-14

**Execution and preservation complete; literary quality is NOT accepted.**
All **592/592** scoped segments have separate draft, refined-before-checks and
final checked Markdown candidates. The unchanged original chapter-1 A2 v1 and
the newly generated frozen chapter-2 A2 v1 are available. **Chapter-3 frozen A2
is only 70/190 segments**: three completed chunks followed by the repeated
extra-ID failure described above. The full chapter-3 baseline requirement is
unmet. No settings change, output trimming or extra retry was used to conceal it.

### Private review artifacts

- `work/v3/review/ch001-side-by-side.md` through `ch003-side-by-side.md`:
  English, v1, draft, raw refine and final checked candidate. Unavailable
  chapter-3 v1 segments are explicitly marked, never fabricated.
- `work/v3/review/blind-ab.md`: **30** shuffled, unlabeled v1/final-candidate
  pairs, ten per chapter, weighted toward dialogue/italic voice. Chapter-3
  selection is restricted to its 70 completed baseline segments, so it is NOT
  a representative sample of that whole chapter.
- `work/v3/review/answer-key.json`: separate mapping; human ticks remain blank.
- `work/v3/results.json`, `results.md`, `semantic-review.md`: counts/coverage,
  raw-pass comparisons, actual limitations and concrete private failure examples.
  No approved user post-edits exist for these candidates: edit distance is
  **unavailable**, not zero. No claim that refinement improves prose is justified.

### Requests and timings

All V3 inference used registry local Qwen, **32k, thinking OFF, fallback OFF**.
Observed provider fallbacks and transport failures: **zero**. Existing E1/E1b
and effective P2 were reused without inference or scoring-gold input.

| Chapter | P4 draft min | P5 refine min | P6 repair min | P7 memory min | Repairs improving flags / attempted |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.27 | 3.19 | 0.99 | 1.34 | 9 / 28 |
| 2 | 7.03 | 6.99 | 9.88 | 2.52 | 36 / 117 |
| 3 | 5.09 | 5.05 | 10.94 | 1.39 | 30 / 96 |

These are cumulative persisted request times, including failed attempts, not
fresh end-to-end wall times. The completing chapter-2 invocation reused prior
work; its wall field must not be presented as a fresh chapter time. P3 and
deterministic P6 CPU time were not separately instrumented, not reported as zero.
V3 request counts: **75 P4, 75 P5, 241 P6 and 31 P7 = 422**. P4/P5 had no failed
contract attempts. Seven P6 single requests exhausted output (three/four by
chapter); they were retained and NOT repeated. Six historical P7 validation
failures remain negative in their original receipts; the optional-claim recovery
adds a separate deterministic record, not a successful-call relabel.

P6 accepted **75/241** targeted requests as fewer lexical/structural flags,
not human approval. Four segments instead retained the lower-flag draft.
No segment got a second semantic repair request. P7 queued **74** evidence-bound
proposals and retained **18** rejected optional records from the new claim filter;
no knowledge, chapter or identity link was approved automatically.

Frozen A2 successful translation-request time: chapter 2 **270.575 s / 4.51 min**
(11 chunks); chapter 3 **65.914 s / 1.10 min** (three partial chunks). These exclude
unrecorded original failed-attempt durations and are not total baseline times.
Whole-volume E1 was reused: prior **2,091.794 s / 34.86 min**, no new E1 calls.

### Remaining checker flags WITH coverage

| Chapter | Segments scanned / exact IDs | Hard flags | Inline-anchor flags | Narration flags / subject-covered segments | Address flags / approved aligned units | Thought-self flags / eligible aligned units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 130 / 130 | 20 | 17 | 1 / 21 | 0 / 20 | 0 / 0 |
| 2 | 272 / 272 | 89 | 75 | 2 / 41 | 3 / 91 | 2 / 12 |
| 3 | 190 / 190 | 82 | 64 | 0 / 20 | 14 / 77 | 3 / 10 |

Inline-anchor flags affect **13.08 / 27.57 / 33.68 segments per 100**.
They combine quote/style-ID failures and do not mean every affected paragraph
lost all visible italics. Of **215 source italic spans**, only **121** have a
nonempty uniquely aligned target region (**15/33, 58/104, 48/78**); quote
alignment is **172/320** (**17/30, 93/159, 62/131**). This is structural alignment,
not correct voice/category/meaning accuracy. No optional P3 context was dropped.

Remaining name flags: **2/1/1**; quality/digit/English/length flags: **1/8/10**;
one premature-persona-name flag remains in chapter 3. The generic calque list
has only one pattern and zero hits: this does not demonstrate idiomatic prose.
Full affected-segment rates and candidate-specific denominators are private.
Address units can overlap quote and italic ranges, so they are not independent
turns. Natural self/other omission is allowed; omission counts are not violations.
Name-missing checks can flag legitimate subject substitution; digit comparison
can flag spelled-out numbers. Narration is only a narrow subject heuristic.

**Critical coverage hole:** missing target anchors prevent many thought/address
checks. A zero thought-self count in chapter 1 is NOT correctness: private manual
inspection found missing italics and wrong inner self-reference in the very
requested thought examples. Recorded-message formatting/duplication, literal
phrasing and meaning shifts also remain. P7 summaries/proposals remain unverified
model interpretations despite literal evidence binding. The correct conclusion
is **review candidates with substantial unresolved defects**, not a promotion.

### Preservation, validation and STOP

All **1,427** pre-V3 book files retain hashes AND mtimes; **304** prior support
files retain hashes. All reading heads/approvals and upstream E1/E1b/P2 job records
are unchanged. The two authorized private knowledge corrections preceded model
use; approved policy was not changed by inference. Frozen archived A2 code/config
remain unchanged. No original candidate, failed receipt or review tick was deleted.

Guarded all-chapter resume made **zero model calls**, could not start a service,
and preserved all **3,400** analysis files' hashes AND mtimes. The initial P6
map/count collision was recovered read-only against exact published Markdown;
its original result and candidate were not rewritten.

Final **266 synthetic tests pass** after the real GPU service stopped; pinned
**Ruff 0.14.2** and lnab/lnab-llm/lnab-tts dependency checks pass. Public
privacy/phrase audit covers **145 files**. Only unrelated desktop GPU processes
remain. No paid API consent/calls, P2 rerun, ablation, training, chapter approval,
audio or V4 work. Implementation/recovery checkpoints precede this report.
**STOP after V3**, with full chapter-3 frozen baseline and literary acceptance
explicitly unresolved. Commits remain local; no push was requested.

## V3.1 services authorization and engineering checkpoint — 2026-12-14

The user approved Step 1 after the read-only audit, with an adapter-control run:
R0 = legacy 9B, R0b = the same GGUF/b13069/executed launch argv on `local_openai`,
R1 = 27B on the new adapter. Only translation/refine may change roles. Preserve
production sampling, including retry temperature .15 and seed+attempt; no new
review call. Stop before R1 if adapter-control JSON validity or L1-L6 differences
are material. No prompt changes, P7, production inference/eval writes, approvals
or R2. New eval artifacts/tracking will remain private.

The audited, solely approved large asset is
`Qwen3.8-27B-UD-Q3_K_XL.gguf`, 13,146,393,504 bytes, from HF commit
`4af51b3542f775b0a8e4b310bfb3f17e01c306c9`, SHA256
`7b20f0679da6f5c6ec7971e241630f44fe1e123e5c99bfea90c433268b355723`,
declared Apache-2.0, architecture `qwen35`. Pinned b13069 source includes that
architecture and its dense 27B variant; exact-file GPU/smoke acceptance is pending.
The vLLM GGUF issue is a confirmed local-path loader failure, not proof every
version/path is unsupported. A universal 17.7-GiB lower bound for all 4-bit
builds was not established. No vLLM installation is authorized.

Implemented an additive service registry, local OpenAI adapter and dialect
boundary for health, native/exact tokenization, standard/explicit legacy schema
envelopes, thinking controls and version extraction. Generic local tokenization
is optional and local-files-only; no optional tokenizer dependency was installed.
Local credentials are environment-only; transport/process logs contain no bodies
or headers. New managed server stdout is suppressed to prevent accidental prompt
logging. Paid API HTTPS/prices/consent/environment-key/cost-ledger guards remain.

Managed services reuse owned-process shutdown, shared GPU lock and the existing
256-MiB VRAM-return rule. Configured external listeners, including loading/auth
states, refuse managed LLM/TTS launches with the named stop-first error; unknown
network state fails closed. External attachment never creates/stops a server.
Legacy protocol and launch construction were not refactored. Only additive
admission and explicit new-runtime STALE handling touch shared legacy paths.

New managed declarations use a minimal binary-SHA/build manifest. Binary checks
do not launch a GPU during fingerprint/cache inspection; live `/props` is checked
at startup. Build strings remain `VERIFY_AT_BRINGUP` blockers pending permitted
real bring-up. All four defaults still select the unchanged `qwen-local`.

Golden tests use synthetic checksums captured from 7f9a65f to prove identical
legacy model provenance, every role's registry key/router fingerprint and profile
key. The R0b resolved argv equals the existing legacy builder exactly. A guarded
real-book cache inspection made **zero model/service calls**, preserved all
**28** existing job statuses/identities/results and reading heads, and retained
hashes AND mtimes for all **3,400** analysis files. No new job became STALE.
Private evidence: `work/v3.1/legacy-identity-check.json`.

New synthetic tests cover loopback/network/root validation, unknown services,
credentials/redaction, both dialects' token/schema/thinking handling, optional
tokenizer identity, a real tiny CPU HTTP child lifecycle, external refusal,
VRAM-return failure and runtime mismatch before generation. Focused **43 tests**
and the full **309-test** suite pass; Ruff **0.14.2** and three environment
dependency checks pass. The final index privacy audit precedes the implementation
commit. Shutdown still runs if the HTTP client fails to close; all resolved
external addresses must explicitly refuse before an endpoint counts as stopped.
Step-2 disk/GPU admission is mandatory before any actual download or model
launch. Ask the user to unload a busy inference application; never signal it.
Step-2 measurements, fixed-set software/data and R0/R0b/R1 remain pending.

Adapter-equivalence admission is deliberately conservative: require identical
L1-L6 counts AND alignment/eligibility coverage, identical JSON/schema-validity
counts and no transport/reasoning failures on the same frozen targets. A
difference stops R1 for inspection; it is not silently declared immaterial.
Text need not be byte-identical, but changed targets and retry/repair counts
must be disclosed. This gate does not claim semantic equivalence or quality.

### Step-1 commit and Step-2 hardware STOP

Engineering checkpoint: `7668128`. Final full suite: **309 passed** in 124.13 s;
Ruff **0.14.2**, all three `pip check` runs and `git diff --check` pass.
Exact-index privacy/phrase audit passes across **152** files. A repeated guarded
cache check still reports zero calls, zero new STALE jobs, 28 unchanged jobs and
3,400 unchanged analysis files (hashes and mtimes), with unchanged reading heads.

The mandatory read-only hardware gate at **2026-12-14 13:18 UTC** blocked Step 2.
Free disk **104,084,758,528 bytes** exceeds the approved 13,146,393,504-byte GGUF
plus reserve. GPU has **1,220 MiB used / 14,687 MiB actual free** and available
RAM is **21,467 MiB**. The preflight's conservative total-used near-idle ceiling
is **1,024 MiB**. All enumerated compute contexts resolve to allowed desktop
apps: GNOME remote desktop, ptyxis and Chrome (485 MiB for Chrome's GPU process).
No Strata compute process was identified. This is a conservative desktop-memory
blocker, not evidence of a loaded Strata model.

No download or GPU model launch occurred, no unrelated process was signaled,
and no existing runtime was replaced. Ask the user to reduce GPU usage, then
repeat admission before proceeding. Current observed driver is **620.73.04**;
the agent did not install/change it. Runtime/model compatibility remains untested.
Private hardware evidence and preservation receipts are under `work/v3.1/`.
Private `work/v3/issues.md` / `work/v3/scoreboard.md` record the blocker,
historical full V3 reference and explicit not-run R0/R0b/R1/profile rows. No
fixed-set scores, blind ratings or best/worst differences can yet be reported.

### User-authorized desktop-aware admission and fallback

The user resumed with desktop use explicitly permitted. The 1,024-MiB ceiling
is **superseded**, not an acceptance requirement: block only non-desktop compute
processes (including unowned inference servers/Python). Record actual baseline
used/free memory before every launch. No desktop/compositor/remote-desktop/
terminal/browser process may be stopped by the agent.

The user replaced the original four-profile grid with **q8_0 KV, 32k → 24k →
16k**, choosing the largest that loads with >=700 MiB actual free through a
full-budget request. Do not lower quant; ask if 16k fails. R0b uses R1's actual
context/max-output/budgets; the isolated R0 runtime is matched as well, retaining
byte-identical production registry/profile defaults and exact R0/R0b launch argv.
One retry is permitted after fresh baseline admission for a launch/release failure
attributable to desktop movement. A second failure stops. No automatic tuning,
new model download, R2 or early push is authorized.

Readmission passed with **1,017 MiB used / 14,891 MiB actual free** and only
recognized desktop contexts. The only approved pinned-file download was started.
Fixed-set freeze contains **60 targets / 28 original P3 chunk selections**,
including all 42 mandatory targets and 18 narration/italic/accelerate/dialogue
controls. Context/analysis/style/prompts/preceding original V3 text are immutable
across runs; generated passage history is never fed to later targets.
The separate reference file is not used by inference. Preservation inventory
captures hashes and mtimes for **3,583** production book/series files.
Frozen-input hash: `3ccd788e556b1a5e3ec8d4cd0b3936c03d8f456f29fc222da0d0c7bfb20d7f5f`.

**Preservation exception caught during reference export:** using the ordinary
book-context initializer for a read rewrote SQLite header counters. The frozen
inventory detected `state.db` hash/mtime change; the other 3,582 tracked files
remained exact. In-memory reconstruction subtracting one from the four-byte
change counter (offset 24) and version-valid-for counter (offset 92) reproduces
the exact original SHA256, proving all other database bytes, including job and
reading-head records, are unchanged. No original database was restored or
overwritten. The ordinary catalog initializer also runs a schema-version pragma;
its use for reading was therefore removed too. Do not claim byte-identical
database preservation or zero preparation writes for this run.

An additive saved-source reader now uses SQLite `mode=ro`, with no initializer,
schema/version pragma, WAL-mode change, recovery or production-state update.
Freeze/reference operations use this path; inference operates only on the
already frozen JSON and isolated checkpoint ledger. Synthetic regression tests
compare both catalog and book DB hashes AND mtimes before/after saved-source
and effective-P2 reads. Private forensic evidence:
`work/v3.1/reference/header-forensics.json`. The original frozen inventory is
retained as evidence, not rewritten to conceal the exception.

The desktop-aware/fixed-eval engineering checkpoint passes **324 tests**,
Ruff **0.14.2**, all three environment dependency checks and a **158-file**
exact-index privacy audit with private phrase checks. Actual saved-source reads
were also verified to preserve both catalog and book database hashes/mtimes.
The pinned asset transfer and subsequent profile/evaluation acceptance remain
pending; these test results are engineering evidence, not model acceptance.

The approved asset transfer hit the 3,600-s execution limit at 12,806,356,992
bytes (97.4%); no downloader remained. Resume uses the same pinned URL and
partial with HTTP Range, not a second asset. Readmission initially misclassified
a 69-MiB Discord desktop context. Its observed versioned desktop executable was
verified and recognized narrowly; arbitrary Electron/Strata/Python processes
remain refused. No desktop app was stopped. Fresh admission precedes resume,
and the full approved SHA256/size still gate model loading.

Approved transfer completed **2026-12-14 14:32 UTC**: exact size
13,146,393,504 bytes and full SHA256
`7b20f0679da6f5c6ec7971e241630f44fe1e123e5c99bfea90c433268b355723`
match the authorized pinned revision. No additional asset was downloaded.
The separate asset lock records only this file; b13069 remains unchanged.
The desktop-aware 32k/q8_0 measurement was then started, with fallback only
under the updated user policy. Download verification is not load acceptance.

### Bring-up STOP — stress-fixture grammar bound, not model-load OOM

The approved 27B file **loads on unchanged b13069** at 32k, 24k and 16k with
q8_0 KV. Actual `/props` build string is `b13069-aace1f594`, with binary SHA256
`0ab9ed6c62d8cce957282b0daf3b3ccb96de1f85711ea8d3a8bfba121210653a`.
At every context, **both** standard `json_schema` and explicit llama legacy
schema smokes returned schema-valid JSON, one Vietnamese sentence, and no
reasoning leakage. All owned services stopped and passed VRAM-return checks.

| Context / q8_0 KV | Load seconds | Peak total / service MiB | Minimum free MiB |
| --- | ---: | ---: | ---: |
| 32k | 18.80 | 14,170 / 13,334 | 1,738 |
| 24k | 3.47 | 13,789 / 13,022 | 2,119 |
| 16k | 2.28 | 13,418 / 12,710 | 2,490 |

These are **load + short-smoke** sampled peaks/headroom, NOT full-budget
acceptance. The subsequent synthetic stress request received HTTP 400 at each
context. The assistant's initial status incorrectly called this a smoke failure;
saved receipts establish that both short smokes passed at every context.

Offline inspection of the pinned source identifies an invalid test construction:
the fixture uses `minItems=maxItems=7168` to force output exhaustion. Its
array-to-grammar conversion emits a repetition above b13069's
`MAX_REPETITION_THRESHOLD=2000` (`src/llama-grammar.cpp`, lines 15 and 724-725).
`common/json-schema-to-grammar.cpp` lines 18-44 and 996-1003 show the conversion.
The HTTP response body remains redacted; no body/header logging was enabled.
This failure cannot be interpreted as insufficient VRAM, context incompatibility,
schema-format incompatibility, or grounds to lower model quant.

Per the user's stop after 16k failure, **no further launch** or fixture change
is performed without confirmation. Proposed correction: use a small number
of long synthetic array items while retaining the full **7,168 output-token**
allowance and unchanged q8_0/model/context/budget policy; retry from 32k.
The original attempts remain immutable. No newer runtime is necessary on this
evidence, and none was downloaded.

There is no accepted full-request profile yet. **R0/R0b/R1 are not run**; no
adapter-equivalence result, five best/worst model differences or L7 ratings can
be claimed. Private scoreboard/report include the full V3 reference and explicit
not-run rows: `work/v3/scoreboard.md`, `work/v3.1/report.md`. Existing SQLite
header-counter preservation exception remains disclosed. Final full-suite rerun:
**325 passed** in 123.79 s; Ruff **0.14.2**, all three environment dependency
checks, diff checks and the **159-file exact-index privacy audit** pass.
No push has occurred. Fixture-only correction/relaunch awaits user confirmation;
stop before R2.

### Authorized fixture-only retry

The user explicitly approved a fixture-only correction and resumption from 32k,
then R0 → R0b → R1 subject to the adapter gate, with no R2 and no push before
the final report. The stress schema now uses **64 long synthetic items** (32
repetitions of the same sentence per item), not 7,168 array repetitions. Its
output ceiling remains **7,168 tokens**, with the same model quant, q8_0 KV,
prompt text, context fallback and derived budgets. The original rejected
attempts remain immutable; new measurements receive separate timestamped IDs.
Both new service manifests pin the observed live `b13069-aace1f594` build
string; no legacy entry/role/provenance or production prompt was changed.

The corrected full-budget request **passes at 32,768 / q8_0** on b13069:
**23,485 input + 7,168 output tokens**, zero cached prompt tokens, sampled peak
**13,831 MiB total / 13,344 MiB service**, minimum actual free **2,076 MiB**,
no sampler errors. Request wall time **320.23 s**, native prefill **869.62 tok/s**,
decode **24.44 tok/s**. Intentional `finish_reason=length` is expected for this
stress fixture, not a JSON-validity failure; both independent schema smokes pass.
No fallback to 24k/16k is needed. Selection: input ceiling **23,552**, planned
input **22,528**, output **7,168**, reserve **2,048**. The same isolated profile
and budgets are used for R0, R0b and R1; production legacy defaults stay frozen.
Sequential fixed evaluation was started, with R1 blocked unless the exact
adapter-equivalence gate passes. Private selection and original failed fixtures
remain separate, immutable evidence.

### V3.1 final comparison and STOP

The authorized sequence is complete. R0 and R0b produce identical draft,
refined and final strings on all **60/60 targets**; L1–L6, coverage, repair
counts and JSON/schema validity match. The adapter gate passed before R1.
R0/R0b each made **86/86** valid calls; R1 **63/63**, for **235/235** overall.
There were no retries, transport/reasoning failures, provider fallbacks or
paid calls. All runs used the selected 32k/q8_0 profile and identical
23,552-input / 7,168-output / 2,048-reserve budgets.

| Metric | R0 | R0b | R1 |
| --- | ---: | ---: | ---: |
| L1 occurrences / segments | 11 / 7 | 11 / 7 | 2 / 2 |
| L2 quotes containing mình | 5 | 5 | 3 |
| L3 leaked fragments / anchor flags | 24 / 21 | 24 / 21 | 0 / 5 |
| L4 gia tốc / tăng tốc | 3 / 6 | 3 / 6 | 0 / 8 |
| L5 CJK segments | 4 | 4 | 0 |
| L6 address checker flags | 4 | 4 | 3 |
| Repairs accepted / attempted | 6 / 30 | 6 / 30 | 3 / 7 |
| Total P3–P6 elapsed minutes | 6.12 | 6.12 | 15.44 |
| Peak total / process MiB | 6,308 / 5,848 | 6,308 / 5,848 | 13,962 / 13,350 |
| Minimum actual free MiB | 9,600 | 9,600 | 1,946 |
| Median native prefill / decode tok/s | 3252.39 / 70.17 | 3249.30 / 70.19 | 966.20 / 28.14 |

R1 is roughly **2.52× slower** on this fixed set, with substantially fewer
structural/checker problems. This is **not literary acceptance**. Pairing all
62 italic anchors includes four empty spans: nonempty coverage is **58/62**,
versus **27/62** for each control. R1 retains one missing quote anchor. Of 50
approved-address checker units, nonempty coverage is **46**, versus **31** for
each control. Remaining address flags include duplicate/ambiguous lexical
reflexives and a third-person word for friends; they are not three proven
address errors. An unblinded source/output spot-check found a meaning shift
missed by the checks.

The private report contains five best structural changes and five weakest/
residual changes with IDs and one-line observations; these are not five proven
regressions or the L7 verdict. **15** fixed randomized blind passages and a
separate key are saved; ratings remain blank. The full **592-segment V3
reference** is retained separately from the matched fixed slice.

Final engineering validation: **326 tests passed** in 121.59 s; Ruff **0.14.2**,
all three dependency checks, diff checks and the **160-file exact-index
privacy audit** with private phrase checks pass. A guarded cached resume of
all three runs made **zero model/service calls**. All owned services stopped;
final GPU inspection shows only preserved desktop contexts. The disclosed
SQLite header-counter exception remains visible: all other **3,582** frozen
book/series files retain hashes and mtimes, all **3,400** analysis files remain
exact, and the book DB is unchanged since its audited post-header state.
No database was restored, no new STALE state or reading-head/approval change
was introduced, and no production output was regenerated.

Final public aggregate report: `docs/V31.md`. Private detailed report,
scoreboard, issues, spot-checks and blind artifacts remain under ignored
`work/v3.1/` / `work/v3/`. Exact-index privacy audit is performed before each
commit/publication. Push is permitted only after report completion.
**STOP before R2**: no further inference, P7, review-model calls, promotion,
audio, training or automatic identity merge.

## V3.2 authorization and CPU inventory — 2026-12-15

The user explicitly authorizes full volume-1 production from E1 through E1b
and per-chapter P2–P7, all roles on measured local Qwen3.8-27B UD-Q3_K_XL,
32k/q8_0/thinking off, unchanged production sampling and P5. STALE reruns are
explicitly authorized; old V3 9B artifacts must be archived, not deleted.
Unattended candidate generation needs no human approval, but never grants
approvals, clears rejections, changes overrides/reveal cutoffs, or invokes
audio. New knowledge remains proposed/provisional. R2–R4 remain out of scope.

Step 0 is CPU-only: 26 text-layer PDFs inventoried (345,427,559 bytes), volume
1 byte-identical to the managed source; no duplicate ingest. Free disk is
87.7 GB. Volume 1 has 10 existing structured chapters including Afterword,
1,934 segments. No mapping/disk/sudo/human-approval blocker was found.
User systemd is available with lingering enabled and Asia/Bangkok timezone;
the durable worker will run detached, independently of this session.
The old queue lacks the literary dispatch, so an explicit full-text job is
added rather than abusing the approval-gated A2 audio/export path.

Step 1 commits measured 32k/q8_0 at both model and launch declarations, maps
all four roles to 27B and validates managed llama argv/profile agreement at
registry load. The legacy entry identity goldens remain; tests explicitly
select the historical model where they exercise legacy protocols.
See `docs/V32.md` for the observability contract, failure/resume behavior,
private inventory destinations and detached service controls.

The Step-1 config/validation commit is `7e5b938`. Step-2 implements an
append-only, allowlisted event stream with explicit UTC/Asia-Bangkok timestamps,
monotonic call durations, per-call tokens/rates, retry/split/failure, admission
and owned service lifecycle events. New receipts and job records have UTC
start/finish metadata outside semantic identities. Synthetic tests prove
different clocks leave identities unchanged and cached resume makes zero calls.

The full-volume queue job can be targeted with `lnab worker --run ID` so it
cannot consume unrelated queued audio jobs. Safe pause/requeue preserves
completed receipts. Synthetic four-chapter tests exercise no-approval
continuation, report/export generation, failure blocking, preservation of
human decisions and zero-call resume. Worker-generated progress and final
report use the same event summary as `lnab timings`; partial ETA is explicitly
unknown until a completed production chapter provides a measured rate.

Validation before detached execution: **338 tests pass** in 59.70 s; Ruff
**0.14.2**, three environment dependency checks, diff and privacy checks pass.
No GPU work occurred during inventory/implementation/testing. All real source
names, checksums, inventories, generated text, proposals and event streams stay
under ignored paths; only generic code/config/tests/docs are published.

Step 3 completed: all 26 originals were moved (no deletion/collision) to the
ignored source archive; 25 new text-layer volumes were CPU-ingested, while
the identical volume-1 catalog/source was reused. The old volume-1 book and
series are archived before regeneration. Volume 10's nested TOC exposed an
existing structure limitation: only eight Afterword segments were selected.
The inventory preserves that observed count and flags the full count/forecast
unavailable rather than producing a misleading tiny projection. This is not a
volume-1 blocker; no later-volume inference was submitted.

Step 4 launched the targeted durable job under user `lnab-v32.service`,
independent of OpenCode, run `v32-v01-27b-20261215`. Start:
**2026-12-15T01:05:31.026+07:00**. Initial admission records **447 MiB used /
15,461 MiB free** and permitted desktop contexts. The detached process is
confirmed active with its owned llama-server, committed q8_0/32k argv,
thinking off and a shared GPU lock. Progress/timing/report generation belongs
to the worker, not to this assistant session.

A startup observability audit found that service cleanup could occur after the
active trace scope ended. The service now retains its run logger so
`service_stop` is still appended during worker cleanup; a CPU-only subprocess
test covers that lifecycle. One safe checkpoint/pause was requested to load
the correction. The first three completed E1 call receipts remain intact, with
no failed validation, model retry or split; this is an operational restart,
not a change to model inputs/sampling. Cancellation events stay visible but
are not counted as inference failures in the timing summary.

Initial measured chapter-1 **E1-only** rates: two successful calls covering its
130 segments, **200.93 request seconds**, **4,195 completion tokens**,
median native **928.27 prefill / 25.84 decode tok/s**. This is not chapter-1
P2–P7 completion. A full-run ETA is intentionally pending until a complete
production chapter establishes its end-to-end rate; extrapolating the E1-only
rate gives about 50 minutes for extraction alone, not the whole translation.

The cleanup-trace correction passes **339 tests** in 60.18 s with the owned
worker safely paused (the lock-exclusion tests correctly cannot claim a GPU
lock while the real worker owns it). Ruff 0.14.2, dependency and privacy checks
remain green. The worker will resume the same run/job and checkpoints with
the corrected logger, not submit a second production run.

## V3.2 failed-run repair and authorized P2 degradation — 2026-12-15

Saved chapter-2 P2 w0001 attempts 0/1/2 each failed with exactly `unlisted
speaker requires a description`, after 107.19 / 111.81 / 112.38 seconds. All
had valid JSON/schema shape and the exact 24 IDs. Required description fields
were optional in the grammar and omitted from the prompt's quote-field list.
The validator was correct; the prompt and schema now explicitly require each
unlisted speaker/addressee's own description at segment AND speech-quote scope.
Unknown is required instead of inventing unsupported descriptions.

Correction to the preceding pause explanation: the requested pause at 01:11
raised `CancelledWork` after three successful E1 calls. The failure handler
incorrectly marked all chapters upstream-blocked, and Typer's byte write then
crashed the timestamp wrapper while printing the cancellation summary. There
was no P2/model failure then. At 02:47 the same logging bug masked the actual P2
validation failure. Neither historical event/receipt stream is rewritten.

Latest user authorization supersedes P2's former exhausted-validation blocking
policy: three original attempts, one attempt per half, then independently
validate/salvage segments, leaving invalid speaker/addressee/channel unknown
with `p2_validation_degraded`, private reasons, receipt references and per-chapter
event/progress/report counts. Complete segment values can survive a truncated
trailing JSON value; no JSON/value repair is invented. Turn-taking/P3 heuristics
cannot refill degraded unknowns. Approved manual overrides still win.
Transport/integrity/safety failures and E1/E1b/P4–P7 remain blocking. Every
original attempt/outcome is retained as originally passed/failed.

P2 version is 6. A tightly checked prompt/schema-only recovery can inherit the
old exhausted parent batch and split directly, including after an interruption;
it cannot reuse failures across changed model/source/knowledge/settings/other
prompts. Completed chapter 1 is skipped at its existing same-run checkpoint.
The queued policy fingerprint will be reconciled explicitly for the single
changed P2 prompt, retaining original/new requests in a private repair receipt
and reusing the same run/job, not weakening general queued-input validation.

Timestamp writes accept str/bytes with UTF-8 replacement and compatible
buffer/encoding/isatty/flush paths; optional logging I/O cannot terminate work.
Blocking failures publish an explicit FAILED detail block before optional
report scoring; secondary reporting errors cannot replace the original error.
Cancellation is paused, not upstream failure. Progress and timings use one
persisted-checkpoint ETA anchor rather than separate invocation-time estimates.

Validation: **359 tests pass** in 86.81 s with the real worker stopped; pinned
**Ruff 0.14.2** and all three environment dependency checks pass. Tests cover
byte/string Typer echoes through the real worker logging path, broken sinks,
conditional descriptions, exactly 3+1+1 attempts, retained valid parent/half
segments, unknown-only degradation, interruption/resume, old failure inheritance,
zero-call repeated runs, four-chapter continuation and non-P2 blocking.
A read-only production identity probe verifies cached source/P1/E1/merge/E1b
with **zero generation calls**, matching model/source/knowledge/settings for
P2 inheritance. All **788 chapter-1 stage files** are hash-snapshotted; protected
human knowledge matches the pre-V3.2 archive. No approvals/audio/later-volume
inference, install, download, sudo, deletion or external-process signalling.

The **167-file exact-index privacy/phrase audit** passes; repair commit
`653e6a7` was pushed before resuming inference. The same run/job resumed under
user `lnab-v32.service` at **2026-12-15T06:53:20.509+07:00**, with admission
**573 MiB used / 15,335 MiB free** and permitted desktop processes only.
It reached chapter 2 without E1/E1b or chapter-1 generation. Shared progress/CLI
resume ETA: **2026-12-15T14:50:48.757+07:00**, roughly 7 h 57 min, extrapolated
from the completed chapter-1 rate (15.8804 P2–P7 wall seconds/segment).
This is not a quality/completion claim; the same detached volume-1 run continues.

### Latest scope reduction — stop after chapter 3

The user now directs the running job to finish chapter 3, then terminate for
later review/comparison. This supersedes permission to continue chapters 4–10.
The current inference is not interrupted. A detached user-systemd event watcher
is armed to request the existing safe pause immediately on the chapter-3
completion checkpoint (after P7, preservation checks and Markdown export).
It observes actual filesystem events, not an estimated completion-time timer;
the drained worker then releases only its owned service. The pause marker is
retained, and no automatic resume or review/comparison is authorized.

The private operational controller was tested CPU-only for no premature pause,
chapter-completion triggering, real inotify delivery, waiting for owned-service
release, and zero later-chapter calls. Ruff 0.14.2 passes for the controller.
No production stage/prompt/model identity, sampling, inference receipt, source,
human decision or running pipeline code was changed to install this stop.

### Stop verified and read-only comparison authorized

Chapter 3 finished and the owned model was released at
**2026-12-15T09:39:32.548+07:00**. Both user units are inactive/successful.
Chapters 1–3 have **592/592** segments through P7/export. The durable stop
receipt verifies **zero later-chapter generation calls**. The terminal queue
CANCELLED / run paused labels reflect the requested stop; do not automatically
resume the remaining volume.

The user's next request authorizes review/comparison of this saved output.
Private `work/v3.2/review/` contains full chapter side-by-sides (archived V3
9B final, new 27B draft, P5 and final), **30 unrated randomized A/B passages**,
cross-context scores, residual evidence and unblinded assistant observations.
Original V3/V3.1 blind reviews and ratings are retained, not overwritten.
This work creates **zero inference calls, approvals, edits or production writes**.

On identical 592-segment source: quote alignment **172/320 → 318/320**; italic
alignment **124/215 → 201/215**; leaked markers **37 → 0**; CJK-leakage
segments **5 → 0**. Merged font runs and empty anchors are not equated with
missing translated words. The old reference counts and coverage reproduce
exactly. Since E1/P2/P3 changed, this is not a controlled model-only ablation.
Both candidates were scored under both saved contexts: hard flags **191/40**
under old context and **203/27** under new. Address-flag conclusions are
context-dependent; raw counts are not confirmed semantic errors.

The assistant inspected all **30 residual flagged segments** plus **8 additional
targeted segments**, not the entire book. The flagged cases comprise 13 genuine
internal alignment/style-identity problems, 3 approved direct-address deviations
and 14 likely word-list/number false positives. Further meaning/prose concerns
remain outside the checker diagnoses. These observations are explicitly
unblinded, not approved gold; all human A/B ratings remain blank.
Structural improvement is established, **literary acceptance is not**.

Preservation checks cover **8,619 files** with unchanged hashes and mtimes,
including book/series state, archive and earlier reviews. Protected human
knowledge, overrides and reading heads remain intact. Full validation:
**359 tests pass** in 89.98 s; pinned Ruff 0.14.2 and three dependency checks pass.
The **167-file exact-index privacy/phrase audit** also passes; only generic
status/findings documentation is published, never the private comparison text.
No model, prompt, schema, validator, source, output or chapter-4–10 inference
change is authorized by this review. Stop for reader review/next instruction.

## V3.3 authorization — automatic adaptive series terminology

The user's new instruction authorizes a separate **T1 discovery → G1 decision**
pipeline and an isolated glossary-only P3–P6 rerun of volume 1 chapters 1–3,
**592 segments**. Automatic glossary entries need no human approval and are
not disguised as approved human facts. Explicit user entries win; there is
no forced gold list. Category policy is generic in `config/style.yaml`.
Term contents/evidence/renderings/history are private book facts under work/.

E1/E1b/P2 and protected V3.2 book/series records, heads, identities, candidates,
exports and reviews must remain byte-identical. Existing P2/knowledge/P7/story/
recent bilingual context is frozen. No P7 generation, promotion, approvals,
audio, chapters 4–10, other volumes, paid calls, training or downloads.
One local measured 27B/32k/q8_0/thinking-off service, unchanged sampling,
desktop admission and V3.2 timestamp/events rules apply. Stop after the report.

The CPU freeze contains **592 targets / 75 exact original chunk payloads**;
none of the original chunks dropped optional context. Preservation guards
cover **8,659 file records** (some archive/book paths overlap); no differences.
The new policy block is excluded from attribution-stage style bytes/hashes,
retaining the previous E1/E1b/P2 style identity component. T1/G1 never publish
character knowledge or write production stage state.

Implementation adds private versioned auto/user precedence, source/lemma
grounding, category routing, observed V3.2 seed counts, new/changed-only G1,
segment-only STALE dependency tracking with no automatic rerun, required
sense-aware P3 glossary context and deterministic P6 term flags. Adaptive
repairs are one request and cannot add/change inline anchors, HTML, emphasis,
links or Markdown block markup. Negative receipts remain negative.
The isolated usage ledger is book/run namespaced, not production promotion.

The translation driver uses exact frozen payloads, changing only their
`glossary` field (plus the resulting new P4 draft supplied to P5). It does not
feed its own new bilingual history or regenerate P7. Reporting supplies known
rendering/forbidden counts with explicit unresolved cases, L1–L6/structural
differences, term repair outcomes, stage timing/tokens/rates, changed-only
side-by-side and 15 unrated A/B passages with a separate key. See docs/V33.md.
Real inference/report acceptance follows validation, not this implementation
checkpoint. No claim of glossary completeness or literary acceptance.

Implementation gate: **389 tests pass** in 90.00 s, **Ruff 0.14.2** passes,
three environment dependency checks pass, and the **175-file exact-index
privacy/phrase audit** and whitespace review pass. Real model inference has
not begun at this checkpoint. The 8,659-record V3.2 preservation guard passes.

Real launch after pushing implementation `f4f8fb2`: detached user
`lnab-v33.service`, new run `v33-v01-glossary-20261215`, trace start
**2026-12-15T13:10:56.335+07:00**. GPU admission **662 MiB used / 15,246 MiB
free**, permitted desktop contexts only. The first request is T1 ch001-w001
(7,855 input tokens); zero E1/E1b/P2/P7 or later-chapter generation calls.
The post-launch 8,659-record preservation check still passes. Reporting and
owned-service cleanup belong to the detached worker. Results remain pending;
do not claim completion or resume another volume/chapter scope.

### V3.3 T1 contract correction and continuation

The first detached attempt exited at **13:17:20 +07** after three T1 chapter-2
window-1 validation failures. Successful chapter-1 discovery remains saved;
G1/P3–P6 did not run. The owned model was released. All **8,659 protected
file records** remain unchanged; no glossary was published.

Diagnosis: one overly strict validator required every evidence segment to
repeat the term, incorrectly rejecting nearby definition/explanation evidence.
Separately, the model normalized an on-screen string's extracted hyphen/space
form, violating the user's verbatim-source policy. The latter is a real model
contract error, not permission to normalize the source silently.

T1 contract version 2 requires a literal first occurrence/evidence anchor but
allows additional explanatory evidence. Observed V3.2 snippets remain literally
grounded. Error feedback/prompt now specify the offending fields and exact
screen-source preservation. Generic ALL-CAPS suggestions retain hyphen/space
artifacts. No term values are manually substituted or forced.

The user says Continue. A new isolated attempt may reuse ONLY successful T1
units after matching source/model/policy/existing-glossary fingerprints and
revalidation. Imported receipt bytes, negative outcomes and historical timing
remain unchanged and explicitly attributed; failed-only calls are not promoted.
The failed workspace is archived before the new run. New/changed glossary
first_seen preserves its original first occurrence. Scope and all previous
no-P7/promotion/approval/later-chapter constraints remain unchanged.

Continuation validation: **392 tests pass** in 89.80 s; pinned Ruff **0.14.2**
and all three dependency checks pass. The failed workspace is retained at
`work/v3.3-attempt-01/`, all **50 original files** hash/mtime unchanged.
Four successful chapter-1 T1 units were independently revalidated and imported
with exact bytes, retaining 211.255 historical request seconds separately.
No failed-only call became a success. New isolated run ID:
`v33-v01-glossary-v2-20261215`; original frozen hash/592 targets/75 chunks
and all 8,659 protected records still match. No generation during recovery.

The second attempt stopped at **13:59:17 +07** during T1 chapter-2 window-2,
after passing the earlier blocker. Its software term occurred as the stem of
a versioned filename; the strict whole-word matcher falsely rejected it.
T1 version 3 adds a narrow named software/brand/system numeric-version suffix
match, never arbitrary alphabetic substrings. Verbatim screen requirements
remain unchanged, and the isolated root identity includes explicit T1/G1 versions.

The **59-file** second workspace is retained at `work/v3.3-attempt-02/`.
Five successful T1 units are reused. Chapter-2 window-2 is recovered via a
separate deterministic projection of an existing complete schema-valid
response, after full corrected grounding checks and exact source/model/policy/
baseline agreement. The projection references all original attempt/outcome
hashes; it is NOT a successful-call receipt or a rewrite of the three negative
outcomes. Both prior run event streams remain separately timed. No book term
is manually supplied and no further generation occurs during this recovery.
All 8,659 protected V3.2 records remain unchanged; no G1/translation ran yet.

Version-3 repair validation: **394 tests pass** in 89.18 s; Ruff **0.14.2**
and all three dependency checks pass. A guarded CPU probe reaches the next
new unit `ch002-w003` with **zero generation calls**, replaying five imported
successes and the distinct corrected-contract recovery. It reconstructs 13
model-discovered terms, not a supplied gold list. The new isolated run is
`v33-v01-glossary-v3-20261215`; all original upstream/592-target/75-chunk and
8,659-record preservation checks remain intact.

The third attempt reached T1 chapter-3 window-3 and stopped at **14:11:59 +07**.
Its first_seen term contains a speech ellipsis between adjacent words; the
matcher wrongly rejected that valid occurrence. T1 version 4 permits only
Unicode/three-dot speech ellipses as additional interword separators, not
single sentence-ending dots, commas or arbitrary text. Screen text stays exact.
This corrects source matching rather than inventing or manually rendering terms.

The **88-file** third workspace is retained at `work/v3.3-attempt-03/` unchanged.
Twelve successful windows and the independently revalidated earlier projection
are reused. The ellipsis response is separately projected after full corrected
validation; all negative historical outcomes remain negative, and all prior
event streams are separately attributed. All 8,659 V3.2 protected records
remain unchanged. Next new generation is ch003-w004; no G1/translation yet.

Version-4 validation passes **395 tests** in 90.82 s, Ruff **0.14.2**, and three
dependency checks. The CPU replay reconstructs 20 model-discovered registry
terms from 12 successful windows plus 2 separate recovery projections, reaches
`ch003-w004`, and makes **zero generation calls**. New isolated run:
`v33-v01-glossary-v4-20261215`. No gold/manual glossary entry was introduced.

G1 stopped at **14:21:33 +07** after three attempts in the same decision window.
The model returned `keep_english: yes` for a concept and an unchanged English
rendering for a category the generic policy requires translated, citing the
observed V3.2 majority. The validator refused to publish, so no automatic
glossary or translation output exists from that attempt. This is a real model
policy error, not a validator defect; the observed-majority seed remains
evidence only.

G1 version 2 moves the generic category rule into the generation schema:
kept-English categories allow only attested source forms with `keep_english:
yes`; translated categories require a Vietnamese rendering with
`keep_english: no`; screen text stays literal-only and ordinary-word ambiguity
stays sense-only. No Vietnamese value is supplied or forced — every rendering
remains the model's choice — and no book term is hardcoded. Reason text is
bounded to one 480-character line, and validation messages name the field and
state that an observed majority never overrides policy.

The **99-file** fourth workspace is retained at `work/v3.3-attempt-04/`
unchanged. Completed discovery and its successful T1 windows are reused after
frozen/prompt/policy/model identity checks; failed G1 responses remain negative
and are not imported. All 8,659 protected V3.2 records still match, and no
translation, P7 or promotion ran.

G1 version-2 continuation launched: `v33-v01-glossary-v5-20261215`, unit
`lnab-v33.service`, trace start **2026-12-15T14:30:58.208+07:00**. Completed
T1 for chapters 1–3 is reused with **zero discovery regeneration calls**
(20 model-discovered terms: brand 1, command 2, concept 7, screen text 6,
skill 1, software 3). The first new request is the policy-constrained G1
window at 4,104 input tokens; admission 662 MiB used / 15,246 MiB free.
All 8,659 protected V3.2 records remain unchanged. No P7/promotion runs, and
results remain pending until the worker writes its own report.

V3.3 completed in isolated run `v33-v01-glossary-v5-20261215` after
**1 h 47 m 30 s**; owned unit inactive and model released. Scope stayed volume 1
chapters 1–3 (592 segments), with zero P7 calls, promotions, approvals, audio,
later chapters or other volumes, and the 8,659-record preservation guard passes.

Automatic discovery/decision published **20 private entries** across six
categories with no human term approval and no gold list. **197 segments
changed**. Known forbidden occurrences across entries fell 33 → 7, but one
concept was not applied consistently (16 segments; bounded repair did not fix
it), and structural checks regressed slightly (quote anchors 318 → 313,
italic-anchor flags 13 → 18) while italic mapping improved 201 → 204.
Therefore the result is reported as mixed, not as a no-regression success;
no glossary completeness or literary acceptance is claimed. Private evidence,
report and blind review stay under `work/`; ratings and approvals remain blank.
Stop here for the user's review.

## V3.4 authorization — finish volume 1 with V3.2 production + self-healing run

The user's final decision makes **V3.2 the production translation
configuration**; the V3.3 automatic glossary is **not adopted**. Resuming the
existing private run for volume 1 chapters 4–10 (afterword included as
production defines it) is authorized: chapters 1–3, E1 and E1b stay cached with
zero model calls. Text only, one GPU service, no audio, no approvals, no
promotion of V3.3 outputs, no other volume.

Production now loads **no automatic glossary** and runs **no adaptive term
checks/repairs**. The V3.3 glossary is an explicit opt-in used only by
`lnab glossary-run`; its private file/outputs stay untouched, unused. The
budget fit restores the exact V3.2 drop order (glossary optional last), and the
inert generic `glossary_policy` block is stripped from production style payloads
so new chapter identities use V3.2 style bytes. The no-markup P6 repair guard
remains only for adaptive entries; production P6 is unchanged.

New generic behaviour: per-chapter term-drift observability (no prompts/no
writes), bounded in-pipeline degradation (`untranslated_failed` with visible
English, `refine_skipped`, `memory_stale`, one owned-service restart for
transport errors, existing P2 and P6 policies), a detached watchdog with
operational restart/pause limits and a visible STATUS, and a two-fix maximum
headless autofix escalation on a local branch. No fallback invents content and
none changes successful/cached identities. `work/library.db` is operational
queue control; SQLite header counters change when the queue opens, so it is
never claimed byte-identical, while every book/series record remains guarded.

The existing run/event stream is resumed. A legitimate policy change since the
original submission requires a **new explicit request** (new idempotency key)
for the same run, never a hand edit of the historical job row. Stop after
volume 1; do not start volume 2.

V3.4 launched after pushing implementation `7a8675e` and the watchdog pause
refinement `87469a9`. Because config/policy changed legitimately during V3.3, a
new explicit queue request (job `1f1c605b98d74d5f98abeb457b7c4f8c`) resumes the
same private run/event stream instead of hand-editing the historical job row.
Admission: 662 MiB used / 15,246 MiB free, desktop-only contexts, 86 GB free.
Worker `lnab-v34.service` and watchdog `lnab-v34-watchdog.service` are active.
Chapter 1–3 cached work made zero calls after restart; the trace resumed at
chapter 4. Results remain pending; stop after volume 1.

V3.4 completed volume 1 at **2026-12-16T02:05:25+07:00**: chapters 1–10,
1,934 segments, full-volume Markdown export, zero degradations, zero automatic
approvals, zero audio calls and no promotion. Chapters 1–3 and the private V3.3
glossary stayed unused (zero calls). Production behaviour was V3.2: empty
production glossary, V3.2 budget order, adaptive checks/repairs off.

Final structural/lexical result: quotes 946/955, italics 1051/1139, address
1325/1392, leaked anchors 0, CJK 1, hard flags 160 (87 italics/quotes, 57
address, 12 quality, 2 name, 2 thought-self). Unknown attribution: parent
speaker 1.9% / addressee 1.2%; speech quotes 5.7% / 3.6%. These are not
literary acceptance. P2 kept its documented recovery; P4/P7 failures were
handled without invented content and P7's retained failure is the drift-reader
bug fixed during the run.

Watchdog defects found in flight were fixed and pushed: owned-service
identification (`bd60cbe`), managed-service port (`bd128b2`), drift receipt
normalisation and traceback logging (`9cce351`), and completed-run recognition
(`9b87e2a`). The final defect restarted an empty worker three times and
safe-stopped **after** completion; outputs/exports were already final. Status
was corrected to STOPPED "run finished: volume 1 complete". Stop here: no
volume 2, no audio, no approvals.

## V4.0 — vLLM experiment and TTS phrasing test

Authorized scope: install vLLM + the official GGUF plugin in a new env and test the
existing 3-bit GGUF, then run an isolated TTS phrasing comparison. Production stays
llama.cpp; no promotion/approval/audio production, no volume 2.

vLLM 0.35.0 + plugin PR #143 loads the GGUF (12.75 GiB) and passes live dialect tests
at 8k, but cannot serve inference on 16 GB: KV at 32k needs 1.46 GiB, and the 8k
fallback OOMs on a 340 MiB plugin dequantization buffer (15.02/15.53 GiB). The 60-target
quality comparison could not run. llama.cpp measured 8.2/16.9/34.5 s prefill and
28.1/26.6/24.4 tok/s decode at 8k/16k/31k; concurrency 1/2/4 aggregate 6.8/7.7/8.1
tok/s, VRAM peak 14.2 GiB. Recommendation: keep llama.cpp; default concurrency 1.

TTS test (private): 50 segments/1,047 words; variants A/B/B-small/C synthesized with
the consented narrator, zero failures/clipping/silence; ASR CER 6.53/6.66/7.27/7.99%.
Director B accepted 97/100 with 49 added breaks; B-small 80/100 with 20 fallbacks;
31% identical chunks, break correlation 0.83. Blind X/Y/Z/W packet and key are
separate; ratings blank. No production state touched.

Environment-local shims used for vLLM (CUDA 13 rsqrt noexcept patch, cudart symlinks,
transformers-config import shim, text-only PR #143) are documented in
docs/ENVIRONMENT.md; no model file was modified and no alternate model downloaded.

## T1b — preset-voice audition (B-small phrasing)

Authorized: isolated preset-voice audition using the exact T1 B-small chunk texts,
no director calls, no reference cloning for this test. Implemented per-request voice
specs (preset name or local reference clip) in the TTS service/adapter; legacy
narrator clone keeps byte-identical request shape and audio cache identity, while
preset/clip specs enter the cache context. `GET /v1/voices` exposes SDK metadata.

Installed SDK has **25 presets** (North 15, Central 2, South 8; Natural 11, News 4,
Storytelling 10), not the model card's 23 (North 13, Central 2, South 8): +2 North.
The live endpoint lists 26 because the runtime also enrolls the consented narrator.
Default preset is Hải Đăng (alias Minh Quân).

Rendered 25 short excerpts (all presets, fixed T1 B-small text, 37.7–57.2 s due to
voice speed; includes narration, attributed dialogue, italic inner monologue, English
terms, stutter) and 11 full samples (10 Storytelling + default Minh Quân alias);
zero chunk failures/clipping/silence; CER via same ASR. Index and blank note column:
`work/t1b/voices.md`. No production path, approval, or audio promotion.

## T1c — preset-only narration and speech pronunciation (2026-12-17)

The user authorizes generic TTS engineering plus an isolated five-preset
original/respelling audition. Translation V3.2 remains frozen; no production
outputs, approvals or new volumes. No final narrator has been selected.

Startup now loads presets without enrolling any reference. `tts.reference` is
optional, `tts.voice: null` refuses S8 clearly, and doctor uses a preset. Clone
compatibility requires explicit opt-in. Legacy clone cache files are retained
but unreachable under the v2 audio identity, which includes model/codec revisions,
voice and SDK version. The discovered reference was moved intact to ignored
retirement storage; no second configured reference was found, no clip deleted.

TTS-only `speech_pron.py` applies before chunking, with editable generic rules
and private per-series generated/override lexicons. Full Hepburn parsing,
filtered E1 evidence or capitalized English Zipf <2.5 candidates, actual native
sea-g2p output aligned to its installed dictionary, and real-context validation
replace the rejected IPA-character heuristic. Invalid spellings/overrides stay
unchanged and are flagged. English terms are preserved. Rules and constraints,
including the statistical limits of candidate detection, are in `docs/T1C.md`.

B-small validation now rejects source-word breaks, adjacent punctuation and new
sub-three-word fragments, preserving one retry then fallback and reject reasons.
The isolated protocol uses 20 name-heavy sentences plus the exact T1b montage,
five requested presets, original/respelling × seeds 42/43/44, T=0.8.
ASR proxies, masks, failures, full private lexicon and listening files are kept
under `work/t1c/`; no automatic voice selection or production promotion.

T1c synthesis checkpoint: **1,016/1,020** accepted chunks, **4 exhausted HTTP 500
failures**, 12 failed attempts/8 retries. Three diagnostic replays confirmed raw
clipping; one failure did not reproduce. No failed audition audio was substituted.
All five excerpt/sixty pair files are complete because their indices avoid the
failures. Director: 25 calls, 15 accepted/5 fallbacks, zero net added breaks.
Thirty-four spellings validate; two real-context occurrences retain originals.
476 tests and Ruff pass. Final A/B summaries await CPU ASR; narrator remains unset.

T1c completion: CPU ASR finished all 1,016 valid chunks in **1,297.74 s**, with
zero empty results. Paired-valid comparisons (58/60/59/60/60 sentence-seed pairs
per voice) avoid imputing failed cells. Mean masked non-name CER original→respelled:
Thiện Minh **5.4→4.8%**, Ngọc Huyền **5.7→5.4%**, Xuân Vĩnh **7.8→8.0%**,
Quỳnh Anh **4.3→4.3%**, Quốc Tuấn **5.5→5.0%**. Pause effects are mixed, not a
universal improvement; full mean/p90 tables and ASR-alignment limits are in
`docs/T1C.md`. Private full lexicon/director/failure/timing report and all 65
listening files: `work/t1c/report.md` / `work/t1c/listen.md`.

**8,229 snapshotted source/state/series/export artifacts are SHA256-unchanged**.
All owned services are stopped; desktop-only GPU baseline restored. No final
narrator selected (`tts.voice` remains null), no approval, production output,
translation change or additional volume. **STOP after generic final commit/push.**

## T2 — authorized isolated F5 vs VieNeu rhythm/name listening packet

One contiguous private passage, no director, four synthetic preset references
plus a documented author demo, shared rhythm/attenuation and retimed T1c WAVs.
Translation V3.2, approvals, production outputs and S8 engine selection stay
unchanged. User F5 checkout/environment are **read-only**, including user changes.

Inventory: **hynt F5-TTS-Vietnamese-ViVoice 1000h**, 1.35 GB verified against
pinned HF revision/LFS digest, cached 24 kHz Vocos; no downloads needed.
**Weights: CC-BY-NC-SA-4.0**, non-commercial research/experimentation only.
F5 code/Vocos MIT. VieNeu's pinned Apache-2.0 card permits reuse of generated
preset audio; no specific ban on synthetic preset conditioning found. No online
narrator reference is authorized. Exact sources/limitations are in `docs/T2.md`.

The user's shared TTS environment now has transformers 5.24.1, not the previous
VieNeu pin. No installation/downgrade is authorized there; observe compatibility.
Avoid upstream byte re-chunking/API seed bug through our external adapter,
not clone edits. Configurable rhythm remains audition-only.

T2 completed on 2026-12-18: **41 listening files**, using one contiguous
c002-s0054–c002-s0065 passage (2,637 normalized characters, hash recorded in
`docs/T2.md`), 19 source-aligned chunks and six name sentences from that passage.
Four freshly generated preset references are 8.93–9.67 s; the additional documented
author demo is 1.88 s and explicitly not equal reference coverage.

Both engines worked in the user's existing shared environment without changes.
Zero synthesis failures/retries; seed 42 throughout. VieNeu/F5 RTF **0.0792/0.2534**,
sampled service peaks **1,530/2,142 MiB**, GPU-service wall **93.41/312.29 s**.
Logged whole-chunk attenuation handled **12/93** unique chunks; 43 F5 raw outputs
exceeded full scale and were not discarded. A CPU numpy-boolean serialization
bug was fixed and tested; cached WAVs were assembled without repeated inference.

The new assembly reduces T1c mean pauses **449–512→330–378 ms**, but the requested
~200 ms target is not met. New-passage means remain **297–372 ms**; actual duration
**127.5–159.5 s**, not uniformly 2.5–3.5 min under the requested character budget.
Do not disguise that with speed changes or filler. VieNeu hyphen/space variants
have identical native phoneme sequences on all 19 chunks. ASR was optional and
not run; the user judges name flow and narrator preference by listening.

Full tables/licences/limits: `docs/T2.md`; private packet/report:
`work/t2/listen.md`, `work/t2/report.md`. **509 tests**, Ruff and privacy pass;
**12,178 protected files unchanged**, F5 user changes preserved, environment
freezes identical. GPU services stopped, desktop baseline restored. Translation,
approvals and production output unchanged; no narrator chosen. **STOP after push.**

## T3 — production narration and approved Chapter 1 pilot

Use the saved V3.2/V3.4 literary candidate as an unapproved reading revision,
with verified provenance. Human approval of the current revision gates audio;
marked Markdown imports preserve history and invalidate dependent work. STALE
work requires an explicit regeneration request.

Select **F5 author demo A** locally as the single production narrator, with
original Romaji spelling and lowercase F5 speech text. Keep the tracked voice
null and retain the other F5 profiles, Piper, and the explicitly budgeted cloud
speech adapter. Use four-tier pauses of **180 / 320 / 550 / 1,200 ms**, with
sentence-first chunks, reusable WAVs, and an AAC-LC M4B with a chapter TOC and
synchronized subtitle streams and sidecars. Release F5 before CPU ASR.

The approved Chapter 1 pilot produced **26:47.663** of audio from **287 chunks**
with no F5 retries. Cache replay used zero inference calls. Final loudness was
**−16.04 LUFS / −1.59 dBTP**. Qualifying pause share was **12.34%**, below the
**19–22%** preference; mean qualifying pause was **358.8 ms**. Masked CPU ASR CER
was **3.59%**, with **7** chunks flagged for review. **545 tests**, pinned Ruff,
staged privacy, and protected SHA256 checks passed. See [T3](T3.md) for methods
and measurements. **Stop after push for Chapter 1 listening review.**

## Local web UI and DeepSeek baseline (2026-12-22)

- **Baseline model:** `deepseek-flash` for all four text roles, temperature 0, thinking off.
  Local Qwen entries stay in the registry and can be chosen per role in local settings.
  API use still requires explicit consent and a hard cost cap per run.
- **UI:** FastAPI plus a static page (`lnab ui`, optional extra `ui`), replacing the deferred
  Streamlit plan: word-level highlighting needs direct control of the audio element.
  Loopback only, Host check, per-process token on every write, allowlisted settings.
  All writes go through `application.py`; approval is always an explicit user action on
  the exact revision shown.
- **Reading speed:** `tts.rhythm.tempo` (0.7–1.4) and per-sentence overrides use ffmpeg
  `atempo` at assembly time. No synthesis, cached speech untouched, pitch preserved.
  Defaults are left out of the export identity, so earlier exports stay valid.
- **Subtitles:** `audio.subtitle_max_chars` (0 = one subtitle per spoken sentence).

## Smaller prompts and pair hints (2026-12-23)

- **P2 (speaker attribution):** sends 40 scene segments before and 20 after the targets,
  plus the nearest earlier mention of any cast member missing from that window. Text is
  sent once; relations, address pairs, hashes and proposed facts already settled by an
  approved field are not sent. The cast still comes from the whole scene.
- **P2 validation:** a wrong optional `as_persona` is dropped with a warning instead of
  rejecting the window. Wrong speakers are still rejected.
- **P4 (translation):** each character card once per call; inline anchors stay in the example.
  A directed pair without an approved address gets `address_hints`: known relations and its
  two latest translated lines. Hints are reference, never policy, and are not given when a
  knowledge gate withheld the pair.
- **P5 (second pass)** is off by default: `translate.refine`, also in the UI settings.
  P6 checks and repairs always run.
- **P6:** reflexive, classifier and ordinary-noun words no longer count as address
  conflicts beside the approved form.
- **Inline boundaries:** a space lost between translated words is restored; names that the
  English contains are never split.
- Editing address pairs or relations stales translation (P3 onward), not attribution (P2).
- P2, P3, P4/P5 and P6 stage versions changed: chapters translated earlier stay readable and
  exportable, but translating them again needs an explicit request.

Measured on private chapters with the baseline API model. The trial version (before scene
mentions and pair hints, which add about 1–2% scene text): P2–P7 input −77%, cost −67% on
three complete chapters, with equal reference attribution and a tied blind reading. On a
long, crowded chapter the old P2 spent $0.51 on 184 of 339 segments because of rejected
windows; the new P2 finished all 339 for $0.056.

## Long stories: terms, volume changes, growing cards (2026-12-23)

- **Term memory:** P7 lists recurring story terms (names of things and words with a
  story-specific meaning) with literal English and Vietnamese evidence. Code counts which
  rendering each translated slice really used. P4 and P6 repairs get the most used rendering
  of terms present in their text, at most 20; a longer term hides a shorter one inside it.
  It is reference, never a check or a required rendering. This replaces the untargeted list
  of the last 50 proper nouns. The rejected V3.3 glossary stays off.
- **Character names are left out of term memory:** P6 keeps card names in English, so a
  remembered translation of a title is only reverted, at the cost of repairs. A glossary
  entry can now translate a card name; P6 accepts that form.
- **Private glossary:** `glossary.yaml` in the series folder holds the terms of one series and
  wins over `config/glossary.yaml`, which is public and stays generic.
- **New volume:** each finished chapter saves its ending summary, terms and address examples
  in the private series folder (`story/<book>/chNNN.json`). The first chapter of a later
  volume starts from the nearest earlier volume: how each chapter ended (afterwords
  skipped), terms, and address examples. It keeps that starting point until chapter 1 is
  translated again on request, so work on an earlier volume does not stale later ones.
- **Growing cards:** at most six unapproved values per descriptive field reach P2 and P4,
  repeated ones first, then lasting descriptions before events, then the most recent. Names and
  approved facts are never cut, and nothing is deleted from the saved knowledge.
- Volumes finished before this change have no series memory; the next volume then starts
  empty, as before. P2, P3, P4/P5 and P7 stage versions changed; see the note above on
  translating again.

Measured on private chapters with the baseline API model, one run each, against an earlier
build without this memory. Four chapters of one volume: a common verb with a special meaning
went from 1 of 9 uses rendered correctly to 7 of 9, and five other recurring terms went from
two to four renderings to one or nearly one; a blind reading of 40 differing passages was 12 better, 9 worse, 19
equal. The first chapter of the next volume took over the earlier volume's group and title
names. Cost there was 5% higher. Remaining weakness: the majority rendering may be a poor
one and then persists; fix it in the glossary. The name and nested-term rules were settled
after the last API run and are covered by tests only.

## People screen and hand edits (2026-12-23)

- **People screen:** characters, address pairs and glossary are decided in the UI. Everything
  shown comes from the book's own analysis, translation and term memory; no name, pair or term
  is in the code. Approved pairs are policy for later translation, checked by P6, which allows
  omitted pronouns and one repair; text is never replaced by code. One entry is rewritten per
  decision (`glossary/edit.py`): other bytes and notes stay, the previous file is archived, and an
  entry with a note inside is left for editing by hand.
- Only undecided pairs with at least five lines in the volume ask for a decision. Rarer pairs are
  listed closed and translated from context; they can still be settled by hand.
- One approved form per direction and knowledge condition, for the whole series. A change of
  address from a given chapter on is not supported yet.
- **Approving a hand-edited chapter** no longer marks later P2–P7 chapters STALE: they continue
  from the saved translation, never from edited text. Older single-pass translations keep the rule.
- The page offers to replace the text only when a newer translation exists.

## Very short spoken lines (2026-12-24)

- Upstream F5 gives a line time by its UTF-8 bytes and slows it only below ten bytes. Curly
  quotes take three bytes each, so a quoted one-word line crossed that limit and got about a
  third of the time of a slightly shorter one: too little to say a word.
- Lines under 20 letters now get at least 0.8 s plus 0.04 s per letter, and lose their
  quotation marks before synthesis. Silence at the edges is still trimmed at assembly. Longer
  lines keep the upstream rule, their text and their cached audio.
- The rule is part of the cache identity of those lines only, so a finished chapter becomes
  STALE and, on request, re-reads just them.
- A line of punctuation only is a silence and is no longer sent to the voice model.
- Measured on 194 private short lines with two seeds, transcribed with the same small ASR
  model: renderings with at least half the characters wrong fell from 157 to 108 of 388. Sound
  effects, stutters and interjections make up much of the rest; that ASR is weak on them, so
  a listener decides.
- The GPU guard also accepts the GNOME file manager as a desktop program.
