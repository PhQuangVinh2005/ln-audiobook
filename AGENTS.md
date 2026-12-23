# LN-Audiobook agent rules

Latest authorization (2026-12-22): **local web UI (`lnab ui`) and DeepSeek baseline**, see the
last entry of docs/DECISIONS.md. Supersedes "No UI" and the local-Qwen default below.
Smaller P2/P4 prompts, pair hints, P5 off by default, and long-story memory (terms, volume
change, capped unapproved facts) and the UI people screen were authorized on 2026-12-23.
Other prompt/model changes, OCR and further paid translation wait for a new user request.

Latest authorization: **T2b persistent SecretStore + isolated Piper/FPT smoke**.
This supersedes historical stop/env-only/ONNX deferral below. No S8/production
switch, approvals or translation changes. Retire VieNeu without deleting files;
keep five F5 profiles and T2 references, default original-Romaji A. SecretStore
0600 ignored YAML overrides env; local runtime config reloads per operation.
FPT synthetic smoke only: max 2 requests/300 chars/$0.01, no book text. Piper
author consent/gated terms accepted; download only pinned ONNX/JSON/card/MP3
assets after <2 GB guard, separate Python 3.12 CPU runtime. Preserve all T2,
F5 clone and lnab-tts files. Actual HF inventory 9 ONNX / 5 sample-only.
Full tests/Ruff/privacy/preservation, report, commit/push, then STOP for review.
See docs/T2B.md; do not infer authorization beyond these explicit limits.
T2b packet is complete after 2026-12-21 resume: 30 MP3s, nine Piper ONNX voices,
zero synthesis failures/retries, no F5 rerun. FPT is sealed at 2 calls/168 chars/
$0.002772; NEVER rerun its smoke under the current authorization. All 12,983
protected files unchanged. Piper pause means 334–392 ms do not beat F5's 310 ms;
no narrator selected. Final audits, commit/push, then STOP for listening review.

Latest authorization: **T2 isolated F5 vs VieNeu listening packet**, no production
engine switch. Translation V3.2, reading text, approvals and production audio
remain frozen. F5 checkout and its existing environment are read-only; never pull,
edit or install there. Only freshly generated preset references, documented
author demo clips or explicitly labelled user-owned clips are allowed. Unknown
or online-narrator references are excluded. No director; contiguous passage,
shared source-aligned chunks, configurable trimming/gaps/attenuation for both
engines. One owned GPU service, desktop admission, durable detached runs. All
book text/audio/reference/lexicon/absolute local paths stay ignored. Step-0
inventory completed before GPU work; no downloads required. See docs/T2.md.
T2 is complete: 41 private listening files, zero synthesis failures/retries;
509 tests pass, 12,178 protected files unchanged. Mean pause target remains unmet
(new passage 297–372 ms); report this honestly. F5 checkout/env stayed unchanged,
all services stopped, narrator remains unselected. Commit/push generic results
then STOP for user review; no further inference or production switch.

Latest authorization: **T1c isolated five-preset original/respelling audition**.
Translation V3.2 and all production reading/approval/output state are frozen.
Implement TTS-only validated pronunciation and stricter B-small validation;
retire local reference clips by moving, never deleting. Presets only at startup,
`tts.voice: null` until the user selects the final narrator; no character routing.
Use read-only V3.4 text/E1 and exact T1b excerpt. Seeds 42/43/44, T=0.8, one GPU
service, desktop admission, detached work, owned-process cleanup. Generic
code/config/tests/docs only in public Git; lexicons/text/audio remain in work/.
Full tests, Ruff, privacy audit, report, commit/push, then STOP. See docs/T1C.md.
T1c is complete: 1,016/1,020 accepted chunks, four failures retained, all 65
listening files and ASR reports private. 476 tests pass; 8,229 frozen artifacts
are hash-unchanged. Services stopped; final narrator remains unset. Do not start
more inference, production audio or another volume without a new request.

The original build specification is `docs/BUILD_SPEC.md`. The approved amendments
in `docs/DECISIONS.md` supersede its milestone order and conflicting policies.
Current authorization: **V4.0 vLLM/GGUF experiment + isolated TTS phrasing test; production stays llama.cpp**.
V3.2 is the production configuration; the V3.3 automatic glossary is NOT
adopted and must never load in production (explicit opt-in only for
`lnab glossary-run`). Resume the existing run for volume 1 chapters 4–10
(afterword as production defines it); chapters 1–3/E1/E1b cached with zero
calls. Text-only whole-volume Markdown; no audio, approvals, promotion, other
volumes, chapters outside 1–10, paid API or model changes. One GPU service,
desktop admission, full timestamps, detached systemd user services, stop only
owned processes. Self-healing is bounded: transport restart, P4 split/visible
English marker, P5 draft kept, P2/P6 policies preserved, P7 previous memory;
watchdog restarts/pauses with limits; at most two local autofix branches.
STALE is never auto-rerun; successful/cached identities stay unchanged.
Commit/push generic code/tests/docs only; private glossary/outputs stay ignored.
See docs/V40.md, docs/V34.md and docs/V33.md. Production default is unchanged; no model switch, no approval, no volume 2.
Previous status: **V3.2 chapters 1–3 complete; worker/model stopped**.
The latest user request authorizes read-only review/comparison of the new
chapters against archived 9B candidates. No further inference, edits, approvals
or chapters 4–10. Private review packet: work/v3.2/review/README.md.
Latest user limit: finish the in-flight chapter 3 through P7 and Markdown export,
then terminate the worker/release its owned model; no chapter 4–10 inference.
The stop watcher completed at 09:39 local with zero later-chapter generation;
both user services are inactive. See private work/v3.2/CONTROL.md.
Do not resume beyond chapter 3 or approve/revise text without a new request.
The earlier full-volume production authorization below is limited by this stop.
All roles use measured qwen38-27b-q3, 32k/q8_0/thinking off; sampling unchanged.
Explicit rerun from E1/E1b/P2 through P7 is authorized, including STALE work.
Archive old V3 9B artifacts, never delete. Preserve approvals/rejections/overrides;
new knowledge stays proposed/provisional. No TTS/audio, no paid API, no R2–R4.
Inventory and move (no delete) volume 1–26 sources under ignored work/, ingest
all text-layer sources CPU-only; reuse identical volume 1. Run inference on
volume 1 ONLY, all production chapters including afterword. Front matter follows
the existing structure policy; never bypass approvals for audio or reading heads.
Implement identity-neutral timestamps/tracing and detached durable worker;
commit/push generic code/config/tests/docs, never private data or outputs.
Latest V3.2 repair authorization: after three P2 validation failures, split in
halves, attempt each once, retain valid segments and mark invalid attribution
unknown with p2_validation_degraded/reasons/counts. No fabricated replacements;
E1/E1b and P4–P7 remain blocking. Preserve all receipts; resume the same detached
volume-1 job with E1/E1b and completed chapter 1 cached. Fix byte-safe logging and
explicit FAILED progress blocks; progress and CLI share one ETA calculation.
Previous status: **V3.1 complete — STOP before R2**. Final evidence is in
docs/V31.md and private work/v3.1/report.md / work/v3/scoreboard.md.
R0/R0b draft/refined/final strings match on all 60 targets; the gate passed and
R1 completed. Selected 32k/q8_0, 7168 max output; structural improvement is not
literary acceptance. Fifteen blind passages remain unrated. No further inference,
prompt changes, production promotion or R2 without a new explicit instruction.
Known preservation exception: an earlier read initializer rewrote two SQLite
header counters only; exact SHA reconstruction proves all other DB bytes intact.
Do not hide this or claim byte-identical preservation. All subsequent reads use
the read-only saved-source path.
Completed authorization: **V3.1 services + fixed eval**, explicitly approved after
Step 0. Additive only: legacy qwen-local/provider/provenance/role registry keys
must remain identical to 7f9a65f. Do not change prompts or production sampling.
Implement/mock-test local_openai managed/external services and dialect boundary.
Before any model download or GPU launch, check disk and nvidia-smi: desktop,
compositor, remote desktop, terminal and browser contexts are permitted. Refuse
any other compute process; no fixed desktop-memory ceiling. Record used/free
baseline before every launch; never signal external processes. Only the approved
27B GGUF may be
downloaded; retain b13069, no vLLM install. Frozen private eval: R0 legacy 9B,
R0b same 9B/b13069/argv through new adapter, then R1 27B only if R0/R0b are
materially equivalent on L1-L6 and JSON validity. Use q8_0 KV: try 32k, then 24k,
then 16k; select the largest leaving >=700 MiB actual free through a full-length
request. Ask if 16k fails; never lower quant. R0b must match R1 context, output
and budgets. A desktop-related launch/release failure permits one fresh-baseline
retry, then stop. Override translation/refine
only; no review calls, P7, approvals, production writes, prompt edits or R2.
All real artifacts remain ignored. Commit engineering and report checkpoints.
Push 7668128/d8eae78 only after the final report, not during execution.
Previous status: **V3 measured stop**. Chapters 1-3 candidates and private review
artifacts exist, but literary quality is NOT accepted. Frozen chapter-3 A2 v1
is only partial; substantial inline/voice/prose defects remain. See the final
V3 entry in docs/DECISIONS.md. STOP: no further inference, repair, baseline
settings changes or V4 except the explicitly approved V3.1 work above.
The completed authorized scope was P3 context -> P4 draft -> P5 refine ->
P6 one bounded repair -> P7 proposed memory, preserving separate candidates
and all current reading revisions.
Reuse effective saved P2 (quote/span attribution), E1/E1b; NO new P2 rerun.
Preserve exact chapter-1 A2 v1; generate chapters 2/3 with archived frozen A2
in an isolated private workspace. All v2 calls use config/models.yaml, local Qwen,
32k/thinking off/fallback off. No paid calls, chapter approvals or audio.
Save private comparisons and ~30 shuffled blind A/B passages with separate key.
Report lexical checker coverage/limitations, violations, repairs and pass timings.
STOP after V3 acceptance/report, before V4, ablations or edit learning.
Step 0 is reviewed and reveal
policies are confirmed. Write only the user's explicitly approved manual
knowledge/address/narration rules; retain contradicting engine proposals as
rejected history, excluding them from prompts/checks. Reveal cutoffs require
explicit user policy; do not silently choose reader/character knowledge points.
Attribution uses PERSON IDs; personas are optional appearance metadata, never
speaker/addressee enum choices. Reveals govern naming/address only. Approved
ordinary facts/address pairs are volume-wide. No ablations or new 40-item check.
The V2.3 single P2 rerun is complete. Manual P2 overrides take precedence but
must not inflate gold scoring. V3 reads effective saved `segments`, never the
regression loader's unoverridden scoring view. Preserve all previous results.
All v2 inference (E1/P2, later P4/P5/P7) uses the accepted 32k text-only profile,
thinking OFF, from work/v5/context/selection.json. A2 keeps frozen 8k settings.
Default model for every role: Qwen3.5-9B Q4_K_M. Other configured models are
optional, never automatic by default. Paid provider first use needs user consent,
explicit enabling and a hard cost cap. V2.3 acceptance uses local Qwen only.
Drop fine-tuning, DPO/CPO and all training tracks. V4 edit learning is approved-
chapter in-context example retrieval only, not training.
Approved order: V1 rich ingest/migration -> V5 text-only context measurements ->
V2 scenes/E1/P2 -> V3 context/draft/refine/checks/memory -> V4 learning/evaluation.
After EACH phase run full tests, pinned Ruff 0.14.2, dependency/privacy checks,
commit implementation then acceptance/report, append docs/DECISIONS.md, and STOP.
Do not start the next phase until the user says "continue".
Migration/translation scope: current volume chapters 1-3 only. E1 later reads
the whole extracted English volume, without translation/OCR. No real-book audio.
V2 replaces remaining Phase C; Phase B OCR is postponed. No UI, multi-voice,
training, model comparisons, Q6_K, ModernBookNLP or co-residency experiments.
Implementation is complete through A2. Real chapter 1 is deliberately unapproved
by user choice; its edit/import/audio/listening acceptance remains pending.
Never approve that real chapter or generate its audio without the user's review.

1. Ask before assuming; section 12 was answered in the initiating conversation.
2. Verify APIs, CLI flags, model names and runtime support against README/help or
   a tiny smoke test. Report conflicts and follow observed behavior.
3. Ask before sudo, system packages, deletion, or unapproved large downloads.
   Ask before downloads over **2 GB aggregate**. The old 14 GB budget applied only
   to M0. Existing narrator consent remains valid; do not change the reference.
4. Pin versions. Save conda history exports, explicit conda locks, pip freezes,
   model revisions/checksums, and `docs/ENVIRONMENT.md`.
5. Commit at sensible internal checkpoints AND phase completion. This repository
   is public: never commit books, page images, reference voices, generated
   text/audio, model weights, caches, work/ or private local configuration.
6. Production stages must be resumable/idempotent; doctor intentionally reruns
    inference to measure it. Valid marked edits are imported as revisions;
    malformed/unknown/duplicate/missing markers cause conflicts with no writes.
    Integrity checks are chapter-scoped; one edited chapter cannot block another.
    Expensive cache keys use explicit STAGE_VERSION, never Python source hashes.
    Changed inference inputs mark completed work STALE with reasons; resume must
    not automatically regenerate STALE work. Only an explicit request may do so.
7. Test as you go with original synthetic fixtures, not copyrighted book content.
8. Plain Python, CLI first, isolated local HTTP model services. Stage code must
    never import Streamlit. All CLI/UI operations go through application.py.
9. Personal use only; clone only owned/consented voices. No impersonation features.
10. Only one heavy GPU service at a time; preserve existing desktop processes.
    Doctor, CLI and worker share one machine/GPU lock independent of work paths.
    Use existing Q4_K_M. Q6_K and co-residency remain out of scope.

User priorities: readable Vietnamese first, audio second; preserve names and
English skills/titles; preserve viewpoint and follow each novel's tone. Preserve
honorifics pending reviewed glossary policy. Audio requires chapter approval.
An approved edit to chapter N marks later dependent translations/summaries STALE
and displays their range; NEVER re-translate automatically. Series relationships
will use SQLite graph tables + editable JSON behind RelationshipStore, not a
dedicated graph DB. vLLM, ONNX and multi-voice remain deferred; training is dropped.
