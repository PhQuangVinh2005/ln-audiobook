# LN-Audiobook agent rules

The original build specification is `docs/BUILD_SPEC.md`. The approved amendments
in `docs/DECISIONS.md` supersede its milestone order and conflicting policies.
Current authorization: **V2.3 follow-up only**, after V2.4 engineering acceptance
(the user explicitly chose this phase label). The single P2 rerun is complete.
STOP before V3 or any further rerun until a separate user instruction. See the
final V2.3 entry in docs/DECISIONS.md for results and semantic failures.
Step 0 is reviewed and reveal
policies are confirmed. Write only the user's explicitly approved manual
knowledge/address/narration rules; retain contradicting engine proposals as
rejected history, excluding them from prompts/checks. Reveal cutoffs require
explicit user policy; do not silently choose reader/character knowledge points.
Attribution uses PERSON IDs; personas are optional appearance metadata, never
speaker/addressee enum choices. Reveals govern naming/address only. Approved
ordinary facts/address pairs are volume-wide. No ablations or new 40-item check.
Then implement the requested small generic fixes and synthetic tests, bump P2
version and execute **ONE** explicit chapters 1-3 P2 rerun with local Qwen,
32k/thinking off/fallback off; reuse immutable E1/E1b. Manual P2 overrides take
precedence but must not inflate gold scoring. Preserve all previous results.
Commit checkpoints, validate and report, then STOP before V3. No paid calls,
translation, audio or approvals beyond the user's explicit manual knowledge.
Never translate or generate audio in V2.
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
