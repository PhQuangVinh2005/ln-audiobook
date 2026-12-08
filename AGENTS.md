# LN-Audiobook agent rules

The original build specification is `docs/BUILD_SPEC.md`. The approved amendments
in `docs/DECISIONS.md` supersede its milestone order and conflicting policies.
Current authorization: **A1 only**. Stop, commit and report after its acceptance:
server-folder PDF/EPUB import → English chapters; front matter as metadata;
afterword as reading content. A2 and phases B–D require another instruction.
**A1 is complete. Do not start A2 or further implementation without authorization.**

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
   inference to measure it. Preserve manual edits; conflicts must stop writes.
7. Test as you go with original synthetic fixtures, not copyrighted book content.
8. Plain Python, CLI first, isolated local HTTP model services. Stage code must
   never import Streamlit. A1 needs no inference or background queue.
9. Personal use only; clone only owned/consented voices. No impersonation features.
10. Only one heavy GPU service at a time; preserve existing desktop processes.
    Use existing Q4_K_M. Q6_K downloads/co-residency tests wait until after C.

User priorities: readable Vietnamese first, audio second; preserve names and
English skills/titles; preserve viewpoint and follow each novel's tone. Preserve
honorifics pending reviewed glossary policy. Audio requires chapter approval.
An approved edit to chapter N marks later dependent translations/summaries STALE
and displays their range; NEVER re-translate automatically. Series relationships
will use SQLite graph tables + editable JSON behind RelationshipStore, not a
dedicated graph DB. vLLM, ONNX, multi-voice and fine-tuning remain deferred.
