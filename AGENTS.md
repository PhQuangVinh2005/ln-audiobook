# LN-Audiobook agent rules

The full build specification is `docs/BUILD_SPEC.md`. Work milestone by milestone;
the current authorization is **M0 only**. Stop after its three smoke tests pass.

1. Ask before assuming; section 12 was answered in the initiating conversation.
2. Verify APIs, CLI flags, model names and runtime support against README/help or
   a tiny smoke test. Report conflicts and follow observed behavior.
3. Ask before sudo, system packages, deletion, or unapproved large downloads.
   The user approved **14 GB aggregate downloads for M0**, including dependencies,
   and confirmed permission to clone the first supplied reference voice.
4. Pin versions. Save conda history exports, explicit conda locks, pip freezes,
   model revisions/checksums, and `docs/ENVIRONMENT.md`.
5. Commit at milestone completion. Never commit books, reference voices, generated
   text/audio, model weights, caches or private local configuration.
6. Production stages must be resumable/idempotent; doctor intentionally reruns
   inference to measure it. Do not implement production stages during M0.
7. Test as you go with original synthetic fixtures, not copyrighted book content.
8. Plain Python, CLI first, isolated local HTTP model services. No UI in M0.
9. Personal use only; clone only owned/consented voices. No impersonation features.
10. Only one heavy GPU service at a time; preserve existing desktop processes.

User priorities: readable Vietnamese first, audio second; preserve names and
English skills/titles. Honorifics and character relationship/address rules belong
in the future glossary, not M0. vLLM and ONNX deployment work are deferred.
