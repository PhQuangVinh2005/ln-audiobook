# V2.3 follow-up: handoff for repository review

## Current state

- V2.4 engineering is accepted, not its semantic accuracy.
- The user explicitly calls the next follow-up **V2.3**; this is not a rollback.
- Step 0 is reviewed; the user confirmed the temporal policies. Book-neutral
  fixes and the explicitly approved private knowledge are implemented.
  **The one live P2 rerun is complete. Stop before V3 or another rerun.**
- Attribution always uses person IDs, with optional persona metadata; reveals
  govern naming/address, not who speaks. No chapter approvals are implied.
- Last full validation: **245 synthetic tests pass**, Ruff **0.14.2** passes,
  dependency checks pass in all three environments.

Read [AGENTS.md](../AGENTS.md) and the final V2.4 / V2.3 entries in
[DECISIONS.md](DECISIONS.md) before proposing changes.

Final result: **30/39** joint frozen-gold agreement, **29/39** including
kind/channel; chapters **9/13, 9/13, 12/13**. Chapter 3 improves, chapter 1
regresses, and the run is slower than V2.4. Zero eligible unknown parent speakers
does not mean zero unknown quotations or correct kinds/channels. The private
`work/v2.3/semantic-review.md` records residual failures. No new 40-item check,
ablation, E1/E1b inference, API call, translation, audio or chapter approval.

## Diagnosis: observations versus hypotheses

The local archived requests and raw responses establish:

1. All **18/81 eligible chapter-3 unknown speakers** were unknown in raw model
   output. No named speaker was changed to unknown by postprocessing.
2. **12 of those 18** cluster in one neurospeak request window.
3. Both relevant named participants were present in the exact speaker/addressee
   enums, with visible names and unredacted nearby context.
4. The action-adjacent attribution example produced no deterministic speaker
   hint; a different narration opening produced a false vocative hint.
5. Persona identity links were missing or recorded too late. Same-scene name
   look-ahead admitted later names before their identity links were available.
6. Reveal-evidence exclusions can prohibit citing earlier, unredacted context
   because a later engine fact cites the same source segment.

The immediate observed failure is model attribution, not missing correct enum
members. Persona/cue/temporal defects, contaminated provisional knowledge and
large context are supporting risks. **Their separate causal contributions have
not been experimentally isolated.** No diagnostic inference was performed.

GitHub has only this non-content summary, not the private evidence. A web
reviewer can inspect the implementation but cannot independently verify the
archived-book observations without private attachments.

## Relevant implementation

| Path / symbols | Review focus |
| --- | --- |
| `src/lnab/translation/analysis.py`: `context_for`, `sanitize`, `run` | Cast selection, temporal evidence, semantic consistency and window payloads |
| `src/lnab/translation/cues.py`: `candidates` | Speech-tag coverage and false unquoted vocatives |
| `src/lnab/glossary/store.py`: `visible`, `duplicates`, `review` | Approved/rejected precedence, persona visibility, duplicate heuristics, approved-first review |
| `src/lnab/translation/contracts.py` | Rejected statuses, quote categories and valid row/channel shapes |
| `src/lnab/translation/evidence.py`: `visible`, `name_like` | Temporal gates and descriptive alias filtering |
| `src/lnab/translation/identities.py` | Address validation and deduplication |
| `src/lnab/translation/rich.py`: `quotes` | Quote inventory versus speech classification |
| `src/lnab/translation/attribution.py` | Stratified review sampling |
| `src/lnab/translation/regression.py` | Frozen-gold scoring, canonical IDs and override isolation |
| `src/lnab/translation/pipeline.py`, `src/lnab/application.py` | P2-only rerun, preservation and E1/E1b compatibility |
| `config/prompts/scene_analysis.md`, `config/style.yaml` | Generic attribution/style instructions, never private character facts |
| `tests/test_v24.py`, `tests/test_v22.py`, `tests/test_v2.py` | Existing synthetic coverage |
| `tests/test_v23.py` | Person-only attribution, gates, rejection, quote types, turns, overrides and upstream reuse |

## Authorized work and implementation checkpoint

- Write only the user's supplied approved manual knowledge; retain conflicting
  engine proposals as rejected history, excluded from inference/checks.
- Apply generic objective-narration/free-indirect-discourse and italic-category
  policy. Private character-specific rules stay under `work/`.
- Add manual P2 overrides with provenance/precedence; do not score overridden
  output as a model success or modify the frozen gold.
- Keep approved chapter-relevant main characters in every window's person enums.
  Persona owners are attribution identities independently of reveal; later
  naming/address views retain reader and character knowledge cutoffs.
- Pass approved speech cues as hints, not unconditional identity rules.
- Keep unnamed people/groups unlisted/described rather than forcing a nearby
  named character. Distinguish quoted speech from scare quotes, terms, titles
  and quoted text; only speech requires attribution.
- Enforce kind/channel consistency, Vietnamese address rules with approved
  honorific exceptions, and name-only alias/duplicate checks.
- P2 is now **STAGE_VERSION 5**. Synthetic tests cover the new behavior.
  P2-only reuse retains the immutable upstream extraction style/bootstrap while
  checking unchanged source, model/profile and extraction/rubric prompts.
- Fill unknown untagged turns only after two people have spoken; label inferred
  alternation at medium confidence and stop at tags/new people/scene breaks.
- Run P2 chapters 1-3 **once** using local Qwen, 32k, thinking off, fallback off.
  Report 39-item gold overall/per chapter, unknown rates, non-speech quotes and
  timings, approved-first character review, and a one-page approved
  address/narration summary. **No new 40-item check and no ablations**; this
  supersedes the earlier sample quotas.
- Preserve prior outputs, validate/commit and stop before V3. No translation,
  audio, paid calls or approvals beyond the user's explicit manual knowledge.

## Private attachments needed for evidence review

Upload directly to a private conversation if required; **do not add to Git**:

- `work/v2.3/step0/diagnosis.md`
- `work/v2.3/step0/reveal-confirmation.md`
- `work/v2.3/step0/target-dump.json`
- `work/v2.3/step0/w0002-0.payload.json` and `w0003-0.payload.json`
- Corresponding saved `.schema.json` / `.prompt.md`, and
  `evidence-manifest.json` when checking exact request provenance.

These contain private source/knowledge. The user's full approved-knowledge
message is also needed for implementation; its character details are not
published in this repository handoff.
