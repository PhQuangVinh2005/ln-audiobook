# Translation v2: context-aware literary EN→VI

Status: approved design; implement V1 -> V5 -> V2 -> V3 -> V4, stopping after
each phase for the user's "continue". It replaces the remaining Phase C scope;
Phase B OCR is postponed. All examples below are synthetic. Original private
review notes remain under ignored work/. Never commit book-derived material.

Migration and v2 translation cover chapters 1-3 of the selected volume only.
E1 covers the whole extracted English volume, without OCR or translation.
All phase stops require full tests, Ruff 0.14.2, dependency checks and privacy
audit; implementation and acceptance/report commits; results in DECISIONS.md.

---

## 0. Diagnosis: what the user's review of chapter 1 found

| # | Symptom | Root cause in A2 |
|---|---------|------------------|
| 1 | **Rigid pronouns.** A young apprentice, an adult mentor and a hostile rival need different Vietnamese references and directional address terms. | The model gets no age, role, relationship, speaker or addressee information, so it falls back to a literal mapping. |
| 2 | **Subjects are over-specified.** Synthetic example: "Mira opened the gate. Mira stepped inside." Vietnamese can omit a subject when clear. | No narration-reference policy. The model mirrors English sentence structure. |
| 3 | **Literal calques.** Synthetic example: "The news knocked the wind out of her" must not imply physical wind. | No notes step, no refine pass, and only one sampled draft. |
| 4 | **Italics are lost.** In light novels, italics mark voice messages, thoughts, telepathy and emphasis. The model cannot tell a voice message from narration. | `s1_ingest` uses `page.get_text("blocks")`, which throws away span font flags. This happens on the text-layer path, not in OCR. |
| 5 | **Typos in the source get copied.** The source sometimes misspells a character's name. | There is no alias normalization from a character list. |
| 6 | **Thin context.** | Each chunk gets 1–2 previous segments, the previous chapter's summary, and a glossary that is currently empty (`[]`). There is nothing about speaker, addressee, emotion, attitude or the scene. |

---

## 1. Research basis

- **DelTA (ICLR 2025), document-level translation agent with multi-level memory.**
  It keeps Proper Noun Records, a Bilingual Summary, Long-Term Memory and
  Short-Term Memory, all updated by helper LLM calls. It improved consistency and
  pronoun / context-dependent accuracy. https://arxiv.org/abs/2410.08143
  (code: https://github.com/YutongWang1216/DocMTAgent)
- **TransAgents (TACL 2025), multi-agent literary translation.** It has a
  preparation stage (team plus translation guidelines) and an execution stage
  (translate, localize, proofread, final check). https://arxiv.org/abs/2405.11804
- **Translating Step-by-Step (WMT 2024)** runs pre-translation research, then
  drafting, refining and proofreading. https://arxiv.org/abs/2409.06790
  **"Please Translate Again" (EMNLP 2025)** finds that simply asking for another
  translation plus self-refinement does at least as well as elaborate
  chain-of-thought decomposition. https://arxiv.org/abs/2506.04521
  → Takeaway for a 9B model: one draft plus one refine pass. No long reasoning chains.
- **Context strategies for discourse-aware MT (Findings EMNLP 2025).** Feeding
  the model source context together with its own earlier translations improves
  discourse phenomena. https://aclanthology.org/2025.findings-emnlp.1324.pdf
  → Takeaway: give the model its own recent Vietnamese output, not only English.
- **Dyadic profiles for EN→VI pragmatics (WMT 2026).** Explicit sender–recipient
  relationship profiles in the prompt. Overall gain was not significant, but in a
  role-reversal test the profiled translations matched the intended relationship
  (20/20) and broke when it was reversed (4/20). That shows the profile really
  controls address choice. https://aclanthology.org/2026.wmt-main.16/
  → Takeaway: address pairs are a control knob, so they must be correct.
- **Quotation attribution with LLMs (NAACL 2025).** Llama-3 does well on
  well-known novels, but on an unseen novel the 8B model was slightly below a
  standard baseline. https://arxiv.org/abs/2406.11380 A fast attribution model
  (ModernBookNLP, a BookNLP fork, reported 94.5%) exists:
  https://arxiv.org/abs/2608.02359 Addressee identification matters as much as the
  speaker: https://arxiv.org/abs/2408.09452
   → Takeaway: check speaker labels from the 9B model. Qwen-only is authorized.
   Model is fixed to Qwen3.5-9B Q4_K_M; no attribution-model comparison phase.
- **Vietnamese address terms** carry emotional meaning that shows only in
  combination and in situational context, and speakers switch terms mid-scene
  (Ton Nu Linh Thoai, UNE thesis). Address must be modeled per scene and per
  pair, not as one fixed table.

---

## 2. Pipeline (passes)

```
P0 rich ingest ─► P1 scenes ─► E1 enrichment ─► P2 analysis ─► P3 context assembly
                                                        │
                    P7 memory update ◄─ P6 checks ◄─ P5 refine ◄─ P4 draft
                         │
                    P8 learning from the user's edits (feeds P3)
```

### P0 Rich ingest
- Use `page.get_text("dict")` and read span flags and font names (italic and bold).
  Keep plain `text_en` plus half-open Unicode style ranges with source provenance;
  render Markdown emphasis in English reading views. Segment-level style flags
  cannot represent mixed inline emphasis. Preserve EPUB `<i>/<em>/<b>/<strong>`.
- Explicit dry-run/apply migration aligns plain text and source anchors, preserves
  IDs, manual text and revision history, and stops on ambiguous mappings.
  Mark affected dependencies STALE with reason/range; never auto-retranslate.
- Scoped rollback restores the pre-migration source/style snapshot while retaining
  later imported Vietnamese edits. Later conflicting English edits stop rollback;
  unimported edits are never overwritten. No general-purpose undo system.

### P1 Scene segmentation
- Split at explicit breaks or evidence-backed location/time changes.
  Processing limits are not narrative boundaries; oversized scenes use windows
  under the same stable scene ID.

### E1 Whole-volume English enrichment
- Bounded extraction and evidence-preserving merge over the whole extracted
  current volume. No translation or OCR. Checkpoint/resume each window.
- Extract stable character IDs, aliases, likely name typos, gender, age/role hints,
  POV and relationships; propose Vietnamese narration references and directional
  address pairs using age, status, closeness and hostility.
- Every fact has evidence segment IDs and `valid_from: {volume, chapter}`.
  Within-chapter cutoffs prevent later evidence reaching earlier scenes. Preserve
  uncertainty and do not leak later identity merges backwards.
- Write private characters.yaml, address.yaml and graph/relations.json with
  `status: proposed`; preserve existing reviewed decisions.
- Proposed entries may be PROVISIONAL prompt context, explicitly labelled.
  Approved policy takes precedence. P6 enforces approved entries only; provisional
  issues are warnings. P2 uses E1 character IDs and permits unknown attribution.
- Generate a compact top-characters-by-frequency review list and report whole-volume
  extraction/merge time separately. Report gaps in unavailable image-only content.

### P2 Scene analysis (English only, JSON, one call per scene)
For each segment:
- `kind`: narration | dialogue | thought | message | sfx | heading
- `speaker`, `addressee` (character IDs, `narrator`, `group:<id>` or `unknown`)
- `attitude`: for example mocking, fearful, affectionate, formal, angry, sarcastic
- `register`: rude | casual | neutral | polite | formal
- `emotion`: short free text, for example "humiliated, suppressing anger"
- `notes`: idioms, wordplay, cultural items, sound effects, each with a suggested
  Vietnamese approach
For the whole scene: `pov` character, `cast`, `location`, `mood`, a one-line summary.

Rules:
- The analysis must not invent facts that aren't in the text. Mark uncertain
  attributions `confidence: low`.
- Qwen-only; retain confidence, evidence and unknown/mixed-speaker cases.
- Use the accepted 32k text-only profile, thinking off, for all v2 passes.
  V5's synthetic probe does not authorize enabling thinking for P2.

### P3 Context assembly (token-budgeted)

V3 implementation: `lnab translate-v2 BOOK_ID --chapters 1-3` reads completed
effective P2 `segments` (not the regression scoring loader) without rerunning any
upstream pass. Per-quote/per-italic-span voice units override unreliable parent
kinds. Literal English corrections are recorded separately; saved P2 is immutable.
Inline i/b/q IDs survive draft/refine/repair and render to ordinary Markdown.
Separate candidate artifacts do not replace reading revisions or approvals.
For each translation chunk, assemble in priority order and drop lower items to fit:
1. Rules: `config/prompts/translate.md` and `style_rules.yaml` (approved only)
2. Character cards for the **cast present** in the chunk (see section 3)
3. Address pairs for the speaker→addressee pairs present, valid at this
   volume/chapter
4. P2 analysis for the chunk's segments
5. Proper-noun records and glossary entries matched in the chunk
6. Short-term memory: the last ~8 **Vietnamese** sentences actually produced,
   with their English
7. Story memory: series/volume summary, previous chapter summary, and a summary
   of the current scene so far (bilingual)
8. 2–4 retrieved examples from the user's corrections (P8), chosen by English
   similarity (BM25 is enough)

### P4 Draft translation
- Keep the 1:1 segment-ID mapping. Inside a segment, the model may restructure,
  merge or split sentences.
- Prompt rules (Vietnamese-specific):
  - Follow the narration reference policy for the POV character: name on first
    mention in a paragraph or after a scene change, then a pronoun or **no
     subject**. Repeated names are a soft preference, with clarity, contrast and
     emphasis exceptions.
  - In dialogue, use the address pair (self/other terms) from the card. If the
     attitude changes mid-scene (polite → angry), propose an override; never
     automatically override an approved pair.
  - Translate meaning, not words. Use the P2 notes for idioms and cultural items.
  - Message and thought segments keep their markers. Messages and thoughts keep
    the speaker's voice.
  - Insults and nicknames: translate the intent and keep any wordplay if possible
    (the P2 notes propose how).

### P5 Refine pass ("biên tập")
- Input: English, the draft Vietnamese, the P2 analysis, the cards and the rules.
- The task is to make it read like a Vietnamese novel without changing meaning:
  fix pronoun and address consistency, drop redundant subjects, smooth rhythm,
  remove calques, and keep names and terms exactly.
- Output the same segment IDs. Store both draft and refined text with
  provenance. Run A/B tests to confirm refine actually helps. If it doesn't,
  disable it.

### P6 Deterministic checks (flags, one targeted retry)
- **Narration reference check**: for each character, the forbidden forms in
  narration (from the card's `never` list) must not appear in segments where
  that character is the subject.
- **Address check** in dialogue: the speaker's `self`/`other` terms appear, and
  no conflicting terms are used.
- **Name check**: canonical names only; source aliases and typos are normalized.
- **Calque list**: `config/calques.yaml` (editable), with regex patterns of
  known literal renderings and suggested fixes.
- Existing checks stay: IDs, numbers, leftover English, length ratio.
- On a hard violation, re-run P5 on that segment once, with the violation as the
   reason. Then flag and keep the best version.

Implementation coverage is lexical and attribution-dependent. Approved address
is checked only for attributed, knowledge-gated units with source self/you cues;
natural omission is allowed. Narration flags use narrow leading-subject
heuristics and remain warnings because coreference and free indirect discourse
cannot be proved. Source name/title/honorific and declared inline-anchor checks
are structural, not proof of semantic fidelity. Keep lower hard-error count, then
lower flag count; ties retain the original. Draft/refined/repaired candidates
remain archived, including failed/malformed single repair attempts.

### P7 Memory update
- After each scene: update the bilingual scene summary and the proper-noun records.
- Propose (never auto-approve) new characters, character facts, and changes to
  relationships or address pairs, with evidence (segment IDs). They go into the
  review queue (glossary/graph review).

### P8 Learning from the user's edits
- When the user imports an edited chapter, diff model output against the user's
  final text per segment and store pairs in
  `work/series/<id>/style/examples.jsonl` (private, never committed).
- Edit learning is approval-gated in-context example retrieval only. Existing
  editable style policy remains human-controlled; no training or preference
  optimization is performed.
- Fine-tuning, DPO/CPO,
  training tracks and model comparisons are dropped.
- Record every imported pair. Retrieve only pairs from currently approved parent
  chapters; chapter approval is the only review gate. Reevaluate eligibility when
  approval changes, and apply temporal visibility. No approved chapters means
  empty retrieval, not an extra review workflow.

---

## 3. Series-level editable data (under `work/series/<id>/`, private)

`characters.yaml` (invented example):
```yaml
- id: char_minh
  names: ["Minh", "Minh-kun"]
  aliases_typos: ["Mihn"]          # normalized to the canonical name
  gender: m
  age: 13
  role: protagonist, middle-school student, introverted, self-deprecating
  pov: true
  narration_ref:
    default: "cậu"
    alternate: ["Minh"]
    never: ["anh", "anh ta", "hắn", "ông"]
  speech_style: "nói lí nhí, hay tự giễu; với bạn thân xưng 'tớ'"
  valid_from: {volume: 1, chapter: 1}
- id: char_teacher_math
  names: ["the math teacher"]
  gender: m
  age: 40s
  narration_ref: {default: "thầy", alternate: ["thầy giáo"], never: ["anh ta"]}
```

`address.yaml` (pairs, directional, with time validity and evidence):
```yaml
- from: char_bully_a
  to: char_minh
  self: "tao"
  other: "mày"
  register: rude
  valid_from: {volume: 1, chapter: 1}
  evidence: ["c001-s0009"]
  status: approved
```

`style_rules.yaml` (approved rules are injected; proposed rules wait for review):
```yaml
- id: rule_subject_drop
  text: "Lược chủ ngữ khi đã rõ; tránh lặp tên trừ khi cần rõ nghĩa hoặc nhấn mạnh."
  status: approved
```

`config/calques.yaml`: `pattern`, `why`, `suggestion`, kept generic (not tied
to one book).

---

## 4. Model and context window

- V5 runs immediately after V1, before V2/V3. Establish a fresh text-only 8k
  baseline, then compare 16k/32k with fixed and near-capacity requests. Record
  startup, VRAM/free headroom, RAM, prompt/decode speed, failures and per-pass
  projections. M0's vision/projector measurement is not a text-only baseline.
- Verify installed llama.cpp help/docs, context and reasoning behavior. Select a
  reliable profile with at least 3 GiB free VRAM headroom and acceptable speed;
  loading alone is insufficient. V2/V3 budgets use the selected profile.
- Model is fixed to Qwen3.5-9B Q4_K_M; there is no model-comparison phase.
- V5 selected 32k text-only, thinking off for E1/P2 and later P4/P5/P7.
  A2 legacy remains on its frozen 8k settings; do not change A2 defaults.
- Expect about 3 model calls per chunk (analysis is per scene, then draft and
  refine). Report minutes per chapter for each pass. Overnight batch runs are fine.

---

## 5. Evaluation (decides what stays)

- **No gold set, development/held-out split or numerical promotion gate.**
- **Post-edit distance:** compute from actual chapter imports against the
  candidate edited. If no edits exist, report unavailable rather than zero.
- **Targeted counts:** narration reference violations, address violations, calque
  hits, and name errors per 100 segments, with explicit checker coverage.
- **Blind A/B review** by the user: v1 vs v2 vs v2 without refine, in shuffled
  order, without labels; store the answer key separately. Preserve chapter 1's
  exact A2 output. Generate chapters 2/3 legacy baselines with frozen A2 settings,
  labelled newly generated, without replacing current reading revisions.
- **Ablations**, one change at a time: +italics, +scene analysis, +character
  cards/address, +own Vietnamese short-term memory, +refine, ctx 8k vs 16k/32k.
  Give estimated time before running each ablation; default to chapter 1.
  Chapters 2/3 require additional approval. The user decides what stays.
- Report per-pass timings, repairs/fallbacks/warnings and whole-volume E1 time.
- End-of-V4: chapters 1-3 side-by-side candidates, blind files/key, violations
  with coverage, timings, E1 review list and available imported-edit metrics.

---

## 6. Privacy and licensing

- Book text, examples, edit pairs, scene analyses and character files with book
  facts live under `work/` only.
- Tests use invented fixtures, like the examples above.
