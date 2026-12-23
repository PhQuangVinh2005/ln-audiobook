"""P2: scene-window analysis, conservative identities and a private sampled audit."""
import html
import json
import math
from statistics import mean
from time import perf_counter

from lnab.translation.contracts import analysis_schema
from lnab.translation.enrichment import segment_payload
from lnab.translation.evidence import bind, position
from lnab.translation.knowledge import attribution_view
from lnab.translation.inference import OutputOverflow, ValidationExhausted, call, metrics
from lnab.translation import compact, cues, rich, p2_recovery
from lnab.translation import overrides, turns
from lnab.providers.router import provider_for

STAGE_VERSION = 9
WINDOW_SEGMENTS = 24
OVERLAP = 10
SPEECH = {"dialogue", "thought", "message"}


def context_for(store, index, scene_ids, target_ids, *, book, volume):
    return attribution_view(store, index, scene_ids, target_ids, book=book, volume=volume)


def attribution_inputs(knowledge):
    """The part of a view P2 is given: editing forms of address must not stale attribution."""
    view = {k: v for k, v in knowledge.items() if k not in {"address", "relations"}}
    # Names are used by value only; where they were learned is bookkeeping.
    return {**view, "characters": [{**c, "names": list(dict.fromkeys(n["value"] for n in c["names"]))}
                                   for c in view["characters"]]}


def plan_windows(scenes, window_segments=WINDOW_SEGMENTS):
    result = []
    for scene in scenes:
        ids = scene["segments"]
        for start in range(0, len(ids), window_segments):
            result.append({"scene": scene["id"], "scene_ids": ids,
                            "targets": ids[start:start + window_segments],
                           "context_ids": ids[max(0, start - OVERLAP):start]})
    return result


def sanitize(data, target_ids, input_rows, knowledge, *, book, volume):
    index = {row["id"]: row for row in input_rows}
    full_rows, warnings = {}, []
    characters = {c["id"]: c for c in knowledge["characters"]}
    for sid in target_ids:
        raw = data["segments"][sid]
        speech = raw["kind"] in SPEECH
        row = {"speaker": "narrator", "addressee": "none", "confidence": "high",
               "attitude": "", "register": "neutral", "emotion": "", "cue_quote": "",
               "cue_type": "context", "channel": "", "span_labels": {},
               "evidence": [sid], **raw, "id": sid,
               "model_speaker": raw.get("speaker", "narrator"),
               "model_addressee": raw.get("addressee", "none"),
               "notes": [], "warnings": [], "scope": "scene_window_analysis_not_memory"}
        if any(e not in index for e in row["evidence"]):
            raise ValueError("Unknown P2 evidence")
        if any(e in knowledge.get("withheld_evidence_ids", []) for e in row["evidence"]):
            raise ValueError("Marked later-reveal evidence is withheld")
        known = max([sid, *row["evidence"]], key=lambda key: position(index, key))
        row["available_from"] = known
        expected_spans = {s["id"] for s in rich.spans(index[sid])}
        if set(row["span_labels"]) != expected_spans or any(
                label not in rich.SPAN_TYPES for label in row["span_labels"].values()):
            raise ValueError(f"{sid}: every italic span requires exactly one declared type")
        if speech and raw["kind"] == "dialogue" and not raw.get("channel"):
            raise ValueError(f"{sid}: dialogue requires a channel")
        if ("channel" in raw and raw["kind"] not in {"dialogue", "message"} or
                raw["kind"] == "message" and raw.get("channel") != "message" or
                raw["kind"] == "dialogue" and raw.get("channel") not in {"spoken", "neurospeak", "recalled"}):
            raise ValueError(f"{sid}: inconsistent kind/channel")
        candidates = knowledge.get("speech_candidates", {}).get(sid, [])
        for field in ("speaker", "addressee"):
            options = {c["character_id"] for c in candidates if c["field"] == field}
            if options and row[field] not in options:
                row["warnings"].append(f"{field}_tag_disagreement")
            # Literal unique speech tags are stronger than an unexplained unknown.
            if field == "speaker" and row[field] == "unknown" and len(options) == 1:
                chosen = next(c for c in candidates if c["field"] == field)
                row.update(speaker=chosen["character_id"], cue_type="speech_tag",
                           cue_quote=chosen["cue_quote"], confidence="high")
                row["warnings"].append("unknown_repaired_from_literal_tag")
        pov = knowledge.get("scene_pov", {}).get("character_id", "unknown")
        thought_spans = [key for key, label in row["span_labels"].items() if label == "thought"]
        # Span labels do not reclassify the model's segment kind. In particular
        # mostly italic messages/dreams/neurospeech must not turn into thoughts.
        protected_voice = any(label in {"dream_voice", "recalled_speech", "recorded_message"}
                              for label in row["span_labels"].values())
        row["span_speakers"] = {key: row["speaker"] if raw.get("speaker", "unknown") != "unknown"
                                else pov if not protected_voice else "unknown" for key in thought_spans}
        if speech and row["kind"] == "thought" and row["speaker"] == "unknown" and not protected_voice and (
                pov in characters and not any(c["field"] == "speaker" for c in candidates)):
            row.update(speaker=pov, confidence="medium", cue_type="pov_inner_voice", cue_quote="")
            row["warnings"].append("pov_inner_voice_default")
        drop_foreign_persona(row, knowledge, sid)
        validate_participants(row, knowledge)
        if position(index, known) > position(index, sid):
            if index[known].get("scene_id") != index[sid].get("scene_id"):
                raise ValueError("Look-ahead evidence must stay within the same scene")
            row["warnings"].append("same_scene_lookahead_evidence")
        if speech:
            if not rich.literal_cue(row["cue_quote"], [index[e]["text"] for e in row["evidence"]]):
                if row["confidence"] == "high":
                    row["confidence"] = "medium"
                row["warnings"].append("invalid_cue")
            if row["cue_type"] in {"pov_inner_voice", "turn_taking", "context", "formatting"}:
                if row["confidence"] == "high":
                    row["confidence"] = "medium"
                row["warnings"].append("inferred_cue")
            for field in ("speaker", "addressee"):
                if row[field] == "unlisted":
                    row["warnings"].append(f"unlisted_{field}")
                    if not row.get(f"{field}_description", "").strip():
                        raise ValueError(f"{sid}: unlisted {field} needs a short description")
        row["cue"] = row["cue_quote"] or row["cue_type"]
        quote_inventory = {q["id"]: q for q in rich.quotes(index[sid])}
        quote_rows = raw.get("quote_attribution", {})
        if (knowledge.get("require_quote_labels") or "quote_attribution" in raw) and (
                set(quote_rows) != set(quote_inventory)):
            raise ValueError(f"{sid}: require exact quote-span speaker/addressee coverage")
        for qid, quote in quote_rows.items():
            category = quote.get("type", "speech")
            if category != "speech":
                if category not in {"scare_quote", "term", "title", "quoted_text"} or set(quote) != {"type"}:
                    raise ValueError(f"{qid}: non-speech quotation must not have attribution")
                continue
            if knowledge.get("require_quote_labels") and "type" not in quote:
                raise ValueError(f"{qid}: quotation requires a category")
            drop_foreign_persona(quote, knowledge, qid, row["warnings"])
            validate_participants(quote, knowledge)
            if not rich.literal_cue(quote.get("cue_quote", ""), [index[e]["text"] for e in row["evidence"]]):
                row["warnings"].append(f"{qid}:invalid_cue")
        row["quote_attribution"] = quote_rows
        for note in raw.get("notes", []):
            try:
                bound = bind(note, index, book=book, volume=volume)
                row["notes"].append({**note, "available_from": bound["known_at"]})
            except ValueError:
                row["warnings"].append("unsupported_note_rejected")
        warnings.extend(f"{sid}:{message}" for message in row["warnings"])
        full_rows[sid] = row
    return full_rows, warnings


def drop_foreign_persona(row, knowledge, scope, warnings=None):
    """as_persona is optional metadata: a wrong one must not discard a valid attribution."""
    if not row.get("as_persona"):
        return
    owner = next((p["person_id"] for p in knowledge.get("personas", []) if p["id"] == row["as_persona"]), None)
    if owner != row.get("speaker"):
        del row["as_persona"]
        (row["warnings"] if warnings is None else warnings).append(f"{scope}:invalid_as_persona_dropped")


def validate_participants(row, knowledge):
    """Only people, listed ownerless personas and specials are identities; appearance is separate."""
    import re
    people = {c["id"] for c in knowledge["characters"] if c.get("entity_kind", "person") in {"person", "persona"}}
    for field in ("speaker", "addressee"):
        cid = row.get(field, "narrator" if field == "speaker" else "none")
        special = {"narrator", "unknown", "unlisted"} if field == "speaker" else {"none", "unknown", "unlisted"}
        if cid not in people | special and not re.fullmatch(r"group:[^\n]{1,80}", cid):
            raise ValueError(f"Invalid person-only {field}")
        if cid == "unlisted" and not row.get(f"{field}_description", "").strip():
            # Legacy callers without category validation retain their old shape.
            if knowledge.get("require_quote_labels") or "id" in row:
                raise ValueError(f"unlisted {field} requires a description")
    if row.get("as_persona"):
        owner = next((p["person_id"] for p in knowledge.get("personas", []) if p["id"] == row["as_persona"]), None)
        if owner != row.get("speaker"):
            raise ValueError("as_persona must belong to the attributed person")


def run(pass_state, scenes, source, store, profile, prompt, *, book, volume, manual_overrides=()):
    if pass_state.cached:
        return pass_state.result()
    index = {r["id"]: r for r in source["segments"]}
    provider = provider_for(pass_state.ctx, profile)
    planned_input = provider.budget.planned_input
    start = perf_counter()
    output, windows, warnings = {}, [], []
    split_count = 0
    measured_rates, speech_costs, plan = [], [], []

    def analyze(window, name, *, recovery_once=False, source_paths=()):
        nonlocal split_count
        old = pass_state.read(f"windows/{name}.json")
        if old:
            output.update(old["segments"])
            windows.append(old["window"])
            warnings.extend(old["warnings"])
            observe(old)
            return
        targets = window["targets"]
        split = pass_state.read(f"splits/{name}.json")
        if not split:
            split = p2_recovery.inherited_failure(pass_state, name, targets)
            if split:
                pass_state.save(f"splits/{name}.json", split)
        if not split:
            # Recover pre-fix split decisions from durable child checkpoints.
            base = pass_state.ctx.paths.path(pass_state.base)
            children = any(list((base / folder).glob(name + suffix + "*.json"))
                           for folder in ("windows", "calls") for suffix in ("a", "b"))
            if children:
                split = {"targets": targets, "reason": "existing_child_checkpoints"}
                pass_state.save(f"splits/{name}.json", split)
        if split:
            if split["targets"] != targets:
                raise ValueError("Saved split targets differ; refusing to mix processing plans")
            split_count += 1
            if len(targets) < 2:
                raise ValueError("Invalid saved P2 split")
            middle = len(targets) // 2
            recovering = recovery_once or split["reason"] == "validation_exhausted"
            sources = split.get("source_attempts", source_paths)
            analyze({**window, "targets": targets[:middle]}, name + "a",
                    recovery_once=recovering, source_paths=sources)
            analyze({**window, "targets": targets[middle:],
                     "context_ids": targets[max(0, middle - OVERLAP):middle]}, name + "b",
                    recovery_once=recovering, source_paths=sources)
            return
        knowledge = context_for(store, index, window["scene_ids"], targets, book=book, volume=volume)
        knowledge["earlier_name_ids"] = [n["known_at"] for c in knowledge["characters"]
                                       for n in c["names"] if n["known_at"] not in index or
                                       position(index, n["known_at"]) <= position(index, targets[0])]
        knowledge["same_scene_name_ids"] = [n["known_at"] for c in knowledge["characters"]
            for n in c["names"] if not n.get("reveal") and n["known_at"] in window["scene_ids"]]
        knowledge["speech_candidates"] = {
            sid: cues.candidates(index[sid], knowledge["characters"]) for sid in targets}
        knowledge["require_quote_labels"] = True
        prior = [{key: r[key] for key in ("id", "kind", "speaker", "addressee", "channel", "cue_type")}
                 for r in list(output.values())[-10:]]
        client = provider
        scene_ids = window["scene_ids"]
        first, last = scene_ids.index(targets[0]), scene_ids.index(targets[-1]) + 1
        # Attribution reads source normally. Only later naming/address views use
        # persona reveal gates; never forbid citing already-read action evidence.
        knowledge["withheld_evidence_ids"] = []

        def payload_for(radius):
            chosen = compact.scene_window(scene_ids, first, last, radius, knowledge["characters"], index)
            return compact.analysis_payload(
                targets, knowledge, prior,
                [segment_payload(index[sid]) for sid in chosen if sid not in targets],
                [{**segment_payload(index[sid]), "quoted_spans": rich.quotes(index[sid])}
                 for sid in targets]), chosen

        radius = len(scene_ids)
        payload, ids = payload_for(radius)
        if client.prompt_tokens(prompt, json.dumps(
                payload, ensure_ascii=False, separators=(",", ":"))) > planned_input:
            lo, hi, radius = 0, len(scene_ids), -1
            while lo <= hi:
                middle = (lo + hi) // 2
                trial, _ = payload_for(middle)
                if client.prompt_tokens(prompt, json.dumps(
                        trial, ensure_ascii=False, separators=(",", ":"))) <= planned_input:
                    radius, lo = middle, middle + 1
                else:
                    hi = middle - 1
            if radius < 0:
                if recovery_once:
                    # Let the bounded half-call report overflow into salvage.
                    radius = 0
                else:
                    if len(targets) <= 1:
                        raise OutputOverflow("One target and cast exceed planned input ceiling")
                    split_count += 1
                    pass_state.save(f"splits/{name}.json", {"targets": targets, "reason": "input_budget"})
                    middle = len(targets) // 2
                    analyze({**window, "targets": targets[:middle]}, name + "a")
                    analyze({**window, "targets": targets[middle:],
                             "context_ids": targets[max(0, middle - OVERLAP):middle]}, name + "b")
                    return
            payload, ids = payload_for(radius)
        rows = [index[sid] for sid in ids]
        italic_ids = [s["id"] for sid in targets for s in rich.spans(index[sid])]
        quote_ids = [q["id"] for sid in targets for q in rich.quotes(index[sid])]
        schema = analysis_schema(targets, ids, [c["id"] for c in knowledge["characters"]],
                                 italic_ids, [c["id"] for c in knowledge["characters"]
                                              if c["entity_kind"] == "group"], quote_ids,
                                 [p["id"] for p in knowledge.get("personas", [])])
        record = {**window, "available_from": targets[-1], "analysis": {},
                  "cast_size": knowledge["cast_size"],
                  "read_only_context_segments": len(ids) - len(targets),
                  "whole_scene_context": len(ids) == len(scene_ids),
                  "planned_input_ceiling": planned_input,
                  "scope": "local_scene_window_not_scene_so_far"}
        try:
            called = call(pass_state, name, prompt, payload, schema,
                          max_attempts=1 if recovery_once else None, resume_validation_batch=False,
                          profile=profile, validator=lambda data: sanitize(
                               data, targets, rows, knowledge, book=book, volume=volume))
            segments, notes = sanitize(called["data"], targets, rows, knowledge, book=book, volume=volume)
            summary = {k: v for k, v in called["data"].items() if k != "segments"}
            record["analysis"] = summary
            tokens = called["stats"].get("usage", {}).get("completion_tokens", 0)
            client = provider
            costs = [client.token_count(json.dumps(raw, ensure_ascii=False)) if hasattr(client, "token_count")
                     else math.ceil(len(json.dumps(raw, ensure_ascii=False)) / 3)
                     for raw in called["data"]["segments"].values() if raw["kind"] in SPEECH]
            saved = {"segments": segments, "window": record, "warnings": notes,
                     "output_tokens": tokens, "speech_tokens": max(costs, default=0),
                     "provenance": called.get("provenance", {})}
            pass_state.save(f"windows/{name}.json", saved)
            observe(saved)
            output.update(segments)
            windows.append(record)
            warnings.extend(notes)
            print(f"P2 {name}: {len(targets)} segments, {called['stats'].get('seconds', 0):.2f}s", flush=True)
        except (OutputOverflow, ValidationExhausted) as exc:
            if recovery_once or isinstance(exc, ValidationExhausted) and len(targets) == 1:
                segments, notes, degraded = p2_recovery.salvage(
                    pass_state, name, targets, rows, knowledge, schema, book=book, volume=volume,
                    source_paths=source_paths)
                saved = {"segments": segments, "window": {**record, "validation_recovered": True},
                         "warnings": notes, "output_tokens": 0, "speech_tokens": 0,
                         "degraded_ids": degraded, "recovery_policy_version": 1}
                pass_state.save(f"windows/{name}.json", saved)
                output.update(segments)
                windows.append(saved["window"])
                warnings.extend(notes)
                return
            if len(targets) <= 1:
                raise
            split_count += 1
            recovering = isinstance(exc, ValidationExhausted)
            sources = p2_recovery.attempted_sources(pass_state, name)
            pass_state.save(f"splits/{name}.json", {"targets": targets,
                "reason": "validation_exhausted" if recovering else "budget_overflow",
                "source_attempts": sources, "policy_version": 1})
            middle = len(targets) // 2
            analyze({**window, "targets": targets[:middle]}, name + "a",
                    recovery_once=recovering, source_paths=sources)
            analyze({**window, "targets": targets[middle:],
                     "context_ids": targets[max(0, middle - OVERLAP):middle]}, name + "b",
                    recovery_once=recovering, source_paths=sources)

    def observe(saved):
        if saved.get("output_tokens"):
            measured_rates.append(saved["output_tokens"] / len(saved["segments"]))
        if saved.get("speech_tokens"):
            speech_costs.append(saved["speech_tokens"])

    for scene in scenes:
        offset, ids = 0, scene["segments"]
        while offset < len(ids):
            # Budget every next segment as speech; narration-heavy calibration
            # must not select an unsafe huge window for the next conversation.
            cost = max(160, max(speech_costs, default=0) * 1.25,
                       max(measured_rates, default=0) * 1.25)
            size = max(24, min(32, int(provider.budget.output * .75 / cost))) if measured_rates else WINDOW_SEGMENTS
            stop = min(len(ids), offset + size)
            window = {"scene": scene["id"], "scene_ids": ids, "targets": ids[offset:stop],
                      "context_ids": ids[max(0, offset - OVERLAP):offset]}
            plan.append({"target_count": stop - offset, "estimated_tokens_per_segment": cost,
                         "observed_tokens_per_segment": max(measured_rates, default=0)})
            analyze(window, f"w{len(plan):04d}")
            offset = stop
            pass_state.ctx.state.progress(pass_state.unit, pass_state.stage,
                                            {"windows": len(windows), "segments": len(output)})
    expected = [sid for scene in scenes for sid in scene["segments"]]
    if set(output) != set(expected):
        raise ValueError("P2 segment coverage mismatch")
    rows = [output[sid] for sid in expected]
    chapter_knowledge = context_for(store, index, expected, [expected[0]], book=book, volume=volume)
    # A persona's owner may be revealed mid-chapter: accept what either end of the chapter lists.
    last_knowledge = context_for(store, index, expected, [expected[-1]], book=book, volume=volume)
    for key in ("characters", "personas"):
        known = {c["id"] for c in chapter_knowledge[key]}
        chapter_knowledge[key] += [c for c in last_knowledge[key] if c["id"] not in known]
    turn_fills = turns.fill_unknown_turns(rows, index, chapter_knowledge["characters"])
    # Preserve model+generic-postprocessing results separately from explicit
    # manual edits. The scorer reads this view, never a manually corrected pair.
    from copy import deepcopy
    unoverridden = deepcopy(rows)
    rows = overrides.apply(rows, manual_overrides, index, chapter_knowledge)
    span_inventory = {s["id"] for sid in expected for s in rich.spans(index[sid])}
    span_labels = {key: value for row in rows for key, value in row["span_labels"].items()}
    if set(span_labels) != span_inventory:
        raise ValueError("Italic span coverage must be 100%")
    quote_inventory = {q["id"] for sid in expected for q in rich.quotes(index[sid])}
    quote_labels = {qid for row in rows for qid in row["quote_attribution"]}
    if quote_labels != quote_inventory:
        raise ValueError("Quote-span coverage must be 100%")
    from collections import Counter
    measured = metrics(pass_state)
    addressed = [r for r in unoverridden if r["kind"] in {"dialogue", "message"}]
    speakers = [r for r in unoverridden if r["kind"] in {"dialogue", "message", "thought", "unknown"}]
    result = {"segments": rows, "windows": windows, "coverage": len(rows),
              "inference_seconds": measured["inference_seconds"],
              "wall_seconds_this_run": perf_counter() - start, "calls": measured["calls"],
              "failures": measured["failures"], "retries": measured["retries"], "split_count": split_count,
              "degraded_segments": sum(p2_recovery.FLAG in r.get("review_flags", []) for r in rows),
              "degraded_ids": [r["id"] for r in rows if p2_recovery.FLAG in r.get("review_flags", [])],
              "unknown_speaker": sum(r["speaker"] == "unknown" for r in unoverridden),
              "unknown_addressee": sum(r["addressee"] == "unknown" for r in unoverridden),
              "unknown_metrics_scope": "generic_pipeline_before_manual_overrides",
              "speaker_eligible": len(speakers), "addressed_eligible": len(addressed),
              "unknown_speaker_eligible": sum(r["speaker"] == "unknown" for r in speakers),
              "unknown_addressee_eligible": sum(r["addressee"] == "unknown" for r in addressed),
               "none_addressee_eligible": sum(r["addressee"] == "none" for r in addressed),
               "unlisted_speaker": sum(r["speaker"] == "unlisted" for r in rows),
               "unlisted_addressee": sum(r["addressee"] == "unlisted" for r in rows),
               "inferred_cue": sum("inferred_cue" in r["warnings"] for r in rows),
               "invalid_cue": sum("invalid_cue" in r["warnings"] for r in rows),
               "cast_sizes": [w["cast_size"] for w in windows],
               "cast_size_min": min(w["cast_size"] for w in windows),
               "cast_size_max": max(w["cast_size"] for w in windows),
               "cast_size_mean": mean(w["cast_size"] for w in windows),
               "window_plan": plan,
               "span_inventory": len(span_inventory), "span_labelled": len(span_labels),
               "span_coverage": 1.0, "span_type_counts": dict(Counter(span_labels.values())),
               "quote_inventory": len(quote_inventory), "quotes_labelled": len(quote_labels),
                "quote_coverage": 1.0,
                "quote_type_counts": dict(Counter(
                    q.get("type", "speech") for row in rows for q in row["quote_attribution"].values())),
                "turn_taking_quotes_filled": turn_fills,
                "manual_override_ids": [r["id"] for r in rows if r.get("manual_override")],
                "unoverridden_segments": unoverridden,
               "mixed_segments": sum(bool(row["quote_attribution"]) and (
                   row["kind"] == "narration" or len(row["quote_attribution"]) > 1) for row in rows),
               "channel_counts": dict(Counter(r["channel"] for r in rows if r["kind"] == "dialogue")),
              "low_confidence": sum(r["confidence"] == "low" for r in rows), "warnings": warnings}
    return pass_state.finish(result, counts={"segments": len(rows), "low_confidence": result["low_confidence"]},
                              seconds=result["wall_seconds_this_run"])


def audit(results, source, labels):
    index = {r["id"]: r for r in source["segments"]}
    selected = []
    for number, result in sorted(results.items()):
        rows = result["segments"]
        buckets = [[r for r in rows if r["confidence"] == "low"],
                   [r for r in rows if r["speaker"] == "unknown" or r["addressee"] == "unknown"],
                   [r for r in rows if r["speaker"] not in {"narrator", "unknown"}], rows]
        picked = []
        for bucket in buckets:
            for row in bucket[::max(1, len(bucket) // 2)]:
                if row["id"] not in {p["id"] for p in picked}:
                    picked.append(row)
                if len(picked) >= 6:
                    break
            if len(picked) >= 6:
                break
        selected.extend(picked)
    for result in results.values():
        for row in result["segments"]:
            if len(selected) >= 20:
                break
            if row["id"] not in {p["id"] for p in selected}:
                selected.append(row)
    lines = ["# P2 sampled-label audit", "",
             "Private English excerpts; labels are proposals, not approval. "
             "Sample includes low-confidence/unknown/named cases, not a quality score.", ""]
    for row in selected:
        def name(cid):
            return html.escape(labels.get(cid, cid))
        lines += [f"## {row['id']}",
                  f"> {html.escape(rich.marked(index[row['id']])).replace(chr(10), ' ')}", "",
                  f"- kind: **{row['kind']}**; confidence: **{row['confidence']}**",
                  f"- speaker: **{name(row['speaker'])}** (`{row['speaker']}`)",
                  f"- addressee: **{name(row['addressee'])}** (`{row['addressee']}`)",
                  f"- attitude/register/emotion: {html.escape(row['attitude'])} / "
                  f"{row['register']} / {html.escape(row['emotion'])}",
                  f"- evidence: {', '.join(row['evidence'])}; available from: {row['available_from']}",
                  f"- quote spans: {html.escape(json.dumps(row.get('quote_attribution', {})))}",
                  f"- warnings: {', '.join(row['warnings']) or 'none'}", ""]
    return "\n".join(lines), len(selected)


def span_audit(results, source):
    index = {r["id"]: r for r in source["segments"]}
    lines = ["# Complete italic-span labels", "",
             "Every source italic range is listed; labels are provisional, not approvals.", ""]
    for chapter, result in sorted(results.items()):
        lines += [f"## Chapter {chapter}: {result['span_labelled']}/{result['span_inventory']}", ""]
        for row in result["segments"]:
            for span in rich.spans(index[row["id"]]):
                lines += [f"### {span['id']} — {row['span_labels'][span['id']]}",
                          f"> *{html.escape(span['text'])}*", "",
                          f"- segment: {row['id']}; span speaker: "
                          f"{row['span_speakers'].get(span['id'], row['speaker'])}", ""]
    return "\n".join(lines)


def quote_audit(results, source, labels):
    index = {r["id"]: r for r in source["segments"]}
    lines = ["# Complete quoted-span attributions", "", "Proposals, not approvals.", ""]
    for chapter, result in sorted(results.items()):
        lines += [f"## Chapter {chapter}: {result['quotes_labelled']}/{result['quote_inventory']}", ""]
        for row in result["segments"]:
            for quote in rich.quotes(index[row["id"]]):
                prediction = row["quote_attribution"][quote["id"]]
                lines += [f"### {quote['id']}", "> " + html.escape(quote["text"]), "",
                    f"- type: {prediction.get('type', 'speech')}"]
                if prediction.get("type", "speech") == "speech":
                    lines += [
                        f"- speaker: {html.escape(labels.get(prediction['speaker'], prediction['speaker']))}",
                        f"- addressee: {html.escape(labels.get(prediction['addressee'], prediction['addressee']))}",
                        f"- channel: {prediction['channel']}; confidence: {prediction['confidence']}"]
                lines.append("")
    return "\n".join(lines)
