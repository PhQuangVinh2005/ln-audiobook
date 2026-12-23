"""V3 P3→P7 orchestration. Candidates only: never change reading heads/approval.

Upstream P1/E1/P2 must already be completed. This module cannot rerun them.
"""
import json
from pathlib import Path
from time import perf_counter

import yaml

from lnab.cache import BlockedWork, StaleWork
from lnab.glossary.store import KnowledgeStore
from lnab.stages.s6_translate import validate_output
from lnab.storage import ArtifactConflict, atomic_write, data_hash, file_hash, json_text
from lnab.translation import checks, compact, context, formatting, memory, recovery, story as long_story
from lnab.translation.contracts import STRING, object_schema
from lnab.translation.inference import OutputOverflow, call, metrics, validate_schema
from lnab.translation.pass_state import PassState, identity
from lnab import tracing

STAGE_VERSION = 3
CHUNK_SEGMENTS = 8
SOURCE_CHARS = 3400
MEMORY_SEGMENTS = 24


def saved(ctx, stage, unit):
    """Load effective result.json, NOT regression.load_predictions (raw scoring)."""
    job = ctx.state.job(unit, stage)
    if not job or job["status"] != "DONE" or not job["result_json"]:
        raise BlockedWork(f"V3 needs saved DONE {stage}/{unit}; no upstream rerun permitted")
    result = json.loads(job["result_json"])
    if not ctx.state.cached(unit, stage, job["input_hash"], job["config_hash"]):
        raise ArtifactConflict(f"Invalid upstream checkpoint {stage}/{unit}")
    path = next(p for p in result["outputs"] if p.endswith("/result.json"))
    ctx.state.verify_file(path)
    return json.loads(ctx.paths.path(path).read_text())


def schema(ids):
    return object_schema({sid: {**STRING, "minLength": 1} for sid in ids})


def _state(ctx, number, stage, version, inputs, prompts, *, role=None, explicit=False):
    ctx.v2_model = ctx.models.fingerprint(role) if role else {}
    profile = ctx.models.registry.entry(ctx.models.registry.roles[role].model).runtime_profile() if role else None
    key = identity(ctx, version, prompts=prompts, inputs=inputs, profile=profile,
                   options={"chunk_segments": CHUNK_SEGMENTS, "source_chars": SOURCE_CHARS,
                            "memory_segments": MEMORY_SEGMENTS, "semantic_repairs_per_segment": 1})
    return PassState(ctx, stage, f"ch{number:03d}", key, explicit=explicit, affected=[number])


def _call(state, name, prompt, payload, output_schema, *, role, one=False, validator=None):
    state.ctx.v2_active = (state.unit, state.stage)
    profile = state.ctx.models.registry.entry(state.ctx.models.registry.roles[role].model).runtime_profile()
    def invoke():
        return call(state, name, prompt, payload, output_schema, profile=profile, role=role,
                    validator=validator, max_attempts=1 if one else None)
    try:
        return invoke()
    except ValueError as exc:
        # Bounded transport recovery: restart only the owned service once per
        # chapter, then retry the same logical call. Validation errors never
        # trigger a restart.
        import re as _re
        match = _re.fullmatch(r"ch(\d+)", state.unit)
        chapter = int(match.group(1)) if match else getattr(state.ctx, "current_chapter", None)
        if chapter is None or not recovery.transport_error(exc):
            raise
        if not recovery.restart_owned(state.ctx, chapter=chapter, stage=state.stage,
                                      unit=state.unit, exc=exc, role=role):
            raise
        return invoke()


def _propose(ctx, series, state, records):
    relative = Path("review/p7") / ctx.paths.root.name / f"{state.unit}-{state.key}.json"
    path = series / relative
    text = json_text({"status": "proposed", "no_automatic_application": True, "records": records})
    if path.exists() and path.read_text() != text:
        raise ArtifactConflict("Edited P7 review queue retained: " + str(path))
    if not path.exists():
        atomic_write(path, text)


def _markdown(title, rows, output):
    return f"# {title}\n\n" + "\n\n".join(
        f"<!-- {r['id']} -->\n\n{formatting.markdown(output[r['id']])}" for r in rows) + "\n"


def _memory_slice(state, name, prompt, payload, local_index):
    """Versioned postprocessing, including non-mutating recovery of optional claims.

    Historical negative outcomes are never reclassified as successful calls.
    A separate deterministic receipt may use the FIRST schema-valid historical
    response, dropping unsupported optional claims instead of requesting it again.
    """
    state.ctx.v2_active = (state.unit, state.stage)
    receipt = f"claim-filter/v{memory.FILTER_VERSION}/{name}.json"
    old = state.read(receipt)
    if old:
        return old
    output_schema = memory.schema(list(local_index))
    raw, recovered_from = None, None
    if not state.read(f"calls/{name}.json"):
        for attempt in range(3):
            request = state.read(f"requests/{name}-{attempt}.json")
            response = state.read(f"attempts/{name}-{attempt}.json")
            if not request or not response or response.get("finish_reason") != "stop" or response.get("reasoning"):
                continue
            base_payload = {k: v for k, v in request["payload"].items()
                            if k not in {"validation_feedback", "registry_ref_reminder"}}
            if base_payload != payload or request["schema"] != output_schema:
                continue
            try:
                data = json.loads(response["content"])
                validate_schema(data, output_schema)
                if not data["summary_en"].strip() or not data["summary_vi"].strip():
                    continue
                raw, recovered_from = data, {"attempt": attempt, "response_hash": data_hash(response),
                                             "historical_outcome_unchanged": True}
                break
            except (ValueError, TypeError, KeyError):
                continue
    if raw is None:
        raw = _call(state, name, prompt, payload, output_schema, role="analysis")["data"]
    accepted, rejected = memory.filter_claims(
        raw, local_index, book=state.ctx.paths.root.name, volume=state.ctx.volume)
    result = {"data": accepted, "rejected": rejected, "filter_version": memory.FILTER_VERSION,
              "recovered_from": recovered_from, "raw_data_hash": data_hash(raw)}
    state.save(receipt, result)
    return result


def _chunks(rows):
    chunk, size = [], 0
    for row in rows:
        if chunk and (len(chunk) >= CHUNK_SEGMENTS or size + len(row["text"]) > SOURCE_CHARS):
            yield chunk
            chunk, size = [], 0
        chunk.append(row)
        size += len(row["text"])
    if chunk:
        yield chunk


def checked_candidate(ctx, number):
    """Read final output; recover the original count/map collision without writes.

    Affected version-1 JSON kept the segment count over the map, but every P5
    text, accepted repair, draft selection and rendered final Markdown survived.
    Reconstruct ONLY those recorded choices and verify exact published Markdown.
    """
    checked = saved(ctx, "p6_checks", f"ch{number:03d}")
    if isinstance(checked.get("output"), dict):
        return checked["output"]
    if isinstance(checked.get("segments"), dict):
        return checked["segments"]
    refined = saved(ctx, "p5_refine", f"ch{number:03d}")["segments"]
    draft = saved(ctx, "p4_draft", f"ch{number:03d}")["segments"]
    result = dict(refined)
    job = ctx.state.job(f"ch{number:03d}", "p6_checks")
    base = f"analysis/v2/p6_checks/ch{number:03d}/{job['input_hash']}"
    for chunk in checked["checks"]:
        for repair in chunk["repairs"]:
            if repair["accepted"]:
                path = f"{base}/repairs/{repair['id']}.json"
                ctx.state.verify_file(path)
                record = json.loads(ctx.paths.path(path).read_text())
                result[repair["id"]] = record["output"][repair["id"]]
        for sid in chunk.get("draft_kept", []):
            result[sid] = draft[sid]
    source = saved(ctx, "v2_source", "v2-source")
    rows = [r for r in source["segments"] if r["chapter"] == number]
    validate_output(result, [r["id"] for r in rows])
    chapter = json.loads(ctx.paths.path(f"segments/ch{number:03d}.json").read_text())
    path = f"{base}/chapter.vi.md"
    ctx.state.verify_file(path)
    if ctx.paths.path(path).read_text() != _markdown(chapter["title_en"], rows, result):
        raise ArtifactConflict("Cannot reconstruct exact published P6 choices; no output changed")
    return result


def run(ctx, numbers, work, *, explicit=False, full_volume=False):
    available = {int(p.stem[2:]) for p in ctx.paths.path("segments").glob("ch*.json")}
    if not numbers or any(n not in (available if full_volume else {1, 2, 3}) for n in numbers) or numbers != sorted(set(numbers)):
        raise ValueError("V3 accepts ordered unique chapters 1-3 only")
    if not ctx.series_id or not ctx.volume:
        raise ValueError("V3 requires a series and volume")
    from lnab.migration import require_ready
    require_ready(ctx)
    source = saved(ctx, "v2_source", "v2-source")
    scenes = saved(ctx, "p1_scenes", "v2-scenes")["scenes"]
    enrichment = saved(ctx, "e1_merge", "v2-merge")
    povs = {p["scene_id"]: p["character_id"] for p in enrichment["candidates"].get("scene_pov", [])}
    index = {r["id"]: r for r in source["segments"]}
    series = work / "series" / ctx.series_id
    store = KnowledgeStore(series).snapshot()
    people = [n for c in store.load()["characters"] for n in context.names(c)]
    style, style_rules, glossary = context.load_policy(ctx.root, series)
    calques = yaml.safe_load((ctx.root / "config/calques.yaml").read_text()) or []
    prompts = {p: (ctx.root / f"config/prompts/{p}_v2.md").read_text()
               for p in ("draft", "refine", "memory")}
    hashes = {p: file_hash(ctx.root / f"config/prompts/{p}_v2.md") for p in prompts}
    refine = ctx.settings.translate.refine
    history, story, pairs, terms, results = [], {}, {}, {}, {}
    for number in numbers:
        # Verify actual current source against the immutable source index.
        ctx.state.verify_file(f"segments/ch{number:03d}.json")
        from lnab.models import ChapterRecord
        chapter = ChapterRecord.model_validate_json(ctx.paths.path(f"segments/ch{number:03d}.json").read_text())
        rows = [r for r in source["segments"] if r["chapter"] == number]
        if ([(s.id, s.text_en) for s in chapter.segments] != [(r["id"], r["text"]) for r in rows]
                or any(s.styles and [v.model_dump() for v in s.styles] != r["styles"]
                       for s, r in zip(chapter.segments, rows, strict=True))):
            raise StaleWork(f"Chapter {number} source/styles changed; explicit upstream analysis needed")
        p2 = saved(ctx, "p2_analysis", f"ch{number:03d}")
        hints = {r["id"]: r for r in p2["segments"]}
        if set(hints) != {r["id"] for r in rows}:
            raise ValueError("Effective P2/source segment IDs differ")
        if number > 1 and not story:
            previous = saved(ctx, "p7_memory", f"ch{number-1:03d}")
            story = previous["story_memory"]
            history = previous["recent_history"]
            pairs, terms = previous.get("pair_lines", {}), previous.get("terms", {})
        elif number == 1:
            opening = long_story.opening(ctx, series, explicit=explicit)
            story = {"earlier_volume": opening["summary"]} if opening else {}
            pairs, terms = opening.get("pair_lines", {}), opening.get("terms", {})
        selected_scenes = [s for s in scenes if s["chapter"] == number]
        scene_for = {sid: s["id"] for s in selected_scenes for sid in s["segments"]}
        contexts = {}
        p3_started = perf_counter()
        tracing.emit("stage_start", chapter=number, stage="p3_context", unit=f"ch{number:03d}")
        previous, previous_scene = None, None
        for row in rows:
            scene_id = scene_for[row["id"]]
            item = context.segment_context(
                row, hints[row["id"]], store, index, book=ctx.paths.root.name, volume=ctx.volume,
                pov=povs.get(scene_id, "unknown"), previous=previous if previous_scene == scene_id else None)
            contexts[row["id"]] = previous = item
            previous_scene = scene_id
        tracing.emit("stage_end", chapter=number, stage="p3_context", unit=f"ch{number:03d}",
                     duration_s=perf_counter()-p3_started)
        base = {"source": rows, "effective_p2": data_hash(p2["segments"]), "contexts": contexts,
                "style": style, "style_rules": style_rules, "glossary": glossary, "calques": calques,
                "preceding_memory": story, "preceding_history": history, "preceding_pairs": pairs,
                "preceding_terms": terms,
                "context_version": context.STAGE_VERSION, "format_version": 1}
        p3 = _state(ctx, number, "p3_context", context.STAGE_VERSION, base, {}, explicit=explicit)
        p4 = _state(ctx, number, "p4_draft", STAGE_VERSION, {"context": p3.key}, {"draft": hashes["draft"]},
                    role="translation", explicit=explicit)
        p5 = _state(ctx, number, "p5_refine", STAGE_VERSION, {"draft": p4.key, "enabled": refine},
                    {"refine": hashes["refine"]} if refine else {}, role="refine" if refine else None,
                    explicit=explicit)
        p6 = _state(ctx, number, "p6_checks", checks.STAGE_VERSION,
                    {"refine": p5.key, "policy": base, "repair_model": ctx.models.fingerprint("refine")},
                    {"refine": hashes["refine"]}, explicit=explicit)
        p7 = _state(ctx, number, "p7_memory", memory.STAGE_VERSION, {"checked": p6.key},
                    {"memory": hashes["memory"]}, role="analysis", explicit=explicit)
        if all(p.cached for p in (p3, p4, p5, p6, p7)):
            results[number] = p7.result()["chapter_result"]
            story, history = p7.result()["story_memory"], p7.result()["recent_history"]
            pairs, terms = p7.result().get("pair_lines", {}), p7.result().get("terms", {})
            continue
        started = perf_counter()
        draft, refined, final, check_rows, memories, proposals, chunk_stats = {}, {}, {}, [], [], [], []
        rejected_memory = []
        chapter_history, chapter_summaries = [], []
        def check(selected, output):
            return checks.evaluate(selected, contexts, output, glossary=glossary, calques=calques,
                                   all_cards=store.load()["characters"])

        def recall(selected, **extra):
            text = " ".join(r["text"] for r in selected)
            return {**story, "terms": long_story.used_terms(terms, text, glossary, people), **extra}

        def joined(output):
            return {sid: compact.join_words(index[sid], text) for sid, text in output.items()}

        def translate_chunk(selected, label, scene_memory):
            nonlocal pairs
            ids = [r["id"] for r in selected]

            def fallback(stage, exc):
                """Split, then keep visible English for one still-failing segment."""
                tracing.emit("split", chapter=number, stage=stage, unit=label)
                if len(selected) > 1:
                    middle = len(selected) // 2
                    translate_chunk(selected[:middle], label + "a", scene_memory)
                    translate_chunk(selected[middle:], label + "b", scene_memory)
                    return
                row = selected[0]
                final[row["id"]] = recovery.untranslated(row)
                recovery.degraded(ctx, chapter=number, stage=stage, unit=label,
                                  kind="untranslated_failed", identifiers=[row["id"]], error=str(exc))

            payload = context.assemble([contexts[r["id"]] for r in selected], style=style,
                                      style_rules=style_rules, glossary=glossary, history=history,
                                      memory=recall(selected, current_scene_so_far=scene_memory))
            try:
                fitted, fit_stats = context.fit(ctx.models.role("translation"), prompts["draft"],
                                                compact.draft_payload(payload, pairs), schema(ids))
                p3.save(f"chunks/{label}.json", {"context": fitted, "budget": fit_stats})
                d = joined(_call(p4, label, prompts["draft"], fitted, schema(ids), role="translation",
                                 validator=lambda data: validate_output(data, ids))["data"])
            except (OutputOverflow, ValueError) as exc:
                fallback("p4_draft", exc)
                return
            v = dict(d)
            try:
                if refine:
                    edit_payload, _ = context.fit(ctx.models.role("refine"), prompts["refine"],
                                                  {**payload, "draft": d}, schema(ids))
                    v = joined(_call(p5, label, prompts["refine"], edit_payload, schema(ids), role="refine",
                                     validator=lambda data: validate_output(data, ids))["data"])
            except (OutputOverflow, ValueError) as exc:
                recovery.degraded(ctx, chapter=number, stage="p5_refine", unit=label,
                                  kind="refine_skipped", identifiers=ids, error=str(exc))
            draft.update(d)
            refined.update(v)
            checked = check(selected, v)
            hard_ids = {f["id"] for f in checked["flags"] if f["severity"] == "hard"}
            chosen = dict(v)
            repairs = []
            for sid in sorted(hard_ids):
                target = next(r for r in selected if r["id"] == sid)
                violations = [f for f in checked["flags"] if f["id"] == sid]
                repair_payload = context.assemble([contexts[sid]], style=style, style_rules=style_rules,
                    glossary=glossary, history=history, memory=recall([target]))
                repair_payload.update(draft={sid: v[sid]}, targeted_violations=violations)
                repair_name = "repair-" + sid
                # One request per segment, persisted even if malformed/transport failure.
                failure = p6.read(f"repairs/{sid}.json")
                if failure is None:
                    try:
                        def repair_valid(data):
                            validate_output(data, [sid])
                            if any("match" in g for g in glossary):
                                formatting.repair_guard(v[sid], data[sid])
                        repaired = _call(p6, repair_name, prompts["refine"], repair_payload, schema([sid]),
                                          role="refine", one=True,
                                          validator=repair_valid)["data"]
                        repaired = joined(repaired)
                        better = checks.choose(check([target], {sid: v[sid]}), check([target], repaired))
                        failure = {"id": sid, "accepted": better, "output": repaired, "error": ""}
                    except (ValueError, OutputOverflow) as exc:
                        failure = {"id": sid, "accepted": False, "output": {}, "error": str(exc)}
                    p6.save(f"repairs/{sid}.json", failure)
                if failure["accepted"]:
                    chosen[sid] = failure["output"][sid]
                repairs.append(failure)
            draft_kept = []
            for target in selected:
                sid = target["id"]
                if checks.choose(check([target], {sid: chosen[sid]}), check([target], {sid: d[sid]})):
                    chosen[sid] = d[sid]
                    draft_kept.append(sid)
            final.update(chosen)
            pairs = compact.remember_pairs(pairs, contexts, chosen, ids)
            after = check(selected, chosen)
            record = {"chunk": label, "ids": ids, "before": checked, "after": after,
                      "repairs": [{k: v for k, v in r.items() if k != "output"} for r in repairs],
                      "draft_kept": draft_kept}
            p6.save(f"chunks/{label}.json", record)
            check_rows.append(record)
            chunk_stats.append({"chunk": label, "ids": ids, "budget": fit_stats})
            for row in selected:
                entry = {"id": row["id"], "en": row["text"], "vi": chosen[row["id"]]}
                history.append(entry)
                chapter_history.append(entry)
            ctx.state.progress(p4.unit, "p4_draft", {"segments": len(draft), "total": len(rows)})
            ctx.state.progress(p5.unit, "p5_refine", {"segments": len(refined), "total": len(rows)})

        for scene in selected_scenes:
            scene_rows = [index[sid] for sid in scene["segments"]]
            pending, current = [], {}
            for chunk_number, selected in enumerate(_chunks(scene_rows), 1):
                # Current scene-so-far is a labelled extract of ACTUAL EN/VI, not
                # an invented analysis summary or future part of the scene.
                so_far = [h for h in chapter_history if h["id"] in set(scene["segments"])]
                current_context = {"summary": current, "recent_completed_extract": so_far[-2:]}
                label = f"{scene['id']}-w{chunk_number:03d}"
                translate_chunk(selected, label, current_context)
                pending.extend(selected)
                if len(pending) < MEMORY_SEGMENTS and selected[-1]["id"] != scene_rows[-1]["id"]:
                    continue
                mem_payload = {"previous_scene_summary": current,
                    "segments": [{"id": r["id"], "en": r["text"], "vi": formatting.markdown(final[r["id"]])}
                                 for r in pending]}
                local_index = {r["id"]: {**r, "vi": formatting.markdown(final[r["id"]])} for r in pending}
                filtered = None
                try:
                    filtered = _memory_slice(p7, label, prompts["memory"], mem_payload, local_index)
                except (ValueError, OutputOverflow) as exc:
                    recovery.degraded(ctx, chapter=number, stage="p7_memory", unit=label,
                                      kind="memory_stale", identifiers=[r["id"] for r in pending],
                                      error=str(exc))
                terms = long_story.remember_terms(
                    terms, filtered["data"]["terms"] if filtered else [], local_index.values(), people)
                if filtered is None:
                    memories.append({"scene_id": scene["id"], "through": pending[-1]["id"],
                                     "summary_en": current.get("summary_en", ""),
                                     "summary_vi": current.get("summary_vi", ""),
                                     "degraded": "memory_stale"})
                    pending = []
                    continue
                result = filtered["data"]
                rejected_memory.extend(filtered["rejected"])
                current = {k: result[k] for k in ("summary_en", "summary_vi")}
                proposals.extend(memory.proposals(result, local_index, book=ctx.paths.root.name, volume=ctx.volume))
                memories.append({"scene_id": scene["id"], "through": pending[-1]["id"], **result})
                pending = []
            chapter_summaries.append({"scene_id": scene["id"], **current})
        validate_output(final, [r["id"] for r in rows])
        if KnowledgeStore(series).load() != store.load():
            ctx.state.set_status(p4.unit, "p4_draft", "STALE", "Knowledge changed during V3")
            raise StaleWork("Knowledge changed during V3; outputs retained, explicit regeneration required")
        story = {"previous_chapter": {"chapter": number, "scenes": chapter_summaries}}
        report = {"chapter": number, "segments": len(rows), "chunks": len(chunk_stats),
                  "passes": {p.stage: metrics(p) for p in (p4, p5, p6, p7)},
                  "checks": check_rows, "final_checks": check(rows, final),
                  "repairs": sum(len(r["repairs"]) for r in check_rows),
                  "repairs_accepted": sum(v["accepted"] for r in check_rows for v in r["repairs"]),
                  "draft_kept_segments": sum(len(r["draft_kept"]) for r in check_rows),
                  "rejected_memory_claims": len(rejected_memory),
                  "degradations": [d for d in getattr(ctx, "degradations", []) if d["chapter"] == number],
                  "chapter_wall_seconds": perf_counter() - started, "automatic_approvals": 0}
        for p, candidate in ((p4, draft), (p5, refined), (p6, final)):
            # A degraded segment has no draft/refine text; keep its visible
            # English fallback in every candidate file rather than failing.
            merged = {sid: candidate.get(sid) or final[sid] for sid in (r["id"] for r in rows)}
            p.writer.write(p.path("chapter.vi.md"), _markdown(chapter.title_en, rows, merged))
        p3.finish({"contexts": contexts, "chunks": chunk_stats})
        p4.finish({"segments": draft, "provenance": ctx.models.fingerprint("translation"), **metrics(p4)})
        p5.finish({"segments": refined, "provenance": ctx.models.fingerprint("refine"), **metrics(p5)})
        p6.finish({"output": final, "candidate_format": 2, **report})
        recent_history = history[-16:]
        _propose(ctx, series, p7, proposals)
        long_story.save_chapter(series, ctx.paths.root.name, {
            "volume": ctx.volume, "chapter": number, "title": chapter.title_en,
            "summary_en": next((s["summary_en"] for s in reversed(chapter_summaries) if s.get("summary_en")), ""),
            "pair_lines": pairs, "terms": terms})
        p7.finish({"memories": memories, "proposals": proposals, "story_memory": story,
                   "rejected_claims": rejected_memory, "claim_filter_version": memory.FILTER_VERSION,
                   "recent_history": recent_history, "pair_lines": pairs, "terms": terms,
                   "chapter_result": report,
                   "provenance": ctx.models.fingerprint("analysis"), **metrics(p7)})
        history = recent_history
        results[number] = report
    return {"book_id": ctx.paths.root.name, "chapters": results, "reading_heads_unchanged": True}
