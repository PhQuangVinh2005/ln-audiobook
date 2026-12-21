"""Chapter-ordered translation with semantic identities and immutable chunk checkpoints."""
import json
import math
import re
from time import perf_counter

import httpx
import yaml

from lnab.cache import BlockedWork, CacheIdentity, StaleWork
from lnab.config import resolve
from lnab.models import StageResult
from lnab.revisions import load_chapter, save_revision
from lnab.storage import data_hash, file_hash
from lnab.providers.router import provider_for
from lnab.providers.safety import CostCapExceeded, ProviderApprovalRequired

STAGE_VERSION = 1
SUMMARY_VERSION = 1


def policies(ctx):
    style_path = ctx.root / "config/style.yaml"
    glossary_path = resolve(ctx.root, ctx.settings.translate.glossary)
    glossary = yaml.safe_load(glossary_path.read_text()) or []
    if not isinstance(glossary, list) or any(
            not isinstance(e, dict) or not isinstance(e.get("source"), list)
            or not e["source"] or not all(isinstance(s, str) and s for s in e["source"])
            or not isinstance(e.get("vi"), str) or not e["vi"].strip()
            or ("tts_hint" in e and not isinstance(e["tts_hint"], str))
            or e.get("status", "approved") not in (
                "approved", "locked") for e in glossary):
        raise ValueError("Basic glossary must be a list of approved source-list/vi entries")
    return yaml.safe_load(style_path.read_text()), glossary, file_hash(style_path)


def previous_context(ctx, number):
    if number == 1:
        return ""
    unit = f"ch{number - 1:03d}"
    for stage in ("translate", "summary"):
        job = ctx.state.job(unit, stage)
        if not job or job["status"] != "DONE":
            reason = f"Chapter {number} blocked: {unit}/{stage} is " + (
                f"{job['status']}: {job['error'] or ''}" if job else "not finished")
            ctx.state.set_status(f"ch{number:03d}", "translate", "BLOCKED", reason)
            raise BlockedWork(reason)
    summary_job = ctx.state.job(unit, "summary")
    if not ctx.state.cached(unit, "summary", summary_job["input_hash"], summary_job["config_hash"]):
        raise BlockedWork(f"Chapter {number} blocked: {unit}/summary artifacts are missing or modified")
    return ctx.paths.path(f"summaries/{unit}.md").read_text()


def translation_identity(ctx, chapter, previous, style_hash, glossary):
    llm, options = ctx.settings.llm, ctx.settings.translate
    provider = provider_for(ctx, role="translation")
    return CacheIdentity(
        stage_version=STAGE_VERSION,
        model={"id": llm.model_id, "revision": llm.revision, "quant": llm.quant,
               "runtime": llm.runtime_revision, "provider": provider.router.fingerprint("translation")},
        prompts={"translate": file_hash(ctx.root / "config/prompts/translate.md"), "style": style_hash},
        settings={**options.model_dump(exclude={"glossary"}), "temperature": llm.temperature,
                  "context": llm.context, "thinking": False},
        glossary=data_hash(glossary), context={"previous_summary": data_hash(previous)},
        inputs=[{"id": s.id, "text": s.text_en} for s in chapter.segments])


def validate_output(data, ids):
    if not isinstance(data, dict) or set(data) != set(ids):
        raise ValueError(f"Exact segment IDs required: missing={set(ids) - set(data)}, extra={set(data) - set(ids)}")
    for key, value in data.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"empty_output:{key}")
        if "<think>" in value or "</think>" in value:
            raise ValueError("Reasoning leaked into translation")
    return {key: value.strip() for key, value in data.items()}


def quality_flags(source, target, glossary):
    flags = []
    ratio = len(target) / max(1, len(source))
    if not .35 <= ratio <= 3.5:
        flags.append(f"length_ratio:{ratio:.2f}")
    if not target.strip():
        flags.append("empty_output")
    source_numbers = re.findall(r"\d+(?:[.,]\d+)*", source)
    if sorted(source_numbers) != sorted(re.findall(r"\d+(?:[.,]\d+)*", target)):
        flags.append("numbers_changed")
    allowed = {part.lower() for entry in glossary for term in entry["source"] + [entry["vi"]]
               for part in re.findall(r"[A-Za-z]+", term)}
    allowed |= {word.lower() for word in re.findall(r"\b[A-Z][A-Za-z'-]+\b", source)}
    common_english = set("the and was were with from this that these those would could should "
                         "said have has had there their they them into through before after "
                         "because about without something someone where which while".split())
    leftovers = sorted(set(re.findall(r"\b[a-zA-Z]+\b", target.lower())) & common_english - allowed)
    if leftovers:
        flags.append("possible_leftover_english:" + ",".join(leftovers))
    return flags


def image_warnings(ctx, chapter):
    book = json.loads(ctx.paths.path("book.json").read_text())
    positions = [int(a.page_id[1:]) for s in chapter.segments for a in s.anchors]
    if not positions:
        return []
    start = min(positions)
    following = [int(entry["page_id"][1:]) for entry in book["toc"]
                 if int(entry["page_id"][1:]) > start]
    stop = min(following) if following else len(book["pages"]) + 1
    return [f"image_only_page:{p['page_id']}:OCR_deferred_warning_not_blocker"
            for p in book["pages"] if start <= p["number"] < stop
            and p["role"] != "front_matter" and (p["route"] == "ocr" or p["flags"])]


def refresh_translation_identity(ctx, number):
    """Discover changed settings without loading a service or rerunning output."""
    from lnab.cache import StaleWork
    unit = f"ch{number:03d}"
    if ctx.state.job(unit, "translate") is None:
        return
    from lnab.revisions import BRIDGE_SOURCES, revision_source
    head = ctx.state.head(number)
    if head and (revision_source(ctx, number, head["revision"]) or {}).get("kind") in BRIDGE_SOURCES:
        return  # Archived A2 job is not the source of the current reading revision.
    chapter = load_chapter(ctx, number)
    summary_path = ctx.paths.path(f"summaries/ch{number - 1:03d}.md")
    previous = summary_path.read_text() if number > 1 and summary_path.is_file() else ""
    _, glossary, style_hash = policies(ctx)
    identity = translation_identity(ctx, chapter, previous, style_hash, glossary)
    try:
        ctx.state.identity(unit, "translate", identity)
    except StaleWork:
        for stage in ("summary", "speech", "tts", "export"):
            existing = ctx.state.job(unit, stage)
            if existing and existing["status"] != "STALE":
                ctx.state.set_status(unit, stage, "STALE", "Translation inference inputs changed")


def translate_chapter(ctx, number, *, explicit=False):
    started = perf_counter()
    unit = f"ch{number:03d}"
    chapter = load_chapter(ctx, number)
    if not chapter.segments:
        raise BlockedWork("Chapter has no text-layer segments")
    ctx.state.adopt_chapter(number)
    ctx.state.verify_artifacts(unit)
    previous = previous_context(ctx, number)
    style, glossary, style_hash = policies(ctx)
    identity = translation_identity(ctx, chapter, previous, style_hash, glossary)
    ctx.state.identity(unit, "translate", identity, explicit=explicit)
    cached = ctx.state.cached(unit, "translate", identity.key, identity.key)
    if cached:
        summary = summarize_chapter(ctx, chapter, explicit=explicit)
        return {"cached": True, "translation": cached.model_dump(), "summary": summary}
    ctx.state.require_explicit_repair(unit, "translate", explicit=explicit)
    ctx.state.start(unit, "translate", identity.key, identity.key)
    ctx.state.progress(unit, "translate", {"chunks_done": 0, "segments_done": 0,
                                          "segments_total": len(chapter.segments)})
    writer = ctx.writer("translate", unit)
    options = ctx.settings.translate
    base = f"translation/{unit}/{identity.key}"
    prompt = (ctx.root / "config/prompts/translate.md").read_text()
    prompt += "\n\nStyle policy:\n" + json.dumps(style, ensure_ascii=False)
    offset, chunk_index, calls = 0, 0, 0
    stats, output = [], {}
    try:
        while offset < len(chapter.segments):
            ctx.cancel_check()
            chunk_index += 1
            path = f"{base}/chunk{chunk_index:04d}.json"
            absolute = ctx.paths.path(path)
            context = [{"id": s.id, "en": s.text_en, "vi": output.get(s.id, "")}
                       for s in chapter.segments[max(0, offset - options.context_segments):offset]]
            if absolute.is_file():
                saved = json.loads(absolute.read_text())
                ids = [s.id for s in chapter.segments[offset:offset + len(saved["ids"])]]
                if ids != saved["ids"] or saved["parent_key"] != identity.key:
                    raise ValueError("Chunk checkpoint identity/order mismatch")
                if saved["context_hash"] == data_hash(context):
                    validate_output(saved["output"], ids)
                    output.update(saved["output"])
                    stats.append(saved)
                    offset += len(ids)
                    ctx.state.progress(unit, "translate", {
                        "chunks_done": chunk_index, "segments_done": offset,
                        "segments_total": len(chapter.segments)})
                    continue
                if not explicit:
                    raise StaleWork(f"Chunk {chunk_index}: read-only context segment hashes changed")
            client = provider_for(ctx, role="translation")
            scope = f"{unit}/chunk{chunk_index:04d}"
            budget = client.budget_for(scope)
            selected = []
            source_tokens = 0
            for segment in chapter.segments[offset:]:
                count = client.token_count(segment.text_en)
                if selected and source_tokens + count > options.chunk_tokens:
                    break
                selected.append(segment)
                source_tokens += count
            while True:
                request = {"previous_summary": previous, "context_segments": context,
                           "glossary": glossary,
                           "segments": {s.id: s.text_en for s in selected}}
                text = json.dumps(request, ensure_ascii=False)
                prompt_tokens = client.prompt_tokens(prompt, text)
                source_tokens = client.token_count(json.dumps(request["segments"], ensure_ascii=False))
                max_output = min(options.max_output_tokens, budget.output,
                                  max(512, math.ceil(source_tokens * options.output_expansion) + 256))
                if prompt_tokens <= budget.input and prompt_tokens + max_output + options.safety_tokens <= budget.context:
                    break
                if len(selected) == 1:
                    raise ValueError("A single segment/context exceeds the measured token budget")
                selected.pop()
            ids = [s.id for s in selected]
            error, failures, result = "", [], None
            for attempt in range(options.retries + 1):
                ctx.cancel_check()
                request["retry_reason"] = error[:700]
                attempt_text = json.dumps(request, ensure_ascii=False)
                budget = client.budget_for(scope, attempt)
                measured = client.prompt_tokens(prompt, attempt_text, scope=scope, attempt=attempt)
                if measured > budget.input or measured + max_output + options.safety_tokens > budget.context:
                    raise ValueError("Retry would exceed context budget")
                try:
                    calls += 1
                    result = client.chat(prompt, attempt_text, temperature=ctx.settings.llm.temperature,
                                          max_tokens=max_output, seed=options.seed + attempt,
                                          scope=scope, attempt=attempt,
                                          call_id=data_hash([identity.key, scope, attempt]))
                    values = validate_output(result["output"], ids)
                    break
                except (CostCapExceeded, ProviderApprovalRequired):
                    raise
                except (ValueError, RuntimeError, httpx.HTTPError) as exc:
                    error = str(exc)
                    failures.append(error)
                    writer.write_json(f"{base}/chunk{chunk_index:04d}.attempt{attempt}.json",
                                      {"reason": error, "attempt": attempt, "ids": ids})
                    result = None
            else:
                raise ValueError(f"Chunk {chunk_index} failed after retries: {error}")
            saved = {"ids": ids, "output": values, "parent_key": identity.key,
                     "chunk_key": data_hash({"parent": identity.key, "context": context,
                                            "inputs": request["segments"]}),
                     "context_hash": data_hash(context), "failures": failures,
                     "stats": {k: v for k, v in result.items() if k != "output"},
                     "budget": {"prompt_tokens": measured, "source_tokens": source_tokens,
                                "max_output_tokens": max_output, "safety_tokens": options.safety_tokens,
                                 "context_limit": budget.context}}
            writer.write_json(path, saved)
            stats.append(saved)
            output.update(values)
            offset += len(ids)
            ctx.state.progress(unit, "translate", {
                "chunks_done": chunk_index, "segments_done": offset,
                "segments_total": len(chapter.segments)})
            print(f"{unit}: translated chunk {chunk_index}, {offset}/{len(chapter.segments)} segments", flush=True)
        for segment in chapter.segments:
            segment.text_vi = output[segment.id]
            segment.flags = quality_flags(segment.text_en, segment.text_vi, glossary)
        revision = save_revision(ctx, chapter, "model_translation")
        warnings = [f"{s.id}:{flag}" for s in chapter.segments for flag in s.flags]
        warnings.extend(image_warnings(ctx, chapter))
        total_tokens = sum(s["stats"].get("usage", {}).get("completion_tokens", 0) for s in stats)
        inference_seconds = sum(s["stats"]["seconds"] for s in stats)
        prediction_seconds = sum(s["stats"].get("timings", {}).get("predicted_ms", 0) for s in stats) / 1000
        report = {"revision": revision, "chunks": len(stats), "calls_this_run": calls,
                  "completion_tokens": total_tokens, "inference_seconds": inference_seconds,
                  "output_tokens_per_wall_second": total_tokens / max(.001, inference_seconds),
                  "decode_tokens_per_second": total_tokens / prediction_seconds if prediction_seconds else None,
                  "seconds_this_run": perf_counter() - started, "warnings": warnings,
                  "budgets": [s["budget"] for s in stats]}
        writer.write_json(f"reports/translate.{unit}.json", report)
        # Canonical chapter views are revision-owned, not immutable inference outputs.
        outputs = {f"{base}/chunk{i:04d}.json": file_hash(ctx.paths.path(f"{base}/chunk{i:04d}.json"))
                   for i in range(1, chunk_index + 1)}
        outputs[f"reports/translate.{unit}.json"] = file_hash(ctx.paths.path(f"reports/translate.{unit}.json"))
        ctx.state.finish(unit, "translate", StageResult(outputs=outputs,
                         counts={"chunks": chunk_index, "segments": len(chapter.segments)},
                         warnings=warnings, seconds=perf_counter() - started))
    except BaseException as exc:
        if isinstance(exc, StaleWork):
            ctx.state.set_status(unit, "translate", "STALE", str(exc))
        else:
            ctx.state.fail(unit, "translate", f"{type(exc).__name__}: {exc}")
        raise
    summary = summarize_chapter(ctx, chapter, explicit=explicit)
    return {"cached": False, "translation": report, "summary": summary}


def summarize_chapter(ctx, chapter, *, explicit=False):
    unit = f"ch{chapter.chapter:03d}"
    head = ctx.state.head(chapter.chapter)
    prompt_path = ctx.root / "config/prompts/summarize.md"
    identity = CacheIdentity(SUMMARY_VERSION,
                             {"id": ctx.settings.llm.model_id, "revision": ctx.settings.llm.revision,
                               "quant": ctx.settings.llm.quant, "runtime": ctx.settings.llm.runtime_revision,
                               "provider": provider_for(ctx, role="translation").router.fingerprint("translation")},
                             {"summary": file_hash(prompt_path)},
                             {"temperature": 0.1, "max_tokens": 512, "seed": 42},
                             "", {}, {"revision": head["revision"],
                                      "text": [s.text_vi for s in chapter.segments]})
    ctx.state.identity(unit, "summary", identity, explicit=explicit)
    if ctx.state.cached(unit, "summary", identity.key, identity.key):
        return {"cached": True}
    ctx.state.require_explicit_repair(unit, "summary", explicit=explicit)
    ctx.state.start(unit, "summary", identity.key, identity.key)
    writer = ctx.writer("summary", unit)
    published = ctx.paths.path(f"summaries/{unit}.md")
    old_summary = published.read_text().strip() if published.is_file() else None
    try:
        client = provider_for(ctx, role="translation")
        # Rolling compression: never put an entire long chapter into an 8192-token request.
        summary, excerpts, index, calls = "", [], 0, 0
        parts = []
        prompt = prompt_path.read_text()
        for segment in chapter.segments:
            excerpts.append(segment.text_vi)
            if client.token_count("\n".join(excerpts)) >= 2800:
                parts.append(excerpts)
                excerpts = []
        if excerpts:
            parts.append(excerpts)
        ctx.state.progress(unit, "summary", {"parts_done": 0, "parts_total": len(parts)})
        for excerpts in parts:
            ctx.cancel_check()
            index += 1
            path = f"summaries/cache/{unit}/{identity.key}/part{index:03d}.json"
            if ctx.paths.path(path).is_file():
                summary = json.loads(ctx.paths.path(path).read_text())["summary"]
                ctx.state.progress(unit, "summary", {"parts_done": index, "parts_total": len(parts)})
                continue
            request = json.dumps({"previous_partial_summary": summary, "excerpts": excerpts},
                                 ensure_ascii=False)
            measured = client.prompt_tokens(prompt, request)
            if measured > client.budget.input or measured + 512 + ctx.settings.translate.safety_tokens > client.budget.context:
                raise ValueError("Summary exceeds measured context budget")
            error = ""
            for attempt in range(ctx.settings.translate.retries + 1):
                ctx.cancel_check()
                try:
                    result = client.chat(prompt, request, temperature=.1, max_tokens=512, seed=42 + attempt,
                        scope=f"{unit}/summary{index:03d}", attempt=attempt,
                        call_id=data_hash([identity.key, index, attempt]))
                    calls += 1
                    if set(result["output"]) != {"summary"} or not isinstance(result["output"]["summary"], str):
                        raise ValueError("Summary must be a single nonempty string")
                    summary = result["output"]["summary"].strip()
                    if not summary:
                        raise ValueError("Empty summary")
                    break
                except ValueError as exc:
                    error = str(exc)
            else:
                raise ValueError(error)
            writer.write_json(path, {"summary": summary, "prompt_tokens": measured, "stats": {
                k: v for k, v in result.items() if k != "output"}})
            ctx.state.progress(unit, "summary", {"parts_done": index, "parts_total": len(parts)})
        writer.write(f"summaries/{unit}.md", summary + "\n")
        writer.write_json(f"summaries/{unit}.provenance.json",
                          {"revision": head["revision"], "identity": identity.payload(), "parts": len(parts)})
        result = writer.result(counts={"words": len(summary.split()), "parts": len(parts)})
        ctx.state.finish(unit, "summary", result)
        if old_summary is not None and old_summary != summary:
            ctx.state.stale_after(chapter.chapter, f"Chapter {chapter.chapter} published summary changed")
        return {"cached": False, "words": len(summary.split()), "calls_this_run": calls}
    except BaseException as exc:
        ctx.state.fail(unit, "summary", f"{type(exc).__name__}: {exc}")
        raise
