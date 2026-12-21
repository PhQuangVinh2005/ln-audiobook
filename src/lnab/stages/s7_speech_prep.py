"""Approved chapter → speech chunks and pauses, without modifying reading text."""
from lnab.cache import CacheIdentity
from lnab.models import StageResult
from lnab.revisions import load_chapter, require_approval
from lnab.speech import speech_chunks
from lnab.stages.s6_translate import policies
from lnab.storage import data_hash

STAGE_VERSION = 3


def speech_pronunciation(ctx):
    """Original-Romaji Variant A keeps names untouched; B uses validated layer."""
    if ctx.settings.tts.default_name_mode == "B":
        from lnab.speech_pron import for_context
        return for_context(ctx)
    return None


def speech_identity(ctx, chapter, revision, glossary, pronunciation=None):
    if pronunciation is None:
        pronunciation = speech_pronunciation(ctx)
    rhythm = ctx.settings.tts.rhythm
    pronunciation_identity = pronunciation.identity if pronunciation is not None else {"mode": "original_romaji_A"}
    return CacheIdentity(STAGE_VERSION, {}, {}, {
        "min_chunk_chars": rhythm.min_chunk_chars,
        "max_chunk_chars": rhythm.max_chunk_chars,
        "engine": ctx.settings.tts.engine or "f5",
        "name_mode": ctx.settings.tts.default_name_mode,
        "chunk_schema": 2},
        data_hash(glossary), pronunciation_identity,
        {"revision": revision, "text": [s.text_vi for s in chapter.segments]})


def prepare_chapter(ctx, number, *, explicit=False):
    chapter = load_chapter(ctx, number)
    revision = require_approval(ctx, number)
    unit = f"ch{number:03d}"
    _, glossary, _ = policies(ctx)
    pronunciation = speech_pronunciation(ctx)
    identity = speech_identity(ctx, chapter, revision, glossary, pronunciation)
    ctx.state.identity(unit, "speech", identity, explicit=explicit)
    cached = ctx.state.cached(unit, "speech", identity.key, identity.key)
    if cached:
        return cached
    ctx.state.start(unit, "speech", identity.key, identity.key)
    writer = ctx.writer("speech", unit)
    try:
        manifest = speech_chunks(chapter, ctx.settings, glossary, pronunciation=pronunciation)
        manifest["revision"] = revision
        writer.write_json(f"speech/{unit}.json", manifest)
        result = StageResult(outputs=writer.outputs, counts={"chunks": len(manifest["chunks"])},
                             warnings=manifest["warnings"])
        ctx.state.finish(unit, "speech", result)
        return result
    except BaseException as exc:
        ctx.state.fail(unit, "speech", f"{type(exc).__name__}: {exc}")
        raise
