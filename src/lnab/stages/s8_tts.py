"""Approved chapter synthesis; immutable per-speech-segment caches and bounded gates."""
import json
from time import perf_counter

import httpx

from lnab.audio.checks import check_wav
from lnab.cache import CacheIdentity
from lnab.config import resolve
from lnab.models import StageResult
from lnab.revisions import require_approval
from lnab.services.tts_client import synthesize
from lnab.services.voices import cache_context, configured_voice
from lnab.storage import file_hash

STAGE_VERSION = 2


def require_voice(settings):
    voice = configured_voice(settings)
    if voice is None:
        raise ValueError("TTS requires an explicit preset voice in settings.tts.voice "
                          "(no default narrator or clone)")
    if voice["kind"] == "clone" and not settings.enable_clone:
        raise ValueError("Clone voices require explicit tts.enable_clone; use a preset voice")
    return voice


def chunk_identity(ctx, chunk):
    settings = ctx.settings.tts
    return CacheIdentity(
        STAGE_VERSION, {"id": "vieneu-v3-turbo", "revision": settings.revision,
                        "codec_revision": settings.codec_revision, "backend": settings.backend,
                        "sdk_version": getattr(settings, "sdk_version", "")},
        {}, {"seed": settings.seed, "temperature": settings.temperature, "retries": settings.retries,
             "denoise": True, "apply_watermark": False,
             "min_cps": settings.min_chars_per_second, "max_cps": settings.max_chars_per_second},
        "", cache_context(settings, ctx.root, file_hash=file_hash, resolve=resolve),
        {"tts_text": chunk["text"]})


def chapter_identity(ctx, manifest):
    identities = {chunk["id"]: chunk_identity(ctx, chunk) for chunk in manifest["chunks"] if chunk["text"]}
    exemplar = next(iter(identities.values()), None)
    identity = CacheIdentity(
        STAGE_VERSION, exemplar.model if exemplar else {}, {}, exemplar.settings if exemplar else {},
        "", exemplar.context if exemplar else {},
        {"revision": manifest["revision"], "chunks": {k: v.key for k, v in identities.items()}})
    return identity, identities


def refresh_audio_identity(ctx, number):
    """Discover stale speech/audio with no service loads; export cannot bypass it."""
    from lnab.cache import StaleWork
    from lnab.revisions import load_chapter
    from lnab.stages.s6_translate import policies
    from lnab.stages.s7_speech_prep import speech_identity
    unit = f"ch{number:03d}"
    head = ctx.state.head(number)
    if not head or not ctx.state.job(unit, "speech"):
        return
    chapter = load_chapter(ctx, number)
    _, glossary, _ = policies(ctx)
    try:
        ctx.state.identity(unit, "speech", speech_identity(ctx, chapter, head["revision"], glossary))
        path = ctx.paths.path(f"speech/{unit}.json")
        if path.is_file() and ctx.state.job(unit, "tts"):
            identity, _ = chapter_identity(ctx, json.loads(path.read_text()))
            ctx.state.identity(unit, "tts", identity)
    except StaleWork as exc:
        for stage in ("tts", "export"):
            if ctx.state.job(unit, stage):
                ctx.state.set_status(unit, stage, "STALE", str(exc))


def synthesize_chapter(ctx, number, *, explicit=False):
    voice = require_voice(ctx.settings.tts)
    revision = require_approval(ctx, number)
    unit = f"ch{number:03d}"
    manifest = json.loads(ctx.paths.path(f"speech/{unit}.json").read_text())
    if manifest["revision"] != revision:
        raise ValueError("Speech manifest belongs to another revision")
    identity, identities = chapter_identity(ctx, manifest)
    ctx.state.identity(unit, "tts", identity, explicit=explicit)
    cached = ctx.state.cached(unit, "tts", identity.key, identity.key)
    if cached:
        return cached.model_dump() | {"calls_this_run": 0}
    ctx.state.require_explicit_repair(unit, "tts", explicit=explicit)
    ctx.state.start(unit, "tts", identity.key, identity.key)
    ctx.state.progress(unit, "tts", {"chunks_done": 0, "chunks_total": len(manifest["chunks"])})
    writer = ctx.writer("tts", unit)
    started = perf_counter()
    failure_path = ctx.paths.path(f"reports/tts.{unit}.failures.json")
    failures = [entry for entry in json.loads(failure_path.read_text())
                if entry.get("identity") == identity.key] if failure_path.is_file() else []
    calls, audio = 0, []
    try:
        for chunk in manifest["chunks"]:
            ctx.cancel_check()
            if not chunk["text"]:
                audio.append(chunk | {"path": None, "seconds": 0, "inference_seconds": 0})
                ctx.state.progress(unit, "tts", {"chunks_done": len(audio), "chunks_total": len(manifest["chunks"])})
                continue
            chunk_key = identities[chunk["id"]].key
            base = f"tts/{unit}/{chunk['id']}/{chunk_key}"
            wav_path, stats_path = base + ".wav", base + ".json"
            if ctx.paths.path(wav_path).is_file() and ctx.paths.path(stats_path).is_file():
                data = ctx.paths.path(wav_path).read_bytes()
                stats = json.loads(ctx.paths.path(stats_path).read_text())
                check_wav(data, min_seconds=.2, max_seconds=90)
            else:
                error = ""
                for attempt in range(ctx.settings.tts.retries + 1):
                    ctx.cancel_check()
                    try:
                        calls += 1
                        url = ctx.services.ensure("tts")
                        ctx.cancel_check()
                        data, stats = synthesize(url, chunk["text"],
                                                 seed=ctx.settings.tts.seed + attempt,
                                                 temperature=ctx.settings.tts.temperature,
                                                 voice=voice)
                        cps = len(chunk["text"]) / stats["duration_seconds"]
                        if not ctx.settings.tts.min_chars_per_second <= cps <= ctx.settings.tts.max_chars_per_second:
                            raise ValueError(f"duration_band: {cps:.2f} chars/s")
                        break
                    except (ValueError, httpx.HTTPError) as exc:
                        error = str(exc)
                        failures.append({"chunk": chunk["id"], "attempt": attempt,
                                         "reason": error, "identity": identity.key})
                        writer.write_json(f"reports/tts.{unit}.failures.json", failures)
                else:
                    raise ValueError(f"{chunk['id']} failed TTS gates: {error}")
                writer.write(wav_path, data)
                writer.write_json(stats_path, stats)
            audio.append(chunk | {"path": wav_path, "hash": file_hash(ctx.paths.path(wav_path)),
                                  "seconds": stats["duration_seconds"],
                                  "inference_seconds": stats["inference_seconds"]})
            ctx.state.progress(unit, "tts", {"chunks_done": len(audio), "chunks_total": len(manifest["chunks"])})
        duration = sum(a["seconds"] for a in audio)
        inference = sum(a["inference_seconds"] for a in audio)
        report = {"chapter": number, "revision": revision, "audio": audio,
                  "identity": identity.payload(),
                  "chunk_identities": {key: value.payload() for key, value in identities.items()},
                  "speech_seconds": duration, "inference_seconds": inference,
                  "rtf_inference": inference / max(.001, duration),
                  "calls_this_run": calls, "gate_failures": failures,
                  "seconds_this_run": perf_counter() - started}
        writer.write_json(f"tts/{unit}/manifest.json", report)
        outputs = {a["path"]: a["hash"] for a in audio if a["path"]}
        outputs[f"tts/{unit}/manifest.json"] = file_hash(ctx.paths.path(f"tts/{unit}/manifest.json"))
        result = StageResult(outputs=outputs, counts={"chunks": len(audio), "gate_failures": len(failures)},
                             seconds=perf_counter() - started)
        ctx.state.finish(unit, "tts", result)
        return report
    except BaseException as exc:
        ctx.state.fail(unit, "tts", f"{type(exc).__name__}: {exc}")
        raise
