"""Approved chapter synthesis via unified TTS adapters and content-addressed caches."""
from contextlib import ExitStack
import hashlib
import json
from time import perf_counter

from lnab import tracing
from lnab.audio.checks import inspect_audio
from lnab.cache import CacheIdentity, StaleWork
from lnab.models import StageResult
from lnab.revisions import require_approval
from lnab.services.audition_engines import SHORT_LINE, is_short_line
from lnab.services.tts_adapters import require_engine, tts_identity, tts_session
from lnab.services.voices import configured_voice
from lnab.storage import file_hash

STAGE_VERSION = 3


def require_voice(settings):
    voice = configured_voice(settings)
    if voice is None:
        raise ValueError("TTS requires an explicit preset voice in settings.tts.voice "
                          "(no default narrator or clone)")
    if voice["kind"] == "clone" and not settings.enable_clone:
        raise ValueError("Clone voices require explicit tts.enable_clone; use a preset voice")
    return voice


def chunk_identity(ctx, chunk, *, resolved=None, stage_version=STAGE_VERSION):
    settings = ctx.settings.tts
    if resolved is None:
        resolved = tts_identity(ctx.settings, ctx.root)
    model = {"engine": resolved.get("engine"), **resolved.get("model", {})}
    voice = resolved.get("voice", {})
    synthesis = resolved.get("synthesis", {})
    # Required semantic tuple: engine, model_id, voice_id, reference hash,
    # tts_text, speed, nfe, cfg, seed. Rhythm gaps are intentionally absent.
    model["model_id"] = model.get("model_id") or model.get("id")
    cache_settings = {
        "voice_id": voice.get("voice_id"),
        "ref_audio_sha256": voice.get("ref_audio_sha256"),
        "speed": synthesis.get("speed"),
        "nfe": synthesis.get("nfe"),
        "cfg": synthesis.get("cfg"),
        "seed": synthesis.get("seed", settings.seed),
        "sway": synthesis.get("sway"),
        "target_rms": synthesis.get("target_rms"),
        "name_mode": voice.get("name_mode"),
        "response_format": synthesis.get("response_format"),
    }
    text = _tts_text(chunk)
    if resolved.get("engine") == "f5" and is_short_line(text):
        cache_settings["short_line"] = SHORT_LINE  # Only these lines are timed by this rule.
    return CacheIdentity(
        stage_version,
        model,
        {},
        cache_settings,
        "",
        {"engine": resolved.get("engine"), "voice_id": cache_settings["voice_id"],
         "ref_audio_sha256": cache_settings["ref_audio_sha256"]},
        {"tts_text": text},
    )


def chapter_identity(ctx, manifest):
    resolved = tts_identity(ctx.settings, ctx.root)
    identities = {chunk["id"]: chunk_identity(ctx, chunk, resolved=resolved)
                  for chunk in manifest["chunks"]
                  if _speakable(chunk)}
    exemplar = next(iter(identities.values()), None)
    identity = CacheIdentity(
        STAGE_VERSION,
        exemplar.model if exemplar else {"engine": resolved.get("engine"), **resolved.get("model", {})},
        {},
        exemplar.settings if exemplar else resolved.get("synthesis", {}),
        "",
        exemplar.context if exemplar else resolved.get("voice", {}),
        {"revision": manifest["revision"], "chunks": {k: v.key for k, v in identities.items()}},
    )
    return identity, identities


def refresh_audio_identity(ctx, number):
    """Discover stale speech/audio with no service loads; export cannot bypass it."""
    from lnab.revisions import load_chapter
    from lnab.stages.s6_translate import policies
    from lnab.stages.s7_speech_prep import speech_identity
    unit = f"ch{number:03d}"
    head = ctx.state.head(number)
    if not head or not ctx.state.job(unit, "speech"):
        return
    try:
        chapter = load_chapter(ctx, number)
        _, glossary, _ = policies(ctx)
        ctx.state.identity(unit, "speech", speech_identity(ctx, chapter, head["revision"], glossary))
        path = ctx.paths.path(f"speech/{unit}.json")
        if path.is_file() and ctx.state.job(unit, "tts"):
            identity, _ = chapter_identity(ctx, json.loads(path.read_text()))
            ctx.state.identity(unit, "tts", identity)
    except StaleWork as exc:
        for stage in ("tts", "export"):
            if ctx.state.job(unit, stage):
                ctx.state.set_status(unit, stage, "STALE", str(exc))


def _tts_text(chunk):
    text = chunk.get("tts_text")
    return chunk.get("text", "") if text is None else text


def _speakable(chunk):
    """A line of punctuation only is a silence; a voice model would turn it into a noise."""
    return any(c.isalnum() for c in _tts_text(chunk))


def synthesize_chapter(ctx, number, *, explicit=False, adapter=None, get_adapter=None):
    require_voice(ctx.settings.tts)
    require_engine(ctx.settings.tts)
    revision = require_approval(ctx, number)
    unit = f"ch{number:03d}"
    manifest = json.loads(ctx.paths.path(f"speech/{unit}.json").read_text())
    if manifest["revision"] != revision:
        raise ValueError("Speech manifest belongs to another revision")
    if manifest.get("schema_version", 0) < 2:
        raise ValueError("Speech manifest needs the T3 display/tts schema; re-run speech prep explicitly")
    resolved = tts_identity(ctx.settings, ctx.root)
    identity, identities = chapter_identity(ctx, manifest)
    ctx.state.identity(unit, "tts", identity, explicit=explicit)
    cached = ctx.state.cached(unit, "tts", identity.key, identity.key)
    if cached:
        report = json.loads(ctx.paths.path(f"tts/{unit}/manifest.json").read_text())
        tracing.emit("cache_hit", stage="tts", chapter=number, unit=unit, count=len(identities))
        return cached.model_dump() | report | {"calls_this_run": 0, "cache_hits": len(identities),
            "cache_misses": 0, "retries_this_run": 0, "inference_seconds_this_run": 0.0,
            "rtf_inference_this_run": 0.0, "seconds_this_run": 0.0}
    ctx.state.require_explicit_repair(unit, "tts", explicit=explicit)
    ctx.state.start(unit, "tts", identity.key, identity.key)
    ctx.state.progress(unit, "tts", {"chunks_done": 0, "chunks_total": len(manifest["chunks"])})
    writer = ctx.writer("tts", unit)
    started = perf_counter()
    failure_path = ctx.paths.path(f"reports/tts.{unit}.failures.json")
    failures = [entry for entry in json.loads(failure_path.read_text())
                if entry.get("identity") == identity.key] if failure_path.is_file() else []
    attempted = {(entry["chunk"], entry["attempt"]) for entry in failures}
    calls, retries, cache_hits, cache_misses, audio = 0, 0, 0, 0, []
    current_inference = 0.0
    active = adapter if adapter is not None else getattr(ctx, "tts_adapter", None)
    try:
        with ExitStack() as sessions:
            for chunk in manifest["chunks"]:
                ctx.cancel_check()
                text = _tts_text(chunk)
                if not _speakable(chunk):
                    audio.append(chunk | {"path": None, "seconds": 0, "inference_seconds": 0,
                                          "cache_hit": True})
                    ctx.state.progress(unit, "tts", {"chunks_done": len(audio),
                                                     "chunks_total": len(manifest["chunks"])})
                    continue
                chunk_key = identities[chunk["id"]].key
                base = f"tts/cache/{chunk_key[:2]}/{chunk_key}"
                wav_path, stats_path = base + ".wav", base + ".json"
                wav_file, stats_file = ctx.paths.path(wav_path), ctx.paths.path(stats_path)
                if wav_file.is_file() and stats_file.is_file():
                    data = wav_file.read_bytes()
                    stats = json.loads(stats_file.read_text())
                    if stats.get("wav_sha256") and file_hash(wav_file) != stats["wav_sha256"]:
                        raise ValueError(f"Edited cached chunk: {wav_path}")
                    inspect_audio(data)
                    cache_hits += 1
                    audio.append(chunk | {"path": wav_path, "hash": file_hash(wav_file),
                                          "seconds": stats["duration_seconds"],
                                          "inference_seconds": stats.get("inference_seconds", 0),
                                          "seed": stats.get("seed"), "rms_dbfs": stats.get("rms_dbfs"),
                                          "cache_hit": True})
                else:
                    cache_misses += 1
                    error = "Synthesis retry budget exhausted on an earlier attempt"
                    for attempt in range(ctx.settings.tts.retries + 1):
                        if (chunk["id"], attempt) in attempted:
                            continue
                        if active is None:
                            active = get_adapter() if get_adapter else sessions.enter_context(tts_session(
                                ctx.settings, ctx.root, ctx.paths.path("tts/runtime")))
                        ctx.cancel_check()
                        seed = ctx.settings.tts.seed + attempt
                        event = {"stage": "tts", "chapter": number, "unit": chunk["id"], "attempt": attempt}
                        if attempt:
                            retries += 1
                            tracing.emit("retry", **event)
                        tracing.emit("call_start", **event)
                        call_started = perf_counter()
                        try:
                            calls += 1
                            result = active.synthesize(text, seed=seed)
                            data, stats = result.audio, dict(result.stats)
                            info = inspect_audio(data)
                            duration = info["duration_seconds"]
                            cps = len(text) / duration
                            if not ctx.settings.tts.min_chars_per_second <= cps <= ctx.settings.tts.max_chars_per_second:
                                raise ValueError(f"duration_band: {cps:.2f} chars/s")
                            stats.update({"duration_seconds": duration, "seed": seed,
                                          "seed_requested": ctx.settings.tts.seed,
                                          "attempt": attempt,
                                          "tts_text_hash": hashlib.sha256(text.encode()).hexdigest(),
                                          "wav_sha256": hashlib.sha256(data).hexdigest()})
                            break
                        except Exception as exc:  # bounded attempt, durable failure receipt
                            error = str(exc)
                            failures.append({"chunk": chunk["id"], "attempt": attempt, "seed": seed,
                                             "reason": error, "identity": identity.key,
                                             "ts_utc": tracing.utc_now()})
                            writer.write_json(f"reports/tts.{unit}.failures.json", failures)
                            tracing.emit("failure", **event, error_class=type(exc).__name__)
                        finally:
                            tracing.emit("call_end", **event, duration_s=perf_counter() - call_started)
                    else:
                        raise ValueError(f"{chunk['id']} failed TTS gates: {error}")
                    writer.write(wav_path, data)
                    writer.write_json(stats_path, stats)
                    current_inference += float(stats.get("inference_seconds", 0.0))
                    audio.append(chunk | {"path": wav_path, "hash": file_hash(wav_file),
                                          "seconds": stats["duration_seconds"],
                                          "inference_seconds": stats.get("inference_seconds", 0),
                                          "seed": stats["seed"], "rms_dbfs": stats.get("rms_dbfs"),
                                          "cache_hit": False})
                ctx.state.progress(unit, "tts", {"chunks_done": len(audio),
                                                 "chunks_total": len(manifest["chunks"])})
        duration = sum(a["seconds"] for a in audio)
        total_inference = sum(a.get("inference_seconds", 0) for a in audio)
        report = {"chapter": number, "revision": revision, "audio": audio,
                  "identity": identity.payload(),
                  "chunk_identities": {key: value.payload() for key, value in identities.items()},
                  "engine_identity": resolved,
                  "speech_seconds": duration, "inference_seconds": total_inference,
                  "inference_seconds_this_run": current_inference,
                  "rtf_inference": total_inference / max(.001, duration),
                  "rtf_inference_this_run": current_inference / max(.001, duration),
                  "calls_this_run": calls, "cache_hits": cache_hits, "cache_misses": cache_misses,
                   "retries_this_run": retries,
                  "gate_failures": failures, "seconds_this_run": perf_counter() - started}
        writer.write_json(f"tts/{unit}/manifest.json", report)
        outputs = {a["path"]: a["hash"] for a in audio if a["path"]}
        outputs[f"tts/{unit}/manifest.json"] = file_hash(ctx.paths.path(f"tts/{unit}/manifest.json"))
        result = StageResult(outputs=outputs,
                             counts={"chunks": len(audio), "gate_failures": len(failures),
                                     "cache_hits": cache_hits, "cache_misses": cache_misses},
                             seconds=perf_counter() - started)
        ctx.state.finish(unit, "tts", result)
        return report
    except BaseException as exc:
        ctx.state.fail(unit, "tts", f"{type(exc).__name__}: {exc}")
        raise
