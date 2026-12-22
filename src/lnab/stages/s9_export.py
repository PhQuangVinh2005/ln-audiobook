"""Approved audiobook export: four-tier assembly, M4B/chapters, subtitles, ASR QC."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

from lnab import tracing
from lnab.audio import tempo
from lnab.audio.export import (build_cues, build_srt, build_vtt, decode_float, encode_m4b, post_codec_loudness,
                               probe_media, split_cues)
from lnab.audio.normalize import normalize_mp3
from lnab.audio.qc import qc_best_effort
from lnab.audio.rhythm import assemble, metrics
from lnab.cache import CacheIdentity
from lnab.models import StageResult
from lnab.revisions import load_chapter, markdown, plain_text, require_approval
from lnab.storage import file_hash

STAGE_VERSION = 4


def _manifest(ctx, number, revision):
    unit = f"ch{number:03d}"
    job = ctx.state.job(unit, "tts")
    if not job or job["status"] != "DONE":
        raise ValueError("Complete current TTS before M4B export")
    manifest_path = ctx.paths.path(f"tts/{unit}/manifest.json")
    ctx.state.verify_file(f"tts/{unit}/manifest.json")
    manifest = json.loads(manifest_path.read_text())
    if manifest["revision"] != revision:
        raise ValueError("Audio manifest is from a different revision")
    return unit, manifest, manifest_path


def _render_settings(ctx, manifests):
    """Identity of the render; options at their default stay out, so older exports remain valid."""
    rhythm = ctx.settings.tts.rhythm.model_dump()
    if rhythm["tempo"] == 1:
        rhythm.pop("tempo")
    result = {"rhythm": rhythm, "bitrate": ctx.settings.audio.bitrate}
    if ctx.settings.audio.subtitle_max_chars:
        result["subtitle_max_chars"] = ctx.settings.audio.subtitle_max_chars
    sentences = {str(n): found for n, manifest in manifests.items()
                 if (found := tempo.effective_overrides(ctx.paths, n, manifest["audio"]))}
    if sentences:
        result["sentence_tempo"] = sentences
    return result


def _apply_tempo(ctx, number, manifest, rows, ffmpeg, scratch):
    return tempo.apply(rows, ffmpeg=ffmpeg, scratch=scratch / f"ch{number:03d}",
                       book=ctx.settings.tts.rhythm.tempo, cancel_check=ctx.cancel_check,
                       overrides=tempo.effective_overrides(ctx.paths, number, manifest["audio"]))


def _export_identity(ctx, number, revision, manifest, manifest_path, ffmpeg):
    try:
        version = subprocess.check_output([ffmpeg, "-version"], text=True).splitlines()[0]
    except (OSError, IndexError):
        version = "unknown"
    return CacheIdentity(
        STAGE_VERSION, {"ffmpeg": version, "format": "m4b+subs+qc"},
        {}, _render_settings(ctx, {number: manifest}),
        "", {}, {"revision": revision, "audio": file_hash(manifest_path)})


def _assemble_rows(ctx, manifest):
    rows = []
    for item in manifest["audio"]:
        if not item.get("path"):
            continue
        path = ctx.paths.path(item["path"])
        if not path.is_file() or file_hash(path) != item["hash"]:
            raise ValueError("Cached audio missing or edited; complete current TTS before export")
        rows.append(dict(item, path=str(path)))
    if not rows:
        raise ValueError("Audio manifest contains no rendered chunks")
    return rows


def _paths(ctx, unit, *, mp3=False):
    extensions = ("m4b", "srt", "vtt", "mp3") if mp3 else ("m4b", "srt", "vtt")
    return {extension: str(ctx.paths.path(f"out/{unit}.{extension}")) for extension in extensions}


def _verify_container(probe, chapters, normalization):
    audio = probe.get("audio") or {}
    if (audio.get("codec"), audio.get("profile"), audio.get("sample_rate"), audio.get("channels")) != (
            "aac", "LC", "48000", 1):
        raise ValueError("M4B audio is not 48 kHz mono AAC-LC")
    subtitle = probe.get("subtitle") or {}
    if normalization["subtitle_codec"] and (subtitle.get("codec"), subtitle.get("language")) != (
            "mov_text", "vie"):
        raise ValueError("M4B embedded Vietnamese mov_text could not be verified")
    actual = probe.get("chapters", [])
    if len(actual) != len(chapters):
        raise ValueError("M4B chapter table of contents could not be verified")
    for index, (found, expected) in enumerate(zip(actual, chapters, strict=True)):
        # Some MP4 demuxers derive the last chapter end from the AAC stream length.
        end_tolerance = .001 + (1024 / 48000 if index == len(chapters) - 1 else 0)
        if (found["title"] != expected["title"]
                or abs(float(found["start_time"]) - expected["start_s"]) > .001
                or abs(float(found["end_time"]) - expected["end_s"]) > end_tolerance):
            raise ValueError("M4B chapter table of contents could not be verified")


def _measure(ctx, ffmpeg, target, dsp, cues, *, duration, start=0):
    reading = {"duration_s": duration}
    loudness = {}
    try:
        audio = decode_float(ffmpeg, target, start=start, duration=duration)
        reading.update(metrics(audio, 48000, dsp, " ".join(c["display_text"] for c in cues)))
        for pause in reading["pauses"]:
            pause["start"] += start
            pause["end"] += start
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        reading["error_class"] = type(exc).__name__
        tracing.emit("measurement_unavailable", stage="export", error_class=type(exc).__name__)
    try:
        loudness = post_codec_loudness(ffmpeg, target, start=start, duration=duration,
                                      cancel_check=ctx.cancel_check)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        loudness["error_class"] = type(exc).__name__
        tracing.emit("measurement_unavailable", stage="export", error_class=type(exc).__name__)
    return reading, loudness


def export_chapter(ctx, number, *, explicit=False, qc_runner=None):
    revision = require_approval(ctx, number)
    chapter = load_chapter(ctx, number)
    unit, manifest, manifest_path = _manifest(ctx, number, revision)
    ffmpeg = shutil.which("ffmpeg") or str(Path(sys.executable).parent / "ffmpeg")
    ffprobe = shutil.which("ffprobe") or str(Path(ffmpeg).parent / "ffprobe")
    identity = _export_identity(ctx, number, revision, manifest, manifest_path, ffmpeg)
    ctx.state.identity(unit, "export", identity, explicit=explicit)
    cached = ctx.state.cached(unit, "export", identity.key, identity.key)
    if cached:
        report = json.loads(ctx.paths.path(f"reports/export.{unit}.json").read_text())
        return cached.model_dump() | report | _paths(ctx, unit, mp3=True)
    ctx.state.start(unit, "export", identity.key, identity.key)
    ctx.state.progress(unit, "export", {"steps_done": 0, "steps_total": 5})
    writer = ctx.writer("export", unit)
    rhythm = ctx.settings.tts.rhythm
    dsp = rhythm.dsp()
    try:
        ctx.cancel_check()
        rows = _assemble_rows(ctx, manifest)
        native_seconds = sum(float(r.get("seconds", 0)) + r.get("gap_ms", 0) / 1000 for r in rows)
        if shutil.disk_usage(ctx.paths.root).free < native_seconds * 256000 + 32 * 1024**2:
            raise RuntimeError("Insufficient space for stitched/export audio; nothing deleted")
        scratch = ctx.paths.path(f"out/build/{unit}-{uuid.uuid4().hex}")
        scratch.mkdir(parents=True, exist_ok=True)
        _apply_tempo(ctx, number, manifest, rows, ffmpeg, scratch)
        native_wav = scratch / "assembled.wav"
        assembly = assemble(rows, native_wav, dsp, cancel_check=ctx.cancel_check)
        ctx.state.progress(unit, "export", {"steps_done": 1, "steps_total": 5})
        ctx.cancel_check()
        cues = build_cues(rows, assembly["chunks"])
        chapters = [{"start_s": 0.0, "end_s": assembly["duration_s"],
                     "title": chapter.title_en}]
        subtitles = split_cues(cues, ctx.settings.audio.subtitle_max_chars)
        srt, vtt = build_srt(subtitles), build_vtt(subtitles)
        temp_m4b = scratch / f"{unit}.m4b"
        m4b_normalization = encode_m4b(
            ffmpeg, native_wav, temp_m4b, rhythm=rhythm, cues=subtitles, chapters=chapters,
            title=ctx.title, scratch=scratch / "m4b", cancel_check=ctx.cancel_check)
        probe = probe_media(ffprobe, temp_m4b)
        _verify_container(probe, chapters, m4b_normalization)
        writer.write_file(f"out/{unit}.m4b", temp_m4b)
        writer.write(f"out/{unit}.srt", srt)
        writer.write(f"out/{unit}.vtt", vtt)
        ctx.state.progress(unit, "export", {"steps_done": 2, "steps_total": 5})
        ctx.cancel_check()
        temp_mp3 = scratch / f"{unit}.mp3"
        mp3_normalization = normalize_mp3(
            ffmpeg, native_wav, temp_mp3, lufs=rhythm.target_lufs,
            bitrate=ctx.settings.audio.bitrate, title=chapter.title_en,
            cancel_check=ctx.cancel_check, true_peak_db=rhythm.peak_limit_dbtp,
            lra=rhythm.target_lra)
        writer.write_file(f"out/{unit}.mp3", temp_mp3)
        writer.write(f"out/{unit}.vi.md", markdown(chapter, "vi"))
        writer.write(f"out/{unit}.vi.txt", plain_text(chapter))
        ctx.state.progress(unit, "export", {"steps_done": 3, "steps_total": 5})
        ctx.cancel_check()
        target_m4b = ctx.paths.path(f"out/{unit}.m4b")
        final_metrics, loudness = _measure(ctx, ffmpeg, target_m4b, dsp, cues, duration=assembly["duration_s"])
        audio_by_id = {item["id"]: item for item in rows}
        qc_chunks = []
        for cue in cues:
            source = audio_by_id.get(cue["chunk_id"], {})
            qc_chunks.append({
                "id": cue["chunk_id"], "segment_ids": cue["segment_ids"],
                "display_text": cue["display_text"],
                "tts_text": source.get("tts_text", ""),
                "start_s": cue["start_s"], "end_s": cue["end_s"],
                "seconds": cue["seconds"], "gap_ms": cue["gap_ms"],
                "gap_kind": cue["gap_kind"],
                "wav_path": str(ctx.paths.path(source["path"])) if source.get("path") else None,
                "rms_dbfs": source.get("rms_dbfs"),
            })
        qc_input = {
            "book_id": ctx.paths.root.name, "chapter": number, "unit": unit,
            "output_m4b": str(target_m4b), "duration_s": final_metrics["duration_s"],
            "metrics": final_metrics, "loudness": loudness,
            "rtf": manifest.get("rtf_inference"),
            "inference_seconds": manifest.get("inference_seconds"),
            "chunks": [c for c in qc_chunks if c["wav_path"]],
        }
        qc_summary = qc_best_effort(ctx, unit, qc_input, writer=ctx.writer("qc", f"qc-{unit}"),
                                    worker_runner=qc_runner)
        ctx.state.progress(unit, "export", {"steps_done": 4, "steps_total": 5})
        report = {
            "chapter": number, "revision": revision, "revision_hash": revision,
            "assembly": assembly, "timestamps": cues,
            "subtitle_max_chars": ctx.settings.audio.subtitle_max_chars,
            "normalization": mp3_normalization, "m4b_normalization": m4b_normalization,
            "probe": probe, "metrics": final_metrics, "post_codec_loudness": loudness,
            "rtf": manifest.get("rtf_inference"), "inference_seconds": manifest.get("inference_seconds"),
            "speech_seconds": manifest.get("speech_seconds"),
            "mp3_bytes": ctx.paths.path(f"out/{unit}.mp3").stat().st_size,
            "m4b_bytes": target_m4b.stat().st_size,
            "srt_sha256": file_hash(ctx.paths.path(f"out/{unit}.srt")),
            "vtt_sha256": file_hash(ctx.paths.path(f"out/{unit}.vtt")),
            "qc": qc_summary,
        }
        writer.write_json(f"reports/export.{unit}.json", report)
        result = StageResult(outputs=writer.outputs,
                             counts={"chapters": 1, "chunks": len(rows)})
        ctx.state.progress(unit, "export", {"steps_done": 5, "steps_total": 5})
        ctx.state.finish(unit, "export", result)
        return {"cached": False, **report, **_paths(ctx, unit, mp3=True)}
    except BaseException as exc:
        ctx.state.fail(unit, "export", f"{type(exc).__name__}: {exc}")
        raise


def export_book(ctx, numbers, *, explicit=False, qc_runner=None):
    """Export multiple explicitly approved chapters into one playable M4B with TOC/subtitles."""
    numbers = sorted(set(numbers))
    if not numbers:
        raise ValueError("Choose at least one approved chapter")
    revisions = {number: require_approval(ctx, number) for number in numbers}
    chapters_meta, manifests = [], []
    for number in numbers:
        revision = revisions[number]
        chapter = load_chapter(ctx, number)
        unit, manifest, manifest_path = _manifest(ctx, number, revision)
        chapters_meta.append((number, chapter, revision, manifest_path))
        manifests.append(manifest)
    ffmpeg = shutil.which("ffmpeg") or str(Path(sys.executable).parent / "ffmpeg")
    ffprobe = shutil.which("ffprobe") or str(Path(ffmpeg).parent / "ffprobe")
    manifest_hashes = {str(f"ch{n:03d}"): file_hash(path)
                       for (n, _, _, path) in chapters_meta}
    identity = CacheIdentity(
        STAGE_VERSION, {"ffmpeg": subprocess.check_output([ffmpeg, "-version"], text=True).splitlines()[0],
            "format": "book-m4b+subs"},
        {}, _render_settings(ctx, dict(zip(numbers, manifests, strict=True))) | {
            "chapters": [n for n, *_ in chapters_meta]},
        "", {}, {"manifests": manifest_hashes})
    unit = "book"
    ctx.state.identity(unit, "export", identity, explicit=explicit)
    cached = ctx.state.cached(unit, "export", identity.key, identity.key)
    if cached:
        report = json.loads(ctx.paths.path("reports/export.book.json").read_text())
        return cached.model_dump() | report | _paths(ctx, unit)
    ctx.state.start(unit, "export", identity.key, identity.key)
    ctx.state.progress(unit, "export", {"steps_done": 0, "steps_total": 5})
    writer = ctx.writer("export", unit)
    rhythm = ctx.settings.tts.rhythm
    dsp = rhythm.dsp()
    try:
        scratch = ctx.paths.path(f"out/build/book-{uuid.uuid4().hex}")
        scratch.mkdir(parents=True, exist_ok=True)
        native_wav = scratch / "book.wav"
        all_rows, chapter_rows, qc_chunks = [], {}, []
        for number, chapter, revision, manifest_path in chapters_meta:
            manifest = manifests[numbers.index(number)]
            rows = _apply_tempo(ctx, number, manifest, _assemble_rows(ctx, manifest), ffmpeg, scratch)
            for index, row in enumerate(rows):
                if index == len(rows) - 1 and number != numbers[-1]:
                    row["gap_kind"] = "scene_break"
                row["_chapter"] = number
                all_rows.append(row)
            chapter_rows[number] = rows
        native_seconds = sum(float(row["seconds"]) + dsp.scene_gap_ms / 1000 for row in all_rows)
        if shutil.disk_usage(ctx.paths.root).free < native_seconds * 256000 + 32 * 1024**2:
            raise RuntimeError("Insufficient space for stitched/export audio")
        assembly = assemble(all_rows, native_wav, dsp, cancel_check=ctx.cancel_check)
        receipts = assembly["chunks"]
        offset = 0
        cues = []
        chapters = []
        for number, chapter, revision, manifest_path in chapters_meta:
            rows = chapter_rows[number]
            local_receipts = receipts[offset:offset + len(rows)]
            offset += len(rows)
            chapter_cues = build_cues(rows, local_receipts)
            cue_by_id = {cue["chunk_id"]: cue for cue in chapter_cues}
            for cue in chapter_cues:
                cue["chapter"] = number
            cues.extend(chapter_cues)
            start_s = local_receipts[0]["start_seconds"] if local_receipts else 0.0
            end_sample = local_receipts[-1]["end_sample"] + local_receipts[-1]["gap_samples"]
            chapters.append({"start_s": start_s, "end_s": end_sample / assembly["sample_rate"],
                             "start_sample": local_receipts[0]["start_sample"], "end_sample": end_sample,
                             "title": chapter.title_en})
            for r, x in zip(rows, local_receipts):
                cue = cue_by_id.get(r["id"])
                if not cue:
                    continue
                qc_chunks.append({"id": f"ch{number:03d}-{r['id']}", "chapter": number,
                    "segment_ids": cue["segment_ids"], "display_text": cue["display_text"],
                    "tts_text": r.get("tts_text", ""), "start_s": x["start_seconds"],
                    "end_s": x["end_seconds"], "seconds": cue["seconds"],
                    "gap_ms": x["gap_ms"], "gap_kind": x["gap_kind"],
                    "wav_path": str(ctx.paths.path(r["path"])), "rms_dbfs": r.get("rms_dbfs")})
        subtitles = split_cues(cues, ctx.settings.audio.subtitle_max_chars)
        srt, vtt = build_srt(subtitles), build_vtt(subtitles)
        temp_m4b = scratch / "book.m4b"
        m4b_normalization = encode_m4b(
            ffmpeg, native_wav, temp_m4b, rhythm=rhythm, cues=subtitles, chapters=chapters,
            title=ctx.title, scratch=scratch / "m4b", cancel_check=ctx.cancel_check)
        probe = probe_media(ffprobe, temp_m4b)
        _verify_container(probe, chapters, m4b_normalization)
        writer.write_file("out/book.m4b", temp_m4b)
        writer.write("out/book.srt", srt)
        writer.write("out/book.vtt", vtt)
        target_m4b = ctx.paths.path("out/book.m4b")
        try:
            loudness = post_codec_loudness(ffmpeg, target_m4b, cancel_check=ctx.cancel_check)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            loudness = {"error_class": type(exc).__name__}
        qc, chapter_metrics = {}, {}
        for number, bounds, manifest in zip(numbers, chapters, manifests, strict=True):
            chapter_qc_chunks = [c for c in qc_chunks if c["chapter"] == number]
            duration = bounds["end_s"] - bounds["start_s"]
            reading, chapter_loudness = _measure(ctx, ffmpeg, target_m4b, dsp, chapter_qc_chunks,
                                                 duration=duration, start=bounds["start_s"])
            chapter_metrics[number] = {"metrics": reading, "loudness": chapter_loudness}
            qc_input = {"book_id": ctx.paths.root.name, "chapter": number, "unit": f"book-ch{number:03d}",
                        "output_m4b": str(target_m4b), "duration_s": duration,
                        "metrics": reading, "loudness": chapter_loudness,
                        "rtf": manifest.get("rtf_inference"),
                        "inference_seconds": manifest.get("inference_seconds"),
                        "chunks": chapter_qc_chunks}
            qc[number] = qc_best_effort(ctx, f"book-ch{number:03d}", qc_input,
                                         writer=ctx.writer("qc", "qc-book"), worker_runner=qc_runner)
        report = {"chapters": [n for n, *_ in chapters_meta], "assembly": assembly,
                  "timestamps": cues, "normalization": m4b_normalization,
                   "probe": probe, "chapter_bounds": chapters, "chapter_metrics": chapter_metrics,
                   "post_codec_loudness": loudness,
                  "m4b_bytes": target_m4b.stat().st_size, "qc": qc,
                  "srt_sha256": file_hash(ctx.paths.path("out/book.srt")),
                  "vtt_sha256": file_hash(ctx.paths.path("out/book.vtt"))}
        writer.write_json("reports/export.book.json", report)
        result = StageResult(outputs=writer.outputs,
                             counts={"chapters": len(chapters), "chunks": len(all_rows)})
        ctx.state.finish(unit, "export", result)
        return {"cached": False, **report, **_paths(ctx, unit)}
    except BaseException as exc:
        ctx.state.fail(unit, "export", f"{type(exc).__name__}: {exc}")
        raise
