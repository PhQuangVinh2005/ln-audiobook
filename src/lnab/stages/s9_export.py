"""Approved reading exports and two-pass-normalized chapter MP3; no inference."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

from lnab.audio.normalize import normalize_mp3
from lnab.audio.stitch import stitch
from lnab.cache import CacheIdentity
from lnab.models import StageResult
from lnab.revisions import load_chapter, markdown, plain_text, require_approval
from lnab.storage import file_hash

STAGE_VERSION = 1


def export_chapter(ctx, number, *, explicit=False):
    revision = require_approval(ctx, number)
    chapter = load_chapter(ctx, number)
    unit = f"ch{number:03d}"
    job = ctx.state.job(unit, "tts")
    if not job or job["status"] != "DONE":
        raise ValueError("Complete current TTS before MP3 export")
    manifest_path = ctx.paths.path(f"tts/{unit}/manifest.json")
    manifest = json.loads(manifest_path.read_text())
    if manifest["revision"] != revision:
        raise ValueError("Audio manifest is from a different revision")
    ffmpeg = shutil.which("ffmpeg") or str(Path(sys.executable).parent / "ffmpeg")
    version = subprocess.check_output([ffmpeg, "-version"], text=True).splitlines()[0]
    identity = CacheIdentity(STAGE_VERSION, {"ffmpeg": version}, {}, ctx.settings.audio.model_dump(),
                             "", {}, {"revision": revision, "audio": file_hash(manifest_path)})
    ctx.state.identity(unit, "export", identity, explicit=explicit)
    cached = ctx.state.cached(unit, "export", identity.key, identity.key)
    if cached:
        return cached.model_dump()
    ctx.state.start(unit, "export", identity.key, identity.key)
    writer = ctx.writer("export", unit)
    try:
        ctx.cancel_check()
        scratch = ctx.paths.path(f"out/build/{unit}-{uuid.uuid4().hex}")
        wav, mp3 = scratch / "stitched.wav", scratch / "normalized.mp3"
        measurements = stitch(ctx.paths, manifest["audio"], wav)
        ctx.cancel_check()
        normalization = normalize_mp3(ffmpeg, wav, mp3, lufs=ctx.settings.audio.lufs,
                                      bitrate=ctx.settings.audio.bitrate, title=chapter.title_en)
        ctx.cancel_check()
        writer.write_file(f"out/{unit}.mp3", mp3)
        writer.write(f"out/{unit}.vi.md", markdown(chapter, "vi"))
        writer.write(f"out/{unit}.vi.txt", plain_text(chapter))
        writer.write_json(f"reports/export.{unit}.json",
                          measurements | {"normalization": normalization, "revision": revision,
                                          "mp3_bytes": mp3.stat().st_size})
        result = StageResult(outputs=writer.outputs, counts={"chapters": 1})
        ctx.state.finish(unit, "export", result)
        return {"cached": False, **measurements, "normalization": normalization,
                "mp3": str(ctx.paths.path(f"out/{unit}.mp3"))}
    except BaseException as exc:
        ctx.state.fail(unit, "export", f"{type(exc).__name__}: {exc}")
        raise
