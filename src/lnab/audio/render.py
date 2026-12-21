"""Shared audition rendering boundary with typed per-call rhythm overrides."""
import json
from pathlib import Path
import subprocess

from lnab.audio.normalize import normalize_mp3
from lnab.audio.rhythm import assemble, decode_wav, metrics
from lnab.config import RhythmSettings


def probe_audio(ffprobe, path):
    data = json.loads(subprocess.check_output([
        str(ffprobe), "-v", "error", "-show_entries",
        "stream=codec_name,sample_rate,channels,bit_rate:format=duration", "-of", "json", str(path)]))
    stream = next(s for s in data["streams"] if "sample_rate" in s)
    return {"codec": stream["codec_name"], "sample_rate": int(stream["sample_rate"]),
            "channels": stream["channels"], "duration_s": float(data["format"]["duration"]),
            "bit_rate": stream.get("bit_rate")}


def decode_audio(ffmpeg, source, target):
    """Decode at the native sample rate: no rate relabelling/pitch/tempo changes."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(ffmpeg), "-v", "error", "-nostdin", "-n", "-i", str(source),
                    "-ac", "1", "-c:a", "pcm_f32le", str(target)], check=True, capture_output=True)
    return decode_wav(target)


def render_chunks(rows, target, scratch, *, ffmpeg, text="", rhythm=None, overrides=None):
    config = (rhythm or RhythmSettings()).overridden(overrides)
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    source = scratch / "assembled.wav"
    assembly = assemble(rows, source, config.dsp())
    normalization = normalize_mp3(ffmpeg, source, target, lufs=config.target_lufs,
        true_peak_db=config.peak_limit_dbtp, lra=config.target_lra, title=Path(target).stem)
    decoded = scratch / "final-decoded.wav"
    rate, audio = decode_audio(ffmpeg, target, decoded)
    return {"rhythm": config.model_dump(), "assembly": assembly, "normalization": normalization,
            "metrics": metrics(audio, rate, config.dsp(), text)}
