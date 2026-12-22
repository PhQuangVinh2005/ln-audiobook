"""M4B/chapter TOC, synchronized SRT/VTT and ffmpeg export helpers."""
import html
import json
from pathlib import Path
import re
import subprocess
import textwrap

import numpy as np

from lnab.audio.normalize import loudnorm_measure, run_command


def format_srt_time(seconds):
    millis = max(0, round(float(seconds) * 1000))
    hours, rem = divmod(millis, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_vtt_time(seconds):
    return format_srt_time(seconds).replace(",", ".")


def format_clock(seconds):
    """Exact HH:MM:SS.mmm used in QC spot-listening receipts."""
    millis = max(0, round(float(seconds) * 1000))
    hours, rem = divmod(millis, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def wrap_subtitle(text, width=44):
    lines = []
    for paragraph in text.splitlines():
        wrapped = textwrap.wrap(paragraph, width=width, break_long_words=False,
                                break_on_hyphens=False)
        lines.extend(wrapped or [""])
    return "\n".join(lines)


def build_cues(audio_rows, assembly_chunks, *, offset_s=0.0):
    if len(audio_rows) != len(assembly_chunks):
        raise ValueError("Audio rows and assembled timestamps are misaligned")
    cues = []
    for row, receipt in zip(audio_rows, assembly_chunks, strict=True):
        display = (row.get("display_text") or "").strip()
        if not display:
            continue
        cues.append({
            "chunk_id": row.get("id"),
            "segment_ids": row.get("segment_ids") or ([row["segment_id"]] if row.get("segment_id") else []),
            "start_s": float(receipt["start_seconds"]) + offset_s,
            "end_s": float(receipt["end_seconds"]) + offset_s,
            "start_sample": receipt.get("start_sample"),
            "end_sample": receipt.get("end_sample"),
            "gap_ms": receipt.get("gap_ms", 0),
            "gap_kind": receipt.get("gap_kind", row.get("gap_kind")),
            "display_text": display,
            "wav_path": row.get("path"),
            "seconds": _speech_seconds(receipt),
            "tempo": row.get("tempo", 1.0),
        })
    return cues


def _speech_seconds(receipt):
    return max(0.0, float(receipt["end_seconds"]) - float(receipt["start_seconds"]))


def split_cues(cues, max_chars):
    """Shorter subtitles: break at punctuation, else between words. Times inside a chunk are proportional."""
    if not max_chars:
        return cues
    result = []
    for cue in cues:
        parts, current = [], ""
        for word in cue["display_text"].split():
            if current and len(current) + 1 + len(word) > max_chars:
                parts.append(current)
                current = word
            else:
                current = f"{current} {word}".strip()
            if len(current) >= max_chars * .5 and re.search(r"[,;:—–.!?…][”’\"')»*]*$", current):
                parts.append(current)
                current = ""
        if current:
            # Do not leave a one-word last line when it still fits the previous part.
            if parts and len(current) < 12 and len(parts[-1]) + 1 + len(current) <= max_chars:
                parts[-1] += " " + current
            else:
                parts.append(current)
        total, done = sum(map(len, parts)), 0
        span = cue["end_s"] - cue["start_s"]
        for part in parts:
            start = cue["start_s"] + span * done / total
            done += len(part)
            result.append({**cue, "display_text": part, "start_s": start,
                           "end_s": cue["start_s"] + span * done / total})
    return result


def build_srt(cues):
    blocks = []
    for index, cue in enumerate(cues, 1):
        blocks.append(f"{index}\n{format_srt_time(cue['start_s'])} --> "
                      f"{format_srt_time(cue['end_s'])}\n{wrap_subtitle(cue['display_text'])}\n")
    return "\n".join(blocks)


def _vtt_escape(text):
    return html.escape(text, quote=False).replace("-->", "->")


def build_vtt(cues):
    blocks = ["WEBVTT\n"]
    for cue in cues:
        blocks.append(f"{format_vtt_time(cue['start_s'])} --> "
                      f"{format_vtt_time(cue['end_s'])}\n{wrap_subtitle(_vtt_escape(cue['display_text']))}\n")
    return "\n".join(blocks) + "\n"


def ffmetadata_escape(value):
    text = str(value).replace("\\", "\\\\").replace("=", "\\=").replace(";", "\\;")
    text = text.replace("#", "\\#").replace("\n", "\\\n")
    return text


def build_ffmetadata(title, chapters, *, artist="LN-Audiobook"):
    lines = [";FFMETADATA1", f"title={ffmetadata_escape(title)}",
             f"artist={ffmetadata_escape(artist)}"]
    for chapter in chapters:
        start_ms = max(0, round(float(chapter["start_s"]) * 1000))
        end_ms = max(start_ms + 1, round(float(chapter["end_s"]) * 1000))
        lines += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={start_ms}", f"END={end_ms}",
                  f"title={ffmetadata_escape(chapter['title'])}"]
    return "\n".join(lines) + "\n"


def encode_m4b(ffmpeg, source_wav, target, *, rhythm, cues, chapters, title, scratch,
               cancel_check=lambda: None):
    """Encode loudnorm-normalized AAC-LC 128k M4B with chapters and mov_text."""
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    srt_path, metadata_path = scratch / "subtitles.srt", scratch / "ffmetadata.txt"
    srt_path.write_text(build_srt(cues), encoding="utf-8")
    metadata_path.write_text(build_ffmetadata(title, chapters), encoding="utf-8")
    # AAC can raise reconstructed peaks; leave headroom before encoding.
    encoder_peak = max(-9.0, rhythm.peak_limit_dbtp - .3)
    measured, filter_ = loudnorm_measure(
        ffmpeg, source_wav, lufs=rhythm.target_lufs,
        true_peak_db=encoder_peak, lra=rhythm.target_lra,
        cancel_check=cancel_check)
    # Loudnorm's dynamic resampler can add a short tail. Keep the decoded clock
    # anchored to the source assembly, independently of encoder packet padding.
    samples = round(chapters[-1]["end_s"] * 48000)
    filter_ += f",aresample=48000,apad,atrim=end_sample={samples},asetpts=N/SR/TB"
    cancel_check()
    cmd = [str(ffmpeg), "-hide_banner", "-nostdin", "-n", "-i", str(source_wav),
           "-i", str(metadata_path)]
    audio_options = ["-map", "0:a:0", "-map_metadata", "1", "-map_chapters", "1",
        "-af", filter_, "-ar", "48000", "-ac", "1", "-c:a", "aac", "-b:a", "128k",
        "-movie_timescale", "48000",
        "-movflags", "+faststart", "-metadata", f"title={title}", "-metadata", "artist=LN-Audiobook"]
    subtitle_options = ["-map", "2:s:0", "-c:s", "mov_text", "-metadata:s:s:0", "language=vie",
        "-metadata:s:s:0", "title=Vietnamese", "-disposition:s:0", "default",
    ]
    muxed = scratch / "with-subtitles.m4b"
    try:
        run = run_command(cmd + ["-i", str(srt_path)] + audio_options +
                          subtitle_options + [str(muxed)], cancel_check)
        muxed.replace(target)
        embedded = True
    except subprocess.CalledProcessError:
        cancel_check()
        run = run_command(cmd + audio_options + [str(target)], cancel_check)
        embedded = False
    values = re.findall(r'\{\s*"input_i".*?\}', run.stderr, re.S)
    return {"first_pass": measured, "second_pass": json.loads(values[-1]) if values else {},
            "requested_lufs": rhythm.target_lufs,
            "true_peak_limit_db": rhythm.peak_limit_dbtp, "target_lra": rhythm.target_lra,
            "encoder_true_peak_target_db": encoder_peak,
            "filter": filter_, "codec": "aac", "profile": "LC", "bitrate": "128k",
            "sample_rate": 48000, "channels": 1, "subtitle_codec": "mov_text" if embedded else None,
            "subtitle_language": "vie" if embedded else None, "chapters": len(chapters)}


def probe_media(ffprobe, path):
    data = json.loads(subprocess.check_output([
        str(ffprobe), "-v", "error", "-show_streams", "-show_chapters", "-show_format",
        "-of", "json", str(path)], text=True))
    audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    subtitle = next((s for s in data.get("streams", []) if s.get("codec_type") == "subtitle"), None)
    return {
        "audio": None if audio is None else {
            "codec": audio.get("codec_name"), "profile": audio.get("profile"),
            "sample_rate": audio.get("sample_rate"), "channels": audio.get("channels"),
            "bit_rate": audio.get("bit_rate"), "duration": audio.get("duration")},
        "subtitle": None if subtitle is None else {
            "codec": subtitle.get("codec_name"),
            "language": subtitle.get("tags", {}).get("language"),
            "title": subtitle.get("tags", {}).get("title"),
            "disposition": subtitle.get("disposition", {})},
        "chapters": [{"start_time": c.get("start_time"), "end_time": c.get("end_time"),
                      "title": c.get("tags", {}).get("title")} for c in data.get("chapters", [])],
        "format": {"format_name": data.get("format", {}).get("format_name"),
                   "duration": data.get("format", {}).get("duration"),
                   "size": data.get("format", {}).get("size"),
                   "tags": data.get("format", {}).get("tags", {})},
    }


def _audio_range(start, duration):
    return ["-ss", str(start)], (["-t", str(duration)] if duration is not None else [])


def decode_float(ffmpeg, path, *, rate=48000, start=0, duration=None):
    seek, limit = _audio_range(start, duration)
    raw = subprocess.check_output([
        str(ffmpeg), "-v", "error", "-nostdin", *seek, "-i", str(path), *limit,
        "-map", "0:a:0", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"])
    return np.frombuffer(raw, dtype="<f4").astype(np.float64)


def post_codec_loudness(ffmpeg, path, *, start=0, duration=None, cancel_check=lambda: None):
    seek, limit = _audio_range(start, duration)
    run = run_command([
        str(ffmpeg), "-hide_banner", "-nostdin", *seek, "-i", str(path), *limit, "-map", "0:a:0",
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
        "-f", "null", "-"], cancel_check)
    matches = re.findall(r'\{\s*"input_i".*?\}', run.stderr, re.S)
    if not matches:
        return {}
    values = json.loads(matches[-1])
    return {"lufs": float(values["input_i"]), "true_peak_db": float(values["input_tp"]),
            "lra": float(values["input_lra"])}
