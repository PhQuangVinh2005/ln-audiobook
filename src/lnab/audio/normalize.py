"""Measured two-pass ffmpeg loudnorm and chapter MP3 encoding."""
import json
import re
import subprocess


def normalize_mp3(ffmpeg, source, target, *, lufs=-16, bitrate="128k", title="Chapter"):
    first = subprocess.run([
        str(ffmpeg), "-hide_banner", "-nostdin", "-i", str(source),
        "-af", f"loudnorm=I={lufs}:TP=-1.5:LRA=11:print_format=json",
        "-f", "null", "-"], capture_output=True, text=True, timeout=7200, check=True)
    matches = re.findall(r'\{\s*"input_i".*?\}', first.stderr, re.S)
    if not matches:
        raise ValueError("ffmpeg did not return loudnorm measurements")
    measured = json.loads(matches[-1])
    if measured["input_i"] in ("-inf", "inf"):
        raise ValueError("Cannot normalize silent/nonfinite chapter audio")
    filter_ = (f"loudnorm=I={lufs}:TP=-1.5:LRA=11:"
               f"measured_I={measured['input_i']}:measured_TP={measured['input_tp']}:"
               f"measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}:"
               f"offset={measured['target_offset']}:linear=true:print_format=json")
    second = subprocess.run([
        str(ffmpeg), "-hide_banner", "-nostdin", "-n", "-i", str(source), "-af", filter_,
        "-ar", "48000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", bitrate,
        "-metadata", f"title={title}", str(target)],
        capture_output=True, text=True, timeout=7200, check=True)
    output = re.findall(r'\{\s*"input_i".*?\}', second.stderr, re.S)
    return {"first_pass": measured, "second_pass": json.loads(output[-1]) if output else {},
            "requested_lufs": lufs, "true_peak_limit_db": -1.5}
