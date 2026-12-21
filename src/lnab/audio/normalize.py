"""Measured two-pass ffmpeg loudnorm and chapter MP3 encoding."""
import json
import re
import subprocess


def run_command(args, cancel_check):
    process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        while True:
            try:
                stdout, stderr = process.communicate(timeout=.25)
                break
            except subprocess.TimeoutExpired:
                cancel_check()
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, args, stdout, stderr)
        return subprocess.CompletedProcess(args, process.returncode, stdout, stderr)
    except BaseException:
        process.terminate()
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
        raise


def loudnorm_measure(ffmpeg, source, *, lufs=-16.0, true_peak_db=-1.5, lra=11.0,
                     cancel_check=lambda: None):
    """Measured two-pass loudnorm filter (never a fixed-gain approximation)."""
    from lnab.config import RhythmSettings
    RhythmSettings(target_lufs=lufs, peak_limit_dbtp=true_peak_db, target_lra=lra)
    first = run_command([
        str(ffmpeg), "-hide_banner", "-nostdin", "-i", str(source),
        "-af", f"loudnorm=I={lufs}:TP={true_peak_db}:LRA={lra}:print_format=json",
        "-f", "null", "-"], cancel_check)
    matches = re.findall(r'\{\s*"input_i".*?\}', first.stderr, re.S)
    if not matches:
        raise ValueError("ffmpeg did not return loudnorm measurements")
    measured = json.loads(matches[-1])
    if measured["input_i"] in ("-inf", "inf"):
        raise ValueError("Cannot normalize silent/nonfinite chapter audio")
    filter_ = (f"loudnorm=I={lufs}:TP={true_peak_db}:LRA={lra}:"
               f"measured_I={measured['input_i']}:measured_TP={measured['input_tp']}:"
               f"measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}:"
               f"offset={measured['target_offset']}:linear=true:print_format=json")
    return measured, filter_


def normalize_mp3(ffmpeg, source, target, *, lufs=-16, bitrate="128k", title="Chapter",
                  cancel_check=lambda: None, true_peak_db=-1.5, lra=11):
    measured, filter_ = loudnorm_measure(ffmpeg, source, lufs=lufs, true_peak_db=true_peak_db,
                                         lra=lra, cancel_check=cancel_check)
    cancel_check()
    second = run_command([
        str(ffmpeg), "-hide_banner", "-nostdin", "-n", "-i", str(source), "-af", filter_,
        "-ar", "48000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", bitrate,
        "-metadata", f"title={title}", str(target)], cancel_check)
    output = re.findall(r'\{\s*"input_i".*?\}', second.stderr, re.S)
    return {"first_pass": measured, "second_pass": json.loads(output[-1]) if output else {},
            "requested_lufs": lufs, "true_peak_limit_db": true_peak_db, "target_lra": lra}
