"""Configurable four-tier edge trimming, attenuation, gaps, timing and pause proxies."""
from dataclasses import asdict, dataclass
import io
from pathlib import Path
import re
import uuid
import wave
import warnings

import numpy as np


@dataclass(frozen=True)
class Rhythm:
    threshold_dbfs: float = -45.0
    frame_ms: int = 10
    padding_ms: int = 30
    chunk_gap_ms: int = 180
    paragraph_gap_ms: int = 450
    scene_gap_ms: int = 1200
    peak_dbfs: float = -1.5
    min_pause_ms: int = 150
    clause_gap_ms: int = 180
    sentence_gap_ms: int | None = None
    min_chunk_chars: int = 40
    max_chunk_chars: int = 220

    def __post_init__(self):
        if self.sentence_gap_ms is None:
            object.__setattr__(self, "sentence_gap_ms", self.chunk_gap_ms)
        if not -100 < self.threshold_dbfs < 0 or not -30 <= self.peak_dbfs < 0:
            raise ValueError("Invalid dBFS threshold/ceiling")
        if self.frame_ms < 1 or self.min_pause_ms < self.frame_ms:
            raise ValueError("Invalid analysis frame/pause")
        if any(value < 0 for value in (self.padding_ms, self.chunk_gap_ms, self.clause_gap_ms,
                                      self.sentence_gap_ms, self.paragraph_gap_ms,
                                      self.scene_gap_ms)):
            raise ValueError("Negative padding/gap")
        if self.min_chunk_chars < 1 or self.min_chunk_chars > self.max_chunk_chars:
            raise ValueError("Invalid chunk character range")

def decode_wav(data):
    """Accept original PCM and unclipped float WAVs, including peaks above 1."""
    from scipy.io import wavfile
    with warnings.catch_warnings():
        # libsndfile float WAVs include optional PEAK metadata; samples are read
        # unchanged. This is not suppression of sample-clipping/data errors.
        warnings.filterwarnings("ignore", message=r"Chunk \(non-data\) not understood, skipping it.",
                                category=wavfile.WavFileWarning)
        rate, audio = wavfile.read(io.BytesIO(data) if isinstance(data, bytes) else data)
    if audio.ndim != 1:
        raise ValueError("Expected mono WAV")
    if np.issubdtype(audio.dtype, np.signedinteger):
        audio = audio.astype(np.float64) / (2 ** (audio.dtype.itemsize * 8 - 1))
    elif audio.dtype == np.uint8:
        audio = (audio.astype(np.float64) - 128) / 128
    else:
        audio = audio.astype(np.float64)
    if rate <= 0 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Empty/nonfinite WAV")
    return int(rate), audio


def write_pcm(path, rate, audio):
    from scipy.io import wavfile
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not np.isfinite(audio).all() or np.max(np.abs(audio), initial=0) >= 1:
        raise ValueError("Refusing hidden PCM clipping")
    wavfile.write(path, rate, np.round(audio * 32767).astype(np.int16))


def frames(audio, rate, config):
    size = max(1, round(rate * config.frame_ms / 1000))
    # Do not dilute a short final frame with artificial zero padding.
    starts = np.arange(0, len(audio), size, dtype=int)
    rms = np.sqrt(np.add.reduceat(audio * audio, starts) /
                  np.minimum(size, len(audio) - starts))
    return starts, rms


def prepare(audio, rate, config):
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Empty/nonfinite audio")
    starts, rms = frames(audio, rate, config)
    audible = np.flatnonzero(rms >= 10 ** (config.threshold_dbfs / 20))
    if not len(audible):
        raise ValueError("Silent audio")
    frame = max(1, round(rate * config.frame_ms / 1000))
    pad = round(rate * config.padding_ms / 1000)
    left = max(0, int(starts[audible[0]]) - pad)
    right = min(len(audio), int(starts[audible[-1]]) + frame + pad)
    trimmed = audio[left:right].copy()
    peak = float(np.max(np.abs(trimmed)))
    ceiling = 10 ** (config.peak_dbfs / 20)
    gain = min(1.0, ceiling / peak)
    trimmed *= gain
    return trimmed, {"input_seconds": len(audio)/rate, "output_seconds": len(trimmed)/rate,
                     "leading_trim_s": left/rate, "trailing_trim_s": (len(audio)-right)/rate,
                     "raw_peak": float(np.max(np.abs(audio))), "trimmed_peak": peak,
                     "gain": gain, "attenuation_db": float(-20*np.log10(gain)),
                     "limiter_hit": gain < 1, "output_peak": float(np.max(np.abs(trimmed)))}


GAP_FIELDS = {"clause": "clause_gap_ms", "sentence": "sentence_gap_ms",
              "paragraph": "paragraph_gap_ms", "scene_break": "scene_gap_ms"}


def gap_ms(row, config):
    kind = row.get("gap_kind")
    if kind is not None:
        if kind not in GAP_FIELDS:
            raise ValueError(f"Unknown gap_kind: {kind}")
        return getattr(config, GAP_FIELDS[kind])
    # Legacy T2/T2b rows had only paragraph/scene flags and one chunk gap.
    if row.get("scene_end"):
        return config.scene_gap_ms
    return config.paragraph_gap_ms if row.get("paragraph_end") else config.chunk_gap_ms


def assemble(rows, target, config, *, cancel_check=lambda: None):
    """Assemble chunks with four-tier gaps and exact cumulative sample timestamps.

    ``gap_kind`` denotes the gap after a chunk. No trailing gap is emitted.
    The returned receipts retain previous fields and add sample-accurate
    start/end offsets usable for synchronized subtitles and ASR QC.
    """
    if not rows:
        raise ValueError("No chunks")
    receipts, rate = [], None
    cursor = 0
    # Use a sibling temporary so an interrupted assembly never replaces a prior render.
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.partial")
    with tmp.open("xb") as stream, wave.open(stream, "wb") as wav:
        for index, row in enumerate(rows):
            cancel_check()
            sample_rate, audio = decode_wav(row["path"])
            if rate is None:
                rate = sample_rate
                wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            elif rate != sample_rate:
                raise ValueError("Mixed chunk sample rates")
            clean, receipt = prepare(audio, rate, config)
            start_sample, end_sample = cursor, cursor + len(clean)
            gap = gap_ms(row, config) if index < len(rows) - 1 else 0
            gap_samples = round(rate * gap / 1000)
            cursor = end_sample + gap_samples
            if 2 * cursor + 36 >= 2**32:
                raise ValueError("Assembled PCM exceeds the WAV container size limit")
            wav.writeframesraw(np.round(clean * 32767).astype("<i2").tobytes())
            wav.writeframesraw(bytes(2 * gap_samples))
            receipts.append({**receipt, "path": str(row["path"]),
                             "chunk_id": row.get("id", row.get("chunk_id")),
                             "start_sample": start_sample, "end_sample": end_sample,
                             "start_seconds": start_sample / rate, "end_seconds": end_sample / rate,
                             "gap_ms": gap, "gap_samples": gap_samples, "gap_kind": row.get("gap_kind")})
    tmp.replace(target)
    return {"sample_rate": rate, "duration_s": cursor/rate, "total_samples": cursor, "policy": asdict(config),
            "limiter_hits": sum(r["limiter_hit"] for r in receipts), "chunks": receipts}


def metrics(audio, rate, config, text=""):
    starts, rms = frames(audio, rate, config)
    quiet = rms < 10 ** (config.threshold_dbfs / 20)
    boundaries = np.flatnonzero(np.diff(np.r_[False, quiet, False].astype(int)))
    runs = []
    frame = max(1, round(rate * config.frame_ms / 1000))
    for first, end in zip(boundaries[::2], boundaries[1::2]):
        start_sample = int(starts[first])
        end_sample = min(len(audio), int(starts[end-1]) + frame)
        duration = (end_sample - start_sample) / rate
        if duration >= config.min_pause_ms / 1000:
            runs.append({"start": start_sample/rate, "end": end_sample/rate,
                         "seconds": duration, "edge": bool(first == 0 or end == len(quiet))})
    internal = [r["seconds"] for r in runs if not r["edge"]]
    duration = len(audio)/rate
    silent_samples = sum(min(frame, len(audio)-int(start)) for start, flag in zip(starts, quiet) if flag)
    voiced = duration - silent_samples/rate
    syllables = len(re.findall(r"[^\W_]+", text))
    return {"duration_s": duration, "mean_pause_ms": float(np.mean(internal)*1000) if internal else None,
            "pause_count": len(internal),
            "pause_share_pct": sum(r["seconds"] for r in runs)/duration*100,
            "silence_share_pct": silent_samples/len(audio)*100,
            "syllable_rate_proxy": syllables/voiced if voiced > 0 else None,
            "text_units": syllables, "voiced_seconds": voiced, "pauses": runs,
            "note": "Whitespace/word units per voiced second; romaji is not a Japanese syllable count."}
