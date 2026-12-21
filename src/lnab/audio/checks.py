"""PCM16 WAV checks, using only Python's standard library."""
from array import array
import io
import math
import sys
import wave


def check_wav(data: bytes, *, min_seconds: float = .5, max_seconds: float = 30) -> dict:
    with wave.open(io.BytesIO(data), "rb") as wav:
        if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
            raise ValueError("Expected mono PCM16 WAV")
        rate = wav.getframerate()
        frames = wav.getnframes()
        samples = array("h", wav.readframes(frames))
    if sys.byteorder != "little":
        samples.byteswap()
    if len(samples) != frames or not samples:
        raise ValueError("Empty or truncated WAV")
    duration = len(samples) / rate
    rms = math.sqrt(sum(s * s for s in samples) / len(samples)) / 32768
    peak = max(abs(s) for s in samples) / 32768
    clipping = sum(abs(s) >= 32767 for s in samples)
    if not (min_seconds <= duration <= max_seconds):
        raise ValueError(f"Implausible smoke sentence duration: {duration:.2f}s")
    if rms < 0.001:
        raise ValueError("Silent/near-silent output")
    if clipping:
        raise ValueError(f"Clipped output: {clipping} samples")
    return {"duration_seconds": duration, "sample_rate": rate, "frames": frames,
            "rms_dbfs": 20 * math.log10(rms), "peak": peak, "clipped_samples": clipping}


def inspect_audio(data: bytes, *, min_seconds: float = .2, max_seconds: float = 90) -> dict:
    """Validate PCM16 or float WAV without discarding F5 raw overshoots.

    Shared peak attenuation and the rhythm policy happen later in S9, so float
    peaks above full scale are reported as metrics rather than rejected here.
    """
    import numpy as np
    from lnab.audio.rhythm import decode_wav
    rate, samples = decode_wav(data)
    duration = len(samples) / rate
    if not (min_seconds <= duration <= max_seconds):
        raise ValueError(f"Implausible speech duration: {duration:.2f}s")
    rms = float(np.sqrt(np.mean(samples ** 2)))
    if not np.isfinite(rms) or rms < 0.001:
        raise ValueError("Silent/near-silent output")
    raw_peak = float(np.max(np.abs(samples)))
    return {"duration_seconds": duration, "sample_rate": int(rate), "frames": int(len(samples)),
            "rms_dbfs": 20 * math.log10(rms), "peak": raw_peak,
            "raw_peak": raw_peak, "saturated_samples": int(np.count_nonzero(np.abs(samples) >= 1.0)),
            "clipped_samples": int(np.count_nonzero(np.abs(samples) > 1.0)),
            "format": "wav"}
