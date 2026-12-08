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
