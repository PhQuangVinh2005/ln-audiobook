"""Stream mono PCM16 segments and explicit pauses into a chapter WAV."""
import wave


def stitch(paths, audio, target, *, cancel_check=lambda: None):
    first = next((item for item in audio if item["path"]), None)
    if first is None:
        raise ValueError("No speech audio to export")
    with wave.open(str(paths.path(first["path"])), "rb") as source:
        rate = source.getframerate()
    frames = 0
    target.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(target), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        for item in audio:
            cancel_check()
            if item["path"]:
                with wave.open(str(paths.path(item["path"])), "rb") as source:
                    if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, rate):
                        raise ValueError("Audio format mismatch while stitching")
                    while data := source.readframes(48000):
                        output.writeframesraw(data)
                        frames += len(data) // 2
            silence = round(rate * item["pause_ms"] / 1000)
            output.writeframesraw(b"\0\0" * silence)
            frames += silence
    return {"sample_rate": rate, "duration_seconds": frames / rate, "frames": frames}
