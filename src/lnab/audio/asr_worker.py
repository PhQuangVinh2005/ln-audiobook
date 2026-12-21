"""CPU-only faster-whisper small int8 worker for optional post-render QC.

Runs in the existing read-only lnab-asr environment. Reads local model and
rendered audio; never downloads a model, starts a server, or touches GPU.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from faster_whisper import WhisperModel


def pcm16k(ffmpeg, path, start, duration):
    raw = subprocess.run(
        [str(ffmpeg), "-v", "error", "-nostdin", "-ss", str(start), "-i", str(path),
         "-t", str(duration), "-map", "0:a:0", "-ar", "16000",
         "-ac", "1", "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.input.read_text(encoding="utf-8"))
    model = WhisperModel(str(args.model), device="cpu", compute_type="int8",
                         cpu_threads=4, local_files_only=True)
    results = {}
    for chunk in request["chunks"]:
        audio = pcm16k(args.ffmpeg, request["output_m4b"], chunk["start_s"], chunk["seconds"])
        rms = np.sqrt(np.mean(audio**2)) if len(audio) else 0.0
        texts, words = [], []
        if rms >= .001:
            segments, _ = model.transcribe(
                audio, language="vi", beam_size=5, vad_filter=True,
                word_timestamps=True, condition_on_previous_text=False)
            for segment in segments:
                texts.append(segment.text.strip())
                for word in (segment.words or []):
                    words.append({"word": word.word, "start": float(word.start),
                                  "end": float(word.end)})
        results[chunk["id"]] = {
            "text": " ".join(texts).strip(), "words": words,
            "duration": len(audio) / 16000, "rms_dbfs": float(20 * np.log10(max(rms, 1e-6)))}
    args.output.write_text(json.dumps({"status": "ok", "chunks": results},
                                      ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
