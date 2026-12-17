"""Small OpenAI-style speech client with explicit performance headers."""
import time
import httpx

from lnab.audio.checks import check_wav
from lnab.services.voices import request_voice_fields
from urllib.parse import unquote


def synthesize(url: str, text: str, *, seed: int = 42, temperature: float = .8,
               voice=None) -> tuple[bytes, dict]:
    fields = request_voice_fields(voice)
    with httpx.Client(base_url=url, timeout=180, trust_env=False) as client:
        start = time.perf_counter()
        response = client.post("/v1/audio/speech", json={
            "model": "vieneu-v3-turbo", **fields,
            "input": text, "response_format": "wav",
            "seed": seed, "temperature": temperature,
        })
        elapsed = time.perf_counter() - start
        response.raise_for_status()
        data = response.content
    info = check_wav(data, min_seconds=.2, max_seconds=90)
    infer = float(response.headers["X-Inference-Seconds"])
    return data, {**info, "http_seconds": elapsed, "inference_seconds": infer,
                  "rtf_inference": infer / info["duration_seconds"],
                  "rtf_http": elapsed / info["duration_seconds"],
                  "torch_peak_allocated_mib": float(response.headers["X-Torch-Peak-Allocated-MiB"]),
                  "torch_peak_reserved_mib": float(response.headers["X-Torch-Peak-Reserved-MiB"]),
                  "raw_peak": float(response.headers["X-Raw-Peak"]),
                  "tts_tokens_per_second": None,
                  "token_note": "Audio frame codec tokens are not comparable to LLM text tokens; report RTF.",
                  "voice_kind": response.headers.get("X-Voice-Kind", ""),
                  "voice_name": unquote(response.headers.get("X-Voice-Name", ""))}
