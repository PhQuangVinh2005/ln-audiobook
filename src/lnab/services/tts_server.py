"""Loopback single-narrator speech service, deliberately without a web framework.

Runs inside lnab-tts. Presets only by default, no startup clone enrollment.
Local cloning requires explicit opt-in and consent. No uploads, streaming or UI.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import time
from urllib.parse import quote
import wave

from lnab.services.voices import preset_catalog, resolve_voice_request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--codec", required=True)
    parser.add_argument("--reference", default=None)
    parser.add_argument("--enable-clone", action="store_true",
                        help="Explicit opt-in: enroll the local reference clip as narrator")
    parser.add_argument("--port", type=int, default=18082)
    parser.add_argument("--sdk-version", default="3.8.5")
    parser.add_argument("--voice-consent", action="store_true", required=True)
    args = parser.parse_args()
    # Offline is enforced before importing model loaders; all assets are local.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import numpy as np
    import torch
    from vieneu import Vieneu
    from importlib.metadata import version

    sdk_version = version("vieneu")
    if sdk_version != args.sdk_version:
        raise ValueError(f"VieNeu SDK mismatch: expected {args.sdk_version}, installed {sdk_version}")

    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU TTS requested but CUDA unavailable; refusing silent CPU fallback")
    for path in (args.model, args.codec):
        if not Path(path).exists():
            raise FileNotFoundError(path)
    clone_enabled = bool(args.enable_clone and args.reference)
    if args.enable_clone and not args.reference:
        raise ValueError("--enable-clone requires --reference")
    if clone_enabled and not Path(args.reference).is_file():
        raise FileNotFoundError(args.reference)
    start = time.perf_counter()
    tts = Vieneu(mode="v3turbo", backbone_repo=args.model,
                 moss_tokenizer=args.codec, model_subfolder="update",
                 backend="pytorch", device="cuda", dtype="bfloat16",
                 max_batch_size=1, max_streams=1)
    if clone_enabled:
        tts.add_voice("narrator", args.reference, denoise=True)
    torch.cuda.synchronize()
    enrollment_seconds = time.perf_counter() - start

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, content_type="application/json", headers=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for key, value in (headers or {}).items():
                self.send_header(key, str(value))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, json.dumps({"status": "ok", "backend": tts.backend,
                           "device": str(tts.engine.device), "enrollment_seconds": enrollment_seconds,
                           "sample_rate": tts.sample_rate,
                           "sdk_version": sdk_version,
                           "voice_mode": "presets+clone" if clone_enabled else "presets",
                           "default_voice": getattr(tts, "_default_voice", None)}).encode())
            elif self.path == "/v1/models":
                self.reply(200, json.dumps({"object": "list", "data": [
                    {"id": "vieneu-v3-turbo", "object": "model", "owned_by": "vieneu"}]}).encode())
            elif self.path == "/v1/voices":
                self.reply(200, json.dumps(preset_catalog(tts), ensure_ascii=False).encode("utf-8"))
            else:
                self.reply(404, b'{"error":"not found"}')

        def do_POST(self):
            if self.path != "/v1/audio/speech":
                self.reply(404, b'{"error":"not found"}')
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 1 <= size <= 16384:
                    raise ValueError("Request body must be 1..16384 bytes")
                req = json.loads(self.rfile.read(size))
                text = req.get("input")
                if not isinstance(text, str) or not text.strip() or len(text) > 500:
                    raise ValueError("input must be a nonempty string <=500 characters")
                if req.get("response_format", "wav") != "wav":
                    raise ValueError("M0 service supports wav only")
                if req.get("model", "vieneu-v3-turbo") != "vieneu-v3-turbo":
                    raise ValueError("Unknown model")
                def resolve_preset(name):
                    resolver = getattr(tts, "resolve_voice_name", None)
                    if resolver is not None:
                        return resolver(name)
                    return next((vid for _, vid in tts.list_preset_voices() if vid == name), None)
                resolved = resolve_voice_request(req.get("voice"), req.get("voice_spec"),
                                                 resolve_preset=resolve_preset,
                                                 default_reference=args.reference or "",
                                                 allow_clone=clone_enabled)
                seed = int(req.get("seed", 42))
                temperature = float(req.get("temperature", .8))
                if not 0 < temperature <= 2:
                    raise ValueError("temperature must be in (0,2]")
            except (ValueError, TypeError, AttributeError) as e:
                self.reply(400, json.dumps({"error": str(e)}).encode())
                return
            try:
                torch.manual_seed(seed)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                if resolved["kind"] == "preset":
                    audio = tts.infer(text, voice=resolved["name"], temperature=temperature,
                                      apply_watermark=False)
                elif resolved.get("name") == "narrator" and clone_enabled:
                    audio = tts.infer(text, voice="narrator", temperature=temperature,
                                      apply_watermark=False)
                else:
                    audio = tts.infer(text, ref_audio=resolved["reference"], temperature=temperature,
                                      apply_watermark=False)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                audio = np.asarray(audio, dtype=np.float32).reshape(-1)
                if not np.isfinite(audio).all():
                    raise ValueError("Non-finite audio")
                peak_raw = float(np.max(np.abs(audio))) if len(audio) else 0
                # Do not normalize/hide clipping before the smoke-test quality gate.
                if peak_raw >= 1:
                    raise ValueError(f"Raw audio clips: peak={peak_raw}")
                pcm = (audio * 32767).astype("<i2").tobytes()
                out = io.BytesIO()
                with wave.open(out, "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(tts.sample_rate)
                    wav.writeframes(pcm)
                self.reply(200, out.getvalue(), "audio/wav", {
                    "X-Inference-Seconds": seconds,
                    "X-Torch-Peak-Allocated-MiB": torch.cuda.max_memory_allocated() / 1048576,
                    "X-Torch-Peak-Reserved-MiB": torch.cuda.max_memory_reserved() / 1048576,
                    "X-Raw-Peak": peak_raw,
                    "X-Voice-Kind": resolved["kind"],
                    "X-Voice-Name": quote(resolved["name"]),
                })
            except Exception as e:
                self.reply(500, json.dumps({"error": str(e)}).encode())

    print(f"Ready: http://127.0.0.1:{args.port}, backend={tts.backend}", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
