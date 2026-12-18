"""Offline loopback float-WAV audition service; no production switch or enrollment."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["vieneu", "f5"], required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18084)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    import numpy as np
    import soundfile as sf
    import torch
    from lnab.services.audition_engines import create_engine
    config = json.loads(args.config.read_text())
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA audition requested; no CPU fallback")
    engine = create_engine(args.engine, config["settings"])

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, data, content_type="application/json", headers=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            for key, value in (headers or {}).items():
                self.send_header(key, str(value))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/health":
                self.reply(404, b"{}")
                return
            self.reply(200, json.dumps({"status": "ok", "engine": args.engine,
                                       "identity": config["identity"]}).encode())

        def do_POST(self):
            if self.path != "/speech":
                self.reply(404, b"{}")
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size < 32768:
                    raise ValueError("Invalid request size")
                request = json.loads(self.rfile.read(size))
                text, voice = request["text"], request["voice"]
                if not isinstance(text, str) or not text.strip() or len(text) > 1000:
                    raise ValueError("Audition text must contain 1–1000 characters")
                seed = int(request["seed"])
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                result = engine.speak(text, voice, seed)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                samples = np.asarray(result.samples, dtype=np.float32).reshape(-1)
                if not len(samples) or not np.isfinite(samples).all():
                    raise ValueError("Empty/nonfinite output")
                stream = io.BytesIO()
                # FLOAT retains overshoots for the logged, shared host attenuation.
                # Do not silently clamp before the rhythm policy sees raw peaks.
                sf.write(stream, samples, result.sample_rate, format="WAV", subtype="FLOAT")
                self.reply(200, stream.getvalue(), "audio/wav", {
                    "X-Inference-Seconds": seconds, "X-Raw-Peak": float(np.max(np.abs(samples))),
                    "X-Peak-Allocated-MiB": torch.cuda.max_memory_allocated()/1048576,
                    "X-Peak-Reserved-MiB": torch.cuda.max_memory_reserved()/1048576})
            except Exception as exc:
                self.reply(500, json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode())

    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
