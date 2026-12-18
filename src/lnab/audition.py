"""Resumable isolated engine requests; exact identities and one bounded seed retry."""
from pathlib import Path
import time

import httpx

from lnab.audio.rhythm import decode_wav
from lnab.storage import atomic_write, data_hash, file_hash, json_text

VERSION = 1


class Client:
    def __init__(self, url, cache, identity, *, seed=42, retry_seed=43):
        if not identity:
            raise ValueError("Explicit engine/model/settings identity required")
        self.http = httpx.Client(base_url=url, trust_env=False, timeout=300)
        self.cache = Path(cache)
        self.identity = identity
        self.seeds = (seed, retry_seed)

    def close(self):
        self.http.close()

    def render(self, text, voice):
        import json
        key = data_hash({"version": VERSION, "engine": self.identity, "voice": voice,
                         "text": text, "seeds": self.seeds})
        path, meta = self.cache/f"{key}.wav", self.cache/f"{key}.json"
        if meta.is_file():
            row = json.loads(meta.read_text())
            if row.get("failed"):
                # A restart must not silently reset the bounded retry budget.
                return row | {"cached": True}
            if path.is_file() and row.get("wav_sha256") == file_hash(path):
                return row | {"cached": True}
            raise ValueError("Audition cache integrity conflict; preserve and inspect")
        failures = []
        for seed in self.seeds:
            start = time.perf_counter()
            try:
                response = self.http.post("/speech", json={"text": text, "voice": voice, "seed": seed})
                if response.status_code != 200:
                    raise ValueError(str(response.json()))
                rate, audio = decode_wav(response.content)
                duration = len(audio)/rate
                import numpy as np
                if not .2 <= duration <= 90 or np.sqrt(np.mean(audio**2)) < .001:
                    raise ValueError("Empty/silent/implausible output")
                row = {"path": str(path), "key": key, "engine": self.identity, "seed": seed,
                       "voice": voice, "text_hash": data_hash(text), "duration_s": duration,
                       "inference_s": float(response.headers["X-Inference-Seconds"]),
                       "wall_s": time.perf_counter()-start,
                       "raw_peak": float(response.headers["X-Raw-Peak"]),
                       "peak_allocated_mib": float(response.headers["X-Peak-Allocated-MiB"]),
                       "peak_reserved_mib": float(response.headers["X-Peak-Reserved-MiB"]),
                       "failures": failures, "failed": False}
                atomic_write(path, response.content)
                row["wav_sha256"] = file_hash(path)
                atomic_write(meta, json_text(row))
                return row | {"cached": False}
            except (ValueError, httpx.HTTPError) as exc:
                failures.append({"seed": seed, "reason": str(exc), "wall_s": time.perf_counter()-start})
        row = {"key": key, "voice": voice, "failed": True, "failures": failures}
        atomic_write(meta, json_text(row))
        return row | {"cached": False}
