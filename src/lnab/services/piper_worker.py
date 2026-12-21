"""Single-thread Piper JSON-line worker. No HTTP listener or GPU residency."""
import argparse
import base64
import json
from pathlib import Path
import sys
import time


def peak_rss_mib():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except Exception:
        return None  # Best-effort observability must not kill synthesis.


def main():
    from lnab.services.piper_engine import PiperCore, discover_piper
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    try:
        core = PiperCore(discover_piper(args.models), args.scratch)
    except Exception:
        print(json.dumps({"status": "error"}), flush=True)
        return
    print(json.dumps({"status": "ready"}), flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            start, cpu = time.perf_counter(), time.process_time()
            result = core.speak(request["text"], request["voice"], request.get("seed", 42))
            seconds, cpu_seconds = time.perf_counter() - start, time.process_time() - cpu
            encoded = base64.b64encode(result.samples.astype("<f4").tobytes()).decode("ascii")
            row = {"status": "ok", "audio": encoded, "sample_rate": result.sample_rate,
                   "inference_s": seconds, "cpu_s": cpu_seconds, "peak_rss_mib": peak_rss_mib(),
                   "peak_vram_mib": 0, "model_loads": core.loads}
            try:
                import numpy as np
                row["api_saturated_samples"] = int(np.count_nonzero(np.abs(result.samples) >= 1))
            except Exception:
                row["api_saturated_samples"] = None
        except Exception:
            row = {"status": "error"}  # Never echo text or exception objects.
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
