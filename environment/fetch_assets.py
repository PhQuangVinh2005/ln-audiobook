"""Fetch only the explicitly approved, revision-pinned M0 assets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
QWEN_REV = "3885219b6810b007914f3a7950a8d1b469d598a5"
LLAMA_TAG = "b13069"
EXPECTED_SHA256 = {
    "Qwen3.5-9B-Q4_K_M.gguf": "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8",
    "mmproj-F16.gguf": "f70dc3509053962b0d0d3ee8a7eacebf5d60aa560cad78254ae8698516ae029f",
    "llama-b13069-cuda.tar.gz": "8a98cba391c73238719ec2a54ba9d559dd43bacd562ec64cba76b6bfe8cf994a",
    "cudart-b13069.tar.gz": "9d905a398776d94cde76f7e482c2ba7e6696dbe8b8c95c9e6e61555ff9481355",
}
ASSETS = [
    (f"https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/{QWEN_REV}/Qwen3.5-9B-Q4_K_M.gguf",
     "models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf", 5680522464),
    (f"https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/{QWEN_REV}/mmproj-F16.gguf",
     "models/qwen3.5-9b/mmproj-F16.gguf", 918166080),
    (f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
     f"runtime/llama-{LLAMA_TAG}-cuda.tar.gz", 230505343),
    (f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
     f"runtime/cudart-{LLAMA_TAG}.tar.gz", 594373584),
]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    manifest = []
    for url, relative, size in ASSETS:
        dest = ROOT / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            partial = dest.with_suffix(dest.suffix + ".partial")
            offset = partial.stat().st_size if partial.exists() else 0
            req = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
            print(f"Fetching {relative}: {size:,} bytes (resume at {offset:,})", flush=True)
            with urllib.request.urlopen(req, timeout=120) as response:
                if offset and response.status != 206:
                    raise RuntimeError("Server ignored resume Range; retaining partial for inspection")
                with partial.open("ab" if offset else "wb") as f:
                    shutil.copyfileobj(response, f, length=8 * 1024 * 1024)
            if partial.stat().st_size != size:
                raise RuntimeError(f"Size mismatch: {partial}")
            partial.rename(dest)
        if dest.stat().st_size != size:
            raise RuntimeError(f"Existing asset size mismatch: {dest}")
        sha = digest(dest)
        if sha != EXPECTED_SHA256[dest.name]:
            raise RuntimeError(f"Upstream SHA256 mismatch: {dest}")
        print(f"Verified {relative}: {sha}", flush=True)
        manifest.append({"url": url, "path": relative, "bytes": size, "sha256": sha})
    (ROOT / "environment/assets.lock.json").write_text(json.dumps(manifest, indent=2) + "\n")
    target = ROOT / "runtime/llama"
    target.mkdir(exist_ok=True)
    marker = target / "extraction.lock.json"
    archive_hashes = {m["path"]: m["sha256"] for m in manifest if m["path"].startswith("runtime/")}
    if not marker.exists() or json.loads(marker.read_text()) != archive_hashes:
        for _, relative, _ in ASSETS[2:]:
            with tarfile.open(ROOT / relative) as tar:
                tar.extractall(target, filter="data")
        marker.write_text(json.dumps(archive_hashes, indent=2) + "\n")
    print("Assets ready", flush=True)


if __name__ == "__main__":
    main()
