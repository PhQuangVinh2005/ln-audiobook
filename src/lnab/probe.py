"""Read-only hardware and software inspection; never installs anything."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess


def command(args: list[str], timeout: float = 30) -> dict:
    if shutil.which(args[0]) is None:
        return {"command": args, "available": False, "returncode": None, "output": "not on PATH"}
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return {"command": args, "available": True, "returncode": p.returncode,
                "output": (p.stdout + p.stderr).strip()}
    except subprocess.TimeoutExpired:
        return {"command": args, "available": True, "returncode": None, "output": "timed out"}


def hardware_probe(root: Path) -> dict:
    commands = {
        "gpu": ["nvidia-smi"], "cuda_toolkit": ["nvcc", "--version"],
        "cpu": ["lscpu"], "ram": ["free", "-h"], "disk": ["df", "-h", str(root)],
        "kernel": ["uname", "-a"], "conda": ["conda", "--version"],
        "ffmpeg": ["ffmpeg", "-version"], "git": ["git", "--version"],
    }
    return {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "os": Path("/etc/os-release").read_text(),
        "commands": {name: command(args) for name, args in commands.items()},
        "disk_free_bytes": shutil.disk_usage(root).free,
    }


def gpu_memory() -> dict:
    total = command(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,memory.free",
                     "--format=csv,noheader,nounits"])
    processes = command(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                         "--format=csv,noheader,nounits"])
    if total["returncode"] != 0:
        raise RuntimeError(f"Cannot measure GPU memory: {total['output']}")
    rows = []
    for line in total["output"].splitlines():
        idx, used, capacity, free = [int(x.strip()) for x in line.split(",")]
        rows.append({"index": idx, "used_mib": used, "total_mib": capacity, "free_mib": free})
    return {"gpus": rows, "compute_processes": processes["output"]}
