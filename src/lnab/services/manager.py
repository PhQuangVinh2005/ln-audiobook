"""Own only the subprocesses we launch; never stop unrelated GPU processes."""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import fcntl
from functools import lru_cache
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time
import hashlib
from urllib.parse import urlsplit

import httpx

from lnab.probe import gpu_memory
from lnab import tracing

_LIBC = ctypes.CDLL(None)
_GPU_LOCK_FD: int | None = None


def _parent_death_signal(parent_pid: int):
    # Linux PR_SET_PDEATHSIG: SIGKILL of an orchestrator must not orphan its model.
    if _LIBC.prctl(1, signal.SIGTERM) != 0 or os.getppid() != parent_pid:
        os._exit(1)

class MemorySampler:
    """100 ms target sampling interval; actual cadence also includes nvidia-smi."""

    def __init__(self, pid_provider=None):
        self.pid_provider = pid_provider
        self.baseline = self._sample()
        self.samples: list[dict] = [self.baseline]
        self.errors: list[str] = []
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self):
        sample = gpu_memory()
        info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        sample["available_ram_mib"] = int(info["MemAvailable"].split()[0]) / 1024
        pid = self.pid_provider() if self.pid_provider else None
        if pid:
            try:
                status = Path(f"/proc/{pid}/status").read_text()
                rss = next(line for line in status.splitlines() if line.startswith("VmRSS:"))
                sample["process_rss_mib"] = int(rss.split()[1]) / 1024
            except (OSError, StopIteration):
                pass
        return sample

    def _run(self):
        while not self.done.wait(0.1):
            try:
                self.samples.append(self._sample())
            except Exception as e:
                self.errors.append(str(e))

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.thread.join(timeout=10)
        self.samples.append(self._sample())

    def report(self, pid: int | None = None, *, since: int = 0) -> dict:
        samples = self.samples[since:] or self.samples[-1:]
        peak = max(s["gpus"][0]["used_mib"] for s in samples)
        process_peak = None
        if pid:
            values = []
            for sample in samples:
                for line in sample["compute_processes"].splitlines():
                    fields = line.split(",")
                    if len(fields) == 2 and fields[0].strip() == str(pid):
                        try:
                            values.append(int(fields[1].strip()))
                        except ValueError:
                            pass
            process_peak = max(values) if values else None
        return {"baseline_mib": self.baseline["gpus"][0]["used_mib"],
                "peak_total_mib": peak,
                "peak_delta_mib": peak - self.baseline["gpus"][0]["used_mib"],
                 "peak_service_process_mib": process_peak,
                 "min_free_mib": min(s["gpus"][0]["free_mib"] for s in samples),
                 "peak_process_rss_mib": max((s.get("process_rss_mib", 0) for s in samples), default=0),
                 "min_available_ram_mib": min(s["available_ram_mib"] for s in samples),
                 "samples": len(samples), "errors": self.errors,
                "note": "Sampled peak, not allocator high-water mark; includes desktop in total."}


@lru_cache(maxsize=1)
def gpu_lock_path() -> Path:
    """One lock per physical GPU/user, irrespective of repository/library paths."""
    try:
        uuid = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True, timeout=10).splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        uuid = "gpu0"
    directory = Path("/tmp/opencode") / f"lnab-locks-{os.getuid()}"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"gpu-{hashlib.sha256(uuid.encode()).hexdigest()[:16]}.lock"


@contextmanager
def gpu_lock(work: Path | None = None):
    global _GPU_LOCK_FD
    # Retain the old parameter for doctor callers; deliberately ignore its path.
    with gpu_lock_path().open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError("Another lnab process owns the GPU lock") from e
        previous = _GPU_LOCK_FD
        _GPU_LOCK_FD = f.fileno()
        try:
            yield f.fileno()
        finally:
            _GPU_LOCK_FD = previous
            fcntl.flock(f, fcntl.LOCK_UN)


class Service:
    def __init__(self, args: list[str], port: int, cwd: Path, log: Path, env: dict | None = None,
                 *, ready=None, ready_timeout_s=240, base_url=None, log_output=True, admission=None):
        self.args, self.port, self.cwd, self.log = args, port, cwd, log
        self.env = {**os.environ, **(env or {})}
        self.process: subprocess.Popen | None = None
        self.load_seconds = 0.0
        self.before: dict | None = None
        self.after: dict | None = None
        self.output = None
        self.ready, self.ready_timeout_s = ready, ready_timeout_s
        self.base_url, self.log_output = base_url, log_output
        self.admission = admission
        self.trace_meta = {}
        self.log_thread = None
        self.trace = None

    @property
    def url(self) -> str:
        return self.base_url or f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        self.trace = tracing.CURRENT.get()
        from lnab.services.admission import assert_external_stopped
        assert_external_stopped(self.cwd)
        if self.admission:
            self.admission()
        if self.base_url:
            try:
                with socket.create_connection((urlsplit(self.base_url).hostname, self.port), timeout=2):
                    raise RuntimeError(f"Port {self.port} already in use; refusing to reuse another service")
            except ConnectionRefusedError:
                pass
        else:
            with socket.socket() as sock:
                if sock.connect_ex(("127.0.0.1", self.port)) == 0:
                    raise RuntimeError(f"Port {self.port} already in use; refusing to reuse another service")
        self.before = gpu_memory()
        tracing.emit("service_start", **self.trace_meta, used_mib=self.before["gpus"][0]["used_mib"],
                     free_mib=self.before["gpus"][0].get("free_mib"))
        if self.log_output:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            self.output = self.log.open("w")
        start = time.perf_counter()
        parent_pid = os.getpid()
        try:
            self.process = subprocess.Popen(self.args, cwd=self.cwd, env=self.env,
                                            stdout=subprocess.PIPE if self.log_output else subprocess.DEVNULL,
                                            stderr=subprocess.STDOUT,
                                            start_new_session=True,
                                            pass_fds=(_GPU_LOCK_FD,) if _GPU_LOCK_FD is not None else (),
                                             preexec_fn=lambda: _parent_death_signal(parent_pid))
            if self.log_output:
                def copy_log():
                    for line in iter(self.process.stdout.readline, b""):
                        self.output.write(tracing.utc_now() + " " + line.decode(errors="replace"))
                        self.output.flush()
                self.log_thread = threading.Thread(target=copy_log, daemon=True)
                self.log_thread.start()
            with httpx.Client(base_url=self.url, trust_env=False, timeout=2) as client:
                deadline = time.monotonic() + self.ready_timeout_s
                while time.monotonic() < deadline:
                    if self.process.poll() is not None:
                        raise RuntimeError(f"Service exited ({self.process.returncode}); see {self.log}")
                    try:
                        if self.ready is None:
                            response = client.get(self.url + "/health")
                            healthy = response.status_code == 200 and response.json().get("status") == "ok"
                        else:
                            healthy = self.ready(client)
                        if healthy:
                            self.load_seconds = time.perf_counter() - start
                            tracing.emit("service_ready", **self.trace_meta, duration_s=self.load_seconds,
                                         pid=self.process.pid)
                            return self
                    except (httpx.HTTPError, ValueError, KeyError, TypeError):
                        pass
                    time.sleep(0.25)
            raise RuntimeError(f"Service health timeout; see {self.log}")
        except BaseException:
            self.stop()
            raise

    def stop(self):
        try:
            if self.process is not None and self.process.poll() is None:
                os.killpg(self.process.pid, signal.SIGTERM)
                try:
                    self.process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait(timeout=10)
        finally:
            if self.log_thread:
                self.log_thread.join(timeout=10)
            if self.output is not None:
                self.output.close()
        if self.before is not None:
            deadline = time.monotonic() + 20
            while True:
                self.after = gpu_memory()
                if self.after["gpus"][0]["used_mib"] <= self.before["gpus"][0]["used_mib"] + 256:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("GPU memory did not return near baseline; refusing next service")
                time.sleep(0.25)
            if self.trace:
                self.trace.emit("service_stop", **self.trace_meta, status="released",
                                used_mib=self.after["gpus"][0]["used_mib"],
                                free_mib=self.after["gpus"][0].get("free_mib"))

    def __exit__(self, *_):
        self.stop()
