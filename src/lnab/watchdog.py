"""Detached supervisor for unattended V3.4 production.

It observes the existing worker/unit/events/log, classifies incidents and performs
only operational recovery (restart our own worker/service, wait for admission) or
a bounded automatic code fix. It never edits code, prompts, outputs or state
itself; the fixing agent is a separate, bounded escalation.
"""
import json
import os
import shutil
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from lnab import autofix, tracing
from lnab.storage import atomic_write, json_text

OPERATIONAL = {"crashed", "hung", "server_down", "oom"}
PAUSE = {"external_gpu_process", "disk_low"}
CLASSES = OPERATIONAL | PAUSE | {"code_error"}


def run_finished(events):
    """A completed run ignores trailing service/trace shutdown events."""
    for row in reversed(events):
        if row.get("event") == "run_end":
            return row.get("status") == "done"
        if row.get("event") in {"run_start", "chapter_start", "call_start"}:
            return False
    return False


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _run(command, timeout=120):
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout)


def _systemctl(*args, timeout=120):
    return _run(["systemctl", "--user", *args], timeout=timeout)


def unit_active(unit):
    result = _systemctl("is-active", unit)
    return result.stdout.strip() == "active"


def service_healthy(port):
    try:
        with socket.create_connection(("127.0.0.1", int(port)), timeout=2):
            return True
    except OSError:
        return False


def vram_free():
    try:
        result = _run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], timeout=20)
        return int(result.stdout.splitlines()[0].strip())
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def gpu_compute_foreign(root, hidden=()):
    """True only for non-desktop compute; our own managed service is ignored."""
    from lnab.services.hardware import preflight  # local import keeps tests light
    try:
        preflight(root, ignore_pids=hidden)
        return False
    except RuntimeError as exc:
        return "non-desktop" in str(exc)


def is_owned_llama(command, root, work):
    """A llama-server is ours only when its argv references this repo/work tree."""
    if "llama-server" not in command:
        return False
    root, work = str(Path(root).resolve()), str(Path(work).resolve())
    return root in command or work in command


def llm_service_port(settings, root):
    """The managed service's real port, not the legacy settings.llm fallback."""
    try:
        from lnab.providers.registry import load_registry
        registry = load_registry(Path(root)/settings.models_registry)
        entry = registry.entry(registry.roles["translation"].model)
        return registry.services[entry.service].port
    except Exception:
        return settings.llm.port


def owned_servers(work, *, root=None, unit=None):
    """Find repo llama-server processes, optionally limited to the worker's cgroup."""
    found = []
    root = Path(root) if root else Path(work).resolve().parent
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if unit:
                name = unit.removesuffix(".service") + ".service"
                cgroups = (entry/"cgroup").read_text().splitlines()
                if not any(name in line.rsplit(":", 1)[-1].split("/") for line in cgroups):
                    continue
            command = (entry/"cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if is_owned_llama(command, root, work):
            found.append(int(entry.name))
    return found


def observe(work, run_id, unit, *, port, root, phase=None, hidden_servers=(), remote=False):
    events = tracing.read_events(work/"runs"/run_id/"events.jsonl")
    last = events[-1] if events else {}
    now = datetime.now(timezone.utc)
    def age(ts):
        if not ts:
            return None
        return (now - datetime.fromisoformat(ts)).total_seconds()
    started = {}
    for row in events:
        if row["event"] == "call_start":
            started[(row.get("stage"), row.get("unit"), row.get("attempt"))] = row
        elif row["event"] == "call_end":
            started.pop((row.get("stage"), row.get("unit"), row.get("attempt")), None)
    active = started[max(started, key=lambda key: started[key]["ts_utc"])] if started else None
    longest = max((row.get("duration_s") or 0 for row in events if row["event"] == "call_end"), default=0)
    log = (phase or work/"v3.4")/"worker.log"
    tail = log.read_text(errors="replace").splitlines()[-200:] if log.is_file() else []
    traceback = "\n".join(tail[-80:]) if any("Traceback (most recent call last)" in line for line in tail) else None
    pause = work/"runs"/run_id/"pause"
    paused = pause.is_file() and pause.read_text().strip() == "requested"
    terminal = run_finished(events)
    chapter = None
    for row in reversed(events):
        if row["event"] == "chapter_start":
            chapter = row.get("chapter")
            break
        if row["event"] == "chapter_end" and row.get("status") == "done":
            break
    return {
        "observed_at": _now(), "worker_active": unit_active(unit), "unit": unit,
        "heartbeat_age_s": age(last.get("ts_utc")), "active_call_age_s": age(active["ts_utc"]) if active else None,
        "active_stage": active and active.get("stage"), "active_unit": active and active.get("unit"),
        "longest_call_s": longest or None, "traceback": traceback,
        "traceback_in_project": bool(traceback and "src/lnab" in traceback),
        "log_oom": any(token in line for line in tail for token in ("MemoryError", "out of memory", "Killed")),
        # An API run owns no local server or GPU: nothing of that kind is probed.
        "server_active": remote or bool(hidden_servers), "server_healthy": remote or service_healthy(port),
        "disk_free_gb": shutil.disk_usage(work).free/1e9, "vram_free_mib": None if remote else vram_free(),
        "foreign_compute": False if terminal or remote else gpu_compute_foreign(root, hidden=hidden_servers),
        "run_terminal": terminal, "run_status": last.get("status"),
        "paused": paused,
        "chapter": chapter, "last_event": last.get("event"),
    }


def classify(obs, *, disk_min_gb=5.0, idle_hung_s=900):
    if obs["run_terminal"] or obs.get("paused"):
        return None
    if obs["foreign_compute"]:
        return "external_gpu_process"
    if obs["disk_free_gb"] < disk_min_gb:
        return "disk_low"
    if obs["traceback"]:
        return "code_error" if obs["traceback_in_project"] else "crashed"
    if obs["log_oom"]:
        return "oom"
    if not obs["worker_active"]:
        return "crashed"
    expect_server = obs["active_call_age_s"] is not None and obs["active_call_age_s"] > 30
    if expect_server and (not obs["server_active"] or not obs["server_healthy"]):
        return "server_down"
    if obs["active_call_age_s"] is not None:
        if obs["active_call_age_s"] > max(idle_hung_s, 2*(obs["longest_call_s"] or 0)):
            return "hung"
    elif (obs["heartbeat_age_s"] or 0) > idle_hung_s:
        return "hung"
    return None


class Supervisor:
    """One-process, publisher-of-reports only. All side effects are injectable."""

    def __init__(self, *, work, run_id, book, unit, root, phase=None, port=None,
                 ops=None, interval=60, pause_every=300, pause_budget=7200,
                 max_chapter_restarts=3, max_run_restarts=8, max_fixes=2):
        self.work, self.run_id, self.book, self.unit, self.root = Path(work), run_id, book, unit, Path(root)
        self.phase = Path(phase) if phase else self.work/"v3.4"
        self.phase.mkdir(parents=True, exist_ok=True)
        self.port = port
        job = self.work/"runs"/run_id/"job.json"
        self.remote = bool(job.is_file() and json.loads(job.read_text()).get("remote"))
        self.interval, self.pause_every, self.pause_budget = interval, pause_every, pause_budget
        self.max_chapter_restarts, self.max_run_restarts, self.max_fixes = (
            max_chapter_restarts, max_run_restarts, max_fixes)
        self.ops = ops or default_ops(self)
        self.state_path = self.phase/"watchdog-state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.is_file() else {
            "restarts_run": 0, "restarts_chapter": {}, "identical": {}, "fixes": 0, "fixed_units": {},
            "paused_since": None, "status": "RUNNING", "worker_unit": self.unit}

    # ---- reports (never state/output edits) ----
    def save(self):
        atomic_write(self.state_path, json_text(self.state))

    def status(self, value, reason):
        self.state["status"] = value
        self.state["reason"] = reason
        self.save()
        target = self.work/"runs"/self.run_id/"status.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(target,
                     json_text({"status": value, "reason": reason, "updated_at": _now()}))
        try:
            tracing.write_progress(self.work, self.run_id, self.phase/"progress.md", book=self.book)
        except Exception:
            pass

    def incident(self, kind, evidence, action, outcome):
        self.phase.mkdir(parents=True, exist_ok=True)
        path = self.phase/"incidents.md"
        entry = [f"## {_now()} — {kind}", "", "Evidence:", *[f"- {line}" for line in evidence],
                 "", f"Action: {action}", f"Outcome: {outcome}", ""]
        with path.open("a", encoding="utf-8") as stream:
            stream.write("\n".join(entry) + "\n")
        return path

    # ---- operational recovery ----
    def safe_stop(self, reason):
        self.status("STOPPED", reason)
        self.ops.stop_worker()
        if not self.remote:
            self.ops.stop_owned_servers()
        self.incident("safe_stop", [reason], "stopped owned worker/service", "STOPPED")
        return "STOPPED"

    def restart(self, kind, chapter, evidence):
        used = self.state["restarts_chapter"].get(str(chapter), 0)
        if self.state["restarts_run"] >= self.max_run_restarts or used >= self.max_chapter_restarts:
            self.incident(kind, evidence, "restart limit reached", "safe stop")
            return self.safe_stop(f"restart limit for {kind} at chapter {chapter}")
        self.status("RECOVERING", f"{kind}: restarting owned worker")
        self.ops.stop_worker()
        if not self.remote:
            self.ops.stop_owned_servers()
            if not self.ops.wait_vram():
                return self.safe_stop("VRAM did not return after stopping owned service")
            if not self.ops.admit():
                return self.safe_stop("GPU admission refused after restart")
        delay = min(300, self.interval*2**used)
        self.ops.sleep(delay)
        self.state["restarts_run"] += 1
        self.state["restarts_chapter"][str(chapter)] = used + 1
        self.save()
        started = self.ops.start_worker()
        self.incident(kind, evidence, f"restart #{used+1} for chapter {chapter} after {delay}s",
                      "worker started" if started else "start failed")
        if not started:
            return self.safe_stop("worker failed to start after restart")
        self.status("RUNNING", "recovered; processing cached work")
        return "RESTARTED"

    def pause(self, kind, evidence):
        self.status("PAUSED", f"{kind}: waiting without touching foreign processes")
        started = self.state.get("paused_since") or time.time()
        self.state["paused_since"] = started
        self.save()
        self.incident(kind, evidence, "pause and re-check every 5 minutes (max 2 h)", "waiting")
        while time.time() - started < self.pause_budget:
            self.ops.sleep(self.pause_every)
            if not self.ops.paused_still(kind):
                self.state["paused_since"] = None
                self.save()
                self.incident(kind, ["condition cleared"], "re-check admission", "resuming")
                self.status("RECOVERING", f"{kind} cleared; re-checking admission")
                return self.restart(kind, self.state.get("last_chapter"), ["paused condition cleared"])
        self.state["paused_since"] = None
        self.save()
        return self.safe_stop(f"{kind} persisted for 2 h")

    def code_error(self, evidence, unit=None):
        if self.state["fixes"] >= self.max_fixes:
            return self.safe_stop("code error; automatic fix budget unavailable or exhausted")
        if unit and self.state.setdefault("fixed_units", {}).get(unit):
            return self.safe_stop(f"code error repeated on {unit} after a fix")
        self.status("RECOVERING", "code error: bounded automatic fix")
        result = self.ops.autofix(self.state["fixes"] + 1)
        self.incident("code_error", evidence, f"automatic fix attempt {result.get('status')}",
                      result.get("detail", ""))
        if result.get("status") != "fixed":
            return self.safe_stop("automatic fix unavailable or rejected")
        self.state["fixes"] += 1
        if unit:
            self.state.setdefault("fixed_units", {})[unit] = self.state["fixed_units"].get(unit, 0) + 1
        self.save()
        self.ops.stop_worker()
        started = self.ops.start_worker()
        if not started:
            return self.safe_stop("worker failed to start after automatic fix")
        self.status("RUNNING", f"automatic fix on branch {result.get('branch')}")
        return "FIXED"

    def step(self):
        observation = self.ops.observe()
        kind = classify(observation, disk_min_gb=self.ops.disk_min_gb)
        self.state["last_chapter"] = observation.get("chapter") or self.state.get("last_chapter")
        if kind is None:
            if self.state["status"] in {"RECOVERING", "PAUSED"}:
                self.status("RUNNING", "monitoring")
            elif self.state["status"] == "RUNNING" and not (self.phase/"incidents.md").exists():
                self.status("RUNNING", "monitoring")
            return {"status": self.state["status"], "incident": None}
        key = f"{kind}:{observation.get('chapter')}:{observation.get('active_unit')}"
        count = self.state["identical"].get(key, 0) + 1
        self.state["identical"][key] = count
        self.save()
        evidence = [f"worker_active={observation['worker_active']}",
                    f"heartbeat_age_s={observation['heartbeat_age_s']}",
                    f"active_call_age_s={observation['active_call_age_s']}",
                    f"server_active={observation['server_active']} server_healthy={observation['server_healthy']}",
                    f"disk_free_gb={observation['disk_free_gb']:.1f} vram_free_mib={observation['vram_free_mib']}",
                    f"foreign_compute={observation['foreign_compute']}",
                    f"last_event={observation['last_event']}"]
        if observation.get("traceback"):
            evidence.append("traceback detected in worker.log")
        if kind in OPERATIONAL:
            if count > self.max_chapter_restarts + 1:
                self.incident(kind, evidence, "identical incident repeated beyond limit", "safe stop")
                return {"status": self.safe_stop(f"repeated {kind} beyond limit"), "incident": kind}
            return {"status": self.restart(kind, observation.get("chapter"), evidence), "incident": kind}
        if kind in PAUSE:
            return {"status": self.pause(kind, evidence), "incident": kind}
        return {"status": self.code_error(evidence, observation.get("active_unit")), "incident": kind}

    def run(self, iterations=None):
        self.status("RUNNING", "watchdog started")
        count = 0
        while iterations is None or count < iterations:
            result = self.step()
            count += 1
            if result["status"] == "STOPPED":
                return result
            if self.ops.terminal():
                self.status("STOPPED", "run finished")
                return {"status": "DONE"}
            if iterations is None:
                self.ops.sleep(self.interval)
        return {"status": self.state["status"]}


def default_ops(supervisor):
    """Real machine operations; tests inject a fake with the same surface."""
    from lnab.config import load_config
    from lnab.services.hardware import preflight

    class Ops:
        disk_min_gb = 5.0
        def observe(self):
            if supervisor.remote:
                return observe(supervisor.work, supervisor.run_id, supervisor.unit, port=None,
                               root=supervisor.root, phase=supervisor.phase, remote=True)
            settings, _ = load_config(supervisor.root/"config/default.yaml")
            supervisor.port = supervisor.port or llm_service_port(settings, supervisor.root)
            return observe(supervisor.work, supervisor.run_id, supervisor.unit,
                            port=supervisor.port, root=supervisor.root, phase=supervisor.phase,
                            hidden_servers=owned_servers(supervisor.work, root=supervisor.root,
                                                         unit=supervisor.unit))
        def terminal(self):
            events = tracing.read_events(supervisor.work/"runs"/supervisor.run_id/"events.jsonl")
            return run_finished(events)
        def stop_worker(self):
            _systemctl("stop", supervisor.state.get("worker_unit", supervisor.unit), timeout=900)
        def stop_owned_servers(self):
            import signal
            for pid in owned_servers(supervisor.work, root=supervisor.root, unit=supervisor.unit):
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
        def wait_vram(self, tries=30):
            for _ in range(tries):
                free = vram_free()
                if free is None or free > 1000:
                    return True
                time.sleep(10)
            return False
        def admit(self):
            try:
                preflight(supervisor.root)
                return True
            except RuntimeError:
                return False
        def sleep(self, seconds):
            time.sleep(seconds)
        def start_worker(self):
            name = f"{supervisor.unit}"
            # An operational restart resumes the SAME private run. A FAILED or
            # dead-RUNNING queue row is requeued; cached chapters cost no calls.
            try:
                from lnab.application import control_volume_run
                control_volume_run(supervisor.work, supervisor.run_id, "resume")
            except (ValueError, RuntimeError, OSError):
                pass
            _systemctl("reset-failed", name)
            command = ["systemd-run", "--user", "--collect", f"--unit={name}",
                       f"--property=WorkingDirectory={supervisor.root}",
                       "--property=KillMode=mixed", "--property=TimeoutStopSec=900",
                       f"--property=StandardOutput=append:{supervisor.phase/'worker.log'}",
                       f"--property=StandardError=append:{supervisor.phase/'worker.log'}",
                        str(Path(os.environ.get("LNAB_BIN", "lnab"))), "worker",
                        "--work", str(supervisor.work), "--run", supervisor.run_id, "--drain"]
            result = _run(command, timeout=120)
            supervisor.state["worker_unit"] = name
            supervisor.save()
            return result.returncode == 0
        def paused_still(self, kind):
            if kind == "disk_low":
                return shutil.disk_usage(supervisor.work).free/1e9 < self.disk_min_gb
            return gpu_compute_foreign(supervisor.root)
        def autofix(self, attempt):
            return autofix.escalate(supervisor, attempt=attempt)
    return Ops()
