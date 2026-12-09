"""Resumable V5 measurements, isolated from library/revisions and all book content."""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

from lnab import context_workloads as workloads
from lnab.probe import gpu_memory
from lnab.services.factory import ServicePool
from lnab.services.manager import MemorySampler, gpu_lock
from lnab.services.profiles import LLMProfile, STAGE_VERSION as PROFILE_VERSION, inspect_runtime
from lnab.storage import ArtifactConflict, atomic_write, data_hash, file_hash, json_text, validate_id
from lnab.config import resolve

STAGE_VERSION = 2
MIN_FREE_MIB = 3072
CONTEXTS = (8192, 16384, 32768)


class BenchStore:
    """Tiny immutable-checkpoint ledger with atomic-write recovery, not a job queue."""
    def __init__(self, root):
        self.root = root
        self.path = root / "ledger.json"
        self.ledger = json.loads(self.path.read_text()) if self.path.is_file() else {
            "files": {}, "pending": {}}
        for name, digest in list(self.ledger["pending"].items()):
            path = self._path(name)
            if path.exists():
                if file_hash(path) != digest:
                    raise ArtifactConflict(f"Edited interrupted benchmark checkpoint: {name}")
                self.ledger["files"][name] = digest
                self.ledger["pending"].pop(name)
                self._flush()
        for name, digest in self.ledger["files"].items():
            path = self._path(name)
            if not path.is_file() or file_hash(path) != digest:
                raise ArtifactConflict(f"Missing/edited benchmark checkpoint: {name}")

    def _flush(self):
        atomic_write(self.path, json_text(self.ledger))

    def _path(self, name):
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root.resolve()) or name == "ledger.json":
            raise ArtifactConflict("Benchmark checkpoint path escapes storage")
        return path

    def read(self, name):
        if name in self.ledger["files"]:
            return json.loads(self._path(name).read_text())
        if self._path(name).exists():
            raise ArtifactConflict(f"Untracked benchmark output: {name}")
        return None

    def save(self, name, value):
        payload = json_text(value)
        digest = hashlib.sha256(payload.encode()).hexdigest()
        if name in self.ledger["files"]:
            if self.ledger["files"][name] != digest:
                raise ArtifactConflict(f"Immutable benchmark checkpoint differs: {name}")
            return
        path = self._path(name)
        if path.exists():
            raise ArtifactConflict(f"Untracked benchmark output: {name}")
        self.ledger["pending"][name] = digest
        self._flush()
        atomic_write(path, payload)
        self.ledger["files"][name] = digest
        self.ledger["pending"].pop(name)
        self._flush()


def budgets(context):
    """Pass ceilings, not fill targets. Tokenize and shrink windows before each call."""
    if context not in CONTEXTS:
        raise ValueError("Use measured 8k/16k/32k contexts")
    scale = context // 8192
    base = {"E1": (5120, 2560), "P2": (3584, 4096), "P4": (4608, 3072),
            "P5": (5120, 2560), "P7": (6656, 1024), "P8": (6144, 1536)}
    # Keep analysis output bounded rather than expanding reasoning with the window.
    if context == 16384:
        values = {"E1": (10240, 5120), "P2": (8192, 7168), "P4": (9216, 6144),
                  "P5": (10240, 5120), "P7": (13312, 2048), "P8": (12288, 3072)}
    elif context == 32768:
        values = {"E1": (23552, 7168), "P2": (23552, 7168), "P4": (22528, 8192),
                  "P5": (22528, 8192), "P7": (26624, 4096), "P8": (26624, 4096)}
    else:
        values = base
    reserve = 512 * scale
    return {key: {"input": a, "output": b, "reserve": reserve} for key, (a, b) in values.items()}


def preflight(workload, context):
    if workload["prompt_tokens"] + workload["max_tokens"] + workload["reserve"] > context:
        raise ValueError("Request exceeds profile context: shrink the source/analysis window")


def median(rows, key):
    values = [r["result"][key] for r in rows if not r["failures"] and r["result"].get(key) is not None]
    return statistics.median(values) if values else None


def aggregate(rows, *, near=False):
    selected = [r for r in rows if r["near"] == near and r["repeat"] > 0]
    return {"warm_requests": len(selected), "prompt_tokens_per_second": median(selected, "prompt_tokens_per_second"),
            "decode_tokens_per_second": median(selected, "decode_tokens_per_second"),
            "wall_seconds": median(selected, "seconds"),
            "per_pass_seconds": {kind: median([r for r in selected if r["kind"] == kind], "seconds")
                                 for kind in workloads.INSTRUCTIONS}}


def _overflow(client, workload, context):
    text = workload["text"] + "\n" + "\n".join(workloads.archive_lines(100))
    tokens = client.prompt_tokens(workload["prompt"], text)
    if tokens <= context:
        raise ValueError("Overflow fixture did not exceed context")
    response = client.client.post("/v1/chat/completions", json={
        "model": client.model, "messages": [{"role": "system", "content": workload["prompt"]},
                                           {"role": "user", "content": text}],
        "max_tokens": 16, "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": client.thinking}})
    return {"prompt_tokens": tokens, "status_code": response.status_code,
            "rejected": response.status_code == 400, "response": response.text}


def measure_profile(store, settings, root, profile, repeats):
    label = f"{profile.context}-{'on' if profile.thinking else 'off'}"
    complete = store.read(f"profiles/{label}.json")
    if complete:
        return complete
    previous_attempts = [int(name.rsplit("-", 1)[-1].removesuffix(".json"))
                         for name in store.ledger["files"]
                         if name.startswith((f"attempt-starts/{label}-", f"startup/{label}-",
                                             f"attempts/{label}-"))]
    attempt = max(previous_attempts, default=0) + 1
    store.save(f"attempt-starts/{label}-{attempt}.json",
               {"profile_key": profile.key, "started_at": datetime.now(timezone.utc).isoformat()})
    pool = ServicePool(settings, root, store.root / f"attempts/{label}-{attempt}")
    pid, error, rows, overflow, runtime = None, None, [], None, None
    try:
        with MemorySampler(lambda: pool.service.process.pid
                           if pool.service and pool.service.process else None) as memory:
            try:
                with pool:
                    client = pool.ensure("llm", profile=profile)
                    pid = pool.service.process.pid
                    startup = {"seconds": pool.service.load_seconds, "pid": pid,
                               "memory": memory.report(pid), "args": pool.service.args}
                    store.save(f"startup/{label}-{attempt}.json", startup)
                    response = client.client.get("/slots")
                    response.raise_for_status()
                    runtime = response.json()
                    if len(runtime) != 1 or runtime[0].get("n_ctx") != profile.context:
                        raise ValueError("Actual per-slot context differs from requested profile")
                    if memory.report(pid)["min_free_mib"] < MIN_FREE_MIB:
                        raise RuntimeError("Profile load violates 3 GiB free-VRAM safety margin")
                    modes = (False,) if profile.thinking else (False, True)
                    for near in modes:
                        for kind in workloads.INSTRUCTIONS:
                            if profile.thinking and kind != "analysis":
                                continue
                            name = f"workloads/{label}-{'near' if near else 'fixed'}-{kind}.json"
                            task = store.read(name)
                            if task is None:
                                task = workloads.build(client, kind, profile.context, near=near)
                                preflight(task, profile.context)
                                store.save(name, task)
                            for repeat in range(repeats + 1):
                                target = f"requests/{label}-{'near' if near else 'fixed'}-{kind}-{repeat}.json"
                                row = store.read(target)
                                if row is None:
                                    preflight(task, profile.context)
                                    start = len(memory.samples)
                                    result = client.request(task["prompt"], task["text"],
                                                            max_tokens=task["max_tokens"],
                                                            temperature=0, seed=42, schema=task["schema"])
                                    failures = workloads.validate(task, result, thinking=profile.thinking)
                                    row = {"kind": kind, "near": near, "repeat": repeat,
                                           "workload_hash": data_hash(task), "result": result,
                                           "failures": failures,
                                           "memory": memory.report(pid, since=start)}
                                    store.save(target, row)
                                    print(f"{label} {'near' if near else 'fixed'} {kind} "
                                          f"{repeat}: {result['seconds']:.2f}s "
                                          f"{'PASS' if not failures else failures}", flush=True)
                                rows.append(row)
                                if memory.report(pid)["min_free_mib"] < MIN_FREE_MIB:
                                    raise RuntimeError("Measured request violates 3 GiB free-VRAM safety margin")
                    if not profile.thinking:
                        near = store.read(f"workloads/{label}-near-analysis.json")
                        overflow = _overflow(client, near, profile.context)
                        if not overflow["rejected"]:
                            raise ValueError("Runtime failed to reject over-context input")
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        resources = memory.report(pid)
    finally:
        # Service.__exit__ also confirms release near the original desktop baseline.
        pool.close()
    attempts = [store.read(name) for name in store.ledger["files"] if name.startswith(f"attempts/{label}-")]
    attempt_data = {"memory": resources, "error": error}
    store.save(f"attempts/{label}-{attempt}.json", attempt_data)
    attempts.append(attempt_data)
    # A resumed service must retain the load/request peaks observed before interruption.
    resource_history = [a["memory"] for a in attempts]
    resource_history += [store.read(name)["memory"] for name in store.ledger["files"]
                         if name.startswith(f"startup/{label}-")]
    resource_history += [r["memory"] for r in rows]
    startup = store.read(f"startup/{label}-{attempt}.json")
    result = {"profile": profile.model_dump(), "profile_key": profile.key, "runtime_slots": runtime,
              "startup_seconds": startup["seconds"] if startup else None, "startup": startup,
              "status": "fail" if error or any(r["failures"] for r in rows) or resources["errors"] else "pass",
              "error": error, "failure_count": sum(bool(r["failures"]) for r in rows) + bool(error),
              "requests": rows, "fixed": aggregate(rows), "near": aggregate(rows, near=True),
              "overflow_probe": overflow,
              "memory": {"peak_total_mib": max(m["peak_total_mib"] for m in resource_history),
                         "min_free_mib": min(m["min_free_mib"] for m in resource_history),
                         "peak_service_process_mib": max((m["peak_service_process_mib"] or 0) for m in resource_history),
                         "peak_process_rss_mib": max(m["peak_process_rss_mib"] for m in resource_history),
                         "min_available_ram_mib": min(m["min_available_ram_mib"] for m in resource_history)},
              "attempts": attempt}
    result["cleanup_failed"] = bool(error and "GPU memory did not return" in error)
    store.save(f"profiles/{label}.json", result)
    return result


def recommendation(profiles):
    eligible = [p for p in profiles if p["status"] == "pass" and p["memory"]["min_free_mib"] >= MIN_FREE_MIB]
    if not eligible:
        return None
    chosen = max(eligible, key=lambda p: p["profile"]["context"])
    return {"profile": chosen["profile"], "profile_key": chosen["profile_key"],
            "budgets": budgets(chosen["profile"]["context"]),
            "basis": "Largest measured text-only window passing functional probes and 3 GiB free margin. "
                     "Timing/reading suitability remains subject to the phase acceptance review.",
            "thinking_for_translation": False, "thinking_for_analysis": False}


def admit_gpu(baseline):
    """Known desktop C+G contexts are not a second model; never terminate them."""
    desktop = {"/usr/libexec/gnome-remote-desktop-daemon", "/usr/bin/ptyxis"}
    allowed = []
    for line in baseline["compute_processes"].splitlines():
        parts = line.split(",")
        if not parts or not parts[0].strip().isdigit():
            raise RuntimeError("Cannot identify GPU process; refusing measurement")
        pid = int(parts[0].strip())
        try:
            executable = str(Path(f"/proc/{pid}/exe").resolve(strict=True))
            args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except OSError as exc:
            raise RuntimeError(f"Cannot inspect GPU PID {pid}; retry admission") from exc
        if executable not in desktop and not (
                executable == "/opt/google/chrome/chrome" and
                b"--type=gpu-process" in b" ".join(args).split()):
            raise RuntimeError(f"Unknown compute PID {pid} uses GPU; no co-residency or termination allowed")
        allowed.append({"pid": pid, "executable": executable})
    return allowed


def run_benchmark(settings, root, work, *, repeats=2, fresh=False, thinking=True):
    if not 1 <= repeats <= 5:
        raise ValueError("Use 1-5 warm repetitions")
    # This is independent storage, not a BookPaths unit or a production revision.
    work = work.expanduser().resolve()
    base = work / "v5/context"
    with gpu_lock():
        runtime = inspect_runtime(settings, root, work / "v5/runtime")
    hardware = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.total",
         "--format=csv,noheader,nounits"], text=True).strip()
    identity = {"stage_version": STAGE_VERSION, "workload_version": workloads.STAGE_VERSION,
                "profile_version": PROFILE_VERSION, "model_sha256": file_hash(resolve(root, settings.llm.model)),
                "model_revision": settings.llm.revision, "quant": settings.llm.quant,
                "runtime": runtime, "binary_sha256": file_hash(resolve(root, settings.llm.executable)),
                "profiles": [LLMProfile(context=c, purpose="benchmark").model_dump() for c in CONTEXTS],
                "prompts": data_hash(workloads.INSTRUCTIONS), "scene": data_hash([workloads.SCENE, workloads.VI]),
                "hardware": hardware, "repeats": repeats, "thinking_probe": thinking}
    # Artifact location is not inference identity.
    identity["runtime"] = {k: v for k, v in runtime.items() if k != "artifacts"}
    key = data_hash(identity)
    identifier = (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + key[:16]) if fresh else key
    # Library lock is acquired by application.py; GPU lock remains per-service.
    store = BenchStore(base / identifier)
    old = store.read("identity.json")
    if old and old != identity:
        raise ArtifactConflict("Benchmark semantic identity differs")
    store.save("identity.json", identity)
    complete = store.read("report.json")
    if complete:
        return complete | {"cached": True, "model_calls_this_run": 0}
    baseline = gpu_memory()
    desktop = admit_gpu(baseline)
    profiles = []
    for context in CONTEXTS:
        measured = measure_profile(store, settings, root, LLMProfile(context=context, purpose="benchmark"), repeats)
        profiles.append(measured)
        if measured.get("cleanup_failed"):
            raise RuntimeError("GPU release check failed; refusing all further service loads")
    selected = recommendation(profiles)
    analysis = None
    if thinking and selected:
        profile = LLMProfile(context=selected["profile"]["context"], purpose="analysis", thinking=True)
        analysis = measure_profile(store, settings, root, profile, repeats)
    # The selection is a benchmark artifact, not an automatic production-config edit.
    report = {"stage_version": STAGE_VERSION, "run_id": identifier, "identity_key": key,
              "artifacts": str(store.root), "cached": False, "baseline": baseline,
              "preserved_desktop_processes": desktop,
              "profiles": profiles, "selected": selected, "analysis_thinking_probe": analysis,
              "quality_note": "Synthetic structural/retrieval smoke tests, not literary-quality evaluation.",
              "status": "pass" if selected else "fail"}
    store.save("report.json", report)
    return report


def project_chapter(profile, *, source_tokens=8508, output_tokens=10095, segments=130):
    """Modeled ch1-sized costs; no future-pass runtime or literary-quality claim."""
    context = profile["profile"]["context"]
    chunk_target = {8192: 1000, 16384: 2000, 32768: 2400}[context]
    chunks = math.ceil(source_tokens / chunk_target)
    scenes = max(math.ceil(segments / 32),
                 math.ceil(source_tokens / (budgets(context)["P2"]["input"] - 2000)))
    shapes = {
        "P2": ("analysis", source_tokens + scenes * 2000, segments * 40, scenes),
        "P4": ("draft", source_tokens + chunks * 2500, output_tokens, chunks),
        "P5": ("refine", source_tokens + output_tokens + chunks * 2500, output_tokens, chunks),
        "P7": ("analysis", source_tokens + output_tokens + scenes * 800, scenes * 384, scenes),
    }
    costs = {}
    for name, (kind, inputs, outputs, calls) in shapes.items():
        measured = [r["result"] for r in profile["requests"]
                    if r["kind"] == kind and r["repeat"] > 0 and not r["failures"]]
        prompts = [r["prompt_tokens_per_second"] for r in measured if r.get("prompt_tokens_per_second")]
        decodes = [r["decode_tokens_per_second"] for r in measured if r.get("decode_tokens_per_second")]
        if not prompts or not decodes:
            raise ValueError("Missing measured throughput for projection")
        costs[name] = {
            "input_tokens_assumed": inputs, "output_tokens_assumed": outputs, "calls_assumed": calls,
            "minutes_low": (inputs / max(prompts) + outputs / max(decodes) + calls) / 60,
            "minutes_high": (inputs / min(prompts) + outputs / min(decodes) + calls * 2) / 60,
        }
    low = sum(c["minutes_low"] for c in costs.values())
    high = sum(c["minutes_high"] for c in costs.values())
    return {"source_chunk_target": chunk_target, "segments_assumed": segments,
            "source_tokens_assumed": source_tokens, "translation_output_tokens_assumed": output_tokens,
            "passes": costs, "model_minutes": [low, high],
            "working_allowance_minutes": [math.ceil(low), math.ceil(high * 1.3 + 1)],
            "excluded": ["whole-volume E1 extraction/merge", "P8 imported-edit learning",
                         "legacy baseline inference", "ablations", "human review"],
            "note": "Projection from measured synthetic throughput and explicit token/call assumptions, "
                    "not timings of unimplemented V2/V3 passes."}


def select_profile(work, run_id, context):
    """Explicit acceptance selection; does not edit legacy config or any book state."""
    validate_id(run_id)
    base = work / "v5/context"
    store = BenchStore(base / run_id)
    report = store.read("report.json")
    if not report:
        raise ValueError("Benchmark report is not complete")
    measured = next((p for p in report["profiles"] if p["profile"]["context"] == context), None)
    if not measured or measured["status"] != "pass" or measured["memory"]["min_free_mib"] < MIN_FREE_MIB:
        raise ValueError("Cannot select a failed or unsafe context")
    profile = LLMProfile(**(measured["profile"] | {"purpose": "translation", "thinking": False}))
    selection = {"stage_version": STAGE_VERSION, "run_id": run_id,
                 "report_sha256": file_hash(store.root / "report.json"),
                 "profile": profile.model_dump(), "profile_key": profile.key,
                 "budgets": budgets(context), "analysis_thinking": False,
                 "projection": project_chapter(measured)}
    result = {"key": data_hash(selection), "selection": selection}
    path = base / "selection.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("key") != data_hash(old.get("selection")):
            raise ArtifactConflict("Edited context selection")
        if old == result:
            return result
        archive = base / "selections" / f"{old['key']}.json"
        if archive.exists() and json.loads(archive.read_text()) != old:
            raise ArtifactConflict("Edited historical context selection")
        if not archive.exists():
            atomic_write(archive, json_text(old))
    atomic_write(path, json_text(result))
    return result


def load_selection(work):
    result = json.loads((work / "v5/context/selection.json").read_text())
    selection = result["selection"]
    if result["key"] != data_hash(selection):
        raise ArtifactConflict("Edited context selection")
    profile = LLMProfile.model_validate(selection["profile"])
    if profile.key != selection["profile_key"]:
        raise ArtifactConflict("Context profile identity differs")
    validate_id(selection["run_id"])
    report = work / "v5/context" / selection["run_id"] / "report.json"
    if file_hash(report) != selection["report_sha256"]:
        raise ArtifactConflict("Selected measurement report changed")
    return result
