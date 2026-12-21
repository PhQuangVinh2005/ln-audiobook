"""Unified production TTS adapter boundary (F5, Piper, opt-in OpenAI speech).

VieNeu is retired and deliberately has no factory branch. F5 runs in a single
owned persistent loopback service under the shared GPU lock and desktop-aware
VRAM admission; Piper runs CPU-only in its isolated persistent worker; cloud
speech is never authorized implicitly.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from math import isfinite
import os
from pathlib import Path
import sys
import time

import httpx

from lnab.audio.checks import inspect_audio
from lnab.config import resolve
from lnab.services.hardware import preflight
from lnab.services.manager import MemorySampler, Service, gpu_lock
from lnab.storage import atomic_write, file_hash, json_text
from lnab import tracing

F5_MODEL_ID = "hynt/F5-TTS-Vietnamese-ViVoice-1000h"
F5_REVISION = "57ebac495a15cbbe7f8eff2f7e42df5320995105"
_HASH_CACHE: dict[tuple[str, int, int], str] = {}


@dataclass(frozen=True)
class AdapterResult:
    audio: bytes
    stats: dict


def _cached_hash(path: Path) -> str:
    key = (str(path), path.stat().st_size, path.stat().st_mtime_ns)
    if key not in _HASH_CACHE:
        _HASH_CACHE[key] = file_hash(path)
    return _HASH_CACHE[key]


def require_engine(tts):
    engine = getattr(tts, "engine", None)
    if not engine:
        raise ValueError("TTS requires explicit engine configuration (tts.engine; no VieNeu fallback)")
    if engine == "vieneu":
        raise ValueError("VieNeu is retired; choose f5, piper or openai_speech")
    if engine not in {"f5", "piper", "openai_speech"}:
        raise ValueError("Unsupported TTS engine")
    return engine


def resolve_f5_profile(settings, root):
    tts = getattr(settings, "tts", settings)
    voice = getattr(tts, "voice", None)
    if not voice:
        raise ValueError("TTS requires an explicit preset voice in settings.tts.voice "
                         "(no default narrator or clone)")
    profiles = (getattr(settings, "audition", None) or {}).get("f5_profiles", {})
    key = voice if voice in profiles else {"f5_author_demo": "f5_author_demo_A"}.get(voice)
    if key is None or key not in profiles:
        raise ValueError(f"Unknown configured F5 voice profile: {voice}; configure it in private local.yaml")
    profile = profiles[key]
    if (profile.get("engine") != "f5" or profile.get("name_mode") != "A"
            or tts.default_name_mode != "A"):
        raise ValueError("Only approved F5 original-Romaji Variant A profiles are production-enabled")
    from lnab.services.audition_engines import f5_profile
    f5_config, voice_id = f5_profile(settings.audition, key)
    reference = f5_config["references"][voice_id]
    if reference.get("provenance") not in {"generated-preset", "author-demo", "user-own-labelled"}:
        raise ValueError("Unapproved F5 reference provenance")
    path = Path(resolve(root, reference["path"]))
    if not path.is_file():
        raise FileNotFoundError(f"Approved F5 reference is missing: {path}")
    if reference.get("sha256") and _cached_hash(path) != reference["sha256"]:
        raise ValueError("Approved F5 reference bytes changed")
    for asset in ("checkpoint", "vocab", "architecture", "vocoder"):
        if asset in f5_config and not Path(resolve(root, f5_config[asset])).exists():
            raise FileNotFoundError(f"F5 asset is missing: {asset}")
    return key, voice_id, f5_config, reference


def _piper_asset(settings, root):
    tts = getattr(settings, "tts", settings)
    local = (getattr(settings, "audition", None) or {}).get("piper", {})
    models = Path(resolve(root, local.get("models", "models/piper-vn")))
    if not models.is_absolute():
        models = resolve(root, str(models))
    from lnab.services.piper_engine import discover_piper
    assets = discover_piper(models)
    voice = getattr(tts, "voice", None)
    if not voice:
        raise ValueError("TTS requires an explicit preset voice in settings.tts.voice")
    speaker = voice.removeprefix("piper_")
    matching = [asset for asset in assets if asset.model and asset.speaker in {voice, speaker}]
    if not matching:
        raise ValueError(f"Unknown runnable Piper voice: {voice}")
    return matching[0], local


def resolve_piper_profile(settings, root):
    voice = getattr(getattr(settings, "tts", settings), "voice", None)
    if not voice:
        raise ValueError("TTS requires an explicit preset voice in settings.tts.voice")
    asset, local = _piper_asset(settings, root)
    python = Path(local.get("python", ""))
    if not python.is_file():
        raise FileNotFoundError("Configured isolated lnab-piper Python is missing")
    return asset, local, python


def registry_speech_profile(settings, root):
    from lnab.providers.registry import load_registry
    registry = load_registry(Path(root) / "config/models.yaml")
    speech = registry.speech
    if not speech:
        raise ValueError("No openai_speech profiles configured")
    voice = getattr(getattr(settings, "tts", settings), "voice", None)
    if voice in speech:
        return speech[voice], voice, speech[voice].default_voice
    if not voice or len(speech) != 1:
        raise ValueError("Select a configured speech profile or an explicit voice with a single profile")
    key, profile = next(iter(speech.items()))
    return profile, key, voice


def tts_identity(settings, root):
    """Return the semantic model/voice/synthesis identity used by S8 chunk cache.

    Deliberately excludes tts.rhythm, so a future UI rhythm-only change reuses
    every cached chunk and only re-exports audio/subtitles.
    """
    tts = getattr(settings, "tts", settings)
    engine = getattr(tts, "engine", None)
    base = {"engine": engine, "model": {}, "voice": {}, "synthesis": {}}
    if not engine:
        return base
    if engine == "f5":
        key, voice_id, config, reference = resolve_f5_profile(settings, root)
        checkpoint = Path(resolve(root, config["checkpoint"]))
        base["model"] = {
            "engine": "f5", "model_id": F5_MODEL_ID, "revision": F5_REVISION,
            "checkpoint_sha256": _cached_hash(checkpoint) if checkpoint.is_file() else None,
            "sdk_version": config.get("sdk_version", "")}
        base["voice"] = {"voice_id": key, "profile_voice": voice_id,
                         "ref_audio_sha256": _cached_hash(Path(resolve(root, reference["path"]))),
                         "name_mode": getattr(tts, "default_name_mode", "A")}
        base["synthesis"] = {"speed": config["speed"], "nfe": config["nfe"], "cfg": config["cfg"],
                             "sway": config.get("sway"), "target_rms": config.get("target_rms"),
                             "seed": tts.seed}
    elif engine == "piper":
        asset, local, python = resolve_piper_profile(settings, root)
        base["model"] = {"engine": "piper", "model_id": f"piper-vn/{asset.speaker}",
                         "onnx_sha256": _cached_hash(asset.model),
                         "config_sha256": _cached_hash(asset.config)}
        base["voice"] = {"voice_id": asset.speaker, "ref_audio_sha256": None,
                         "name_mode": getattr(tts, "default_name_mode", "A")}
        base["synthesis"] = {"speed": 1.0, "nfe": 0, "cfg": 0.0, "seed": tts.seed}
    elif engine == "openai_speech":
        profile, profile_key, speech_voice = registry_speech_profile(settings, root)
        base["model"] = {"engine": "openai_speech", "model_id": f"{profile.provider}:{profile.model}"}
        base["voice"] = {"voice_id": speech_voice, "profile": profile_key,
                         "ref_audio_sha256": None,
                         "name_mode": getattr(tts, "default_name_mode", "A")}
        base["synthesis"] = {"speed": profile.speed, "nfe": 0, "cfg": 0.0, "seed": tts.seed,
                             "response_format": profile.response_format}
    else:
        raise ValueError("VieNeu is retired; choose f5, piper or openai_speech")
    return base


class F5HTTPAdapter:
    def __init__(self, url, voice_id, config, client=None):
        self.url, self.voice_id, self.config = url.rstrip("/"), voice_id, config
        self.http = client or httpx.Client(base_url=self.url, timeout=180, trust_env=False)

    def close(self):
        self.http.close()

    def synthesize(self, text, *, seed=42):
        start = time.perf_counter()
        try:
            response = self.http.post("/speech", json={"text": text, "voice": self.voice_id,
                                                      "seed": int(seed)})
        except httpx.HTTPError:
            raise RuntimeError("F5 service transport failed; no response body logged") from None
        if response.status_code != 200:
            raise RuntimeError(f"F5 service HTTP {response.status_code}; details redacted")
        info = inspect_audio(response.content, min_seconds=.2, max_seconds=90)
        try:
            inference = float(response.headers["X-Inference-Seconds"])
            raw_peak = float(response.headers["X-Raw-Peak"])
            allocated = float(response.headers["X-Peak-Allocated-MiB"])
            reserved = float(response.headers["X-Peak-Reserved-MiB"])
        except (KeyError, ValueError):
            raise RuntimeError("F5 service response lacks valid timing/memory headers") from None
        if not all(isfinite(value) and value >= 0 for value in (inference, allocated, reserved, raw_peak)):
            raise RuntimeError("F5 service returned invalid timing/memory metrics")
        stats = {**info, "inference_seconds": inference,
                 "http_seconds": time.perf_counter() - start,
                 "rtf_inference": inference / info["duration_seconds"],
                 "torch_peak_allocated_mib": allocated,
                 "torch_peak_reserved_mib": reserved,
                 "raw_peak": raw_peak, "engine": "f5", "voice_id": self.voice_id,
                 "seed_requested": int(seed)}
        return AdapterResult(response.content, stats)


class PiperAdapter:
    def __init__(self, settings, root, scratch):
        asset, local, python = resolve_piper_profile(settings, root)
        from lnab.services.piper_engine import PiperWorker
        self.asset = asset
        self.worker = PiperWorker(python, Path(resolve(root, local.get("models", "models/piper-vn"))),
                                  Path(scratch), use_cuda=False)

    def close(self):
        self.worker.close()

    def synthesize(self, text, *, seed=42):
        from scipy.io import wavfile
        result = self.worker.speak(text, self.asset.speaker, seed)
        buffer = BytesIO()
        wavfile.write(buffer, result.sample_rate, result.samples.astype("float32"))
        data = buffer.getvalue()
        info = inspect_audio(data, min_seconds=.2, max_seconds=90)
        receipt = dict(self.worker.last_receipt)
        stats = {**info, "sample_rate": result.sample_rate,
                 "inference_seconds": receipt.get("inference_s", 0.0),
                 "http_seconds": 0.0,
                 "rtf_inference": receipt.get("inference_s", 0.0) / info["duration_seconds"],
                 "torch_peak_allocated_mib": 0.0, "torch_peak_reserved_mib": 0.0,
                 "raw_peak": info["raw_peak"], "engine": "piper",
                 "voice_id": self.asset.speaker, "seed_requested": int(seed),
                 **receipt}
        return AdapterResult(data, stats)


class OpenAISpeechAdapter:
    """Explicitly budgeted cloud adapter; not invoked without user authorization."""
    def __init__(self, settings, root, *, ledger=None, permissions=None, store=None, transport=None):
        profile, _, self.voice = registry_speech_profile(settings, root)
        if not profile.enabled:
            raise ValueError("openai_speech profile is disabled; explicit opt-in required")
        if ledger is None:
            raise ValueError("openai_speech requires explicit character/USD budget caps and authorization")
        from lnab.providers.speech import OpenAISpeech
        self.client = OpenAISpeech(profile, root,
            permissions or Path(root) / "work/permissions/speech.json", ledger,
            store=store, transport=transport)

    def close(self):
        pass

    def synthesize(self, text, *, seed=42):
        result = self.client.render(text, call_id=f"s8-{time.time_ns()}", voice=self.voice,
                                    response_format="wav")
        data = result["audio"]
        info = inspect_audio(data, min_seconds=.2, max_seconds=90)
        stats = {**info, "inference_seconds": result.get("seconds", 0.0),
                 "http_seconds": result.get("seconds", 0.0),
                 "rtf_inference": result.get("seconds", 0.0) / info["duration_seconds"],
                 "torch_peak_allocated_mib": 0.0, "torch_peak_reserved_mib": 0.0,
                 "raw_peak": info["raw_peak"], "engine": "openai_speech",
                 "voice_id": self.voice, "seed_requested": int(seed)}
        return AdapterResult(data, stats)


def _tts_python(settings):
    local = (getattr(settings, "audition", None) or {}).get("python")
    if local and Path(local).is_file():
        return Path(local)
    from lnab.doctor import env_python
    return env_python("lnab-tts")


@contextmanager
def f5_session(settings, root, private_dir, *, port=None):
    key, voice_id, config, reference = resolve_f5_profile(settings, root)
    tts = getattr(settings, "tts", settings)
    private_dir = Path(private_dir)
    private_dir.mkdir(parents=True, exist_ok=True)
    python = _tts_python(settings)
    import shutil
    ffmpeg_bin = shutil.which("ffmpeg") or str(Path(sys.executable).parent / "ffmpeg")
    identity = {"engine": "f5", "voice": key, "profile_voice": voice_id,
                "reference_sha256": _cached_hash(Path(resolve(root, reference["path"]))),
                "checkpoint": str(Path(resolve(root, config["checkpoint"]))),
                "settings": {k: config.get(k) for k in ("nfe", "cfg", "speed", "sway", "target_rms")}}
    config_path = private_dir / "f5-service.json"
    atomic_write(config_path, json_text({"settings": config, "identity": identity}))
    log = private_dir / "f5-service.log"
    env = {"PYTHONPATH": str(Path(__file__).resolve().parents[2]), "PYTHONDONTWRITEBYTECODE": "1",
           "PATH": f"{python.parent}:{Path(ffmpeg_bin).parent}:{os.environ.get('PATH', '')}",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
           "TMPDIR": str(private_dir / "tmp"), "MPLCONFIGDIR": str(private_dir / "mpl"),
           "HF_MODULES_CACHE": str(private_dir / "modules"),
           "TORCHINDUCTOR_CACHE_DIR": str(private_dir / "torch")}
    for d in ("tmp", "mpl", "modules", "torch"):
        (private_dir / d).mkdir(parents=True, exist_ok=True)
    chosen_port = int(port or settings_port(tts))

    def admission():
        record = preflight(root, required_bytes=2 * 1024**3)
        try:
            atomic_write(private_dir / "admission.json", json_text(record))
        except OSError as exc:
            tracing.emit("measurement_unavailable", stage="f5", error_class=type(exc).__name__)
        trace = tracing.CURRENT.get()
        if trace:
            gpu = record["gpu"]["gpus"][0]
            trace.emit("admission", stage="f5", used_mib=gpu["used_mib"], free_mib=gpu["free_mib"])
    def ready(client):
        try:
            reply = client.get("/health")
            data = reply.json()
            return (reply.status_code == 200 and data.get("status") == "ok" and
                    data.get("engine") == "f5" and data.get("identity") == identity)
        except (httpx.HTTPError, ValueError, KeyError):
            return False
    args = [str(python), "-B", "-m", "lnab.services.audition_server", "--engine", "f5",
            "--config", str(config_path), "--port", str(chosen_port)]
    owned = Service(args, chosen_port, root, log, env, admission=admission,
                    ready=ready, ready_timeout_s=240)
    owned.trace_meta = {"stage": "f5", "service_id": "f5"}
    start = time.perf_counter()
    report = {"engine": "f5", "voice": key, "identity": identity, "port": chosen_port,
              "started_from": args, "log": str(log)}
    adapter = None
    try:
        with gpu_lock(), MemorySampler(lambda: owned.process.pid if owned.process else None) as memory:
            try:
                with owned:
                    adapter = F5HTTPAdapter(owned.url, voice_id, config)
                    yield adapter
            finally:
                report.update({"wall_s": time.perf_counter() - start,
                               "load_s": owned.load_seconds,
                               "gpu_before": owned.before, "gpu_after": owned.after,
                               "memory": memory.report(owned.process.pid if owned.process else None)})
                try:
                    atomic_write(private_dir / "f5-session.json", json_text(report))
                except OSError as exc:
                    tracing.emit("measurement_unavailable", stage="f5", error_class=type(exc).__name__)
    finally:
        if adapter is not None:
            adapter.close()


def settings_port(tts):
    return getattr(tts, "port", 18082)


@contextmanager
def tts_session(settings, root, private_dir, *, port=None):
    engine = require_engine(settings.tts)
    if engine == "f5":
        with f5_session(settings, root, private_dir, port=port) as adapter:
            yield adapter
    elif engine == "piper":
        adapter = PiperAdapter(settings, root, Path(private_dir) / "piper-tts")
        try:
            yield adapter
        finally:
            adapter.close()
    elif engine == "openai_speech":
        raise ValueError("openai_speech batch synthesis requires explicit provider authorization, "
                         "consent and character/USD budget; no cloud call was made")
    else:
        raise ValueError("VieNeu is retired; choose f5, piper or openai_speech")
