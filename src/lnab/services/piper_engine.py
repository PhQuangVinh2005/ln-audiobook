"""CPU Piper worker client and dynamic asset discovery. No production S8 wiring."""
import base64
from dataclasses import dataclass
import json
import os
from pathlib import Path
import selectors
import subprocess
import threading

from lnab.services.audition_engines import Render

SYNTHESIS = {"volume": 1.0, "length_scale": 1.0, "noise_scale": .667,
             "noise_w_scale": .8, "normalize_audio": False}
_ESPEAK_LOCK = threading.Lock()  # C globals are shared even across core instances.


@dataclass(frozen=True)
class PiperAsset:
    speaker: str
    model: Path | None
    config: Path | None
    samples: tuple[Path, ...]
    classification: str


def discover_piper(root):
    """No guessed model basename or assumed 14/10 count; ambiguity fails closed."""
    root = Path(root)
    result = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        models = sorted(folder.glob("*.onnx"))
        if len(models) > 1:
            raise ValueError("Multiple ONNX files in speaker folder; explicit selection required")
        model = models[0] if models else None
        config = None
        if model:
            config = next((p for p in (Path(str(model) + ".json"), folder / "config.json",
                                      root / "config.json") if p.is_file()), None)
            if config is None:
                raise ValueError("ONNX speaker has no sibling/folder/root configuration")
            data = json.loads(config.read_text())
            if data.get("audio", {}).get("sample_rate", 0) <= 0:
                raise ValueError("Invalid Piper native sample rate")
        result.append(PiperAsset(folder.name, model, config, tuple(sorted(folder.glob("*.mp3"))),
                                 "runnable_onnx" if model else "sample_only_no_onnx"))
    return result


def load_cpu_voice(asset, scratch):
    """Public Piper API, explicit single-thread CPU session and bundled espeak data."""
    import onnxruntime as ort
    from piper import PiperVoice
    from piper.config import PiperConfig
    from piper.voice import ESPEAK_DATA_DIR
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return PiperVoice(config=PiperConfig.from_dict(json.loads(asset.config.read_text())),
        session=ort.InferenceSession(str(asset.model), sess_options=options, providers=["CPUExecutionProvider"]),
        espeak_data_dir=ESPEAK_DATA_DIR, download_dir=Path(scratch))


class PiperCore:
    """One active voice cached across chunks. Entire generator executes under lock."""
    def __init__(self, assets, scratch, *, loader=load_cpu_voice, synthesis_factory=None):
        self.assets = {a.speaker: a for a in assets if a.model}
        self.scratch, self.loader = scratch, loader
        self.synthesis_factory = synthesis_factory
        self.lock = _ESPEAK_LOCK
        self.voice = self.speaker = None
        self.loads = 0

    def speak(self, text, voice, seed=42):
        import numpy as np
        with self.lock:
            if voice not in self.assets:
                raise ValueError("Unknown runnable Piper speaker")
            if not isinstance(text, str) or not text.strip() or len(text) > 1000:
                raise ValueError("Piper text must contain 1–1000 characters")
            if voice != self.speaker:
                self.voice = None  # Release previous model, keeping steady-state RSS bounded.
                self.voice = self.loader(self.assets[voice], self.scratch)
                self.speaker = voice
                self.loads += 1
            if self.synthesis_factory is None:
                from piper import SynthesisConfig
                factory = SynthesisConfig
            else:
                factory = self.synthesis_factory
            # ONNX VITS uses its own random operators; seed is recorded but is not
            # claimed to control those operators. Do not promise bitwise reproducibility.
            chunks = list(self.voice.synthesize(text, factory(**SYNTHESIS)))
            rates = {c.sample_rate for c in chunks}
            if len(rates) != 1:
                raise ValueError("Empty/mixed-rate Piper output")
            samples = np.concatenate([c.audio_float_array for c in chunks])
            if not len(samples) or not np.isfinite(samples).all():
                raise ValueError("Empty/nonfinite Piper output")
            return Render(samples, rates.pop())


class PiperWorker:
    """Persistent owned subprocess, serialized JSON-line requests, CPU only.

    CUDA is deliberately rejected rather than offering an unguarded GPU mode.
    An eventual CUDA implementation must use the shared GPU admission lock.
    """
    def __init__(self, python, models, scratch, *, use_cuda=False, timeout=300, command=None):
        if use_cuda:
            raise ValueError("Piper CUDA is not enabled; CPU only (no unguarded GPU launch)")
        self.python, self.models, self.scratch = Path(python), Path(models), Path(scratch)
        self.timeout, self.command = timeout, command
        self.process = None
        self.lock = threading.Lock()
        self.last_receipt = {}

    def _receive(self):
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            if not selector.select(self.timeout):
                self._close()
                raise RuntimeError("Piper worker timed out; owned worker stopped")
            line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Piper worker exited; no output")
        try:
            return json.loads(line)
        except ValueError:
            raise RuntimeError("Invalid Piper worker response; details redacted") from None

    def _start(self):
        if self.process is not None:
            return
        self.scratch.mkdir(parents=True, exist_ok=True)
        command = self.command or [str(self.python), "-B", "-m", "lnab.services.piper_worker",
                                   "--models", str(self.models), "--scratch", str(self.scratch)]
        env = os.environ.copy()
        # Cloud secrets have no reason to enter a local TTS subprocess.
        for name in list(env):
            if name.endswith(("_KEY", "_TOKEN")):
                env.pop(name)
        env.update(PYTHONPATH=str(Path(__file__).resolve().parents[2]), PYTHONDONTWRITEBYTECODE="1",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True, env=env, bufsize=1)
        if self._receive().get("status") != "ready":
            self._close()
            raise RuntimeError("Piper worker could not initialize; details redacted")

    def speak(self, text, voice, seed=42):
        import numpy as np
        with self.lock:
            self._start()
            request = json.dumps({"text": text, "voice": voice, "seed": seed}, ensure_ascii=False)
            try:
                self.process.stdin.write(request + "\n")
                self.process.stdin.flush()
                row = self._receive()
            except (BrokenPipeError, OSError):
                raise RuntimeError("Piper worker transport failed; details redacted") from None
            if row.get("status") != "ok":
                raise RuntimeError("Piper synthesis failed; details redacted")
            audio = np.frombuffer(base64.b64decode(row.pop("audio")), dtype="<f4").copy()
            self.last_receipt = row
            return Render(audio, row["sample_rate"])

    def _close(self):
        if self.process is not None:
            process, self.process = self.process, None
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            for stream in (process.stdin, process.stdout):
                stream.close()

    def close(self):
        with self.lock:
            self._close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
