"""Validated configuration; default relative paths resolve against the repository."""
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
import yaml


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Paths(StrictModel):
    models: str = "./models"
    work: str = "./work"
    voices: str = "./voices"


class LLM(StrictModel):
    runtime: Literal["llama.cpp"] = "llama.cpp"
    model_id: str = "qwen3.5-9b"
    model: str
    projector: str
    executable: str
    cuda_libraries: str
    context: int = Field(8192, ge=2048)
    port: int = Field(18081, ge=1024, le=65535)
    temperature: float = Field(0.25, ge=0, le=1)
    revision: str = "3885219b6810b007914f3a7950a8d1b469d598a5"
    quant: str = "Q4_K_M"
    runtime_revision: str = "b13069"


class TTS(StrictModel):
    model: str
    codec: str
    reference: str | None = None
    voice: str | None = None
    enable_clone: bool = False
    sdk_version: str = "3.8.5"
    python_env: str = "lnab-tts"
    backend: Literal["pytorch"] = "pytorch"
    port: int = Field(18082, ge=1024, le=65535)
    revision: str = "61b85e3d937fbbacb387714180e8182823512523"
    codec_revision: str = "6aa02b01e445cc585582cf0ba480bc3ea6c8dd68"
    max_chars: int = Field(220, ge=40, le=500)
    temperature: float = Field(0.8, gt=0, le=2)
    seed: int = 42
    retries: int = Field(2, ge=0, le=5)
    consent: bool = True  # Presets permitted; local cloning still needs enable_clone.
    min_chars_per_second: float = Field(1.0, gt=0)
    max_chars_per_second: float = Field(45.0, gt=0)
    # Optional per-request voice: preset name/dict or local reference clip spec.
    # None uses tts.voice; neither set means S8 refuses (no narrator default).
    voice_spec: dict | str | None = None


class Translation(StrictModel):
    chunk_tokens: int = Field(1100, ge=100, le=2500)
    context_segments: int = Field(2, ge=1, le=2)
    max_output_tokens: int = Field(4096, ge=512, le=6000)
    output_expansion: float = Field(1.5, ge=1.3, le=3)
    safety_tokens: int = Field(512, ge=256)
    retries: int = Field(2, ge=0, le=5)
    seed: int = 42
    glossary: str = "config/glossary.yaml"


class Audio(StrictModel):
    sentence_pause_ms: int = Field(250, ge=0, le=5000)
    paragraph_pause_ms: int = Field(600, ge=0, le=5000)
    scene_pause_ms: int = Field(1200, ge=0, le=10000)
    lufs: float = Field(-16, ge=-30, le=-10)
    bitrate: str = "128k"


class Doctor(StrictModel):
    pdf: str | None = None
    page: int = Field(11, ge=1)
    dpi: int = Field(200, ge=72, le=400)
    repeats: int = Field(3, ge=1, le=10)
    consent: bool = False


class TextPipeline(StrictModel):
    min_text_chars: int = Field(30, ge=1)
    max_segment_chars: int = Field(1800, ge=100, le=20000)
    heading_pattern: str = (
        r"(?i)^(?:chapter\s+(?:\d+|[ivxlcdm]+|one|two|three|four|five|six|seven|"
        r"eight|nine|ten|eleven|twelve)\b.*|prologue\b.*|epilogue\b.*|"
        r"afterword\b.*|commentary\b.*|interlude\b.*)$"
    )


class Settings(StrictModel):
    paths: Paths = Paths()
    llm: LLM
    tts: TTS
    doctor: Doctor = Doctor()
    text: TextPipeline = TextPipeline()
    translate: Translation = Translation()
    audio: Audio = Audio()
    models_registry: str = "config/models.yaml"


def load_config(path: Path) -> tuple[Settings, Path]:
    path = path.resolve()
    root = path.parent.parent
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Settings.model_validate(data), root


def resolve(root: Path, path: str) -> Path:
    return (root / Path(path).expanduser()).resolve()
