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


class TTS(StrictModel):
    model: str
    codec: str
    reference: str
    python_env: str = "lnab-tts"
    backend: Literal["pytorch"] = "pytorch"
    port: int = Field(18082, ge=1024, le=65535)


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


def load_config(path: Path) -> tuple[Settings, Path]:
    path = path.resolve()
    root = path.parent.parent
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Settings.model_validate(data), root


def resolve(root: Path, path: str) -> Path:
    return (root / Path(path).expanduser()).resolve()
