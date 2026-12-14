"""Explicit text-only llama.cpp profiles, independent of production book state."""
import json
import os
from pathlib import Path
import subprocess
from typing import Literal

from pydantic import Field, model_validator

from lnab.config import StrictModel, resolve
from lnab.storage import atomic_write, data_hash

STAGE_VERSION = 1


class LLMProfile(StrictModel):
    model_config = {"frozen": True}

    context: int = Field(8192, ge=2048, le=2097152)
    purpose: Literal["translation", "analysis", "benchmark"] = "translation"
    thinking: bool = False
    reasoning_budget: int = Field(256, ge=1, le=1024)
    batch: int = Field(2048, ge=1)
    ubatch: int = Field(512, ge=1)
    threads: int = Field(8, ge=1)
    cache_k: Literal["f16", "q8_0"] = "f16"
    cache_v: Literal["f16", "q8_0"] = "f16"
    flash_attention: Literal["on"] = "on"

    @model_validator(mode="after")
    def safe(self):
        if self.thinking and self.purpose == "translation":
            raise ValueError("Thinking is allowed only in analysis/benchmark profiles")
        if self.ubatch > self.batch:
            raise ValueError("ubatch exceeds logical batch")
        return self

    @property
    def key(self):
        return data_hash({"stage_version": STAGE_VERSION, **self.model_dump()})


def runtime_environment(settings, root):
    from lnab.doctor import env_python
    executable = resolve(root, settings.llm.executable)
    python = env_python("lnab-llm")
    return {"PATH": f"{python.parent}:{os.environ['PATH']}",
            "LD_LIBRARY_PATH": f"{executable.parent}:{resolve(root, settings.llm.cuda_libraries)}",
            "CUDA_VISIBLE_DEVICES": "0"}


def text_server_args(settings, root, profile=None):
    llm = settings.llm
    args = [str(resolve(root, llm.executable)), "--model", str(resolve(root, llm.model)),
            "--alias", llm.model_id, "--host", "127.0.0.1", "--port", str(llm.port),
            "--ctx-size", str(profile.context if profile else llm.context),
            "--n-gpu-layers", "99", "--parallel", "1", "--jinja",
            "--reasoning", "on" if profile and profile.thinking else "off",
            "--perf", "--no-ui", "--offline"]
    if profile:
        args += ["--batch-size", str(profile.batch), "--ubatch-size", str(profile.ubatch),
                 "--threads", str(profile.threads), "--threads-batch", str(profile.threads),
                 "--cache-type-k", profile.cache_k, "--cache-type-v", profile.cache_v,
                 "--flash-attn", profile.flash_attention, "--fit", "off",
                 "--no-mmproj", "--no-context-shift", "--no-cache-prompt", "--cache-ram", "0",
                 "--reasoning-format", "deepseek", "--chat-template-kwargs",
                 json.dumps({"enable_thinking": profile.thinking}, separators=(",", ":"))]
        if profile.thinking:
            args += ["--reasoning-budget", str(profile.reasoning_budget)]
    return args


def inspect_runtime(settings, root, out: Path):
    """Read installed help/version, recording evidence without loading weights."""
    env = {**os.environ, **runtime_environment(settings, root)}
    executable = str(resolve(root, settings.llm.executable))
    evidence = {}
    for option, name in (("--help", "help"), ("--version", "version")):
        response = subprocess.run([executable, option], env=env, text=True,
                                  capture_output=True, timeout=30, check=True)
        evidence[name] = response.stdout + response.stderr
        atomic_write(out / f"llama-{name}.txt", evidence[name])
    required = ("--ctx-size", "--parallel", "--reasoning", "--reasoning-budget",
                "--reasoning-format", "--chat-template-kwargs", "--batch-size", "--ubatch-size",
                "--cache-type-k", "--cache-type-v", "--flash-attn", "--fit", "--no-mmproj",
                "--no-context-shift", "--no-cache-prompt", "--cache-ram")
    missing = [flag for flag in required if flag not in evidence["help"]]
    if missing:
        raise RuntimeError(f"Installed runtime lacks required flags: {missing}")
    return {"version": evidence["version"].strip(), "help_hash": data_hash(evidence["help"]),
            "verified_flags": list(required), "artifacts": str(out)}
