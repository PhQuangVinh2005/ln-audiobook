"""Additive local HTTP service declarations; no process/network activity on load."""
import ipaddress
import os
from pathlib import Path
import re
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, model_validator

from lnab.config import StrictModel
from lnab.storage import data_hash, file_hash


class RuntimeManifest(StrictModel):
    binary_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    build_string: str = Field(min_length=1)


class Launch(StrictModel):
    argv: list[str] = Field(min_length=1)
    env: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def safe(self):
        if any(not isinstance(s, str) or "\0" in s for s in self.argv):
            raise ValueError("Launch argv must contain strings without NULs, never a shell command")
        if not self.argv[0] or any(not k.isidentifier() for k in self.env):
            raise ValueError("Invalid launch executable/environment name")
        if Path(self.argv[0]).name in {"sh", "bash", "zsh", "fish", "cmd", "powershell"}:
            raise ValueError("Shell launchers are not permitted")
        for key, value in self.env.items():
            if "\0" in value or re.search(r"(?:API_KEY|TOKEN|SECRET|PASSWORD)$", key) and not re.fullmatch(
                    r"\$\{[A-Za-z_][A-Za-z0-9_]*\}", value):
                raise ValueError("Secret launch environment values must be environment-variable references")
        return self

    def resolve(self, root):
        def expand(value):
            value = value.replace("{root}", str(root))
            def variable(match):
                name = match[1]
                if name not in os.environ:
                    raise ValueError(f"Required launch environment variable {name} is unset")
                return os.environ[name]
            return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", variable, value)
        argv = [expand(s) for s in self.argv]
        # All other arguments stay exactly as declared, interpreted with cwd=root.
        argv[0] = str((root / argv[0]).resolve())
        return argv, {key: expand(value) for key, value in self.env.items()}


class ServiceSpec(StrictModel):
    dialect: Literal["llamacpp", "vllm", "generic"]
    base_url: str
    lifecycle: Literal["managed", "external"]
    allow_network: bool = False
    ready_timeout_s: float = Field(default=240, gt=0, le=3600)
    launch: Launch | None = None
    key_env: str | None = None
    runtime_manifest: RuntimeManifest | None = None
    # Opt-in compatibility only; standard json_schema is the new-path default.
    schema_format: Literal["standard", "llama_legacy"] = "standard"
    extra_body: dict = Field(default_factory=dict)
    tokenizer: str | None = None
    thinking_control: Literal["template", "none"] = "template"

    @model_validator(mode="after")
    def safe(self):
        url = urlsplit(self.base_url)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
                or url.password is not None or "?" in self.base_url or "#" in self.base_url
                or url.path not in {"", "/"}):
            raise ValueError("Service base_url must be a server root without credentials, query, fragment or /v1")
        try:
            port = url.port
        except ValueError as exc:
            raise ValueError("Invalid service port") from exc
        if port is not None and not 1 <= port <= 65535:
            raise ValueError("Invalid service port")
        try:
            loopback = ipaddress.ip_address(url.hostname).is_loopback
        except ValueError:
            loopback = url.hostname.lower() == "localhost"
        if not loopback and not self.allow_network:
            raise ValueError("Non-loopback services require explicit allow_network: true")
        if self.lifecycle == "managed" and self.launch is None:
            raise ValueError("Managed service requires launch argv")
        if self.lifecycle == "external" and self.launch is not None:
            raise ValueError("External service cannot declare a launch command")
        if self.key_env and not self.key_env.isidentifier():
            raise ValueError("key_env must name an environment variable")
        if self.schema_format == "llama_legacy" and self.dialect != "llamacpp":
            raise ValueError("Legacy schema envelope is llama-only")
        if self.thinking_control == "none" and self.dialect != "generic":
            raise ValueError("llamacpp/vllm require the explicit thinking template control")
        protected = {"model", "messages", "temperature", "seed", "max_tokens", "response_format",
                     "chat_template_kwargs", "stream", "headers", "api_key", "authorization"}
        if protected & self.extra_body.keys():
            raise ValueError("extra_body cannot override model, inputs, sampling, thinking or schema")
        self.base_url = self.base_url.rstrip("/")
        return self

    @property
    def host(self):
        return urlsplit(self.base_url).hostname

    @property
    def port(self):
        url = urlsplit(self.base_url)
        return url.port or (443 if url.scheme == "https" else 80)

    def provenance(self, root):
        result = self.model_dump(mode="json", exclude={"key_env", "launch"})
        if self.launch:
            # Hash declarations, NOT expanded secrets or the ambient environment.
            result["launch_argv_hash"] = data_hash(self.launch.argv)
            result["launch_env_hash"] = data_hash(self.launch.env)
            if self.runtime_manifest is None or not self.runtime_manifest.binary_sha256:
                raise ValueError("Pin managed runtime_manifest binary_sha256 and build_string before inference")
            binary = Path(self.launch.argv[0].replace("{root}", str(root)))
            binary = (root / binary).resolve()
            if not binary.is_file() or file_hash(binary) != self.runtime_manifest.binary_sha256:
                raise ValueError("Managed runtime binary differs from its pinned manifest")
        if self.tokenizer:
            folder = root / self.tokenizer
            files = [folder / name for name in ("tokenizer.json", "tokenizer_config.json",
                "special_tokens_map.json", "chat_template.jinja", "vocab.json", "merges.txt", "config.json",
                "tokenizer.model", "spiece.model", "added_tokens.json")
                     if (folder / name).is_file()]
            if not files:
                raise ValueError("Configured local tokenizer directory has no tokenizer metadata")
            result["tokenizer_files"] = {p.name: file_hash(p) for p in files}
        return result
