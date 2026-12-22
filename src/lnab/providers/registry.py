"""Strict model/role registry. Credentials are never configuration values."""
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, model_validator
import yaml

from lnab.config import StrictModel
from lnab.storage import data_hash, file_hash
from lnab.services.profiles import LLMProfile
from lnab.services.specs import ServiceSpec


class Sampling(StrictModel):
    temperature: float = Field(0, ge=0, le=2)
    retry_temperature: float = Field(.15, ge=0, le=2)
    seed: int = 42


class Price(StrictModel):
    input: Decimal = Field(ge=0, allow_inf_nan=False)
    output: Decimal = Field(ge=0, allow_inf_nan=False)


# Owned by the pipeline (budget, routing, retries, validation); never overridable.
RESERVED_REQUEST_FIELDS = {"model", "messages", "max_tokens", "temperature", "response_format",
                           "stream", "stream_options", "n"}


class Model(StrictModel):
    id: str
    provider: Literal["llamacpp", "local_openai", "openai_compatible", "anthropic", "gemini"]
    model: str
    model_name: str = ""
    version: str
    context_size: int = Field(ge=2048)
    max_output: int = Field(ge=128)
    structured_output: Literal["json_schema", "json_mode", "prompt_only"]
    thinking_support: bool = False
    thinking: bool = False
    sampling: Sampling = Field(default_factory=Sampling)
    profile: dict = Field(default_factory=dict)
    overlay: str | None = None
    base_url: str | None = None
    key_env: str | None = None
    cost_per_million: Price | None = None
    data_policy: str | None = None
    verified: bool = False
    service: str | None = None
    weights: str | None = None
    weights_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    quant: str | None = None
    # OpenAI-compatible APIs only; local identities never include these.
    request_extra: dict = Field(default_factory=dict)  # Vendor fields, sent verbatim.
    timeout_s: int = Field(600, ge=10, le=3600)  # Whole reply, or longest silence when streaming.
    # Network retries per call (after the first attempt); exponential, jittered, capped, Retry-After honoured.
    max_retries: int = Field(5, ge=0, le=12)
    backoff_s: float = Field(5, gt=0, le=600)
    backoff_cap_s: float = Field(120, gt=0, le=3600)
    stream: bool = False  # Transport only: avoids gateway cut-offs on long replies.
    schema_refs: bool = False  # Send repeated subschemas once, through $defs.
    schema_counted: bool = True  # False only if measured: response_format is not billed/counted.

    @model_validator(mode="after")
    def safe(self):
        if self.thinking and not self.thinking_support:
            raise ValueError("Thinking requested on a model without thinking support")
        if self.max_output + max(256, self.context_size // 16) >= self.context_size:
            raise ValueError("Model output/reserve leave no input budget")
        if self.provider != "openai_compatible" and (
                self.request_extra or self.stream or self.schema_refs or not self.schema_counted):
            raise ValueError("request_extra/schema controls apply only to openai_compatible models")
        reserved = RESERVED_REQUEST_FIELDS & set(self.request_extra)
        if reserved:
            raise ValueError(f"request_extra cannot override pipeline fields: {sorted(reserved)}")
        if self.provider == "local_openai":
            if not self.service or self.base_url is not None:
                raise ValueError("local_openai requires a service reference, not a model base_url")
            if self.key_env and not self.key_env.isidentifier():
                raise ValueError("key_env must name an environment variable")
            self.model_name = self.model_name or self.model
        elif not self.model_name:
            raise ValueError("Legacy/API models require model_name")
        if self.provider not in {"llamacpp", "local_openai"}:
            if not all((self.base_url, self.key_env, self.cost_per_million, self.data_policy)):
                raise ValueError("API models require endpoint, key_env, verified prices and data_policy")
            url = urlsplit(self.base_url)
            if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
                raise ValueError("API endpoint must be HTTPS without embedded credentials/query")
            if not self.key_env.isidentifier():
                raise ValueError("key_env must name an environment variable, never contain a key")
        return self

    def runtime_profile(self):
        return LLMProfile(context=self.context_size, purpose="analysis" if self.thinking else "translation",
                          thinking=self.thinking, **self.profile)

    def provenance(self, root, *, service=None):
        result = {"registry_id": self.id, "provider": self.provider, "model": self.model,
                  "model_name": self.model_name, "model_version": self.version,
                  "profile": self.runtime_profile().model_dump(), "structured_output": self.structured_output,
                  "sampling": self.sampling.model_dump(), "max_output": self.max_output}
        if self.provider == "local_openai":
            if service is None:
                raise ValueError("Local model provenance requires its selected service")
            result.update(service_id=self.service, served_name=self.model, quant=self.quant,
                          service=service.provenance(root))
            if self.weights:
                path = root / self.weights
                if not path.is_file():
                    raise ValueError("Configured local weights are unavailable")
                digest = file_hash(path)
                if self.weights_sha256 and digest != self.weights_sha256:
                    raise ValueError("Local weights differ from their pinned SHA256")
                result["weights_sha256"] = digest
        elif self.provider != "llamacpp":
            result.update(base_url=self.base_url, data_policy=self.data_policy, verified=self.verified,
                          cost_per_million=self.cost_per_million.model_dump(mode="json"))
            if self.provider == "openai_compatible":
                result.update(thinking=self.thinking, request_extra=self.request_extra,
                              schema_refs=self.schema_refs, schema_counted=self.schema_counted)
        if self.provider == "llamacpp" and (root / self.model).is_file():
            result["model_sha256"] = file_hash(root / self.model)
        if self.overlay:
            result["overlay_sha256"] = file_hash(root / self.overlay)
        return result


class Fallback(StrictModel):
    mode: Literal["off", "manual", "on_failure"] = "off"
    model: str | None = None
    after_failures: int = Field(3, ge=1, le=20)
    cost_cap: Decimal | None = Field(default=None, gt=0, allow_inf_nan=False)

    @model_validator(mode="before")
    @classmethod
    def yaml_off(cls, data):
        if isinstance(data, dict) and data.get("mode") is False:
            return {**data, "mode": "off"}  # PyYAML's YAML-1.1 "off" scalar.
        return data

    @model_validator(mode="after")
    def enabled(self):
        if self.mode == "on_failure" and (not self.model or self.cost_cap is None):
            raise ValueError("on_failure requires a fallback model AND explicit cost cap")
        return self


class Role(StrictModel):
    model: str
    fallback: Fallback = Field(default_factory=Fallback)


class Registry(StrictModel):
    models: list[Model]
    roles: dict[str, Role]
    services: dict[str, ServiceSpec] = Field(default_factory=dict)
    # Speech is isolated from translation roles and production S8.
    speech: dict[str, "SpeechProfile"] = Field(default_factory=dict)

    @model_validator(mode="after")
    def references(self):
        ids = {m.id for m in self.models}
        if len(ids) != len(self.models):
            raise ValueError("Duplicate model registry ID")
        if set(self.roles) != {"analysis", "translation", "refine", "review"}:
            raise ValueError("Registry must map analysis/translation/refine/review roles")
        if any(r.model not in ids or r.fallback.model and r.fallback.model not in ids
               for r in self.roles.values()):
            raise ValueError("Role references an unknown model ID")
        if any(m.provider == "local_openai" and m.service not in self.services for m in self.models):
            raise ValueError("Local model references an unknown service")
        for model in self.models:
            if model.provider != "local_openai":
                continue
            service = self.services[model.service]
            if service.dialect != "llamacpp" or not service.launch:
                continue
            args = service.launch.argv
            profile = model.runtime_profile()
            for flag, expected in (("--ctx-size", str(model.context_size)),
                                   ("--cache-type-k", profile.cache_k), ("--cache-type-v", profile.cache_v)):
                values = [args[n+1] for n, arg in enumerate(args[:-1]) if arg == flag]
                values += [arg.split("=", 1)[1] for arg in args if arg.startswith(flag + "=")]
                if values != [expected]:
                    raise ValueError(f"{model.id}: launch {flag} must equal model profile ({expected})")
        return self

    def entry(self, model_id):
        return next(m for m in self.models if m.id == model_id)

    def fingerprint(self, role, root):
        selected = self.roles[role]
        def provenance(mid):
            model = self.entry(mid)
            return model.provenance(root, service=self.services[model.service]) if model.provider == "local_openai" else (
                model.provenance(root))
        return {"primary": provenance(selected.model),
                "fallback_policy": selected.fallback.model_dump(mode="json"),
                "fallback": provenance(selected.fallback.model)
                if selected.fallback.mode != "off" and selected.fallback.model else None}


@dataclass(frozen=True)
class Budget:
    context: int
    input: int
    output: int
    reserve: int
    planned_input: int

    @classmethod
    def from_model(cls, model):
        reserve = max(256, model.context_size // 16)
        input_tokens = model.context_size - model.max_output - reserve
        feedback = min(1024, input_tokens // 16)
        return cls(model.context_size, input_tokens, model.max_output, reserve, input_tokens - feedback)


def load_registry(path, overrides=(), *, local_path=None, use_local=True):
    from lnab.local_config import LocalOverrides, deep_merge
    data = yaml.safe_load(path.read_text())
    if use_local:
        local = LocalOverrides(local_path or path.parent / "local.yaml").read().get("registry", {})
        if "models" in local:
            changes = local["models"]
            if not isinstance(changes, dict) or set(changes) - {m["id"] for m in data["models"]}:
                raise ValueError("Local model overrides must map existing registry IDs")
            data["models"] = [deep_merge(m, changes.get(m["id"], {})) for m in data["models"]]
        for key in set(local) - {"models"}:
            if key not in {"speech", "services", "roles"}:
                raise ValueError("Unknown local registry override")
            data[key] = deep_merge(data.get(key, {}), local[key])
    registry = Registry.model_validate(data)
    for override in overrides:
        role, separator, model = override.partition("=")
        if not separator or role not in registry.roles or model not in {m.id for m in registry.models}:
            raise ValueError("Model override must be ROLE=known-model-id")
        registry.roles[role].model = model
    return registry


def registry_key(registry, role, root):
    return data_hash(registry.fingerprint(role, root))


# Import after the text models: speech does not depend on this module.
from lnab.providers.speech import SpeechProfile  # noqa: E402

Registry.model_rebuild()
