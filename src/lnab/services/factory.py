"""Lazy sequential service residency shared by synchronous CLI and durable worker."""
from contextlib import ExitStack
import os

from lnab.config import resolve
from lnab.doctor import env_python
from lnab.services.llm_client import LLMClient
from lnab.services.manager import Service, gpu_lock
from lnab.services.profiles import runtime_environment, text_server_args


class ServicePool:
    def __init__(self, settings, root, work):
        self.settings, self.root, self.work = settings, root, work
        self.stack = ExitStack()
        self.kind = None
        self.client = None
        self.service = None
        self.loads = 0
        self.profile_key = None
        self.registry = None
        self.launch_admission = None

    def configure_registry(self, registry):
        self.registry = registry

    def _services(self):
        if self.registry is None:
            from lnab.providers.registry import load_registry
            self.registry = load_registry(self.root / self.settings.models_registry)
        return self.registry.services

    def __enter__(self):
        return self

    def close(self):
        try:
            if self.client is not None:
                self.client.close()
        finally:
            self.client = None
            try:
                self.stack.close()
            finally:
                self.kind, self.service = None, None
                self.profile_key = None

    def __exit__(self, *_):
        self.close()

    def ensure_model(self, model):
        return self.ensure("llm", profile=model.runtime_profile(), model=model)

    def ensure_openai(self, model):
        from lnab.services.admission import assert_external_stopped
        from lnab.services.openai_client import OpenAIClient, headers_for
        from lnab.storage import data_hash
        services = self._services()
        spec = services[model.service]
        key = data_hash([model.model_dump(mode="json"), spec.model_dump(mode="json")])
        if self.kind == "llm" and key == self.profile_key:
            return self.client
        self.close()
        self.service = None
        self.stack = ExitStack()
        assert_external_stopped(self.root, services,
                                except_id=model.service if spec.lifecycle == "external" else None)
        self.stack.enter_context(gpu_lock())
        try:
            self.client = OpenAIClient(spec, model, self.root)
            if spec.lifecycle == "managed":
                spec.provenance(self.root)  # Binary manifest check before launching.
                args, env = spec.launch.resolve(self.root)
                def ready(client):
                    client.headers.update(headers_for(model.key_env or spec.key_env))
                    return self.client.dialect.ready(client, model.model)
                owned = Service(
                    args, spec.port, self.root, self.work / "services" / f"{model.service}.log", env,
                    ready=ready, ready_timeout_s=spec.ready_timeout_s, base_url=spec.base_url, log_output=False,
                    admission=self.launch_admission)
                owned.trace_meta = {"model_id": model.id, "service_id": model.service}
                self.service = self.stack.enter_context(owned)
                self.loads += 1
            elif not self.client.ready():
                raise RuntimeError(f"External service {model.service} is not ready; nothing launched")
            self.client.verify_version()
            self.kind, self.profile_key = "llm", key
            return self.client
        except BaseException:
            self.close()
            raise

    def ensure(self, kind, *, profile=None, model=None):
        if profile is not None and kind != "llm":
            raise ValueError("Text profiles apply only to LLM services")
        key = profile.key if profile is not None else None
        if model is not None:
            from lnab.storage import data_hash
            key = data_hash([key, model.model, model.model_name, model.version])
        if kind == self.kind and key == self.profile_key:
            return self.client if kind == "llm" else self.service.url
        self.close()
        self.stack = ExitStack()
        from lnab.services.admission import assert_external_stopped
        assert_external_stopped(self.root, self._services())
        self.stack.enter_context(gpu_lock())
        settings, root = self.settings, self.root
        if model is not None:
            settings = settings.model_copy(deep=True)
            settings.llm.model = model.model
            settings.llm.model_id = model.model_name
            settings.llm.revision = model.version
        log = self.work / "services" / f"{kind}.log"
        admission = {"admission": self.launch_admission} if self.launch_admission else {}
        try:
            if kind == "llm":
                args = text_server_args(settings, root, profile)
                env = runtime_environment(settings, root)
                self.service = self.stack.enter_context(Service(args, settings.llm.port, root, log, env,
                                                                **admission))
                self.client = LLMClient(self.service.url, settings.llm.model_id,
                                        thinking=bool(profile and profile.thinking))
            elif kind == "tts":
                if not settings.tts.vieneu_enabled:
                    raise ValueError("VieNeu is retired/disabled; production S8 is not switched")
                if not settings.tts.consent:
                    raise ValueError("Narrator consent is required")
                python = env_python(settings.tts.python_env)
                args = [str(python), "-m", "lnab.services.tts_server",
                        "--model", str(resolve(root, settings.tts.model)),
                        "--codec", str(resolve(root, settings.tts.codec)),
                        "--port", str(settings.tts.port), "--voice-consent",
                        "--sdk-version", settings.tts.sdk_version]
                if settings.tts.enable_clone and not settings.tts.reference:
                    raise ValueError("tts.enable_clone requires an explicit tts.reference")
                if settings.tts.enable_clone and settings.tts.reference:
                    args += ["--enable-clone", "--reference", str(resolve(root, settings.tts.reference))]
                env = {"PYTHONPATH": str(root / "src"), "PATH": f"{python.parent}:{os.environ['PATH']}",
                       "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "HF_HUB_DISABLE_TELEMETRY": "1", "CUDA_VISIBLE_DEVICES": "0"}
                self.service = self.stack.enter_context(Service(args, settings.tts.port, root, log, env,
                                                                **admission))
            else:
                raise ValueError(f"Unknown service kind: {kind}")
            self.kind = kind
            self.profile_key = key
            self.loads += 1
        except BaseException:
            self.close()
            raise
        return self.client if kind == "llm" else self.service.url
