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

    def __enter__(self):
        return self

    def close(self):
        if self.client is not None:
            self.client.close()
            self.client = None
        self.stack.close()
        self.kind, self.service = None, None
        self.profile_key = None

    def __exit__(self, *_):
        self.close()

    def ensure_model(self, model):
        return self.ensure("llm", profile=model.runtime_profile(), model=model)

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
        self.stack.enter_context(gpu_lock())
        settings, root = self.settings, self.root
        if model is not None:
            settings = settings.model_copy(deep=True)
            settings.llm.model = model.model
            settings.llm.model_id = model.model_name
            settings.llm.revision = model.version
        log = self.work / "services" / f"{kind}.log"
        try:
            if kind == "llm":
                args = text_server_args(settings, root, profile)
                env = runtime_environment(settings, root)
                self.service = self.stack.enter_context(Service(args, settings.llm.port, root, log, env))
                self.client = LLMClient(self.service.url, settings.llm.model_id,
                                        thinking=bool(profile and profile.thinking))
            elif kind == "tts":
                if not settings.tts.consent:
                    raise ValueError("Narrator consent is required")
                python = env_python(settings.tts.python_env)
                args = [str(python), "-m", "lnab.services.tts_server",
                        "--model", str(resolve(root, settings.tts.model)),
                        "--codec", str(resolve(root, settings.tts.codec)),
                        "--reference", str(resolve(root, settings.tts.reference)),
                        "--port", str(settings.tts.port), "--voice-consent"]
                env = {"PYTHONPATH": str(root / "src"), "PATH": f"{python.parent}:{os.environ['PATH']}",
                       "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "HF_HUB_DISABLE_TELEMETRY": "1", "CUDA_VISIBLE_DEVICES": "0"}
                self.service = self.stack.enter_context(Service(args, settings.tts.port, root, log, env))
            else:
                raise ValueError(f"Unknown service kind: {kind}")
            self.kind = kind
            self.profile_key = key
            self.loads += 1
        except BaseException:
            self.close()
            raise
        return self.client if kind == "llm" else self.service.url
