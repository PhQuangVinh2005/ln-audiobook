"""Lazy sequential service residency shared by synchronous CLI and durable worker."""
from contextlib import ExitStack
import os

from lnab.config import resolve
from lnab.doctor import env_python
from lnab.services.llm_client import LLMClient
from lnab.services.manager import Service, gpu_lock


class ServicePool:
    def __init__(self, settings, root, work):
        self.settings, self.root, self.work = settings, root, work
        self.stack = ExitStack()
        self.kind = None
        self.client = None
        self.service = None
        self.loads = 0

    def __enter__(self):
        return self

    def close(self):
        if self.client is not None:
            self.client.close()
            self.client = None
        self.stack.close()
        self.kind, self.service = None, None

    def __exit__(self, *_):
        self.close()

    def ensure(self, kind):
        if kind == self.kind:
            return self.client if kind == "llm" else self.service.url
        self.close()
        self.stack = ExitStack()
        self.stack.enter_context(gpu_lock())
        settings, root = self.settings, self.root
        log = self.work / "services" / f"{kind}.log"
        try:
            if kind == "llm":
                executable = resolve(root, settings.llm.executable)
                python = env_python("lnab-llm")
                args = [str(executable), "--model", str(resolve(root, settings.llm.model)),
                        "--alias", settings.llm.model_id, "--host", "127.0.0.1",
                        "--port", str(settings.llm.port), "--ctx-size", str(settings.llm.context),
                        "--n-gpu-layers", "99", "--parallel", "1", "--jinja",
                        "--reasoning", "off", "--perf", "--no-ui", "--offline"]
                env = {"PATH": f"{python.parent}:{os.environ['PATH']}",
                       "LD_LIBRARY_PATH": f"{executable.parent}:{resolve(root, settings.llm.cuda_libraries)}",
                       "CUDA_VISIBLE_DEVICES": "0"}
                self.service = self.stack.enter_context(Service(args, settings.llm.port, root, log, env))
                self.client = LLMClient(self.service.url, settings.llm.model_id)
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
            self.loads += 1
        except BaseException:
            self.close()
            raise
        return self.client if kind == "llm" else self.service.url
