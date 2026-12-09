"""Synthetic V5 tests. No GPU, downloads, real books or model services."""
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from typer.testing import CliRunner

from lnab import context_benchmark as bench, context_workloads as workloads
from lnab.cli import app
from lnab.config import load_config
from lnab.services.llm_client import LLMClient
from lnab.services.profiles import LLMProfile, text_server_args
from lnab.storage import ArtifactConflict

ROOT = Path(__file__).resolve().parents[1]


def settings():
    return load_config(ROOT / "config/default.yaml")[0]


def test_explicit_profiles_and_no_projector():
    s = settings()
    for size in bench.CONTEXTS:
        profile = LLMProfile(context=size, purpose="benchmark")
        args = text_server_args(s, ROOT, profile)
        assert args[args.index("--ctx-size") + 1] == str(size)
        assert args[args.index("--parallel") + 1] == "1"
        assert args[args.index("--fit") + 1] == "off"
        assert args[args.index("--reasoning") + 1] == "off"
        assert "--mmproj" not in args and "--no-mmproj" in args
        assert "--no-context-shift" in args and "--no-cache-prompt" in args
    assert LLMProfile(context=8192).key != LLMProfile(context=16384).key
    assert LLMProfile(purpose="analysis").key != LLMProfile(purpose="analysis", thinking=True).key
    with pytest.raises(ValueError, match="Thinking"):
        LLMProfile(thinking=True)
    with pytest.raises(ValueError, match="ubatch"):
        LLMProfile(batch=256, ubatch=512)
    assert settings().llm.context == 8192  # Legacy production defaults remain frozen.


def test_profile_pool_restarts_on_context_or_reasoning_change(tmp_path, monkeypatch):
    from lnab.services import factory
    events = []

    class Service:
        url = "http://127.0.0.1:18081"

        def __init__(self, args, *a):
            self.args = args

        def __enter__(self):
            events.append(("start", self.args))
            return self

        def __exit__(self, *a):
            events.append(("stop", self.args))

    monkeypatch.setattr(factory, "Service", Service)
    monkeypatch.setattr(factory, "gpu_lock", lambda: nullcontext())
    monkeypatch.setattr(factory, "runtime_environment", lambda *a: {})
    with factory.ServicePool(settings(), ROOT, tmp_path) as pool:
        p = LLMProfile()
        first = pool.ensure("llm", profile=p)
        assert pool.ensure("llm", profile=p) is first
        pool.ensure("llm", profile=LLMProfile(context=16384))
        pool.ensure("llm", profile=LLMProfile(context=16384, purpose="analysis", thinking=True))
        assert pool.loads == 3 and pool.client.thinking
        with pytest.raises(ValueError):
            pool.ensure("tts", profile=p)
    assert [event[0] for event in events] == ["start", "stop"] * 3


@pytest.mark.parametrize("thinking", [False, True])
def test_reasoning_template_payload_and_separate_content(thinking):
    def handle(request):
        payload = json.loads(request.content)
        if request.url.path != "/tokenize":
            assert payload["chat_template_kwargs"]["enable_thinking"] is thinking
        if request.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "templated prompt"})
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1, 2, 3]})
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {
                "content": '{"answer": "valid"}', "reasoning_content": "bounded reasoning" if thinking else ""}}],
            "usage": {"completion_tokens": 30}, "timings": {"predicted_per_second": 50}})
    client = LLMClient("http://127.0.0.1:12345", "synthetic", thinking=thinking)
    client.client.close()
    client.client = httpx.Client(base_url="http://127.0.0.1:12345", transport=httpx.MockTransport(handle))
    assert client.prompt_tokens("system", "data") == 3
    assert client.chat("system", "data")["output"] == {"answer": "valid"}
    client.close()


def test_off_profile_rejects_reasoning_and_raw_preserves_truncation():
    def handle(request):
        return httpx.Response(200, json={"choices": [{
            "finish_reason": "length", "message": {"content": '{"incomplete":', "reasoning_content": "unexpected"}}]})
    client = LLMClient("http://127.0.0.1:12345", "synthetic")
    client.client.close()
    client.client = httpx.Client(base_url="http://127.0.0.1:12345", transport=httpx.MockTransport(handle))
    assert client.request("system", "data")["finish_reason"] == "length"
    with pytest.raises(ValueError, match="Incomplete"):
        client.chat("system", "data")
    client.client.close()


class Client:
    model = "synthetic"
    thinking = False

    def __init__(self, context=8192):
        self.context = context
        self.client = self
        self.calls = 0

    def prompt_tokens(self, prompt, text):
        return len(prompt) // 4 + len(text) // 4 + 20

    def request(self, prompt, text, **kwargs):
        self.calls += 1
        source = json.loads(text)["source"]
        analysis = prompt == workloads.INSTRUCTIONS["analysis"]
        key = "speakers" if analysis else "segments"
        data = {key: {s: "narrator" if analysis else "Mira mở cửa lúc 7:15." for s in source},
                "needles": workloads.NEEDLES}
        return {"content": json.dumps(data), "reasoning": "", "finish_reason": "stop",
                "usage": {"prompt_tokens": self.prompt_tokens(prompt, text), "completion_tokens": 120},
                "timings": {"cache_n": 0}, "seconds": 2.0,
                "prompt_tokens_per_second": 1500, "decode_tokens_per_second": 60}

    def get(self, path):
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: [{"n_ctx": self.context}])

    def post(self, *args, **kwargs):
        return SimpleNamespace(status_code=400, text="context exceeded")


def test_fixed_workload_identical_and_near_capacity_bounded():
    client = Client()
    for kind in workloads.INSTRUCTIONS:
        fixed = [workloads.build(client, kind, size) for size in bench.CONTEXTS]
        assert fixed[0] == fixed[1] == fixed[2]
        for size in bench.CONTEXTS:
            task = workloads.build(client, kind, size, near=True)
            assert size * .85 <= task["prompt_tokens"] <= size - 1024
            bench.preflight(task, size)
            assert not workloads.validate(task, client.request(task["prompt"], task["text"]))
            task["prompt_tokens"] = size
            with pytest.raises(ValueError, match="shrink"):
                bench.preflight(task, size)


@pytest.mark.parametrize("size", bench.CONTEXTS)
def test_pass_budget_totals(size):
    for row in bench.budgets(size).values():
        assert sum(row.values()) == size
    with pytest.raises(ValueError):
        bench.budgets(12000)


def test_benchmark_checkpoint_integrity_and_atomic_recovery(tmp_path, monkeypatch):
    store = bench.BenchStore(tmp_path / "bench")
    store.save("test.json", {"valid": 1})
    before = (store.root / "test.json").stat().st_mtime_ns
    store.save("test.json", {"valid": 1})
    assert (store.root / "test.json").stat().st_mtime_ns == before
    original = bench.atomic_write

    def crash(path, payload):
        original(path, payload)
        if path.name == "second.json":
            raise RuntimeError("checkpoint crash after publication")

    with monkeypatch.context() as m:
        m.setattr(bench, "atomic_write", crash)
        with pytest.raises(RuntimeError):
            store.save("second.json", {"recover": True})
    recovered = bench.BenchStore(store.root)
    assert recovered.read("second.json") == {"recover": True}
    with pytest.raises(ArtifactConflict):
        recovered.save("test.json", {"valid": 2})
    with pytest.raises(ArtifactConflict, match="escapes"):
        recovered.read("../outside.json")
    (store.root / "test.json").write_text('{"manual": true}')
    with pytest.raises(ArtifactConflict, match="edited"):
        bench.BenchStore(store.root)


def test_profile_measurements_resume_without_service_load(tmp_path, monkeypatch):
    clients = []

    class Pool:
        def __init__(self, *args):
            self.service = None

        def __enter__(self):
            return self

        def ensure(self, kind, *, profile):
            client = Client(profile.context)
            clients.append(client)
            self.service = SimpleNamespace(process=SimpleNamespace(pid=123),
                                           load_seconds=1.5, args=["synthetic"])
            return client

        def close(self):
            self.service = None

        def __exit__(self, *args):
            self.close()

    class Sampler:
        def __init__(self, *args):
            self.samples = [1, 2]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def report(self, *args, **kwargs):
            return {"min_free_mib": 5000, "peak_total_mib": 9000,
                    "peak_service_process_mib": 8500, "peak_process_rss_mib": 6000,
                    "min_available_ram_mib": 20000, "errors": []}

    monkeypatch.setattr(bench, "ServicePool", Pool)
    monkeypatch.setattr(bench, "MemorySampler", Sampler)
    store = bench.BenchStore(tmp_path)
    profile = LLMProfile(purpose="benchmark")
    result = bench.measure_profile(store, settings(), ROOT, profile, 2)
    assert result["status"] == "pass" and len(result["requests"]) == 18
    assert clients[0].calls == 18
    assert bench.measure_profile(store, settings(), ROOT, profile, 2) == result
    assert len(clients) == 1
    assert result["fixed"]["warm_requests"] == 6


def test_recommendation_rejects_failed_or_low_headroom():
    def candidate(context, status="pass", free=4000):
        p = LLMProfile(context=context, purpose="benchmark")
        return {"profile": p.model_dump(), "profile_key": p.key, "status": status,
                "memory": {"min_free_mib": free}}
    assert bench.recommendation([candidate(8192), candidate(32768, free=3000)])["profile"]["context"] == 8192
    assert bench.recommendation([candidate(8192, status="fail")]) is None


def test_context_cli_help_no_model_access():
    result = CliRunner().invoke(app, ["benchmark-context-window", "--help"])
    assert result.exit_code == 0 and "--fresh" in result.output
