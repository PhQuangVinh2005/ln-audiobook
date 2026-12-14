"""Synthetic services/dialects/identity tests. Never install or load a GPU model."""
from contextlib import nullcontext
import copy
import errno
import hashlib
import json
from pathlib import Path
import re
import socket
import sys
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from lnab.cache import StaleWork
from lnab.config import load_config
from lnab.providers.registry import Model, Registry, load_registry, registry_key
from lnab.providers.router import ModelRouter
from lnab.services import admission, factory, manager
from lnab.services.openai_client import OpenAIClient, LocalServiceError
from lnab.services.profiles import text_server_args
from lnab.services.specs import Launch, ServiceSpec
from lnab.storage import data_hash, file_hash

ROOT = Path(__file__).resolve().parents[1]


def spec(**changes):
    return ServiceSpec.model_validate({"dialect": "generic", "base_url": "http://127.0.0.1:19999",
                                      "lifecycle": "external", **changes})


def model(**changes):
    return Model.model_validate({"id": "test", "provider": "local_openai", "service": "test",
        "model": "synthetic", "version": "v1", "context_size": 32768, "max_output": 1024,
        "structured_output": "json_schema", **changes})


@pytest.mark.parametrize("url", ["http://127.0.0.1:1234", "http://localhost:1234", "http://[::1]:1234",
                                "https://127.0.0.2:1234/"])
def test_loopback_roots(url):
    assert spec(base_url=url).base_url == url.rstrip("/")


@pytest.mark.parametrize("url", ["http://192.168.1.20:1234", "http://100.64.1.2:1234",
                                "http://example.invalid", "ftp://127.0.0.1", "http://127.0.0.1/v1",
                                "http://u:p@127.0.0.1", "http://@127.0.0.1", "http://127.0.0.1?token=x",
                                "http://127.0.0.1#fragment"])
def test_invalid_or_unapproved_network_urls(url):
    with pytest.raises(ValueError):
        spec(base_url=url)
    if url in {"http://192.168.1.20:1234", "http://100.64.1.2:1234", "http://example.invalid"}:
        assert spec(base_url=url, allow_network=True).allow_network


def test_unknown_service_launch_validation_and_secret_rules():
    with pytest.raises(ValueError, match="unknown service"):
        Registry(models=[model()], roles={r: {"model": "test"} for r in ("analysis","translation","refine","review")})
    with pytest.raises(ValueError):
        spec(lifecycle="managed")
    with pytest.raises(ValueError):
        spec(launch={"argv": ["program"]})
    with pytest.raises(ValueError):
        Launch(argv="program --arg")
    with pytest.raises(ValueError, match="Shell"):
        Launch(argv=["bash", "-c", "program"])
    with pytest.raises(ValueError, match="Secret"):
        Launch(argv=["program"], env={"SERVER_API_KEY": "literal-secret"})
    assert Launch(argv=["program"], env={"SERVER_API_KEY": "${SERVER_KEY}"})
    with pytest.raises(ValueError):
        spec(extra_body={"messages": []})
    with pytest.raises(ValueError):
        spec(extra_body={"api_key": "secret"})


def test_local_provider_does_not_relax_paid_validation():
    assert model().model_name == "synthetic"
    for provider in ("openai_compatible","anthropic","gemini"):
        data = model().model_dump()
        data.update(provider=provider, model_name="synthetic", service=None)
        with pytest.raises(ValueError, match="API models require"):
            Model.model_validate(data)
        data.update(base_url="http://127.0.0.1:19999", key_env="KEY",
                    cost_per_million={"input":1,"output":2}, data_policy="test")
        with pytest.raises(ValueError, match="HTTPS"):
            Model.model_validate(data)


def transport_handler(sent, *, dialect="llamacpp", reasoning=None, content='{"answer":"Hôm nay trời đẹp."}'):
    def handle(request):
        body = json.loads(request.content) if request.content else None
        sent.append((request.url.path, body, request.headers))
        if request.url.path == "/health":
            return httpx.Response(200, json={"status":"ok"} if dialect == "llamacpp" else {})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data":[{"id":"synthetic"}]})
        if request.url.path == "/props":
            return httpx.Response(200, json={"build_info":"synthetic-build"})
        if request.url.path == "/version":
            return httpx.Response(200, json={"version":"synthetic-build"})
        if request.url.path == "/apply-template":
            assert body["chat_template_kwargs"] == {"enable_thinking":False}
            return httpx.Response(200, json={"prompt":"rendered"})
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens":[1,2,3]} if dialect == "llamacpp" else {"count":3})
        message = {"content":content, **(reasoning or {})}
        return httpx.Response(200, json={"choices":[{"message":message,"finish_reason":"stop"}],
                                         "usage":{"completion_tokens":10}})
    return handle


@pytest.mark.parametrize("dialect", ["llamacpp","vllm","generic"])
def test_health_tokens_schema_thinking_seed_and_extras(dialect):
    sent = []
    cfg = spec(dialect=dialect, runtime_manifest={"build_string":"synthetic-build"} if dialect != "generic" else None)
    client = OpenAIClient(cfg, model(), ROOT, transport=httpx.MockTransport(transport_handler(sent,dialect=dialect)))
    assert client.ready()
    assert client.verify_version() == ("synthetic-build" if dialect != "generic" else None)
    count = client.prompt_tokens("system","data",{"type":"object"})
    assert count == 3 if dialect != "generic" else count > 4096
    assert client.token_count("example") == (3 if dialect != "generic" else len(b"example"))
    result = client.request("system","data",schema={"type":"object"},max_tokens=100,temperature=.15,seed=43)
    assert result["reasoning"] == ""
    body = sent[-1][1]
    assert body["response_format"] == {"type":"json_schema","json_schema":{
        "name":"result","strict":True,"schema":{"type":"object"}}}
    assert body["chat_template_kwargs"] == {"enable_thinking":False}
    assert body["temperature"] == .15 and body["seed"] == 43
    assert ("cache_prompt" in body) == (dialect == "llamacpp")
    if dialect == "vllm":
        tokens = next(b for p,b,h in sent if p == "/tokenize" and "messages" in b)
        assert tokens["add_generation_prompt"] and tokens["chat_template_kwargs"] == {"enable_thinking":False}
    client.close()


def test_explicit_llama_legacy_schema_and_explicit_generic_extra():
    for cfg, expected in ((spec(dialect="llamacpp",schema_format="llama_legacy"),"json_object"),
                          (spec(extra_body={"top_k":10}),"json_schema")):
        sent = []
        with_client = OpenAIClient(cfg,model(),ROOT,transport=httpx.MockTransport(transport_handler(sent)))
        with_client.request("system","data",schema={},max_tokens=100)
        assert sent[-1][1]["response_format"]["type"] == expected
        assert sent[-1][1].get("top_k") == cfg.extra_body.get("top_k")
        with_client.close()


@pytest.mark.parametrize("fields,content", [
    ({"reasoning_content":"secret thought"},"{}"),
    ({"reasoning":"secret thought"},"{}"),
    ({},"<think>secret</think>{}"),
    ({},"<THINK>secret</THINK>{}"),
])
def test_reasoning_leaks_rejected_without_echo(fields,content):
    client = OpenAIClient(spec(),model(),ROOT,transport=httpx.MockTransport(
        transport_handler([],reasoning=fields,content=content)))
    with pytest.raises(LocalServiceError) as exc:
        client.request("system","data",schema={},max_tokens=100)
    assert "secret" not in str(exc.value)
    client.close()


def test_credential_env_http_errors_and_versions_are_safe(monkeypatch):
    monkeypatch.setenv("SYNTHETIC_KEY","synthetic-secret")
    sent = []
    cfg = spec(dialect="vllm",runtime_manifest={"build_string":"other"})
    client = OpenAIClient(cfg,model(key_env="SYNTHETIC_KEY"),ROOT,
                         transport=httpx.MockTransport(transport_handler(sent,dialect="vllm")))
    with pytest.raises(StaleWork):
        client.verify_version()
    assert sent[-1][2]["Authorization"] == "Bearer synthetic-secret"
    client.client.close()
    client.client = httpx.Client(base_url=cfg.base_url, transport=httpx.MockTransport(
        lambda r:httpx.Response(400,text="synthetic-secret echoed body")))
    with pytest.raises(LocalServiceError) as exc:
        client.request("system","data",schema={},max_tokens=100)
    assert "synthetic-secret" not in str(exc.value) and "echoed" not in str(exc.value)
    client.close()


def test_localhost_dns_must_stay_loopback(monkeypatch):
    monkeypatch.setattr(socket,"getaddrinfo",lambda *a,**k:[(2,1,6,"",("192.168.1.2",1234))])
    with pytest.raises(LocalServiceError,match="non-loopback"):
        OpenAIClient(spec(base_url="http://localhost:1234"),model(),ROOT)


def test_external_refusal_before_tts_or_legacy_llm(monkeypatch,tmp_path):
    monkeypatch.setattr(admission,"external_running",lambda s:True)
    monkeypatch.setattr(factory,"gpu_lock",lambda:pytest.fail("GPU lock/launch must not happen"))
    settings,_ = load_config(ROOT/"config/default.yaml")
    for kind in ("tts","llm"):
        with factory.ServicePool(settings,ROOT,tmp_path) as pool:
            pool.configure_registry(SimpleNamespace(services={"outside":spec()}))
            with pytest.raises(RuntimeError,match="stop outside first"):
                pool.ensure(kind)


def test_external_unknown_state_fails_closed(monkeypatch):
    monkeypatch.setattr(socket,"create_connection",lambda *a,**k:(_ for _ in ()).throw(TimeoutError()))
    with pytest.raises(RuntimeError,match="refusing GPU launch"):
        admission.external_running(spec())


def test_managed_cpu_process_health_stop_and_vram_return(tmp_path,monkeypatch):
    settings,_ = load_config(ROOT/"config/default.yaml")
    monkeypatch.setattr(factory,"gpu_lock",lambda:nullcontext())
    samples = []
    def memory():
        samples.append(1)
        return {"gpus":[{"used_mib":100,"free_mib":1000,"total_mib":1100}]}
    monkeypatch.setattr(manager,"gpu_memory",memory)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    cfg = spec(dialect="llamacpp",lifecycle="managed",base_url=f"http://127.0.0.1:{port}",
        ready_timeout_s=10, launch={"argv":[sys.executable,str(ROOT/"tests/fixtures/fake_openai_server.py"),
                                          "--port",str(port)]},
        runtime_manifest={"binary_sha256":file_hash(Path(sys.executable)),"build_string":"synthetic-build"})
    with factory.ServicePool(settings,tmp_path,tmp_path/"logs") as pool:
        pool.configure_registry(SimpleNamespace(services={"test":cfg}))
        first = pool.ensure_openai(model())
        owned = pool.service
        assert first is pool.ensure_openai(model()) and pool.loads == 1
        assert owned.process.poll() is None and owned.before["gpus"][0]["used_mib"] == 100
    assert owned.process.poll() is not None
    assert owned.after["gpus"][0]["used_mib"] == 100 and len(samples) >= 2
    assert not list((tmp_path/"logs").rglob("*.log"))  # Server stdout/body logging disabled.


def test_external_pool_never_starts_or_stops_server(tmp_path,monkeypatch):
    settings,_ = load_config(ROOT/"config/default.yaml")
    monkeypatch.setattr(factory,"gpu_lock",lambda:nullcontext())
    events = []
    class Client:
        def __init__(self,*args): pass
        def ready(self): return True
        def verify_version(self): return None
        def close(self): events.append("http-close")
    monkeypatch.setattr("lnab.services.openai_client.OpenAIClient",Client)
    monkeypatch.setattr(factory,"Service",lambda *a,**k:pytest.fail("External service must not be launched/stopped"))
    with factory.ServicePool(settings,tmp_path,tmp_path/"logs") as pool:
        pool.configure_registry(SimpleNamespace(services={"test":spec()}))
        pool.ensure_openai(model())
        assert pool.service is None and pool.loads == 0
    assert events == ["http-close"]


def test_7f9a65f_legacy_identity_golden_and_r0b_argv_unchanged():
    settings,root = load_config(ROOT/"config/default.yaml")
    registry = load_registry(root/"config/models.yaml")
    # Legacy identity goldens test explicit legacy selection, not changing defaults.
    for role in registry.roles.values():
        role.model = "qwen-local"
    block = re.search(r"(?m)^  - id: qwen-local\n.*?(?=\n(?:  - id:|roles:))",
                      (root/"config/models.yaml").read_text(), re.S)[0]
    assert hashlib.sha256(block.encode()).hexdigest() == (
        "a266b727b2147eca61357235fb9c4525a909726d8aef225fc9aeaa6d3bd70a44")
    old = registry.entry("qwen-local")
    with patch("pathlib.Path.is_file",return_value=True), patch(
            "lnab.providers.registry.file_hash",return_value="1"*64), patch(
            "lnab.storage.file_hash",return_value="2"*64):
        router = ModelRouter(settings,root,root/"work",None,registry=registry)
        assert data_hash(old.provenance(root)) == "6120f36e04a3b1441f806bc7c4d1cf74d657d7dde331109e78f3df781ebbbf3c"
        expected = {
            "analysis":"1db736a6f01f977f0eac3b354754933ab327b90c6ccf1ee6f2359bca0f6545da",
            "translation":"ef743370e32ea760bd5ce7b12946a805402e6f0ea99731c6aaa2efe533f01c9a",
            "refine":"82ef62bc9373db34ab42b89ecefe5cca85cfc1888ada2026e5dd3d3cf47e0c02",
            "review":"e157ee7a47016097594738bbe7aac3d4d8504411261734064d3cbc4a7a4f188c"}
        for role in registry.roles:
            assert registry_key(registry,role,root) == "446bc530e5cb14287eec32f8de9a6bb17ce7d21d1e175ff742911d6eb5bfc6bf"
            assert data_hash(router.fingerprint(role)) == expected[role]
        assert old.runtime_profile().key == "cf245107f2df66486c1f895d1ddfc261af6681fde520ab6032810375527abd12"
    cfg = registry.services["llama-9b-adapter"]
    argv,_ = cfg.launch.resolve(root)
    assert argv == text_server_args(settings,root,old.runtime_profile())
    assert all(r.model == "qwen-local" and r.fallback.mode == "off" for r in registry.roles.values())


def test_new_service_only_affects_selected_new_model_identity(tmp_path):
    from lnab.services.specs import RuntimeManifest
    binary = tmp_path/"server"
    binary.write_bytes(b"synthetic runtime")
    cfg = spec(dialect="llamacpp",lifecycle="managed",launch={"argv":["server"]},
               runtime_manifest={"binary_sha256":file_hash(binary),"build_string":"one"})
    m = model()
    first = m.provenance(tmp_path,service=cfg)
    other = copy.deepcopy(cfg)
    other.runtime_manifest = RuntimeManifest(binary_sha256=file_hash(binary),build_string="two")
    assert first != m.provenance(tmp_path,service=other)
    other.launch.argv.append("--new-option")
    assert first["service"]["launch_argv_hash"] != m.provenance(tmp_path,service=other)["service"]["launch_argv_hash"]
    binary.write_bytes(b"changed")
    with pytest.raises(ValueError,match="manifest"):
        m.provenance(tmp_path,service=cfg)


def test_generic_local_hf_tokenizer_is_optional_and_template_aware(monkeypatch):
    class Tokenizer:
        def encode(self,text,**kwargs):
            assert kwargs == {"add_special_tokens":False}
            return [1,2]
        def apply_chat_template(self,messages,**kwargs):
            assert kwargs == {"tokenize":True,"add_generation_prompt":True,"enable_thinking":False}
            assert messages == [{"role":"system","content":"system"},{"role":"user","content":"data"}]
            return [1,2,3,4]
    monkeypatch.setattr("lnab.services.openai_client.local_tokenizer",lambda p:Tokenizer())
    client = OpenAIClient(spec(tokenizer="synthetic-tokenizer"),model(),ROOT)
    assert client.token_count("example") == 2
    assert client.prompt_tokens("system","data") == 4
    client.close()


def test_any_listening_external_server_blocks_even_without_http_health():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1",0))
        listener.listen()
        cfg = spec(base_url=f"http://127.0.0.1:{listener.getsockname()[1]}")
        assert admission.external_running(cfg)
        with pytest.raises(RuntimeError,match="stop outside first"):
            admission.assert_external_stopped(ROOT,{"outside":cfg})


def test_failed_vram_return_is_not_ignored(tmp_path,monkeypatch):
    service = manager.Service(["unused"],19999,tmp_path,tmp_path/"unused.log")
    service.before = {"gpus":[{"used_mib":100}]}
    monkeypatch.setattr(manager,"gpu_memory",lambda:{"gpus":[{"used_mib":500}]})
    clock = iter((0,21))
    monkeypatch.setattr(manager.time,"monotonic",lambda:next(clock))
    with pytest.raises(RuntimeError,match="refusing next service"):
        service.stop()


def test_version_mismatch_stales_before_generation(tmp_path,monkeypatch):
    from lnab.translation.inference import call
    from test_v2 import setup
    settings,root,work,ctx,pool = setup(tmp_path,monkeypatch)
    registry = load_registry(root/"config/models.yaml")
    class ChangedRuntime:
        def __init__(self,m): pass
        def prompt_tokens(self,*args):
            raise StaleWork("changed build")
        def request(self,*args,**kwargs):
            pytest.fail("Never generate with an unexpected runtime")
    ctx.models = ModelRouter(settings,root,work,pool,registry=registry,factory=ChangedRuntime)
    state = SimpleNamespace(ctx=ctx,unit="ch001",stage="p4_draft",key="test",explicit=False,
                            read=lambda name:None, save=lambda *args:pytest.fail("No inference receipt expected"))
    with pytest.raises(StaleWork):
        call(state,"one","Synthetic only",{},{"type":"object","properties":{},"required":[]},profile=None)
    assert ctx.state.job("ch001","p4_draft")["status"] == "STALE"


def test_generic_standard_only_and_tokenizer_file_identity(tmp_path):
    cfg = spec(thinking_control="none",tokenizer="tokenizer")
    folder = tmp_path/"tokenizer"
    folder.mkdir()
    (folder/"tokenizer.json").write_text('{"synthetic":1}')
    first = cfg.provenance(tmp_path)
    (folder/"tokenizer.json").write_text('{"synthetic":2}')
    assert first != cfg.provenance(tmp_path)
    from lnab.services.dialects import Dialect
    body = Dialect(cfg).body(model(),"system","data",{},temperature=0,seed=42,max_tokens=100)
    assert "chat_template_kwargs" not in body
    with pytest.raises(ValueError,match="template"):
        spec(dialect="vllm",thinking_control="none")
    for url in ("http://127.0.0.1?","http://127.0.0.1#"):
        with pytest.raises(ValueError):
            spec(base_url=url)


def test_readiness_errors_do_not_echo_server_details():
    def fail(request):
        raise httpx.ReadError("sensitive-body-or-header",request=request)
    client = OpenAIClient(spec(),model(),ROOT,transport=httpx.MockTransport(fail))
    with pytest.raises(LocalServiceError) as exc:
        client.ready()
    assert "sensitive" not in str(exc.value)
    client.close()


def test_client_close_failure_still_stops_owned_service(tmp_path):
    settings, _ = load_config(ROOT/"config/default.yaml")
    events = []
    class BrokenClient:
        def close(self):
            raise RuntimeError("synthetic close failure")
    pool = factory.ServicePool(settings, tmp_path, tmp_path)
    pool.client = BrokenClient()
    pool.stack.callback(lambda: events.append("owned-stop"))
    with pytest.raises(RuntimeError, match="synthetic close"):
        pool.close()
    assert events == ["owned-stop"] and pool.client is None and pool.kind is None


@pytest.mark.parametrize("key", ["secret\nheader", "bí-mật", "secret\0value"])
def test_invalid_credentials_never_appear_in_errors(monkeypatch, key):
    monkeypatch.setattr("lnab.services.openai_client.os.environ", {"SYNTHETIC_KEY": key})
    with pytest.raises(LocalServiceError) as exc:
        OpenAIClient(spec(key_env="SYNTHETIC_KEY"), model(), ROOT)
    assert key not in str(exc.value)


def test_external_multi_address_requires_all_refusals(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [
        (2, 1, 6, "", ("127.0.0.1", 19999)), (2, 1, 6, "", ("127.0.0.2", 19999))])
    calls = []
    def refused(address, **kwargs):
        calls.append(address)
        raise ConnectionRefusedError(errno.ECONNREFUSED, "refused")
    monkeypatch.setattr(socket, "create_connection", refused)
    assert not admission.external_running(spec())
    assert len(calls) == 2
    def ambiguous(address, **kwargs):
        if address[0] == "127.0.0.1":
            raise TimeoutError()
        return refused(address, **kwargs)
    monkeypatch.setattr(socket, "create_connection", ambiguous)
    with pytest.raises(RuntimeError, match="refusing GPU launch"):
        admission.external_running(spec())


def test_readiness_timeout_stops_only_owned_cpu_child(tmp_path, monkeypatch):
    monkeypatch.setattr(manager, "gpu_memory", lambda: {"gpus": [{"used_mib": 100}]})
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    service = manager.Service([sys.executable, str(ROOT/"tests/fixtures/fake_openai_server.py"),
        "--port", str(port)], port, tmp_path, tmp_path/"unused.log",
        ready=lambda c: False, ready_timeout_s=.05, log_output=False)
    with pytest.raises(RuntimeError, match="health timeout"):
        with service:
            pytest.fail("Unready service cannot be used")
    assert service.process.poll() is not None
    assert service.after == service.before
