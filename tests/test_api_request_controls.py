"""Generic vendor fields and schema controls on the OpenAI-compatible adapter. Mock HTTP only."""
import json
from pathlib import Path

import httpx
import pytest

from lnab.providers.backends import APIProvider, ProviderRequestFailed
from lnab.providers.registry import Budget, load_registry
from lnab.providers.safety import CostLedger, authorize
from lnab.providers.schema_refs import with_refs
from lnab.translation.contracts import analysis_schema

ROOT = Path(__file__).parents[1]


def entry(name):
    return load_registry(ROOT / "config/models.yaml", use_local=False).entry(name)


def sse(finish="stop"):
    events = [{"choices": [{"delta": {"reasoning_content": "private"}}]},
              {"choices": [{"delta": {"content": "{"}}]},
              {"choices": [{"delta": {"content": "}"}, "finish_reason": finish}]},
              {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 10}}]
    return ": keepalive\n\n" + "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


def sent_body(model, tmp_path, monkeypatch):
    monkeypatch.setenv(model.key_env, "synthetic-key")
    authorize(tmp_path / "model-permissions.json", model)
    bodies = []

    def transport(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, text=sse())
    adapter = APIProvider(model, tmp_path, tmp_path, CostLedger(tmp_path, "mock", "1"),
                          transport=httpx.MockTransport(transport))
    response = adapter.request("Synthetic", {"text": "Synthetic"}, {"type": "object"},
                               Budget.from_model(model), call_id="one")
    assert response["content"] == "{}" and response["usage"]["completion_tokens"] == 10
    assert response["reasoning"] == "" and "private" not in json.dumps(response)
    return bodies[0]


def test_thinking_off_is_sent_explicitly(tmp_path, monkeypatch):
    body = sent_body(entry("deepseek-flash"), tmp_path, monkeypatch)
    assert body["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in body and "seed" not in body
    assert body["stream"] is True and body["max_tokens"] == 65536 and body["response_format"]["json_schema"]["strict"]


def test_any_vendor_field_is_sent_verbatim(tmp_path, monkeypatch):
    extra = {"enable_reasoning": True, "effort": {"level": 3}, "top_p": .9}
    body = sent_body(entry("deepseek-flash-think").model_copy(update={"request_extra": extra}),
                     tmp_path, monkeypatch)
    assert {key: body[key] for key in extra} == extra and "thinking" not in body


@pytest.mark.parametrize("field", ["model", "messages", "max_tokens", "temperature", "response_format", "stream"])
def test_vendor_fields_cannot_override_pipeline_fields(field):
    model = entry("deepseek-flash")
    with pytest.raises(ValueError, match="cannot override"):
        type(model).model_validate({**model.model_dump(), "request_extra": {field: 1}})


def test_controls_change_api_identity_and_stay_out_of_local_identity():
    model = entry("deepseek-flash-think")
    assert model.model_copy(update={"request_extra": {"reasoning_effort": "low"}}).provenance(ROOT) != model.provenance(ROOT)
    local = load_registry(ROOT / "config/models.yaml", use_local=False).entry("qwen-local")
    assert not {"request_extra", "schema_refs", "schema_counted", "timeout_s"} & set(
        local.model_copy(update={"model": "absent.gguf"}).provenance(ROOT))


@pytest.mark.parametrize("change", [{"request_extra": {"top_p": .9}}, {"schema_refs": True}])
def test_controls_rejected_on_local_models(change):
    local = load_registry(ROOT / "config/models.yaml", use_local=False).entry("qwen-local")
    with pytest.raises(ValueError, match="openai_compatible"):
        type(local).model_validate({**local.model_dump(), **change})


def test_thinking_without_vendor_fields_is_refused(tmp_path, monkeypatch):
    model = entry("deepseek-flash-think").model_copy(update={"request_extra": {}})
    with pytest.raises(ValueError, match="request_extra"):
        sent_body(model, tmp_path, monkeypatch)


def expand(node, definitions):
    if isinstance(node, list):
        return [expand(value, definitions) for value in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        return expand(definitions[node["$ref"].rsplit("/", 1)[1]], definitions)
    return {key: expand(value, definitions) for key, value in node.items() if key != "$defs"}


def test_schema_refs_are_lossless_and_much_smaller():
    ids = [f"v-ch001-s{n:04d}" for n in range(60)]
    schema = analysis_schema(ids[-24:], ids, [f"c{n:03d}" for n in range(20)], quote_ids=[i + "-q1" for i in ids])
    wire = with_refs(schema)
    assert expand(wire, wire["$defs"]) == schema
    assert len(json.dumps(wire)) * 5 < len(json.dumps(schema))
    names = {"type": "object", "properties": {"type": {"type": "string"}, "enum": {"type": "string"}}}
    assert with_refs(names) == names


def test_uncounted_schema_does_not_consume_input_budget(tmp_path):
    model = entry("deepseek-flash")
    huge = {"type": "object", "properties": {f"k{n}": {"type": "string"} for n in range(50000)}}
    adapter = APIProvider(model, tmp_path, tmp_path, None)
    assert adapter.prompt_tokens("p", "x", huge) < 5000
    counted = APIProvider(model.model_copy(update={"schema_counted": True}), tmp_path, tmp_path, None)
    assert counted.prompt_tokens("p", "x", huge) > Budget.from_model(model).input


def test_cut_stream_is_rejected_and_keeps_the_reservation(tmp_path, monkeypatch):
    model = entry("deepseek-flash")
    monkeypatch.setenv(model.key_env, "synthetic-key")
    authorize(tmp_path / "model-permissions.json", model)
    ledger = CostLedger(tmp_path, "cut", "1")
    adapter = APIProvider(model, tmp_path, tmp_path, ledger, transport=httpx.MockTransport(
        lambda request: httpx.Response(200, text=sse(finish=None))))
    with pytest.raises(ProviderRequestFailed, match="Malformed"):
        adapter.request("p", "x", {"type": "object"}, Budget.from_model(model), call_id="one")
    assert ledger.data["calls"]["one"]["status"] == "reserved"
