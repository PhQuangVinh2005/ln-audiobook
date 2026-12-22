"""Original synthetic V2.4 attribution and provider safety tests; never live API."""
from decimal import Decimal
import json
from pathlib import Path

import httpx
import pytest
import yaml

from lnab.cache import StaleWork
from lnab.providers.backends import APIProvider
from lnab.providers.registry import Budget, Model, Registry, load_registry
from lnab.providers.router import ModelRouter
from lnab.providers.safety import CostCapExceeded, CostLedger, ProviderApprovalRequired, authorize
from lnab.translation import analysis, regression, rich
from lnab.translation.contracts import analysis_schema
from lnab.translation.inference import validate_schema
from test_v2 import execute, setup
from test_v21 import rows

ROOT = Path(__file__).resolve().parents[1]


def speech(sid, **changes):
    return {"kind": "thought", "speaker": "unknown", "addressee": "none", "confidence": "high",
            "cue_type": "context", "evidence": [sid], **changes}


@pytest.mark.parametrize("label", ["thought", "dream_voice", "recalled_speech", "recorded_message"])
def test_named_model_speaker_is_never_overridden_by_pov(label):
    source = rows("Mira heard Ivo's voice.")
    source[0]["styles"] = [{"start": 0, "end": len(source[0]["text"]), "style": "italic"}]
    sid = source[0]["id"]
    cards = [{"id": name, "names": [{"value": name, "known_at": "", "evidence": []}]}
             for name in ("mira", "ivo")]
    knowledge = {"characters": cards, "scene_pov": {"character_id": "mira"}}
    result, _ = analysis.sanitize({"segments": {sid: speech(sid, speaker="ivo",
        span_labels={sid + "-i001": label})}}, [sid], source, knowledge, book="school", volume=1)
    assert result[sid]["speaker"] == "ivo"
    assert result[sid]["model_speaker"] == "ivo"
    assert "pov_inner_voice_default" not in result[sid]["warnings"]


@pytest.mark.parametrize("label", ["thought", "neurospeak", "recorded_message", "dream_voice", "recalled_speech"])
def test_mostly_italic_never_reclassifies_kind_or_protected_voice(label):
    source = rows("Faster and faster!")
    source[0]["styles"] = [{"start": 0, "end": len(source[0]["text"]), "style": "italic"}]
    sid = source[0]["id"]
    knowledge = {"characters": [{"id": "mira", "names": []}], "scene_pov": {"character_id": "mira"}}
    row = {"kind": "narration", "span_labels": {sid + "-i001": label}}
    result, _ = analysis.sanitize({"segments": {sid: row}}, [sid], source, knowledge, book="school", volume=1)
    assert result[sid]["kind"] == "narration"
    if label in {"dream_voice", "recalled_speech", "recorded_message"}:
        result, _ = analysis.sanitize({"segments": {sid: speech(sid, span_labels=row["span_labels"])}},
            [sid], source, knowledge, book="school", volume=1)
        assert result[sid]["speaker"] == "unknown"


def test_unknown_thought_can_fill_pov_and_quote_speakers_survive_mixed_narration():
    source = rows('“Go,” Mira said. Ivo answered, "No."')
    sid = source[0]["id"]
    inventory = rich.quotes(source[0])
    assert len(inventory) == 2 and inventory[0]["text"] == "“Go,”"
    cards = [{"id": name, "names": [{"value": name, "known_at": "", "evidence": []}]}
             for name in ("mira", "ivo")]
    raw = {"kind": "narration", "quote_attribution": {
        q["id"]: {"type": "speech", "speaker": a, "addressee": b, "channel": "spoken",
                  "confidence": "high", "cue_type": "speech_tag"}
        for q, a, b in zip(inventory, ("mira", "ivo"), ("ivo", "mira"), strict=True)}}
    schema = analysis_schema([sid], [sid], ["mira", "ivo"], quote_ids=[q["id"] for q in inventory])
    validate_schema({"segments": {sid: raw}, "pov": "mira"}, schema)
    out, _ = analysis.sanitize({"segments": {sid: raw}}, [sid], source, {
        "characters": cards, "require_quote_labels": True}, book="school", volume=1)
    assert out[sid]["kind"] == "narration"
    assert out[sid]["quote_attribution"][inventory[1]["id"]]["speaker"] == "ivo"
    del raw["quote_attribution"][inventory[1]["id"]]
    with pytest.raises(ValueError):
        validate_schema({"segments": {sid: raw}, "pov": "mira"}, schema)
    with pytest.raises(ValueError, match="quote-span"):
        analysis.sanitize({"segments": {sid: raw}}, [sid], source, {
            "characters": cards, "require_quote_labels": True}, book="school", volume=1)


def test_quote_inventory_nested_apostrophes_and_unfinished_turn():
    row = rows('Mira’s reply: “Ivo said ‘Don’t!’” Then "Wait')[0]
    quotes = rich.quotes(row)
    assert len(quotes) == 3 and quotes[-1]["open_ended"]
    assert [q["id"] for q in quotes] == [row["id"] + f"-q{i:03d}" for i in (1, 2, 3)]
    assert quotes[1]["text"] == "‘Don’t!’"


def test_scoring_canonical_merge_and_unambiguous_retired_alias(tmp_path):
    sid = "c001-s0001"
    baseline = {sid: {"kind": "dialogue", "speaker": "short", "addressee": "none"}}
    gold = tmp_path / "gold.yaml"
    regression.create(gold, baseline, [sid], {})
    predicted = {sid: {**baseline[sid], "speaker": "full"}}
    cards = [{"id": "short", "label": "Mira", "same_as": "full", "facts": []},
             {"id": "full", "label": "Mira Vale", "same_as": None, "facts": []}]
    assert regression.evaluate(gold, predicted, cards)["correct"] == 1
    cards[0]["same_as"] = None
    cards[1]["facts"] = [{"field": "alias", "value": "Mira", "confidence": "high", "evidence": [sid]}]
    result = regression.evaluate(gold, predicted, cards)
    assert result["correct"] == 1 and result["evaluation_id_links"]
    cards[1]["facts"][0]["confidence"] = "low"
    assert regression.evaluate(gold, predicted, cards)["correct"] == 0
    predicted[sid] = {"kind": "narration", "speaker": "narrator", "addressee": "none"}
    assert regression.evaluate(gold, predicted, cards)["correct"] == 0


def api_model(provider="openai_compatible", capability="json_schema"):
    return Model(id="example", provider=provider, model="synthetic-model", model_name="synthetic-model",
        version="test-1", context_size=32768, max_output=1024, structured_output=capability,
        base_url="https://synthetic.invalid/v1", key_env="SYNTHETIC_MODEL_KEY",
        cost_per_million={"input": "1", "output": "2"}, data_policy="Synthetic fake test only", verified=True)


def test_default_roles_and_derived_limits_switching():
    registry = load_registry(ROOT / "config/models.yaml")
    assert all(r.model == "deepseek-flash" and r.fallback.mode == "off" for r in registry.roles.values())
    local = registry.entry("qwen-local")
    assert Budget.from_model(local).__dict__ == {
        "context": 32768, "input": 23552, "output": 7168, "reserve": 2048, "planned_input": 22528}
    small = local.model_copy(update={"context_size": 8192, "max_output": 2048})
    budget = Budget.from_model(small)
    assert budget.input + budget.output + budget.reserve == 8192
    assert budget.input != 23552


@pytest.mark.parametrize("provider", ["openai_compatible", "anthropic", "gemini"])
@pytest.mark.parametrize("capability", ["json_schema", "json_mode", "prompt_only"])
def test_api_adapters_capabilities_cost_and_secret_redaction(tmp_path, monkeypatch, provider, capability):
    model = api_model(provider, capability)
    monkeypatch.setenv(model.key_env, "never-log-this-synthetic-key")
    authorize(tmp_path / "model-permissions.json", model)
    ledger = CostLedger(tmp_path, "synthetic", "1")
    sent = []
    def transport(request):
        data = json.loads(request.content)
        sent.append(data)
        result = {"answer": "never-log-this-synthetic-key"}
        if provider == "openai_compatible":
            payload = {"choices": [{"message": {"content": json.dumps(result)}, "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 10}}
        elif provider == "anthropic":
            payload = {"content": [{"type": "tool_use", "input": result}] if capability == "json_schema"
                       else [{"type": "text", "text": json.dumps(result)}],
                       "stop_reason": "tool_use" if capability == "json_schema" else "end_turn",
                       "usage": {"input_tokens": 10, "output_tokens": 10}}
        else:
            payload = {"candidates": [{"content": {"parts": [{"text": json.dumps(result)}]}, "finishReason": "STOP"}],
                       "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 10}}
        return httpx.Response(200, json=payload)
    adapter = APIProvider(model, tmp_path, tmp_path, ledger, transport=httpx.MockTransport(transport))
    response = adapter.request("Synthetic only", {"source": "Original fixture"}, {"type": "object"},
        Budget.from_model(model), call_id="one")
    assert Decimal(response["cost"]) == Decimal(".00003")
    assert "never-log-this-synthetic-key" not in json.dumps(response)
    assert "never-log-this-synthetic-key" not in ledger.path.read_text()
    if provider == "openai_compatible":
        assert ("response_format" in sent[0]) == (capability != "prompt_only")
    elif provider == "anthropic":
        assert ("tools" in sent[0]) == (capability == "json_schema")
    else:
        assert ("responseJsonSchema" in sent[0]["generationConfig"]) == (capability == "json_schema")
    if capability != "json_schema":
        assert "Return only JSON" in json.dumps(sent[0])


def test_api_offline_without_keys_consent_and_cap(tmp_path, monkeypatch):
    model = api_model()
    count = 0
    def forbidden(request):
        nonlocal count
        count += 1
        raise AssertionError("No request may be sent")
    adapter = APIProvider(model, tmp_path, tmp_path, None, transport=httpx.MockTransport(forbidden))
    with pytest.raises(ProviderApprovalRequired):
        adapter.request("", {}, {}, Budget.from_model(model), call_id="one")
    authorize(tmp_path / "model-permissions.json", model)
    with pytest.raises(CostCapExceeded):
        adapter.request("", {}, {}, Budget.from_model(model), call_id="one")
    assert count == 0


def test_cost_cap_persists_stop_resume_and_uncertain_reservations(tmp_path):
    ledger = CostLedger(tmp_path, "test", ".10")
    ledger.reserve("one", ".08")
    with pytest.raises(CostCapExceeded):
        CostLedger(tmp_path, "test", ".10").reserve("two", ".03")
    ledger.settle("one", ".02")
    resumed = CostLedger(tmp_path, "test", ".10")
    resumed.reserve("two", ".03")
    with pytest.raises(CostCapExceeded):
        CostLedger(tmp_path, "test", "1").reserve("two", ".03")
    with pytest.raises(CostCapExceeded):
        resumed.reserve("fallback", ".01", fallback=True, fallback_cap=".005")
    with pytest.raises(CostCapExceeded, match="cap differs"):
        CostLedger(tmp_path, "test", "1")


def test_impossible_provider_usage_blocks_entire_run(tmp_path):
    ledger = CostLedger(tmp_path, "usage", ".10")
    ledger.reserve("one", ".01")
    with pytest.raises(CostCapExceeded):
        ledger.settle("one", ".02")
    with pytest.raises(CostCapExceeded, match="blocked"):
        CostLedger(tmp_path, "usage", ".10").reserve("different", ".01")


@pytest.mark.parametrize("text,count", [
    ("James' shoes and Mira's coat.", 0),
    ('He wrote \\"not quoted\\" here.', 0),
    ('End of a turn.” Then narration.', 1),
    ('End of a turn."', 1),
    ("'Stop!' she said.", 1),
])
def test_quote_delimiter_edge_cases(text, count):
    assert len(rich.quotes(rows(text)[0])) == count


def test_api_policy_and_endpoint_affect_identity():
    model = api_model()
    first = model.provenance(ROOT)
    assert model.model_copy(update={"base_url": "https://other.invalid/v1"}).provenance(ROOT) != first
    assert model.model_copy(update={"data_policy": "Changed policy"}).provenance(ROOT) != first


@pytest.mark.parametrize("payload", [{"choices": []}, {
    "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": -1, "completion_tokens": 1},
}])
def test_malformed_api_response_keeps_reservation_and_redacts(tmp_path, monkeypatch, payload):
    from lnab.providers.backends import ProviderRequestFailed
    model = api_model()
    monkeypatch.setenv(model.key_env, "synthetic-secret")
    authorize(tmp_path / "model-permissions.json", model)
    ledger = CostLedger(tmp_path, "malformed", "1")
    adapter = APIProvider(model, tmp_path, tmp_path, ledger,
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload)))
    with pytest.raises(ProviderRequestFailed, match="redacted"):
        adapter.request("", {}, {}, Budget.from_model(model), call_id="one")
    assert ledger.data["calls"]["one"]["status"] == "reserved"


def test_a2_model_switch_invalidates_both_identities_without_calls(tmp_path):
    import shutil
    from lnab.application import book_context, process_book
    from lnab.providers.router import provider_for
    from lnab.revisions import load_chapter
    from lnab.stages.s6_translate import policies, translation_identity
    from test_a2_translation import FakePool, setup as setup_a2
    s, root, work = setup_a2(tmp_path)
    isolated = tmp_path / "project"
    shutil.copytree(root / "config", isolated / "config")
    root = isolated
    pool = FakePool()
    process_book("fixture", s, root, work, explicit=True, services=pool)
    count = len(pool.client.calls)
    data = yaml.safe_load((root / "config/models.yaml").read_text())
    data["models"].append({**data["models"][0], "id": "other", "version": "synthetic-2"})
    data["roles"]["translation"]["model"] = "other"
    (root / "config/models.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(StaleWork, match="model"):
        process_book("fixture", s, root, work, action="resume", services=pool)
    assert len(pool.client.calls) == count
    ctx = book_context("fixture", s, root, work)
    ctx.services = pool
    _, glossary, style = policies(ctx)
    identity = translation_identity(ctx, load_chapter(ctx, 1), "", style, glossary)
    assert identity.model["provider"]["primary"] == "other"
    assert provider_for(ctx, role="translation").provenance()["model_version"] == "synthetic-2"


def test_role_override_stales_without_calls_then_records_provenance(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool)
    path = root / "config/models.yaml"
    data = yaml.safe_load(path.read_text())
    alternative = {**data["models"][0], "id": "other-local", "version": "synthetic-2"}
    data["models"].append(alternative)
    path.write_text(yaml.safe_dump(data))
    count = len(pool.client.calls)
    with pytest.raises(StaleWork):
        execute(s, root, work, pool, model_roles=["analysis=other-local"])
    assert len(pool.client.calls) == count
    result = execute(s, root, work, pool, model_roles=["analysis=other-local"], explicit=True)
    assert result["model_calls_this_run"] > 0
    requests = list(ctx.paths.path("analysis/v2/p2_analysis").glob("**/requests/*.json"))
    assert any(json.loads(p.read_text())["provenance"]["model_version"] == "synthetic-2" for p in requests)


def test_fallback_off_manual_and_enabled_after_failure_are_scoped(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    registry = load_registry(root / "config/models.yaml")
    primary = registry.models[0]
    other = primary.model_copy(update={"id": "fallback", "version": "synthetic-2"})
    registry.models.append(other)
    router = ModelRouter(s, root, work, pool, registry=registry)
    assert router.spec("analysis", "ch001/w0001", 20)[0].id == "qwen-local"
    registry.roles["analysis"].fallback.mode = "manual"
    router.window_overrides["ch001/w0001"] = "fallback"
    assert router.spec("analysis", "ch001/w0001")[0].id == "fallback"
    assert router.spec("analysis", "ch001/w0001ab")[0].id == "fallback"
    assert router.spec("analysis", "ch001/w0002")[0].id == "qwen-local"
    router.window_overrides.clear()
    invalid = registry.model_dump()
    invalid["roles"]["analysis"]["fallback"] = {"mode": "on_failure"}
    with pytest.raises(ValueError, match="cost cap"):
        Registry.model_validate(invalid)
    from lnab.providers.registry import Fallback
    registry.roles["analysis"].fallback = Fallback(
        mode="on_failure", model="fallback", after_failures=2, cost_cap=".10")
    assert router.spec("analysis", "ch001/w0001", 1)[0].id == "qwen-local"
    assert router.spec("analysis", "ch001/w0001", 2)[0].id == "fallback"
    assert router.spec("analysis", "ch001/w0002", 0)[0].id == "qwen-local"


def test_inference_fallback_validates_and_reuses_actual_call_checkpoints(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from lnab.providers.registry import Fallback
    from lnab.translation.inference import call
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    registry = load_registry(root / "config/models.yaml")
    registry.models.append(registry.models[0].model_copy(update={"id": "fallback", "version": "fake-2"}))
    registry.roles["analysis"].fallback = Fallback(
        mode="on_failure", model="fallback", after_failures=2, cost_cap=".10")
    sent, saved = [], {}
    class Fake:
        def __init__(self, model):
            self.model = model
        def prompt_tokens(self, *args):
            return 100
        def request(self, *args, **kwargs):
            sent.append(self.model.id)
            return {"content": "invalid" if self.model.id == "qwen-local" else '{"answer":"ok"}',
                    "finish_reason": "stop", "seconds": .01}
    ctx.models = ModelRouter(s, root, work, pool, registry=registry, factory=Fake)
    ctx.cancel_check = lambda: None
    state = SimpleNamespace(ctx=ctx, unit="ch001", key="synthetic", explicit=False,
                            read=lambda name: saved.get(name), save=lambda name, data: saved.__setitem__(name, data))
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
    result = call(state, "w0001", "Synthetic only", {}, schema, profile=None)
    assert sent == ["qwen-local", "qwen-local", "fallback"]
    assert result["data"] == {"answer": "ok"} and result["provenance"]["model_version"] == "fake-2"
    assert call(state, "w0001", "Synthetic only", {}, schema, profile=None) == result
    assert len(sent) == 3
    call(state, "w0002", "Synthetic only", {}, schema, profile=None)
    assert sent[3:] == ["qwen-local", "qwen-local", "fallback"]


def test_quote_aware_review_upgrade_preserves_original_exclusions(tmp_path):
    from lnab.translation import attribution
    from lnab.storage import data_hash
    source = {"segments": [{**r, "styles": []} for r in rows(*['Mira said, “Go.”'] * 60)]}
    predicted = [{"id": r["id"], "kind": "narration", "speaker": "narrator",
                  "addressee": "none", "confidence": "high", "cue_type": "context", "warnings": [],
                  "quote_attribution": {r["id"] + "-q001": {
                      "speaker": "mira", "addressee": "ivo", "cue_type": "turn_taking"}}}
                 for r in source["segments"]]
    path = tmp_path / "check.md"
    attribution.generate(path, {1: {"segments": predicted}}, source, {}, "same", stratified=True)
    original = json.loads(path.with_suffix(".json").read_text())
    original["review_version"] = 1
    original["excluded_ids"] = [source["segments"][-1]["id"]]
    path.with_suffix(".json").write_text(json.dumps(original))
    old_bytes = path.read_bytes()
    result = attribution.generate(path, {1: {"segments": predicted}}, source, {}, "same", stratified=True)
    upgraded = json.loads(path.with_suffix(".json").read_text())
    assert upgraded["excluded_ids"] == original["excluded_ids"]
    assert not set(upgraded["ids"]) & set(original["excluded_ids"])
    assert result["untagged_dialogue_items"] == 40 and result["untagged_segment_dialogue_items"] == 0
    assert list((tmp_path / "attribution-history").glob("*.md"))[0].read_bytes() == old_bytes
    assert upgraded["unticked_hash"] == data_hash(path.read_text())


def test_all_production_text_passes_use_provider_interface():
    for name in ("translation/analysis.py", "translation/enrichment.py", "translation/consolidation.py",
                 "translation/inference.py", "stages/s6_translate.py"):
        text = (ROOT / "src/lnab" / name).read_text()
        assert 'services.ensure("llm"' not in text
    assert "23552" not in (ROOT / "src/lnab/translation/inference.py").read_text()
    assert "7168" not in (ROOT / "src/lnab/translation/analysis.py").read_text()
