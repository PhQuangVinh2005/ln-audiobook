"""Original synthetic V2.2 emphasis, identity, context and regression fixtures."""
import copy
import json
from pathlib import Path

import pytest

from lnab.storage import ArtifactConflict
from lnab.translation import analysis, attribution, consolidation, cues, enrichment, pipeline, regression
from lnab.translation.evidence import bind
from lnab.translation.identities import address_error, deduplicate_addresses
from lnab.translation.rich import literal_cue, marked, spans, SPAN_TYPES
from test_v2 import execute, setup
from test_v21 import manual_store, rows


def test_inline_emphasis_keeps_plain_alignment_and_every_italic_range():
    row = {"id": "c001-s0001", "text": 'Mira thought "Faster!" and opened Night Finch.',
           "styles": [{"start": 14, "end": 20, "style": "italic"},
                      {"start": 33, "end": 44, "style": "bold"}]}
    assert row["text"][14:20] in marked(row)
    assert "*Faster*" in marked(row)
    assert spans(row)[0]["id"] == "c001-s0001-i001"
    assert spans(row)[0]["text"] == row["text"][14:20]


def test_cues_accept_typography_and_literal_splices_but_not_inventions():
    text = '“All right,” Mira said—then turned to Ivo.'
    assert literal_cue('"All right," ... Mira said-then', [text])
    assert literal_cue("Mira...turned to Ivo", [text])
    assert literal_cue("Mira said - then", [text])
    assert literal_cue("", [text])
    assert not literal_cue("Mira shouted", [text])


def test_literal_tag_prepass_repairs_unknown_but_retains_raw_prediction():
    source = rows('"Try it," Mira answered quietly.')
    card = {"id": "mira", "names": [{"value": "Mira", "known_at": "", "evidence": []}]}
    found = cues.candidates(source[0], [card])
    assert found[0]["cue_quote"] == "Mira answered"
    raw = {"kind": "dialogue", "speaker": "unknown", "addressee": "none", "confidence": "medium",
           "cue_type": "context", "channel": "spoken", "evidence": [source[0]["id"]]}
    knowledge = {"characters": [card], "speech_candidates": {source[0]["id"]: found}}
    clean, _ = analysis.sanitize({"segments": {source[0]["id"]: raw}}, [source[0]["id"]],
                                  source, knowledge, book="school", volume=1)
    result = clean[source[0]["id"]]
    assert result["speaker"] == "mira" and result["model_speaker"] == "unknown"
    assert "speaker_tag_disagreement" in result["warnings"] and result["cue_type"] == "speech_tag"
    call = rows('"Mira, come here!"')
    assert any(c["field"] == "addressee" for c in cues.candidates(call[0], [card]))


def test_mixed_italic_span_keeps_narration_and_assigns_pov():
    source = rows("The bell rang. Faster!")
    source[0]["styles"] = [{"start": 15, "end": 22, "style": "italic"}]
    sid = source[0]["id"]
    card = {"id": "mira", "names": [{"value": "Mira", "known_at": "", "evidence": []}]}
    knowledge = {"characters": [card], "scene_pov": {"character_id": "mira"}}
    raw = {"kind": "narration", "span_labels": {sid + "-i001": "thought"}}
    out, _ = analysis.sanitize({"segments": {sid: raw}}, [sid], source, knowledge, book="school", volume=1)
    assert out[sid]["kind"] == "narration" and out[sid]["span_speakers"][sid + "-i001"] == "mira"
    raw["span_labels"] = {}
    with pytest.raises(ValueError, match="every italic span"):
        analysis.sanitize({"segments": {sid: raw}}, [sid], source, knowledge, book="school", volume=1)


def test_same_scene_lookahead_allows_ordinary_names_but_not_reveal_aliases(tmp_path):
    source = rows('"Wait," the visitor said.', "Mira Vale entered.", "Her secret name was Night Finch.")
    index = {r["id"]: r for r in source}
    name = bind({"evidence": [source[1]["id"]], "quote": "Mira Vale", "confidence": "high"},
                index, book="school", volume=1)
    reveal = bind({"evidence": [source[2]["id"]], "quote": "Night Finch", "confidence": "high"},
                  index, book="school", volume=1)
    store = manual_store(tmp_path, [{"id": "mira", "label": "Mira Vale", "facts": [
        {"id": "name", "field": "name", "value": "Mira Vale", **name},
        {"id": "secret", "field": "alias", "value": "Night Finch", **reveal, "reveal": True}]}])
    view = store.visible(index, source[0]["id"], names_until=source[-1]["id"], book="school", volume=1)
    assert view["characters"] and "Night Finch" not in json.dumps(view)
    assert "Night Finch" in json.dumps(store.visible(
        index, source[-1]["id"], names_until=source[-1]["id"], book="school", volume=1))


def test_persona_reveal_and_known_by_do_not_merge_persona(tmp_path):
    source = rows("Masked Owl arrived.", "Masked Owl was Mira's duel avatar.")
    index = {r["id"]: r for r in source}
    first = bind({"evidence": [source[0]["id"]], "quote": "Masked Owl", "confidence": "high"},
                 index, book="school", volume=1)
    identity = bind({"evidence": [source[1]["id"]], "quote": source[1]["text"], "confidence": "high"},
                    index, book="school", volume=1)
    store = manual_store(tmp_path, [{"id": "mira", "label": "Mira"}, {
        "id": "owl", "label": "Masked Owl", "entity_kind": "persona", "persona_kind": "duel_avatar",
        "facts": [{"id": "name", "field": "name", "value": "Masked Owl", **first}],
        "identity": {**identity, "persona_of": "mira", "revealed_at": source[1]["id"],
                     "known_by": [{"character_id": "mira", "from_when": source[1]["id"]}]}}])
    early = store.visible(index, source[0]["id"], names_until=source[1]["id"], book="school", volume=1)
    assert "identity" not in next(c for c in early["characters"] if c["id"] == "owl")
    late = store.visible(index, source[1]["id"], book="school", volume=1)
    owl = next(c for c in late["characters"] if c["id"] == "owl")
    assert owl["identity"]["persona_of"] == "mira" and owl["identity"]["known_by"]
    assert {c["id"] for c in late["characters"]} == {"mira", "owl"}


def test_name_parts_and_direct_address_dedup_are_deterministic():
    source = rows("Mira Vale greeted Ivo.")
    raw = {"characters": [{"ref": "new", "name": "Mira Vale", "mentions": [
        {"segment": source[0]["id"], "surface": "Mira"}], "facts": []}],
        "relations": [], "address": []}
    converted = enrichment.convert(raw, source, [], book="school", volume=1, series="school-series")
    card = converted["characters"][0]
    assert {f["value"] for f in card["facts"] if f["field"] == "alias"} == {"Mira", "Vale"}
    base = {"id": "pair1", "from_id": "mira", "to_id": "ivo", "self_term": "em", "other_term": "thầy",
            "condition": "school", "confidence": "high", "known_at": source[0]["id"]}
    assert address_error({**base, "other_term": "anh ấy"}, {}) == "third_person_only_other_term"
    assert address_error({**base, "self_term": "Mira", "other_term": "Ivo"}, {
        "mira": "Mira", "ivo": "Ivo"}) == "name_only_placeholder"
    assert address_error({**base, "self_term": "Mira", "other_term": "Ivo", "condition": "name-calling"}, {
        "mira": "Mira", "ivo": "Ivo"}) == "name_only_placeholder"
    selected, rejected = deduplicate_addresses([base, {**base, "id": "pair2", "confidence": "low"}])
    assert len(selected) == 1 and rejected == ["pair2"]


def test_whole_chapter_context_and_span_coverage_are_checkpointed(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    result = execute(s, root, work, pool)
    assert result["e1"]["window_count"] == 4
    assert all(r["span_coverage"] == 1 and r["span_inventory"] == 1 for r in result["p2"].values())
    requests = [p for p in pool.client.calls if "target_ids" in p]
    assert requests and all("read_only_scene" in p and "already_labelled" in p for p in requests)
    assert any("*small*" in r["en"] for p in requests for r in p["segments"])
    persisted = list(ctx.paths.path("analysis/v2/p2_analysis").glob("**/requests/*.json"))
    assert persisted and all("payload" in json.loads(p.read_text()) for p in persisted)
    assert Path(result["span_review"]).exists()


def test_regression_gold_is_explicit_and_never_read_by_inference(tmp_path):
    baseline = {"c001-s0001": {"kind": "dialogue", "speaker": "unknown", "addressee": "none"}}
    path = tmp_path / "gold.yaml"
    regression.create(path, baseline, list(baseline), {"c001-s0001": {"speaker": "mira"}})
    assert regression.evaluate(path, baseline)["correct"] == 0
    updated = copy.deepcopy(baseline)
    updated["c001-s0001"]["speaker"] = "mira"
    assert regression.evaluate(path, updated)["correct"] == 1
    with pytest.raises(ArtifactConflict, match="differs"):
        regression.create(path, baseline, list(baseline), {})
    assert "regression" not in Path(analysis.__file__).read_text()
    assert "attribution-gold" not in Path(pipeline.__file__).read_text()


def test_new_stratified_check_excludes_all_old_items(tmp_path):
    source, predictions = {"segments": []}, []
    for number in range(1, 81):
        sid = f"c001-s{number:04d}"
        row = {"id": sid, "chapter": 1, "ordinal": number, "text": '"Hello from the avatar!"',
               "styles": [], "kind": "dialogue"}
        labels = {}
        if number > 40:
            row["styles"] = [{"start": 1, "end": 6, "style": "italic"}]
            labels[sid + "-i001"] = SPAN_TYPES[number % len(SPAN_TYPES)]
        source["segments"].append(row)
        predictions.append({"id": sid, "kind": "dialogue", "speaker": "mira", "addressee": "none",
                            "confidence": "medium", "cue_type": "turn_taking", "cue": "", "warnings": [],
                            "channel": "neurospeak" if 41 <= number <= 50 else "spoken", "span_labels": labels})
    path = tmp_path / "check.md"
    attribution.generate(path, {1: {"segments": predictions[:40]}}, source, {}, "old")
    result = attribution.generate(path, {1: {"segments": predictions}}, source, {}, "new", stratified=True)
    manifest = json.loads(path.with_suffix(".json").read_text())
    assert all(int(sid[-4:]) > 40 for sid in manifest["ids"])
    assert result["samples"] == 40 and result["requirements_met"]
    assert "*Hello*" in path.read_text()


def test_e1_personas_and_groups_are_proposals_with_literal_identity_evidence():
    source = rows("Mira met the council.", "Star Finch was Mira's school-net avatar.")
    raw = {"characters": [
        {"ref": "new", "name": "Mira", "entity_kind": "person",
         "mentions": [{"segment": source[0]["id"], "surface": "Mira"}], "facts": []},
        {"ref": "new", "name": "Star Finch", "entity_kind": "persona", "persona_kind": "school_net_avatar",
         "mentions": [{"segment": source[1]["id"], "surface": "Star Finch"}], "facts": []},
        {"ref": "new", "name": "the council", "entity_kind": "group",
         "mentions": [{"segment": source[0]["id"], "surface": "the council"}], "facts": []}],
        "relations": [], "address": [], "personas": [{
            "persona_name": "Star Finch", "person_name": "Mira", "revealed_at": source[1]["id"],
            "known_by": [{"name": "Mira", "from_when": source[1]["id"]}],
            "evidence": [source[1]["id"]], "quote": source[1]["text"], "confidence": "high"}]}
    result = enrichment.convert(raw, source, [], book="school", volume=1, series="school-series")
    cards = result["characters"]
    persona = next(c for c in cards if c["entity_kind"] == "persona")
    person = next(c for c in cards if c["label"] == "Mira")
    assert persona["identity"]["persona_of"] == person["id"]
    assert persona["identity"]["is_reveal"] is False
    assert persona["identity"]["status"] == "proposed" and persona["identity"]["known_by"]
    assert next(c for c in cards if c["entity_kind"] == "group")["label"] == "the council"


def test_e1b_output_is_evidence_bound_but_never_applied(tmp_path, monkeypatch):
    from lnab.services.profiles import LLMProfile
    from lnab.translation.pass_state import PassState, identity
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    source = {"segments": rows("Mira was Ivo's guest.")}
    candidates = {"characters": [
        {"id": "mira", "label": "Mira", "entity_kind": "person", "facts": []},
        {"id": "ivo", "label": "Ivo", "entity_kind": "person", "facts": []}]}
    before = copy.deepcopy(candidates)
    def propose(prompt, text, **kwargs):
        return {"finish_reason": "stop", "reasoning": "", "seconds": .1, "content": json.dumps({
            "proposals": [{"kind": "same_as", "from_id": "mira", "to_id": "ivo", "value": "",
                           "reason": "Synthetic deliberately questionable proposal",
                           "evidence": ["c001-s0001"], "quote": "Mira was Ivo's guest.",
                           "confidence": "low"}]})}
    monkeypatch.setattr(pool.client, "request", propose)
    ctx.services, ctx.cancel_check = pool, lambda: None
    state = PassState(ctx, "e1_consolidate", "v2-consolidate", identity(ctx, 1, prompts={}, inputs={}))
    result = consolidation.run(state, candidates, source, LLMProfile(context=32768),
                               "Synthetic identity review", book="school", volume=1)
    assert result["applied"] == 0 and result["proposals"][0]["applied"] is False
    assert result["proposals"][0]["status"] == "proposed" and candidates == before


def test_identity_lookahead_cannot_cross_scene_or_chapter(tmp_path):
    source = rows("A visitor arrived.", "Mira Vale entered.")
    source[1]["scene_id"] = "later_scene"
    index = {r["id"]: r for r in source}
    claim = bind({"evidence": [source[1]["id"]], "quote": "Mira Vale", "confidence": "high"},
                 index, book="school", volume=1)
    store = manual_store(tmp_path, [{"id": "mira", "label": "Mira Vale", "facts": [
        {"id": "name", "field": "name", "value": "Mira Vale", **claim}]}])
    view = store.visible(index, source[0]["id"], names_until=source[1]["id"], book="school", volume=1)
    assert view["characters"] == []


def test_explicit_resume_retains_exhausted_validation_batch(tmp_path, monkeypatch):
    from lnab.storage import file_hash
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    original = pool.client.request
    count = 0
    def fail_three(prompt, text, **kwargs):
        nonlocal count
        count += 1
        if count <= 3:
            return {"finish_reason": "stop", "content": "not JSON", "reasoning": "", "seconds": .1}
        assert "validation_feedback" in json.loads(text)
        return original(prompt, text, **kwargs)
    monkeypatch.setattr(pool.client, "request", fail_three)
    with pytest.raises(ValueError, match="failed after 3"):
        execute(s, root, work, pool, action="enrich")
    saved = {p: (file_hash(p), p.stat().st_mtime_ns) for p in
             ctx.paths.path("analysis/v2/e1_extract").glob("**/attempts/*.json")}
    # Only the first resumed call needs feedback; later independent windows do not.
    def recover(prompt, text, **kwargs):
        nonlocal count
        if count == 3:
            assert "validation_feedback" in json.loads(text)
        count += 1
        return original(prompt, text, **kwargs)
    monkeypatch.setattr(pool.client, "request", recover)
    execute(s, root, work, pool, action="enrich", explicit=True)
    assert saved == {p: (file_hash(p), p.stat().st_mtime_ns) for p in saved}


def test_dialogue_channel_is_required_by_generation_schema_not_only_sanitize():
    from lnab.translation.contracts import analysis_schema
    from lnab.translation.inference import validate_schema
    sid = "c001-s0001"
    row = {"kind": "dialogue", "speaker": "unknown", "addressee": "none", "cue_type": "context",
           "confidence": "medium", "attitude": "", "register": "neutral", "emotion": "", "evidence": [sid]}
    data = {"segments": {sid: row}, "pov": "unknown"}
    schema = analysis_schema([sid], [sid], [])
    with pytest.raises(ValueError, match="No allowed row shape"):
        validate_schema(data, schema)
    row["channel"] = "spoken"
    validate_schema(data, schema)
    row["kind"] = "thought"
    row.pop("channel")
    validate_schema(data, schema)
    from lnab.providers.registry import Budget, load_registry
    registry = load_registry(Path(__file__).resolve().parents[1] / "config/models.yaml")
    budget = Budget.from_model(registry.entry("qwen-local"))
    assert budget.planned_input + 1024 == budget.input


@pytest.mark.parametrize("interrupt", ["outcome", "child"])
def test_schema_fix_resume_preserves_failure_reason_and_existing_split(tmp_path, monkeypatch, interrupt):
    from lnab.storage import file_hash
    from lnab.translation.pass_state import PassState
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool, action="enrich")
    original_schema, original_request = analysis.analysis_schema, pool.client.request
    original_tokens, original_save = pool.client.prompt_tokens, PassState.save
    parent_targets = None
    injected = False

    def legacy_schema(*args, **kwargs):
        schema = original_schema(*args, **kwargs)
        for row in schema["properties"]["segments"]["properties"].values():
            for branch in row["anyOf"]:
                if "channel" in branch["required"]:
                    branch["required"].remove("channel")
        return schema

    def omit_channel_once(prompt, text, **kwargs):
        nonlocal injected, parent_targets
        result = original_request(prompt, text, **kwargs)
        payload = json.loads(text)
        if not injected and "target_ids" in payload:
            parent_targets = payload["target_ids"]
            data = json.loads(result["content"])
            next(r for r in data["segments"].values() if r["kind"] == "dialogue").pop("channel")
            result["content"] = json.dumps(data)
            injected = True
        return result

    def tokens(prompt, text):
        if interrupt == "child" and "previous response failed validation" in prompt:
            return 24000  # Reproduce pre-fix feedback overflow and recursive splitting.
        return original_tokens(prompt, text)

    def crash(self, name, data):
        if interrupt == "child" and self.stage == "p2_analysis" and name == "splits/w0001.json":
            return  # Legacy runs did not persist the parent split decision.
        original_save(self, name, data)
        if self.stage == "p2_analysis" and (
                interrupt == "outcome" and name == "outcomes/w0001-0.json" or
                interrupt == "child" and name == "windows/w0001a.json"):
            raise KeyboardInterrupt("synthetic schema-fix interruption")

    with monkeypatch.context() as m:
        m.setattr(analysis, "analysis_schema", legacy_schema)
        m.setattr(pool.client, "request", omit_channel_once)
        m.setattr(pool.client, "prompt_tokens", tokens)
        m.setattr(PassState, "save", crash)
        with pytest.raises(KeyboardInterrupt):
            execute(s, root, work, pool, action="analyze", chapters="1")
    outcomes = list(ctx.paths.path("analysis/v2/p2_analysis/ch001").glob("*/outcomes/w0001-0.json"))
    assert len(outcomes) == 1
    saved = {p: (file_hash(p), p.stat().st_mtime_ns) for p in outcomes}
    if interrupt == "child":
        assert not list(ctx.paths.path("analysis/v2/p2_analysis/ch001").glob("*/splits/w0001.json"))
    result = execute(s, root, work, pool, action="analyze", chapters="1", explicit=True)
    assert result["p2"]["1"]["coverage"] == 13
    assert saved == {p: (file_hash(p), p.stat().st_mtime_ns) for p in saved}
    if interrupt == "child":
        assert sum(r.get("target_ids") == parent_targets for r in pool.client.calls) == 1
