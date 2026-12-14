"""Book-neutral V2.3 fixtures: private approvals, person identity and one rerun."""
import copy
import json
from pathlib import Path

import pytest
import yaml

from lnab.cache import StaleWork
from lnab.translation import analysis, cues, overrides, pipeline, regression, rich, turns
from lnab.translation.contracts import analysis_schema
from lnab.translation.evidence import name_like, visible
from lnab.translation.identities import address_error, name_parts
from lnab.translation.inference import validate_schema
from test_v2 import execute, setup
from test_v21 import manual_store, rows


def person(cid):
    return {"id": cid, "label": cid.title(), "entity_kind": "person", "status": "approved",
            "names": [{"value": cid.title(), "known_at": "", "evidence": []}]}


def test_approved_facts_are_volume_wide_rejected_never_visible():
    index = {r["id"]: r for r in rows("The visitor arrived.", "A secret was revealed.")}
    first, last = index
    base = {"origin": "manual", "status": "approved", "valid_from": {"volume": 1, "chapter": 8},
            "known_at": last, "source_book": "school"}
    assert visible(base, index, first, book="school", volume=1)
    assert not visible({**base, "status": "rejected"}, index, first, book="school", volume=1)
    assert not visible({**base, "valid_from": {"volume": 2, "chapter": 1}}, index, last, book="school", volume=1)
    assert not visible({**base, "reveal": True}, index, first, book="school", volume=1)


def test_person_enums_ignore_persona_reveal_but_naming_view_keeps_gate(tmp_path):
    source = rows('The amber fox said, “Wait.”', "Mira arrived.", "Her identity became public.")
    index = {r["id"]: r for r in source}
    store = manual_store(tmp_path, [
        {"id": "mira", "label": "Mira", "status": "approved", "main": True,
         "facts": [{"field": "speech_cue", "value": "Calm and formal.", "status": "approved"}]},
        {"id": "fox", "label": "amber fox", "status": "approved", "entity_kind": "persona",
         "identity": {"persona_of": "mira", "revealed_at": source[-1]["id"], "known_at": source[-1]["id"],
                      "source_book": "school", "origin": "manual", "status": "approved",
                      "known_by": [{"character_id": "mira", "from_when": source[0]["id"]}]}},
        {"id": "bad", "label": "Wrong Person", "status": "rejected"}])
    view = analysis.context_for(store, index, [source[0]["id"]], [source[0]["id"]], book="school", volume=1)
    assert {c["id"] for c in view["characters"]} == {"mira"}
    assert view["personas"][0]["person_id"] == "mira" and view["speech_hints"]
    schema = analysis_schema([source[0]["id"]], list(index), ["mira"], persona_ids=["fox"])
    branches = schema["properties"]["segments"]["properties"][source[0]["id"]]["anyOf"]
    vocabularies = [set(choice.get("enum", [])) for branch in branches
                    if (speaker := branch["properties"].get("speaker"))
                    for choice in speaker.get("anyOf", [speaker])]
    assert all("fox" not in vocabulary for vocabulary in vocabularies)
    assert any("mira" in vocabulary for vocabulary in vocabularies)
    early = store.visible(index, source[0]["id"], book="school", volume=1)
    assert "identity" not in next(c for c in early["characters"] if c["id"] == "fox")
    assert "bad" not in {c["id"] for c in store.load()["characters"]}
    assert "bad" in {c["id"] for c in store.load(include_rejected=True)["characters"]}


@pytest.mark.parametrize("verb", ["asserted", "informed", "repeated", "muttered", "responded",
                                 "inquired", "urged", "returned", "called out", "snapped"])
def test_wider_speech_verbs_and_no_narration_vocatives(verb):
    card = person("mira")
    row = rows(f'“Go,” Mira {verb}.')[0]
    assert any(c["field"] == "speaker" for c in cues.candidates(row, [card]))
    assert not cues.candidates(rows("Mira, tired from the walk, sat down.")[0], [card])
    assert any(c["field"] == "addressee" for c in cues.candidates(rows('“Mira, wait!”')[0], [card]))


@pytest.mark.parametrize("category", ["scare_quote", "term", "title", "quoted_text"])
def test_non_speech_quote_has_no_attribution(category):
    source = rows('The feature was called “object overlap”.')
    sid = source[0]["id"]
    qid = rich.quotes(source[0])[0]["id"]
    schema = analysis_schema([sid], [sid], ["mira"], quote_ids=[qid])
    raw = {"kind": "narration", "quote_attribution": {qid: {"type": category}}}
    validate_schema({"segments": {sid: raw}, "pov": "mira"}, schema)
    out, _ = analysis.sanitize({"segments": {sid: raw}}, [sid], source,
        {"characters": [person("mira")], "require_quote_labels": True}, book="school", volume=1)
    assert out[sid]["quote_attribution"][qid] == {"type": category}
    raw["quote_attribution"][qid]["speaker"] = "mira"
    with pytest.raises(ValueError):
        validate_schema({"segments": {sid: raw}, "pov": "mira"}, schema)


def test_thought_has_no_channel_and_group_description_is_allowed():
    sid = "c001-s0001"
    schema = analysis_schema([sid], [sid], ["mira"])
    row = {"kind": "thought", "speaker": "mira", "addressee": "none", "cue_type": "context",
           "confidence": "medium", "attitude": "", "register": "neutral", "emotion": "", "evidence": [sid]}
    data = {"segments": {sid: row}, "pov": "mira"}
    validate_schema(data, schema)
    row["channel"] = "spoken"
    with pytest.raises(ValueError):
        validate_schema(data, schema)
    row.update(kind="dialogue", speaker="group:nearby spectators")
    validate_schema(data, schema)
    row["speaker"] = "invented-id"
    with pytest.raises(ValueError):
        validate_schema(data, schema)


def turn_rows():
    source = rows(*['“Yes.”'] * 4)
    predicted = []
    for i, row in enumerate(source):
        a, b = (("mira", "ivo"), ("ivo", "mira"), ("unknown", "unknown"), ("unknown", "unknown"))[i]
        predicted.append({"id": row["id"], "kind": "dialogue", "speaker": a, "addressee": b,
            "model_speaker": a, "model_addressee": b, "warnings": [], "channel": "spoken",
            "quote_attribution": {row["id"]+"-q001": {"type": "speech", "speaker": a,
                "addressee": b, "channel": "spoken", "confidence": "low", "cue_type": "context"}}})
    return {r["id"]: r for r in source}, predicted


def test_alternation_only_fills_unknown_preserves_named_and_records_rule():
    index, predicted = turn_rows()
    assert turns.fill_unknown_turns(predicted, index, [person("mira"), person("ivo")]) == 2
    assert [r["speaker"] for r in predicted] == ["mira", "ivo", "mira", "ivo"]
    assert predicted[2]["model_speaker"] == "unknown" and predicted[2]["confidence"] == "medium"
    assert predicted[2]["quote_attribution"][predicted[2]["id"]+"-q001"]["postprocess"]["rule"]


@pytest.mark.parametrize("stop", ["tag", "scene", "new_person", "group", "multiple_quotes"])
def test_alternation_stops_on_ambiguity_or_boundary(stop):
    index, predicted = turn_rows()
    third = index[predicted[2]["id"]]
    if stop == "tag":
        third["text"] += " Ivo muttered."
    elif stop == "scene":
        third["scene_id"] = "new_scene"
    elif stop == "new_person":
        third["text"] += " Lina arrived."
    elif stop == "group":
        q = next(iter(predicted[2]["quote_attribution"].values()))
        q["addressee"] = "group:visitors"
    else:
        predicted[2]["quote_attribution"]["extra"] = copy.deepcopy(next(iter(predicted[2]["quote_attribution"].values())))
    turns.fill_unknown_turns(predicted, index, [person("mira"), person("ivo"), person("lina")])
    assert predicted[2]["speaker"] == "unknown"


@pytest.mark.parametrize("self_,other,error", [
    ("I", "you", "non_vietnamese_self_term"),
    ("tôi", "kid", "non_vietnamese_other_term"),
    ("Mira", "cậu", "name_only_placeholder"),
    ("tôi", "cô ấy", "third_person_only_other_term"),
    ("em", "senpai", None),
])
def test_vietnamese_address_validation(self_, other, error):
    assert address_error({"from_id": "mira", "to_id": "ivo", "self_term": self_,
                          "other_term": other, "condition": ""}, {"mira": "Mira", "ivo": "Ivo"}) == error


def test_descriptive_aliases_and_fuzzy_duplicate_names_are_not_identity(tmp_path):
    assert not name_like("Female") and not name_like("Middle-aged")
    assert name_parts("Female Nurse") == []
    store = manual_store(tmp_path, [{"id": "a", "label": "Mira Vale"}, {"id": "b", "label": "Ivo Vale"},
                                   {"id": "c", "label": "Mirabelle"}, {"id": "d", "label": "Female Nurse"}])
    assert {tuple(r["ids"]) for r in store.duplicates()} == {("a", "b")}


def test_different_approved_persona_owners_are_not_duplicate_candidates(tmp_path):
    store = manual_store(tmp_path, [
        {"id": "mira", "label": "Mira"}, {"id": "ivo", "label": "Ivo"},
        {"id": "fox", "label": "Amber Fox", "entity_kind": "persona", "identity": {
            "persona_of": "mira", "revealed_at": "c001-s0001", "status": "approved"}},
        {"id": "owl", "label": "Amber Owl", "entity_kind": "persona", "identity": {
            "persona_of": "ivo", "revealed_at": "c001-s0001", "status": "approved"}}])
    assert store.duplicates() == []


def test_p2_only_reuses_upstream_with_new_approved_knowledge_style_and_override(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool, action="enrich")
    series = work / "series/school-series"
    raw = yaml.safe_load((series / "characters.yaml").read_text())
    raw[0]["status"], raw[0]["origin"] = "approved", "manual"
    raw[0]["facts"].append({"field": "speech_cue", "value": "Calm replies.", "origin": "manual", "status": "approved"})
    (series / "characters.yaml").write_text(yaml.safe_dump(raw))
    (root / "config/style.yaml").write_text("narration: objective\n")
    original = pipeline.enrichment.run
    def cached(state, *args, **kwargs):
        assert state.cached
        return original(state, *args, **kwargs)
    monkeypatch.setattr(pipeline.enrichment, "run", cached)
    old_e1 = {p: p.read_bytes() for p in ctx.paths.path("analysis/v2/e1_extract").glob("**/*.json")}
    result = execute(s, root, work, pool, action="analyze", explicit=True, generate_check=False)
    assert result["attribution_check"] == {"generated": False}
    assert old_e1 == {p: p.read_bytes() for p in old_e1}
    assert Path(result["approved_summary"]).exists()
    check = work / "v2/attribution-check.md"
    assert not check.exists()
    count = len(pool.client.calls)
    execute(s, root, work, pool, action="analyze", generate_check=False)
    assert len(pool.client.calls) == count
    sid = "c001-s0004"
    index = {r["id"]: r for r in pipeline.source_and_scenes(ctx, [1], explicit=False)[0]["segments"]}
    override = {"version": 1, "entries": [{"book": "school", "volume": 1, "id": sid,
        "origin": "manual", "status": "approved", "set": {"speaker": raw[0]["id"]}}]}
    (series / "p2-overrides.yaml").write_text(yaml.safe_dump(override))
    assert overrides.load(series / "p2-overrides.yaml", book="school", volume=1, index=index)
    with pytest.raises(StaleWork):
        execute(s, root, work, pool, action="analyze", generate_check=False)
    assert len(pool.client.calls) == count


def test_override_is_not_returned_as_model_prediction(tmp_path):
    from lnab.storage import atomic_write, json_text
    import sqlite3
    sid = "c001-s0001"
    saved = {"segments": [{"id": sid, "speaker": "corrected"}],
             "unoverridden_segments": [{"id": sid, "speaker": "unknown"}]}
    atomic_write(tmp_path / "p2/result.json", json_text(saved))
    with sqlite3.connect(tmp_path / "state.db") as db:
        db.execute("CREATE TABLE jobs(stage TEXT,status TEXT,result_json TEXT)")
        db.execute("INSERT INTO jobs VALUES(?,?,?)",
                   ("p2_analysis", "DONE", json.dumps({"outputs": {"p2/result.json": ""}})))
    assert regression.load_predictions(tmp_path)[sid]["speaker"] == "unknown"


def test_manual_recorded_override_is_explicit_and_input_is_unchanged():
    source = rows("A recorded warning arrived.")
    sid = source[0]["id"]
    source[0]["styles"] = [{"start": 2, "end": 10, "style": "italic"}]
    predicted = [{"id": sid, "kind": "thought", "speaker": "mira", "addressee": "none", "warnings": []}]
    entries = [{"id": sid, "origin": "manual", "status": "approved", "set": {
        "kind": "message", "channel": "message", "speaker": "ivo", "addressee": "mira",
        "span_type": "recorded_message"}}]
    result = overrides.apply(predicted, entries, {sid: source[0]},
                             {"characters": [person("mira"), person("ivo")]})
    assert result[0]["speaker"] == "ivo" and result[0]["manual_override"]["model_score_credit"] is False
    assert set(result[0]["span_labels"].values()) == {"recorded_message"}
    assert predicted[0]["kind"] == "thought" and "manual_override" not in predicted[0]


def test_rejected_facts_links_and_proposals_do_not_return_to_prompts_or_review(tmp_path):
    source = rows("Mira entered.", "The amber fox appeared.")
    index = {r["id"]: r for r in source}
    store = manual_store(tmp_path, [
        {"id": "ivo", "label": "Ivo"},
        {"id": "mira", "label": "Mira", "status": "approved",
         "facts": [{"field": "role", "value": "wrong captain", "status": "rejected"}]},
        {"id": "fox", "label": "amber fox", "entity_kind": "persona", "status": "approved",
         "identity": {"persona_of": "mira", "revealed_at": source[1]["id"],
                      "origin": "manual", "status": "approved"}},
        {"id": "bad", "label": "Bad", "status": "rejected"},
        {"id": "other", "label": "Other", "same_as": "bad"}])
    assert "wrong captain" not in json.dumps(store.load())
    assert next(c for c in store.load()["characters"] if c["id"] == "other")["same_as"] is None
    review = store.review(index, book="school", volume=1, identity_proposals=[{
        "kind": "persona_of", "from_id": "fox", "to_id": "ivo",
        "value": "wrong link", "reason": "synthetic", "evidence": [source[1]["id"]]}])
    text = Path(review["path"]).read_text()
    assert text.index("**Mira**") < text.index("## Possible duplicate")
    assert "wrong link" not in text
    rejected = json.loads((store.root / "review/rejected-consolidation.json").read_text())
    assert rejected[0]["status"] == "rejected"
