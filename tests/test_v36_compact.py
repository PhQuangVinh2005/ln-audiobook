"""V3.6 smaller prompts on invented people: nothing useful lost, nothing repeated."""
import copy
import json

import pytest
import yaml

from lnab.application import translate_literary
from lnab.cache import StaleWork
from lnab.translation import analysis, checks, compact, context, formatting, literary, rich
from test_v2 import execute, setup
from test_v21 import manual_store, rows
from test_v3 import WriterPool


def person(cid, label, *facts, status="approved"):
    return {"id": cid, "label": label, "status": status, "entity_kind": "person", "names": [{"value": label}],
            "facts": [{"field": f, "value": v, "status": s} for f, v, s in facts]}


def test_scene_window_is_local_but_keeps_the_nearest_mention_of_a_missing_person():
    source = rows(*[{2: "Ivo sat down.", 5: "Ivo waited."}.get(n, "Mira walked on.") for n in range(200)])
    index, ids = {r["id"]: r for r in source}, [r["id"] for r in source]
    cast = [person("mira", "Mira"), person("ivo", "Ivo"), person("zed", "Zed")]
    chosen = compact.scene_window(ids, 100, 132, len(ids), cast, index)
    assert chosen[0] == ids[5]  # Nearest earlier mention only; Zed is never named, so nothing is added.
    assert chosen[1:] == ids[60:152]
    # A smaller radius comes from an input limit: do not add text back.
    assert compact.scene_window(ids, 100, 132, 3, cast, index) == ids[97:135]
    assert compact.scene_window(ids[:30], 0, 24, 30, cast, index) == ids[:30]


def test_analysis_payload_prefers_approved_facts_and_drops_bookkeeping():
    row = rows("“Go,” said Mira.")[0]
    knowledge = {"characters": [person("mira", "Mira", ("role", "pilot", "approved"), ("role", "guess", "proposed"),
                                       ("age", "20", "proposed"), ("inner_self", "mình", "approved"),
                                       ("speech_cue", "curt", "approved"))],
                 "personas": [], "speech_hints": [], "scene_pov": {}, "relations": [{"kind": "friend"}],
                 "address": [], "speech_candidates": {row["id"]: [], "x": [
                     {"field": "speaker", "character_id": "mira", "cue_type": "speech_tag", "cue_quote": "said Mira",
                      "confidence": "high"}]}}
    before = copy.deepcopy(knowledge)
    sent = compact.analysis_payload([row["id"]], knowledge, [], [{"id": "r", "en": "Before.", "plain": "Before."}],
                                    [{**rich.payload(row), "quoted_spans": rich.quotes(row)}])
    assert sent["knowledge"]["characters"] == [{
        "id": "mira", "kind": "person", "status": "approved", "names": ["Mira"],
        "facts": {"role": ["pilot"]}, "proposed_facts": {"age": ["20"]}}]
    assert "relations" not in sent["knowledge"] and list(sent["knowledge"]["speech_candidates"]) == ["x"]
    assert sent["read_only_scene"] == {"r": "Before."}
    assert set(sent["segments"][0]) == {"id", "en", "kind_hint", "quoted_spans", "italic_spans"}
    assert knowledge == before


def test_wrong_optional_persona_does_not_reject_a_valid_window():
    source = rows("“Go,” said Mira.")
    sid, qid = source[0]["id"], rich.quotes(source[0])[0]["id"]
    knowledge = {"characters": [person("mira", "Mira"), person("ivo", "Ivo")],
                 "personas": [{"id": "mask", "person_id": "ivo"}], "require_quote_labels": True}
    speech = {"speaker": "mira", "addressee": "none", "as_persona": "mask", "confidence": "high",
              "cue_type": "speech_tag", "channel": "spoken"}
    raw = {"kind": "dialogue", **speech, "evidence": [sid], "quote_attribution": {qid: {"type": "speech", **speech}}}
    result, notes = analysis.sanitize({"segments": {sid: raw}}, [sid], source, knowledge, book="b", volume=1)
    assert result[sid]["speaker"] == "mira" and "as_persona" not in result[sid]
    assert "as_persona" not in result[sid]["quote_attribution"][qid]
    assert sum("invalid_as_persona_dropped" in n for n in notes) == 2
    raw["speaker"] = "nobody"
    with pytest.raises(ValueError):  # A wrong speaker is still an error.
        analysis.sanitize({"segments": {sid: raw}}, [sid], source, knowledge, book="b", volume=1)


def store_with(tmp_path, address=(), relations=()):
    store = manual_store(tmp_path, [{"id": "mira", "label": "Mira", "status": "approved"},
                                    {"id": "ivo", "label": "Ivo", "status": "approved"}])
    data = store.load()
    base = {"valid_from": {"volume": 1, "chapter": 1}, "from_id": "mira", "to_id": "ivo"}
    data["address"] = [{**base, **a} for a in address]
    # Proposals learned in an earlier volume keep their status and are visible in this one.
    data["relations"] = [{**base, "valid_from": {"volume": 0, "chapter": 1}, "status": "proposed", **r}
                         for r in relations]
    store.load = lambda **_: copy.deepcopy(data)
    return store


def speech(row):
    return {"id": row["id"], "kind": "dialogue", "speaker": "mira", "addressee": "ivo", "span_labels": {},
            "span_speakers": {}, "quote_attribution": {q["id"]: {
                "type": "speech", "speaker": "mira", "addressee": "ivo", "channel": "spoken"} for q in rich.quotes(row)}}


def unit_of(row, store):
    return context.segment_context(row, speech(row), store, {row["id"]: row}, book="school", volume=1, pov="mira")


def test_only_pairs_without_approved_address_get_a_hint(tmp_path):
    row = rows("“I like you.”")[0]
    pair = {"id": "a", "self_term": "tớ", "other_term": "cậu", "persona_id": "", "condition": "",
            "knowledge_condition": "any"}
    kinds = [{"kind": "childhood_friend"}, {"kind": "Childhood friend"}, {"kind": "rival", "status": "approved"}]
    missing = unit_of(row, store_with(tmp_path / "a", relations=kinds))["units"][0]
    assert [r["kind"] for r in missing["pair_hint"]["relations"]] == ["rival", "childhood friend"]
    approved = unit_of(row, store_with(tmp_path / "b", [{**pair, "status": "approved"}], kinds))["units"][0]
    assert approved["address"] and "pair_hint" not in approved
    # A pair withheld by a knowledge gate must not be hinted around the gate.
    gated = unit_of(row, store_with(tmp_path / "c", [
        {**pair, "status": "approved", "knowledge_condition": "unknown"}], kinds))["units"][0]
    assert gated["address"] == [] and "pair_hint" not in gated


def assembled(items):
    return context.assemble(items, style={"tone": "calm", "audio": "admin"}, history=[],
                            memory={"previous_chapter": {"scenes": []}, "current_scene_so_far": {
                                "summary": {}, "recent_completed_extract": [
                                    {"id": "p", "en": "“Hi.”", "vi": "<q:p-q001>“Chào.”</q:p-q001>"}]}})


def test_draft_payload_sends_cards_once_and_the_latest_lines_of_an_unsettled_pair(tmp_path):
    source = rows("“I like you.”", "“You know me.”", "“I will wait for you.”")
    store = store_with(tmp_path, relations=[{"kind": "friend"}])
    contexts = {r["id"]: unit_of(r, store) for r in source}
    output = {r["id"]: formatting.tagged(r).replace(r["text"], f"“Câu {n}.”") for n, r in enumerate(source)}
    pairs = compact.remember_pairs({}, contexts, output, list(contexts))
    assert [x["vi"] for x in pairs["mira|ivo"]] == ["“Câu 1.”", "“Câu 2.”"]  # Latest two, plain text.
    full = assembled(list(contexts.values()))
    before = copy.deepcopy(full)
    sent = compact.draft_payload(full, pairs)
    assert full == before
    assert [c["id"] for c in sent["characters"]] == ["mira", "ivo"]
    assert "cards" not in json.dumps(sent) and '"plain"' not in json.dumps(sent)
    assert sent["style"] == {"tone": "calm"}
    assert sent["address_hints"] == [{"from": "mira", "to": "ivo", "relations": [
        {"from": "mira", "to": "ivo", "kind": "friend"}], "earlier_lines": [
            {"en": "“You know me.”", "vi": "“Câu 1.”"}, {"en": "“I will wait for you.”", "vi": "“Câu 2.”"}]}]
    assert "<q:p-q001>" in sent["recent_bilingual"][0]["vi"]  # Anchors in the example stay.
    assert [u["source"] for s in sent["segments"] for u in s["units"]] == [r["text"] for r in source]


def test_lost_space_between_inline_spans_is_restored_only_at_word_boundaries():
    row = rows("the last century was unbelievable")[0]
    row["styles"] = [{"start": 0, "end": 8, "style": "italic"}, {"start": 9, "end": 16, "style": "italic"},
                     {"start": 23, "end": 28, "style": "italic"}]
    a, b, c = (s["id"] for s in rich.spans(row))
    broken = f"<i:{a}>thế kỷ</i:{a}><i:{b}>trước</i:{b}>thật khó<i:{c}>tin</i:{c}>"
    fixed = compact.join_words(row, broken)
    assert formatting.plain(fixed) == "thế kỷ trước thật khótin"  # The last English span starts inside a word.
    assert not formatting.errors(row, fixed)
    assert compact.join_words(row, fixed) == fixed


def test_word_split_across_source_lines_is_separated_unless_it_is_a_source_name():
    row = rows("a nickname for Kestrelina")[0]
    row["styles"] = [{"start": 0, "end": 6, "style": "italic"}, {"start": 6, "end": 19, "style": "italic"},
                     {"start": 19, "end": 25, "style": "italic"}]
    a, b, c = (s["id"] for s in rich.spans(row))
    text = f"<i:{a}>biệt</i:{a}><i:{b}>danh của Kest</i:{b}><i:{c}>relina</i:{c}>"
    assert formatting.plain(compact.join_words(row, text)) == "biệt danh của Kestrelina"


@pytest.mark.parametrize("text,hard", [
    ("“Mày tưởng mình ghê gớm à? Tao chê.”", 0), ("“Tao thấy con côn trùng như mày.”", 0),
    ("“Mình chê bạn.”", 2), ("“Tôi chê mày.”", 1)])
def test_ambiguous_words_are_no_conflict_beside_the_approved_form(tmp_path, text, hard):
    row = rows("“I despise you.”")[0]
    store = store_with(tmp_path, [{"id": "a", "self_term": "tao", "other_term": "mày", "status": "approved",
                                   "persona_id": "", "condition": "", "knowledge_condition": "any"}])
    output = {row["id"]: formatting.tagged(row).replace(row["text"], text)}
    result = checks.evaluate([row], {row["id"]: unit_of(row, store)}, output)
    assert sum(f["kind"] == "address" and f["severity"] == "hard" for f in result["flags"]) >= hard
    assert (hard == 0) == (not any(f["kind"] == "address" for f in result["flags"]))


def test_second_pass_is_off_by_default_and_can_be_enabled(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool, generate_check=False)
    assert s.translate.refine is False
    writer = WriterPool()
    translate_literary("school", s, root, work, services=writer, chapters="1")
    assert not [c for c in writer.client.calls if "draft" in c and "targeted_violations" not in c]
    draft, refined = (literary.saved(ctx, stage, "ch001")["segments"] for stage in ("p4_draft", "p5_refine"))
    assert draft == refined
    assert "pair_lines" in literary.saved(ctx, "p7_memory", "ch001")
    writer.client.calls.clear()
    s.translate.refine = True
    translate_literary("school", s, root, work, services=writer, chapters="1", explicit=True)
    assert [c for c in writer.client.calls if "draft" in c and "targeted_violations" not in c]


def test_editing_address_stales_translation_but_not_speaker_attribution(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool, chapters="1", generate_check=False)
    writer = WriterPool()
    translate_literary("school", s, root, work, services=writer, chapters="1")
    path = work / "series/school-series/address.yaml"
    data = yaml.safe_load(path.read_text())
    data[0].update(status="approved", self_term="tôi")
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
    pool.client.calls.clear()
    writer.client.calls.clear()
    execute(s, root, work, pool, action="analyze", chapters="1")
    assert pool.client.calls == [] and ctx.state.job("ch001", "p2_analysis")["status"] == "DONE"
    with pytest.raises(StaleWork):
        translate_literary("school", s, root, work, services=writer, chapters="1")
    assert writer.client.calls == []
