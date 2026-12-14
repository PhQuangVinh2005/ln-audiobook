"""Synthetic V3 coverage: effective quotes/spans, bounded repair, no head changes."""
import copy
import json

import pytest
import yaml

from lnab.application import translate_literary
from lnab.cache import StaleWork
from lnab.translation import checks, context, formatting, literary, memory, rich
from lnab.translation.contracts import Address
from lnab.translation.inference import validate_schema
from lnab.storage import file_hash
from test_v2 import execute, setup
from test_v21 import manual_store, rows


def cards(tmp_path):
    return manual_store(tmp_path, [
        {"id": "mira", "label": "Mira", "status": "approved", "facts": [
            {"field": "inner_self", "value": "mình", "status": "approved"},
            {"field": "narration_default", "value": "cô", "status": "approved"},
            {"field": "narration_avoid", "value": "hắn", "status": "approved"},
            {"field": "inner_self", "value": "tôi", "status": "proposed"}]},
        {"id": "ivo", "label": "Ivo", "status": "approved"},
        {"id": "bad", "label": "Rejected", "status": "rejected"}])


def hint(row, *, category="thought"):
    return {"id": row["id"], "kind": "narration", "speaker": "narrator", "addressee": "none",
            "span_labels": {s["id"]: category for s in rich.spans(row)},
            "span_speakers": {s["id"]: "narrator" for s in rich.spans(row)},
            "quote_attribution": {q["id"]: {"type": "speech", "speaker": "mira", "addressee": "ivo",
                                           "channel": "neurospeak"} for q in rich.quotes(row)}}


def test_overlapping_anchors_exact_inventory_rendering():
    row = rows('Mira said, “Wait here.”')[0]
    row["styles"] = [{"start": 14, "end": len(row["text"]), "style": "italic"}]
    target = formatting.tagged(row)
    assert not formatting.errors(row, target)
    assert formatting.plain(target) == row["text"]
    assert "*" in formatting.markdown(target) and "<q:" not in formatting.markdown(target)
    assert formatting.errors(row, target + target)
    assert formatting.errors(row, target.replace("</i:", "</b:"))


def test_parent_narrator_cannot_steal_thought_or_approved_policy(tmp_path):
    row = rows("I must go.")[0]
    row["styles"] = [{"start": 0, "end": len(row["text"]), "style": "italic"}]
    store = cards(tmp_path)
    ctx = context.segment_context(row, hint(row), store, {row["id"]: row}, book="school", volume=1, pov="mira")
    assert ctx["units"][0]["speaker"] == "mira"
    assert ctx["units"][0]["kind"] == "thought"
    values = [f["value"] for c in ctx["cards"] for f in c["facts"] if f["field"] == "inner_self"]
    assert values == ["mình"]
    assert "Rejected" not in json.dumps(ctx)
    target = formatting.tagged(row).replace("I must go.", "Tôi phải đi.")
    result = checks.evaluate([row], {row["id"]: ctx}, {row["id"]: target})
    assert result["counts"]["thought_self"] == 1


def test_multiple_nonquoted_voice_spans_keep_parent_message_pair(tmp_path):
    row = rows("Wait. Then go.")[0]
    row["styles"] = [{"start": 0, "end": 5, "style": "italic"},
                     {"start": 6, "end": len(row["text"]), "style": "italic"}]
    raw = {**hint(row, category="recorded_message"), "kind": "message", "speaker": "ivo",
           "addressee": "mira", "manual_override": {"approved": True}}
    ctx = context.segment_context(row, raw, cards(tmp_path), {row["id"]: row},
                                  book="school", volume=1, pov="mira")
    assert len(ctx["units"]) == 2
    assert all(u["speaker"] == "ivo" and u["kind"] == "recorded_message" for u in ctx["units"])


def test_quote_level_english_tag_overrules_wrong_parent_and_p2(tmp_path):
    row = rows('“I need you,” Ivo muttered.')[0]
    store = cards(tmp_path)
    original = hint(row)
    ctx = context.segment_context(row, original, store, {row["id"]: row}, book="school", volume=1, pov="mira")
    assert ctx["units"][0]["speaker"] == "ivo" and ctx["units"][0]["channel"] == "spoken"
    assert original["quote_attribution"][row["id"]+"-q001"]["speaker"] == "mira"
    original["manual_override"] = {"approved": True}
    manual = context.segment_context(row, original, store, {row["id"]: row}, book="school", volume=1, pov="mira")
    assert manual["units"][0]["speaker"] == "mira"


def test_unnamed_english_speaker_is_not_the_named_p2_person(tmp_path):
    row = rows('A young girl looked up. She smiled and said gently, “Yes?”')[0]
    ctx = context.segment_context(row, hint(row), cards(tmp_path), {row["id"]: row},
                                  book="school", volume=1, pov="ivo")
    assert ctx["units"][0]["speaker"] == "unlisted"


def test_explicit_reply_does_not_inherit_unrelated_named_addressee(tmp_path):
    source = rows('A girl smiled. She asked, “Who are you?”', '“Mira,” Mira replied.')
    store = cards(tmp_path)
    first = hint(source[0])
    first["quote_attribution"][source[0]["id"]+"-q001"].update(speaker="ivo", addressee="mira")
    index = {r["id"]: r for r in source}
    previous = context.segment_context(source[0], first, store, index, book="school", volume=1, pov="mira")
    result = context.segment_context(source[1], hint(source[1]), store, index, book="school", volume=1,
                                     pov="mira", previous=previous)
    assert result["units"][0]["addressee"] == "unlisted"


def test_italic_direct_neurospeak_keeps_quote_voice_not_recalled_category(tmp_path):
    row = rows('“Can you hear?”')[0]
    row["styles"] = [{"start": 1, "end": len(row["text"])-1, "style": "italic"}]
    ctx = context.segment_context(row, hint(row, category="recalled_speech"), cards(tmp_path),
                                  {row["id"]: row}, book="school", volume=1, pov="mira")
    assert ctx["units"][1]["kind"] == "neurospeak" and ctx["units"][1]["speaker"] == "mira"


def test_plain_quote_invalid_neuro_cue_is_not_an_inner_voice(tmp_path):
    row = rows('“Whoa!” Mira stepped back. “Ah!”')[0]
    raw = hint(row)
    for q in raw["quote_attribution"].values():
        q["cue_quote"] = "Mira thought"
    ctx = context.segment_context(row, raw, cards(tmp_path), {row["id"]: row},
                                  book="school", volume=1, pov="mira")
    assert all(u["channel"] == "spoken" for u in ctx["units"])


def test_recent_memory_uses_eight_actual_vietnamese_sentences():
    recent = context.recent_sentences([{"id": "a", "en": "English.", "vi": " ".join(f"Câu {i}." for i in range(12))}])
    assert len(recent) == 8 and recent[0]["vi"] == "Câu 4."
    assert all(r["en"] == "English." for r in recent)


def test_address_omission_is_allowed_but_conflicts_are_flagged(tmp_path):
    store = cards(tmp_path)
    pair = Address(id="pair", from_id="mira", to_id="ivo", self_term="em", other_term="thầy", status="approved")
    (tmp_path / "address.yaml").write_text(yaml.safe_dump([pair.model_dump()]))
    row = rows('“I will tell you.”')[0]
    raw = hint(row)
    raw["quote_attribution"][row["id"]+"-q001"]["channel"] = "spoken"
    ctx = context.segment_context(row, raw, store, {row["id"]: row}, book="school", volume=1, pov="mira")
    target = formatting.tagged(row).replace("I will tell you.", "Sẽ nói sau.")
    result = checks.evaluate([row], {row["id"]: ctx}, {row["id"]: target})
    assert not result["flags"] and result["coverage"]["approved_address_units"] == 1
    bad = target.replace("Sẽ nói sau.", "Tôi sẽ nói với mày.")
    assert checks.evaluate([row], {row["id"]: ctx}, {row["id"]: bad})["hard"] >= 1


def test_persona_knowledge_gates_pairs_not_attribution(tmp_path):
    source = rows('“Can you help?” the amber fox asked.', "The secret became known.")
    store = manual_store(tmp_path, [
        {"id": "mira", "label": "Mira", "status": "approved"},
        {"id": "ivo", "label": "Ivo", "status": "approved"},
        {"id": "fox", "label": "amber fox", "entity_kind": "persona", "status": "approved",
         "identity": {"persona_of": "ivo", "status": "approved", "source_book": "school",
                      "revealed_at": source[1]["id"], "known_at": source[1]["id"],
                      "known_by": [{"character_id": "mira", "from_when": source[1]["id"]}]}}])
    pair = Address(id="pair", from_id="mira", to_id="ivo", self_term="tớ", other_term="cậu", status="approved")
    (tmp_path / "address.yaml").write_text(yaml.safe_dump([pair.model_dump()]))
    ctx = context.segment_context(source[0], hint(source[0]), store, {r["id"]: r for r in source},
                                  book="school", volume=1, pov="mira")
    assert ctx["units"][0]["speaker"] == "mira"  # P2 not gated by owner reveal
    assert ctx["units"][0]["address"] == []  # But unknown identity cannot use a friend pair


def test_memory_proposals_have_evidence_and_never_approve():
    row = rows("Mira opened the door.")[0]
    data = {"summary_en": "A door opened.", "summary_vi": "Cửa mở.",
            "proper_nouns": [{"en": "Mira", "vi": "Mira", "evidence": [row["id"]]}],
            "proposals": [{"kind": "fact", "description": "Opened a door", "quote": "opened the door",
                           "evidence": [row["id"]]}]}
    validate_schema(data, memory.schema([row["id"]]))
    memory.validate(data, {row["id"]: row}, book="school", volume=1)
    assert memory.proposals(data, {row["id"]: row}, book="school", volume=1)[0]["status"] == "proposed"
    data["proposals"][0]["quote"] = "invented quote"
    with pytest.raises(ValueError):
        memory.validate(data, {row["id"]: row}, book="school", volume=1)


def test_optional_memory_claim_rejection_preserves_summary_and_raw():
    row = {**rows("Mira opened the door.")[0], "vi": "Mira mở cửa."}
    raw = {"summary_en": "A door opened.", "summary_vi": "Cửa mở.",
           "proper_nouns": [{"en": "Invented", "vi": "Bịa đặt", "evidence": [row["id"]]},
                            {"en": "Mira", "vi": "Tên khác", "evidence": [row["id"]]},
                            {"en": "Mira", "vi": "Mira", "evidence": [row["id"]]}],
           "proposals": [{"kind": "fact", "description": "unsupported", "quote": "invented",
                          "evidence": [row["id"]]}]}
    before = copy.deepcopy(raw)
    accepted, rejected = memory.filter_claims(raw, {row["id"]: row}, book="school", volume=1)
    assert raw == before and accepted["summary_en"] == raw["summary_en"]
    assert len(rejected) == 3 and len(accepted["proper_nouns"]) == 1 and not accepted["proposals"]
    assert all(r["status"] == "rejected" for r in rejected)


def test_memory_recovery_keeps_historical_negative_outcome_and_makes_no_call(monkeypatch):
    from types import SimpleNamespace
    row = {**rows("Mira opened the door.")[0], "vi": "Mira mở cửa."}
    payload = {"segments": [row], "previous_scene_summary": {}}
    raw = {"summary_en": "A door opened.", "summary_vi": "Cửa mở.",
           "proper_nouns": [{"en": "Wrong", "vi": "Sai", "evidence": [row["id"]]}], "proposals": []}
    records = {"requests/window-0.json": {"payload": payload, "schema": memory.schema([row["id"]])},
               "attempts/window-0.json": {"finish_reason": "stop", "reasoning": "", "content": json.dumps(raw)},
               "outcomes/window-0.json": {"passed": False, "reason": "Proper noun needs literal English evidence"}}
    before = copy.deepcopy(records["outcomes/window-0.json"])
    state = SimpleNamespace(
        unit="ch001", stage="p7_memory",
        ctx=SimpleNamespace(paths=SimpleNamespace(root=SimpleNamespace(name="school")), volume=1),
        read=lambda name: records.get(name), save=lambda name, data: records.update({name: data}))
    def no_call(*args, **kwargs):
        pytest.fail("Must not repeat an inference to discard an optional unsupported noun")
    monkeypatch.setattr(literary, "_call", no_call)
    result = literary._memory_slice(state, "window", "prompt", payload, {row["id"]: row})
    assert result["data"]["proper_nouns"] == []
    assert result["recovered_from"]["attempt"] == 0
    assert records["outcomes/window-0.json"] == before
    assert literary._memory_slice(state, "window", "prompt", payload, {row["id"]: row}) == result


class WriterClient:
    def __init__(self):
        self.calls = []
        self.repair = "bad"
        self.corrupt_numbers = False

    def prompt_tokens(self, prompt, text):
        return len(prompt + text) // 4

    def request(self, prompt, text, *, schema, **kwargs):
        payload = json.loads(text)
        self.calls.append(payload)
        if "summary_en" in schema["properties"]:
            output = {"summary_en": "The scene continued.", "summary_vi": "Câu chuyện tiếp diễn.",
                      "proper_nouns": [], "proposals": []}
        elif "targeted_violations" in payload:
            # Malformed semantic repair must NEVER get another request on resume.
            return {"content": self.repair, "reasoning": "", "finish_reason": "stop", "seconds": 1}
        elif "draft" in payload:
            output = payload["draft"]
        else:
            output = {r["id"]: r["en"] for r in payload["segments"]}
            if self.corrupt_numbers:
                output = {sid: text.replace("13", "14") for sid, text in output.items()}
        return {"content": json.dumps(output), "reasoning": "", "finish_reason": "stop", "seconds": 1,
                "usage": {}, "timings": {}}


class WriterPool:
    def __init__(self):
        self.client = WriterClient()

    def ensure(self, kind, *, profile):
        assert profile.context == 32768 and not profile.thinking
        return self.client


def test_full_v3_resumes_without_calls_and_preserves_heads_p2(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool, generate_check=False)
    protected = {p: file_hash(p) for p in ctx.paths.root.rglob("*") if p.is_file() and
                 ("/text/" in str(p) or "/p2_analysis/" in str(p))}
    writer = WriterPool()
    result = translate_literary("school", s, root, work, services=writer)
    assert result["model_calls_this_run"] > 0 and result["reading_heads_unchanged"]
    assert set(result["chapters"]) == {1, 2, 3}
    assert all(ctx.state.head(n) is None for n in range(1, 5))
    assert all(file_hash(p) == digest for p, digest in protected.items())
    final = literary.checked_candidate(ctx, 1)
    assert set(final) == {r["id"] for r in literary.saved(ctx, "v2_source", "v2-source")["segments"]
                          if r["chapter"] == 1}
    p6 = literary.saved(ctx, "p6_checks", "ch001")
    assert isinstance(p6["output"], dict) and p6["segments"] == 13
    writer.client.calls.clear()
    again = translate_literary("school", s, root, work, services=writer)
    assert again["model_calls_this_run"] == 0 and writer.client.calls == []
    style = root / "config/style.yaml"
    style.write_text(style.read_text() + "\nextra: changed\n")
    with pytest.raises(StaleWork):
        translate_literary("school", s, root, work, services=writer)
    assert not writer.client.calls
    assert ctx.state.job("ch001", "p2_analysis")["status"] == "DONE"


def test_choose_preserves_original_on_tie():
    original = {"hard": 1, "flags": [1]}
    assert not checks.choose(original, copy.deepcopy(original))
    assert checks.choose(original, {"hard": 0, "flags": [1, 2]})


def test_old_p6_count_map_collision_recovers_only_recorded_choices(tmp_path, monkeypatch):
    from types import SimpleNamespace
    source = rows("Mira went home.")
    sid = source[0]["id"]
    key, base = "old", "analysis/v2/p6_checks/ch001/old"
    original = {"segments": 1, "checks": [{"repairs": [{"id": sid, "accepted": True}], "draft_kept": []}]}
    records = {"p6_checks": original, "p4_draft": {"segments": {sid: "Bản nháp."}},
               "p5_refine": {"segments": {sid: "Bản biên tập."}},
               "v2_source": {"segments": source}}
    folder = tmp_path / base
    (folder / "repairs").mkdir(parents=True)
    (folder / "repairs" / f"{sid}.json").write_text(json.dumps({"output": {sid: "Bản sửa."}}))
    (tmp_path / "segments").mkdir()
    (tmp_path / "segments/ch001.json").write_text(json.dumps({"title_en": "Chapter 1"}))
    markdown = literary._markdown("Chapter 1", source, {sid: "Bản sửa."})
    (folder / "chapter.vi.md").write_text(markdown)
    ctx = SimpleNamespace(paths=SimpleNamespace(path=lambda p: tmp_path / p),
                          state=SimpleNamespace(job=lambda *args: {"input_hash": key}, verify_file=lambda p: None))
    monkeypatch.setattr(literary, "saved", lambda ctx, stage, unit: copy.deepcopy(records[stage]))
    assert literary.checked_candidate(ctx, 1) == {sid: "Bản sửa."}
    assert records["p6_checks"] == original
    (folder / "chapter.vi.md").write_text(markdown + "edited")
    from lnab.storage import ArtifactConflict
    with pytest.raises(ArtifactConflict):
        literary.checked_candidate(ctx, 1)


def test_hard_error_one_failed_targeted_request_then_flag_without_repeat(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool, chapters="1", generate_check=False)
    writer = WriterPool()
    writer.client.corrupt_numbers = True
    result = translate_literary("school", s, root, work, services=writer, chapters="1")
    assert result["chapters"][1]["repairs"] == 1
    assert result["chapters"][1]["repairs_accepted"] == 0
    assert len([c for c in writer.client.calls if "targeted_violations" in c]) == 1
    assert result["chapters"][1]["final_checks"]["hard"] == 1
    writer.client.calls.clear()
    translate_literary("school", s, root, work, services=writer, chapters="1", explicit=True)
    assert not writer.client.calls


def test_budget_drops_optional_memory_not_rules_or_cast():
    from types import SimpleNamespace
    class BudgetClient:
        budget = SimpleNamespace(input=180)

        def prompt_tokens(self, prompt, payload, schema):
            return len(payload)
    payload = {"style": {"required": True}, "segments": [], "story_memory": "x" * 200,
               "recent_bilingual_sentences": [], "glossary": [], "retrieved_edit_examples": []}
    fitted, stats = context.fit(BudgetClient(), "", payload, {})
    assert fitted["style"] == payload["style"] and "story_memory" in stats["dropped"]
    assert payload["story_memory"]  # No mutation


def test_blind_export_has_separate_key_and_does_not_overwrite_edits(tmp_path):
    from lnab.storage import ArtifactConflict
    from lnab.translation.comparison import export
    source = rows("Mira went home.", "Ivo stayed.")
    output = {r["id"]: r["text"] for r in source}
    chapter = {"chapter": 1, "rows": source, "candidates": {
        "v1": output, "draft": output, "refined": output}}
    export(tmp_path, [chapter], per_chapter=2)
    blind = (tmp_path / "blind-ab.md").read_text()
    assert "v2-refined" not in blind and "v1" not in blind
    assert len(json.loads((tmp_path / "answer-key.json").read_text())["passages"]) == 2
    export(tmp_path, [chapter], per_chapter=2)
    (tmp_path / "blind-ab.md").write_text(blind + "My review")
    with pytest.raises(ArtifactConflict):
        export(tmp_path, [chapter], per_chapter=2)


def test_blind_export_excludes_unavailable_baseline_rows(tmp_path):
    from lnab.translation.comparison import export
    source = rows("Mira went home.", "Ivo stayed.")
    source[1]["review_eligible"] = False
    original = {r["id"]: r["text"] for r in source}
    baseline = {**original, source[1]["id"]: "[Unavailable baseline]"}
    chapter = {"chapter": 1, "rows": source, "candidates": {"v1": baseline, "refined": original}}
    result = export(tmp_path, [chapter], per_chapter=10)
    assert result["passages"] == 1
    assert "[Unavailable baseline]" not in (tmp_path / "blind-ab.md").read_text()
    assert "[Unavailable baseline]" in (tmp_path / "ch001-side-by-side.md").read_text()
