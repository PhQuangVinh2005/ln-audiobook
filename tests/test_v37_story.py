"""V3.7 long stories on invented people: terms, volume changes and growing cards."""
import json

import pytest
import yaml


from lnab.application import (
    analyze_book, book_context, bridge_book, edit_segments, import_book, review_book,
    translate_literary)
from lnab.storage import ArtifactConflict
from lnab.translation import checks, compact, context, formatting, literary, story
from lnab.ui import library
from test_v2 import execute, fixture_epub, setup
from test_v21 import rows
from test_v3 import WriterClient, WriterPool
from test_v36_compact import assembled, person, store_with, unit_of


def vi(source, *texts):
    return [{**r, "vi": t} for r, t in zip(source, texts, strict=True)]


def test_terms_keep_the_rendering_really_used_most_often():
    done = vi(rows("They tether now.", "Tethering again.", "A tether broke.", "No link here."),
              "Họ nối dây ngay.", "Lại nối dây.", "Một sợi xích đứt.", "Nối dây cũng không.")
    records = [{"en": "tether", "vi": "sợi xích"}, {"en": "Tethering", "vi": "nối dây"}]
    terms = story.remember_terms({}, records, done)
    assert terms == {"tether": {"en": "tether", "vi": {"sợi xích": 1, "nối dây": 2}}}
    assert story.used_terms(terms, "He tethers them.") == ["tether = nối dây"]
    assert story.used_terms(terms, "Nothing relevant, whether or not.") == []


def test_later_text_updates_counts_without_a_new_model_claim_or_mutation():
    first = story.remember_terms({}, [{"en": "Gale Step", "vi": "Bước Gió"}, {"en": "Gale Step", "vi": "Gale Step"}],
                                 vi(rows("Gale Step!"), "Bước Gió, tức Gale Step!"))
    before = json.dumps(first)
    later = story.remember_terms(first, [], vi(rows("GALE STEP"), "*GALE STEP*"))
    assert json.dumps(first) == before
    assert next(iter(later.values()))["vi"] == {"Bước Gió": 1, "Gale Step": 2}
    assert story.used_terms(later, "a Gale Step") == ["Gale Step"]  # Kept in English.


def test_a_longer_rendering_is_not_also_counted_as_its_shorter_part():
    done = vi(rows("The tether held."), "Dây nối trực tiếp vẫn chắc.")
    terms = story.remember_terms({"tether": {"en": "tether", "vi": {"dây nối": 1}}},
                                 [{"en": "tether", "vi": "dây nối trực tiếp"}], done)
    assert terms["tether"]["vi"] == {"dây nối": 1, "dây nối trực tiếp": 1}


def test_character_names_and_approved_glossary_stay_out_of_term_memory():
    done = vi(rows("Mira used the tether."), "Mira dùng sợi xích.")
    terms = story.remember_terms({}, [{"en": "Mira", "vi": "Mira"}, {"en": "tether", "vi": "sợi xích"}],
                                 done, names=["Mira"])
    assert list(terms) == ["tether"]
    assert story.used_terms(terms, "the tether", glossary=[{"source": ["Tethers"], "vi": "nối dây"}]) == []


def test_term_memory_never_argues_with_the_character_name_rule():
    """P6 keeps card names in English, so a remembered translation would only be reverted."""
    done = vi(rows("The Amber Queen bowed."), "Nữ hoàng Hổ phách cúi chào.")
    records = [{"en": "Amber Queen", "vi": "Nữ hoàng Hổ phách"}]
    assert story.remember_terms({}, records, done, names=["Amber Queen"]) == {}
    earlier = story.remember_terms({}, records, done)  # Learned before the character had a card.
    assert story.used_terms(earlier, "Amber Queen", names=["Amber Queen"]) == []


def test_a_longer_term_hides_the_shorter_one_inside_it():
    terms = {"deep step": {"en": "deep step", "vi": {"deep step": 1}}, "step": {"en": "step", "vi": {"bước": 9}}}
    assert story.used_terms(terms, "a deep step") == ["deep step"]
    assert story.used_terms(terms, "a deep step, then one step") == ["step = bước", "deep step"]


def test_approved_glossary_may_translate_a_character_name(tmp_path):
    row = rows("“I like you, Ivo.”")[0]
    ctx = {row["id"]: unit_of(row, store_with(tmp_path))}
    output = {row["id"]: formatting.tagged(row).replace("I like you, Ivo.", "Thích lắm, Thường Xuân.")}
    def names(glossary):
        return [f for f in checks.evaluate([row], ctx, output, glossary=glossary)["flags"] if f["kind"] == "name"]
    assert names([])
    assert not names([{"source": ["Ivo"], "vi": "Thường Xuân"}])
    assert names([{"source": ["Ivo"], "vi": "Cây Leo"}])  # The approved form itself must be there.


def test_singular_and_plural_match_even_when_the_word_only_looks_inflected():
    done = vi(rows("Two Rings and a Spring."), "Hai Nhẫn và một Suối.")
    terms = story.remember_terms({}, [{"en": "Rings", "vi": "Nhẫn"}, {"en": "Spring", "vi": "Suối"}], done)
    assert story.used_terms(terms, "one ring") == ["Rings = Nhẫn"]
    assert story.used_terms(terms, "springs") == ["Spring = Suối"]


def test_term_list_is_bounded_and_prefers_common_terms():
    terms = {f"w{n}": {"en": f"w{n}", "vi": {f"v{n}": n}} for n in range(1, 60)}
    sent = story.used_terms(terms, " ".join(terms))
    assert len(sent) == story.TERM_LIMIT and sent[0] == "w59 = v59"


def record(volume, chapter, title="Chapter", **extra):
    return {"volume": volume, "chapter": chapter, "title": title, "summary_en": f"v{volume}c{chapter}",
            "pair_lines": {}, "terms": {}, **extra}


def test_new_volume_opens_from_the_nearest_earlier_volume(tmp_path):
    assert story.earlier_volume(tmp_path, 2) == {}
    for item in (record(1, 1), record(2, 1), record(2, 2, terms={"x": {"en": "x", "vi": {"y": 1}}}),
                 record(2, 3, "Afterword", pair_lines={"a|b": []}), record(4, 1)):
        story.save_chapter(tmp_path, f"book{item['volume']}", item)
    opening = story.earlier_volume(tmp_path, 4)
    # The author's afterword is no plot, but its file still holds the accumulated memory.
    assert opening["summary"] == {"volume": 2, "chapters": [
        {"chapter": 1, "ended_with": "v2c1"}, {"chapter": 2, "ended_with": "v2c2"}]}
    assert opening["pair_lines"] == {"a|b": []}
    assert story.earlier_volume(tmp_path, 1) == {}  # Never a later volume.


def test_proposed_facts_are_capped_with_lasting_and_recent_ones_first():
    events = [("role", f"attacks tower {n}", "proposed") for n in range(9)]
    lasting = [("role", f"captain of ship {n}", "proposed") for n in range(4)]
    names = [("alias", f"Nick{n}", "proposed") for n in range(9)]
    facts = person("mira", "Mira", *lasting[:2], *events, ("role", "attacks tower 0", "proposed"),
                   *lasting[2:], *names, ("age", "20", "approved"))["facts"]
    kept = compact.lasting(facts)
    assert [f["value"] for f in kept if f["field"] == "role"] == [
        "captain of ship 0", "captain of ship 1", "attacks tower 0", "attacks tower 8",
        "captain of ship 2", "captain of ship 3"]
    assert sum(f["field"] == "alias" for f in kept) == 9 and kept[-1]["value"] == "20"
    approved = [{**f, "status": "approved"} for f in facts]
    assert compact.lasting(approved) == approved


def test_both_prompts_use_the_capped_facts(tmp_path):
    many = [("role", f"captain of ship {n}", "proposed") for n in range(20)]
    sent = compact.analysis_payload([], {"characters": [person("mira", "Mira", *many)], "personas": [],
                                         "speech_hints": [], "scene_pov": {}, "speech_candidates": {}}, [], [], [])
    assert len(sent["knowledge"]["characters"][0]["proposed_facts"]["role"]) == compact.PROPOSED_FACTS
    row = rows("“I like you.”")[0]
    store = store_with(tmp_path)
    data = store.load()
    data["characters"][0]["facts"] = [
        {"id": str(n), "field": "role", "value": f"captain of ship {n}", "status": "proposed", "reveal": False,
         "origin": "manual", "valid_from": {"volume": 1, "chapter": 1}} for n in range(20)]
    store.load = lambda **_: json.loads(json.dumps(data))
    card = next(c for c in unit_of(row, store)["cards"] if c["id"] == "mira")
    assert len(card["facts"]) == compact.PROPOSED_FACTS


def test_draft_payload_shows_terms_and_the_earlier_volume(tmp_path):
    row = rows("“I like you.”")[0]
    full = assembled([unit_of(row, store_with(tmp_path))])
    opening = {"volume": 1, "chapters": [{"chapter": 9, "ended_with": "They won."}]}
    full["story_memory"].update(terms=["tether = nối dây"], earlier_volume=opening)
    sent = compact.draft_payload(full)["story_memory"]
    assert sent["terms"] == ["tether = nối dây"] and sent["earlier_volume"] == opening
    assert "earlier_volume" not in compact.draft_payload(assembled([unit_of(row, store_with(tmp_path / "b"))]))[
        "story_memory"]


class TermClient(WriterClient):
    """Reports one term that really is in the slice, as P7 would."""
    def request(self, prompt, text, *, schema, **kwargs):
        reply = super().request(prompt, text, schema=schema, **kwargs)
        if "summary_en" in schema["properties"]:
            data, payload = json.loads(reply["content"]), json.loads(text)
            hit = next((s["id"] for s in payload["segments"] if "door" in s["en"]), None)
            if hit:
                data["terms"] = [{"en": "door", "vi": "door", "evidence": [hit]}]
            reply["content"] = json.dumps(data)
        return reply


def drafts(writer):
    return [c for c in writer.client.calls if "segments" in c and "story_memory" in c and "draft" not in c]


def test_second_volume_starts_with_memory_and_is_not_staled_by_the_first(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool, generate_check=False)
    writer = WriterPool()
    writer.client = TermClient()
    translate_literary("school", s, root, work, services=writer)
    series = work / "series/school-series"
    assert sorted(p.name for p in (series / "story/school").iterdir()) == ["ch001.json", "ch002.json", "ch003.json"]
    assert "earlier_volume" not in drafts(writer)[0]["story_memory"]

    import_book(fixture_epub(tmp_path / "second.epub"), s, work, book_id="second", series_id="school-series", volume=2)
    second = book_context("second", s, root, work)
    analyze_book("second", s, root, work, services=pool, generate_check=False)
    writer.client.calls.clear()
    translate_literary("second", s, root, work, services=writer, chapters="1-2")
    calls = drafts(writer)
    assert calls[0]["story_memory"]["earlier_volume"]["volume"] == 1
    assert "earlier_volume" not in calls[-1]["story_memory"]  # Only the opening chapter needs it.

    path = series / "story/school/ch003.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "summary_en": "Changed."}))
    writer.client.calls.clear()
    translate_literary("second", s, root, work, services=writer, chapters="1-2")
    assert writer.client.calls == [] and second.state.job("ch001", "p7_memory")["status"] == "DONE"
    translate_literary("second", s, root, work, services=writer, chapters="1", explicit=True)
    assert "Changed." in json.dumps(drafts(writer)[0]["story_memory"])  # Refreshed only when asked.


def test_terms_travel_between_chapters_but_only_when_present(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool, generate_check=False)
    writer = WriterPool()
    writer.client = TermClient()
    translate_literary("school", s, root, work, services=writer)
    saved = literary.saved(ctx, "p7_memory", "ch003")["terms"]
    assert saved["door"]["vi"]["door"] >= 3
    for call in drafts(writer):
        text = " ".join(x["en"] for x in call["segments"]).lower()
        assert call["story_memory"].get("terms", []) == [] or "door" in text
    assert any(call["story_memory"].get("terms") == ["door"] for call in drafts(writer))


def test_ordinary_capitalization_replaces_a_shouted_first_sighting():
    done = vi(rows("GALE STEP", "Use Gale Step."), "GALE STEP", "Dùng Gale Step.")
    terms = story.remember_terms({}, [{"en": "GALE STEP", "vi": "GALE STEP"}], done[:1])
    terms = story.remember_terms(terms, [{"en": "Gale Step", "vi": "Gale Step"}], done[1:])
    assert next(iter(terms.values())) == {"en": "Gale Step", "vi": {"Gale Step": 2}}


def test_a_finished_chapter_always_has_its_series_memory(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool, chapters="1", generate_check=False)
    writer = WriterPool()

    def stop(*args):
        raise OSError("disk full")
    with monkeypatch.context() as patch:
        patch.setattr(story, "save_chapter", stop)
        with pytest.raises(OSError):
            translate_literary("school", s, root, work, services=writer, chapters="1")
    assert ctx.state.job("ch001", "p7_memory")["status"] != "DONE"


def test_markup_and_punctuation_are_not_part_of_a_term():
    done = vi(rows("“Gale Step!” Gale Step again."), "“*Bước Gió!*” Lại Bước Gió.")
    terms = story.remember_terms({}, [{"en": "Gale Step!", "vi": "*Bước Gió!*"}, {"en": "Gale Step", "vi": "Bước Gió"},
                                      {"en": "...", "vi": "..."}, {"en": "Gale", "vi": "!"}], done)
    assert list(terms.values()) == [{"en": "Gale Step", "vi": {"Bước Gió": 1}}]


def test_private_series_glossary_joins_and_overrides_the_public_one(tmp_path):
    root, series = tmp_path / "root", tmp_path / "series"
    (root / "config").mkdir(parents=True)
    series.mkdir()
    public = [{"source": ["Gale Step"], "vi": "Bước Gió"}, {"source": ["Tether"], "vi": "dây"}]
    (root / "config/glossary.yaml").write_text(yaml.safe_dump(public))
    assert context.load_policy(root, series)[2] == public
    private = [{"source": ["gale step"], "vi": "Gale Step"}]
    (series / "glossary.yaml").write_text(yaml.safe_dump(private))
    assert context.load_policy(root, series)[2] == [*private, public[1]]
    (series / "glossary.yaml").write_text(yaml.safe_dump([{"source": "Gale Step", "vi": ""}]))
    with pytest.raises(ArtifactConflict):  # Say so now, not in the middle of a paid run.
        context.load_policy(root, series)


def test_page_does_not_offer_to_replace_hand_edits_with_the_same_translation(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool, chapters="1", generate_check=False)
    writer = WriterPool()
    translate_literary("school", s, root, work, services=writer, chapters="1")

    def page():
        return library.chapter(work, "school", 1, s)
    assert page()["new_candidate"] is True
    bridge_book("school", s, root, work, chapters="1")
    assert page()["new_candidate"] is False
    sid = page()["segments"][0]["id"]
    edit_segments("school", 1, s, root, work, {sid: "Sửa bằng tay."})
    assert page()["new_candidate"] is False and page()["segments"][0]["vi"] == "Sửa bằng tay."

    class Changed(WriterClient):
        def request(self, prompt, text, *, schema, **kwargs):
            reply = super().request(prompt, text, schema=schema, **kwargs)
            if "summary_en" not in schema["properties"]:
                reply["content"] = reply["content"].replace("notebook", "journal")
            return reply
    writer.client = Changed()
    s.translate.refine = True  # Any setting that starts a real new translation.
    translate_literary("school", s, root, work, services=writer, chapters="1", explicit=True)
    assert page()["new_candidate"] is True


def test_approving_a_hand_edited_chapter_leaves_later_chapters_approvable(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool, chapters="1-2", generate_check=False)
    translate_literary("school", s, root, work, services=WriterPool(), chapters="1-2")
    bridge_book("school", s, root, work, chapters="1-2")
    assert review_book("school", 2, s, root, work, operation="approve")["approved"]
    sid = library.chapter(work, "school", 1, s)["segments"][0]["id"]
    edit_segments("school", 1, s, root, work, {sid: "Sửa bằng tay."})
    approved = review_book("school", 1, s, root, work, operation="approve")
    # Later chapters were translated from the saved translation, never from this edit.
    assert approved["approved"] and approved["stale_range"] is None
    assert [c["approved"] for c in library.book(work, "school")["chapters"][:2]] == [True, True]
