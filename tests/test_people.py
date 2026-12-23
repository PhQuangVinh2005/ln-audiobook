"""People, address and glossary decisions from the page, on invented people."""
import json

import pytest
import yaml

from lnab.application import bridge_book, translate_literary
from lnab.glossary import edit
from lnab.glossary.store import KnowledgeStore
from lnab.storage import ArtifactConflict
from lnab.ui import library
from test_v2 import execute, setup
from test_v3 import WriterPool

CHARACTERS = """# My own notes stay here.
- {id: mira, label: Mira, status: proposed, facts: [{field: narration_default, value: chị, status: approved}]}
# Ivo: check chapter 4 again.
- id: ivo
  label: Ivo
  status: approved
"""
ADDRESS = """- {id: old, from_id: mira, to_id: ivo, self_term: em, other_term: thầy, status: proposed}
# Below: the other direction.
- {id: back, from_id: ivo, to_id: mira, self_term: thầy, other_term: em, status: approved}
"""


@pytest.fixture
def series(tmp_path):
    (tmp_path / "characters.yaml").write_text(CHARACTERS)
    (tmp_path / "address.yaml").write_text(ADDRESS)
    return tmp_path


def address(series):
    return {a["id"]: a for a in KnowledgeStore(series).load(include_rejected=True)["address"]}


def test_approving_a_proposed_pair_changes_only_that_entry_and_keeps_notes(series):
    edit.set_address(series, "mira", "ivo", "em", "sư phụ", identifier="old", volume=1)
    text = (series / "address.yaml").read_text()
    assert "# Below: the other direction." in text and ADDRESS.splitlines()[2] in text
    assert (address(series)["old"]["status"], address(series)["old"]["other_term"]) == ("approved", "sư phụ")
    kept = [p.read_text() for p in (series / "versions/files").iterdir()]
    assert kept == [ADDRESS]  # The previous file can always be recovered.


def test_new_pair_is_added_once_and_then_updated(series):
    KnowledgeStore(series)
    (series / "address.yaml").write_text("")
    edit.set_address(series, "ivo", "mira", "tôi", "cô", volume=2)
    edit.set_address(series, "ivo", "mira", "tớ", "cậu", volume=2)
    rows = list(address(series).values())
    assert [(r["self_term"], r["other_term"], r["status"], r["origin"]) for r in rows] == [
        ("tớ", "cậu", "approved", "manual")]
    assert rows[0]["valid_from"]["volume"] == 2


def test_only_one_approved_form_remains_per_direction_but_conditional_ones_stay(series):
    (series / "address.yaml").write_text(ADDRESS + "- {id: mask, from_id: ivo, to_id: mira, self_term: ta, "
                                         "other_term: ngươi, status: approved, knowledge_condition: unknown}\n"
                                         "- {id: new, from_id: ivo, to_id: mira, self_term: tôi, other_term: cô}\n")
    edit.set_address(series, "ivo", "mira", "tôi", "cô", identifier="new", volume=1)
    assert {k: v["status"] for k, v in address(series).items()} == {
        "old": "proposed", "back": "rejected", "mask": "approved", "new": "approved"}


def test_rejecting_a_pair_needs_no_terms(series):
    edit.set_address(series, "mira", "ivo", identifier="old", status="rejected", volume=1)
    assert address(series)["old"]["status"] == "rejected" and address(series)["old"]["self_term"] == "em"


@pytest.mark.parametrize("values", [("", "cậu"), ("tôi / tớ", "cậu"), ("tôi", "a" * 41), ("tôi\nem", "cậu")])
def test_unusable_terms_and_unknown_people_change_nothing(series, values):
    with pytest.raises(ValueError):
        edit.set_address(series, "mira", "ivo", *values, volume=1)
    with pytest.raises(ValueError):
        edit.set_address(series, "mira", "nobody", "tôi", "cậu", volume=1)
    assert (series / "address.yaml").read_text() == ADDRESS and not (series / "versions").exists()


def test_character_decision_keeps_evidence_and_replaces_the_approved_form(series):
    edit.set_character(series, "mira", status="approved", narration="cô", inner_self="mình", volume=1)
    text = (series / "characters.yaml").read_text()
    assert "# My own notes stay here." in text and "# Ivo: check chapter 4 again." in text
    card = next(c for c in KnowledgeStore(series).load(include_rejected=True)["characters"] if c["id"] == "mira")
    assert card["status"] == "approved"
    assert [(f["field"], f["value"], f["status"]) for f in card["facts"]] == [
        ("narration_default", "chị", "rejected"), ("narration_default", "cô", "approved"),
        ("inner_self", "mình", "approved")]
    edit.set_character(series, "mira", narration="chị", volume=1)  # Going back reuses the first entry.
    card = next(c for c in KnowledgeStore(series).load(include_rejected=True)["characters"] if c["id"] == "mira")
    assert [f["status"] for f in card["facts"]] == ["approved", "rejected", "approved"]


def test_entry_with_a_note_inside_is_left_for_editing_by_hand(series):
    (series / "characters.yaml").write_text(CHARACTERS + "  # Is he older?\n  main: true\n")
    with pytest.raises(ArtifactConflict, match="ghi chú"):
        edit.set_character(series, "ivo", status="rejected", volume=1)


def test_glossary_add_change_and_remove(series):
    edit.set_term(series, ["Gale Step"], "Bước Gió")
    path = series / "glossary.yaml"
    path.write_text("# Mine.\n" + path.read_text())
    edit.set_term(series, ["Tether", "tethering"], "nối dây")
    edit.set_term(series, ["gale step"], "Gale Step")
    assert yaml.safe_load(path.read_text()) == [
        {"source": ["gale step"], "vi": "Gale Step", "status": "approved"},
        {"source": ["Tether", "tethering"], "vi": "nối dây", "status": "approved"}]
    edit.remove_term(series, "TETHER")
    assert path.read_text().startswith("# Mine.") and len(yaml.safe_load(path.read_text())) == 1
    edit.remove_term(series, "gale step")
    assert yaml.safe_load(path.read_text()) in (None, [])
    with pytest.raises(ValueError):
        edit.set_term(series, ["  "], "x")
    with pytest.raises(ValueError):
        edit.remove_term(series, "never there")


@pytest.fixture
def page(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from lnab.ui.server import create_app
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool, chapters="1", generate_check=False)
    translate_literary("school", s, root, work, services=WriterPool(), chapters="1")
    app = create_app(root / "config/default.yaml", work, token="t", launch=lambda *a: True)
    with TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Lnab-Token": "t"}) as client:
        client.parts = s, root, work, ctx
        yield client


def test_page_lists_who_talks_to_whom_and_saves_decisions(page):
    s, root, work, ctx = page.parts
    url = "/api/main/books/school"
    data = page.get(f"{url}/people").json()
    names = {c["id"]: c["label"] for c in data["characters"]}
    pair = next(p for p in data["pairs"] if p["lines"])
    assert names[pair["from"]] and names[pair["to"]] and pair["samples"][0]["vi"]
    assert pair["samples"][0]["id"].startswith("c001-")
    body = {"from_id": pair["from"], "to_id": pair["to"], "self_term": "em", "other_term": "thầy"}
    assert page.post(f"{url}/address", json=body, headers={"X-Lnab-Token": ""}).status_code == 403
    saved = page.post(f"{url}/address", json=body).json()
    mine = next(p for p in saved["pairs"] if (p["from"], p["to"]) == (pair["from"], pair["to"]))
    assert [(a["self_term"], a["other_term"]) for a in mine["address"] if a["status"] == "approved"] == [("em", "thầy")]
    changed = page.post(f"{url}/characters/{pair['from']}", json={"status": "approved", "narration": "cô"}).json()
    card = next(c for c in changed["characters"] if c["id"] == pair["from"])
    assert (card["status"], card["narration"]) == ("approved", "cô")
    terms = page.post(f"{url}/glossary", json={"source": ["notebook"], "vi": "sổ tay"}).json()["glossary"]
    assert terms == [{"source": ["notebook"], "vi": "sổ tay"}]
    assert page.request("DELETE", f"{url}/glossary", json={"source": "notebook"}).json()["glossary"] == []
    assert page.post(f"{url}/address", json={**body, "self_term": ""}).status_code == 400


def test_decisions_do_not_disturb_translated_or_approved_chapters(page):
    s, root, work, ctx = page.parts
    bridge_book("school", s, root, work, chapters="1")
    url = "/api/main/books/school"
    shown = page.get(f"{url}/chapters/1").json()
    assert page.post(f"{url}/chapters/1/approve", json={"revision": shown["revision"]}).status_code == 200
    pair = next(p for p in page.get(f"{url}/people").json()["pairs"] if p["lines"])
    page.post(f"{url}/address", json={"from_id": pair["from"], "to_id": pair["to"], "self_term": "em",
                                      "other_term": "thầy"})
    after = page.get(f"{url}/chapters/1").json()
    assert after["approved"] and after["revision"] == shown["revision"]


@pytest.mark.parametrize("extra, ask", [(0, True), (1, False)])
def test_only_undecided_pairs_with_enough_lines_ask_for_a_decision(page, monkeypatch, extra, ask):
    def shown():
        pairs = page.get("/api/main/books/school/people").json()["pairs"]
        return next(p for p in pairs if (p["from"], p["to"]) == key)
    first = next(p for p in page.get("/api/main/books/school/people").json()["pairs"] if p["lines"])
    key = first["from"], first["to"]
    monkeypatch.setattr(library, "ASK_FROM_LINES", first["lines"] + extra, raising=False)
    assert shown().get("ask") is ask
    page.post("/api/main/books/school/address", json={"from_id": key[0], "to_id": key[1], "self_term": "em",
                                                      "other_term": "thầy"})
    assert shown().get("ask") is False


def test_repeated_proposals_are_shown_once_and_not_beside_a_decision(page):
    s, root, work, ctx = page.parts
    path = work / "series/school-series/address.yaml"
    pair = yaml.safe_load(path.read_text())[0]
    path.write_text(yaml.safe_dump([pair, {**pair, "id": "again"}, {**pair, "id": "other", "self_term": "con"}]))
    def shown():
        pairs = page.get("/api/main/books/school/people").json()["pairs"]
        return [(a["self_term"], a["status"]) for a in next(
            p for p in pairs if (p["from"], p["to"]) == (pair["from_id"], pair["to_id"]))["address"]]
    assert shown() == [("em", "proposed"), ("con", "proposed")]
    page.post("/api/main/books/school/address", json={"from_id": pair["from_id"], "to_id": pair["to_id"], "id": "other",
                                                      "self_term": "con", "other_term": "thầy"})
    assert shown() == [("con", "approved")]


def test_terms_with_several_renderings_come_first(tmp_path):
    folder = tmp_path / "story/book"
    folder.mkdir(parents=True)
    (folder / "ch002.json").write_text(json.dumps({"volume": 1, "chapter": 2, "terms": {
        "a": {"en": "avatar", "vi": {"avatar": 90, "các avatar": 2}}, "b": {"en": "tether", "vi": {"sợi xích": 1, "nối dây": 3}},
        "c": {"en": "rare", "vi": {"hiếm": 1}}, "d": {"en": "unused", "vi": {"x": 0}}}}))
    assert library.story_terms(tmp_path, "book", []) == [
        {"en": "tether", "renderings": [["nối dây", 3], ["sợi xích", 1]]}, {"en": "avatar", "renderings": [["avatar", 90], ["các avatar", 2]]}]
    assert [t["en"] for t in library.story_terms(tmp_path, "book", [{"source": ["Tether"], "vi": "x"}])] == ["avatar"]


def test_samples_prefer_lines_that_show_how_people_address_each_other():
    lines = [{"id": str(n), "vi": t} for n, t in enumerate(
        ["Bạn bè… hả?", "Trời đẹp quá!", "Tôi hiểu cô mà.", "Đi thôi nào.", "Cô nghĩ sao?", "Tôi về đây."])]
    assert [x["id"] for x in library.telling(lines)] == ["2", "4", "5"]
    assert [x["id"] for x in library.telling(lines[1:2])] == ["1"] and library.telling([]) == []
