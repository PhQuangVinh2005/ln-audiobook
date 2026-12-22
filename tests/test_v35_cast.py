"""V3.5 cast rules on invented people: read-time overlay, ownerless personas, reveal timing."""
import json
import os

import yaml

from lnab.storage import data_hash
from lnab.translation import analysis, context
from lnab.translation.contracts import analysis_schema
from lnab.translation.evidence import appears_cased, bind
from lnab.translation.knowledge import attribution_view
from test_v21 import manual_store, rows

BOOK = "school"


def engine(index, cid, label, sid, *, facts=(), volume=1, status="proposed", kind="person", **extra):
    """An engine-written card whose name fact is bound to real evidence."""
    def fact(field, value, at):
        bound = bind({"evidence": [at], "quote": index[at]["text"], "confidence": "high"},
                     index, book=BOOK, volume=volume)
        return {"id": f"{cid}-{field}-{value}", "field": field, "value": value, **bound}
    return {"id": cid, "label": label, "status": status, "origin": "engine", "entity_kind": kind,
            "valid_from": {"volume": volume, "chapter": 1}, "mentions": [sid],
            "facts": [fact("name", label, sid), *(fact(f, v, a) for f, v, a in facts)], **extra}


def scenes(*texts):
    """One scene per segment, so only an explicit scene list widens a window."""
    return [{**r, "scene_id": f"scene{r['ordinal']}"} for r in rows(*texts)]


def view(store, index, sid, scene=None, *, volume=1):
    scene = scene or list(index)
    return attribution_view(store, index, scene, [sid], book=BOOK, volume=volume)


def ids(result):
    return {c["id"] for c in result["characters"]}


def link(index, owner, at, **extra):
    return {**bind({"evidence": [at], "quote": index[at]["text"], "confidence": "high"}, index,
                   book=BOOK, volume=1), "persona_of": owner, "revealed_at": at, **extra}


def test_ownerless_persona_is_in_cast_enum_and_validates(tmp_path):
    source = rows("Zed met Ana.", "The Grey Heron said hello.", "Zed left.")
    index = {r["id"]: r for r in source}
    store = manual_store(tmp_path, [
        engine(index, "ana", "Ana", source[0]["id"]),
        engine(index, "heron", "Grey Heron", source[1]["id"], kind="persona")])
    cast = view(store, index, source[1]["id"])
    assert ids(cast) == {"ana", "heron"} and cast["personas"] == []
    kinds = {c["id"]: c["entity_kind"] for c in cast["characters"]}
    assert kinds["heron"] == "persona"
    analysis.validate_participants({"speaker": "heron", "addressee": "ana"}, cast)
    schema = analysis_schema([source[1]["id"]], list(index), [c["id"] for c in cast["characters"]])
    speakers = [c for b in schema["properties"]["segments"]["properties"][source[1]["id"]]["anyOf"]
                if (s := b["properties"].get("speaker")) for c in s.get("anyOf", [s])]
    assert any("heron" in c.get("enum", []) for c in speakers)


def test_owner_known_keeps_person_behaviour_unrevealed_proposed_link_does_not(tmp_path):
    source = scenes("Ana waved.", "Quiet.", "The Grey Heron spoke.", "The Grey Heron is really Ana.", "Ana smiled.")
    index = {r["id"]: r for r in source}
    reveal = source[3]["id"]
    persona = engine(index, "heron", "Grey Heron", source[2]["id"], kind="persona",
                     identity=link(index, "ana", reveal, status="proposed", is_reveal=True))
    store = manual_store(tmp_path, [engine(index, "ana", "Ana", source[0]["id"]), persona])
    early = view(store, index, source[2]["id"], [source[2]["id"]])
    assert ids(early) == {"heron"} and early["personas"] == []  # no owner before the reveal
    late = view(store, index, source[3]["id"], [source[3]["id"]])
    assert "ana" in ids(late) and late["personas"][0]["person_id"] == "ana" and "heron" not in ids(late)
    # An approved link is unchanged: the owner is used even before the reveal.
    approved = {**persona, "identity": {**persona["identity"], "status": "approved"}}
    store = manual_store(tmp_path / "b", [engine(index, "ana", "Ana", source[0]["id"]), approved])
    first = view(store, index, source[2]["id"], [source[2]["id"]])
    assert ids(first) == {"ana"} and first["personas"][0]["person_id"] == "ana"


def test_proposed_person_first_evidenced_later_does_not_enter_cast(tmp_path):
    source = scenes("Ana waved.", "Bo walked in.", "Quiet.", "Cy arrived at last. Cy waved.")
    index = {r["id"]: r for r in source}
    store = manual_store(tmp_path, [engine(index, "ana", "Ana", source[0]["id"]),
                                    engine(index, "cy", "Cy", source[3]["id"])])
    assert ids(view(store, index, source[0]["id"], [source[0]["id"]])) == {"ana"}  # Cy comes later
    assert ids(view(store, index, source[3]["id"], [source[3]["id"]])) == {"cy"}


def test_presence_ignores_mention_surfaces_and_needs_capitalized_single_words(tmp_path):
    source = scenes("Marsh Quill stood up.", "Quiet.", "The quill pen and the bog marsh were wet.")
    index = {r["id"]: r for r in source}
    card = engine(index, "mq", "Marsh Quill", source[0]["id"],
                  facts=[("alias", "Quill", source[0]["id"]), ("mention", "wet", source[2]["id"])])
    store = manual_store(tmp_path, [card])
    assert ids(view(store, index, source[2]["id"], [source[2]["id"]])) == set()
    assert ids(view(store, index, source[0]["id"], [source[0]["id"]])) == {"mq"}
    assert appears_cased("Quill", "Quill spoke") and not appears_cased("Quill", "a quill pen")
    assert appears_cased("Marsh Quill", "marsh quill spoke")


def test_prompt_facts_are_deduplicated_and_lack_internal_metadata(tmp_path):
    source = rows("Ana waved.", "Ana is tall.")
    index = {r["id"]: r for r in source}
    card = engine(index, "ana", "Ana", source[0]["id"], facts=[("role", "pilot", source[0]["id"])])
    card["facts"].append({**card["facts"][1], "id": "dup"})
    store = manual_store(tmp_path, [card])
    person = view(store, index, source[0]["id"])["characters"][0]
    assert [f["field"] for f in person["facts"]] == ["name", "role"]
    assert all(f["status"] == "proposed" and set(f) == {"field", "value", "status", "confidence", "valid_from"}
               for f in person["facts"])


def update_file(root, name, cards, mtime=None):
    path = root / "review" / f"proposed-updates-{name}.yaml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(yaml.safe_dump({"characters": cards, "address": [], "relations": []}))
    if mtime:
        os.utime(path, (mtime, mtime))
    return path


def test_overlay_is_read_time_only_and_respects_rejected_and_approved(tmp_path):
    source = rows("Ana waved.", "Ana is a pilot.", "Ana flew home.")
    index = {r["id"]: r for r in source}
    base = engine(index, "ana", "Ana", source[0]["id"], status="approved")
    base["facts"] += [{**engine(index, "ana", "Ana", source[0]["id"], facts=[("role", "cook", source[0]["id"])]
                               )["facts"][1], "status": "rejected"},
                      {**engine(index, "ana", "Ana", source[0]["id"], facts=[("age", "20", source[0]["id"])]
                                )["facts"][1], "status": "approved"}]
    store = manual_store(tmp_path, [base])
    newer = engine(index, "ana", "Ana", source[0]["id"], facts=[
        ("role", "cook", source[1]["id"]), ("age", "30", source[1]["id"]), ("alias", "Anny", source[1]["id"]),
        ("role", "pilot", source[1]["id"])])
    update_file(tmp_path, "run2", [newer])
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    raw = store.load()["characters"][0]["facts"]
    merged = store.load(overlay=True)["characters"][0]["facts"]
    pairs = {(f["field"], f["value"]): f for f in merged}
    assert ("role", "cook") not in pairs  # rejected value stays rejected
    assert pairs[("age", "20")]["status"] == "approved" and ("age", "30") in pairs
    assert pairs[("alias", "Anny")]["status"] == "proposed" and pairs[("alias", "Anny")]["overlay"]
    assert len(merged) == len(raw) + 3 and not any(f.get("overlay") for f in raw)
    assert store.snapshot().load() == store.load()  # default reads never include the overlay
    # publish/refresh must not read overlay facts as human edits: nothing is rewritten.
    store.publish({"characters": [], "address": [], "relations": []}, run_key="run3")
    assert all(p.read_bytes() == before[p] for p in before if p.suffix == ".yaml")
    assert not any(f.get("overlay") for f in store.load()["characters"][0]["facts"])


def test_overlay_cache_identity_changes_and_is_snapshot_stable(tmp_path):
    source = rows("Ana waved.", "Ana is a pilot.")
    index = {r["id"]: r for r in source}
    store = manual_store(tmp_path, [engine(index, "ana", "Ana", source[0]["id"])])
    args = (index, [source[1]["id"]], [source[1]["id"]])
    plain = data_hash(analysis.context_for(store.snapshot(), *args, book=BOOK, volume=1))
    update_file(tmp_path, "run2", [engine(index, "ana", "Ana", source[0]["id"],
                                          facts=[("role", "pilot", source[1]["id"])])])
    frozen = store.snapshot()
    with_overlay = analysis.context_for(frozen, *args, book=BOOK, volume=1)
    assert data_hash(with_overlay) != plain
    assert "pilot" in json.dumps(with_overlay)
    (tmp_path / "review/proposed-updates-run2.yaml").unlink()  # a snapshot ignores later edits
    assert data_hash(analysis.context_for(frozen, *args, book=BOOK, volume=1)) == data_hash(with_overlay)
    assert analysis.STAGE_VERSION >= 7 and context.STAGE_VERSION >= 2


def test_overlay_reveal_timing_for_facts_even_on_approved_cards(tmp_path):
    source = rows("Ana waved.", "Ana is a pilot.", "Ana flew home.")
    index = {r["id"]: r for r in source}
    store = manual_store(tmp_path, [engine(index, "ana", "Ana", source[0]["id"], status="approved")])
    later = engine(index, "ana", "Ana", source[0]["id"], facts=[("role", "pilot", source[2]["id"])])
    farther = engine(index, "ana", "Ana", source[0]["id"], facts=[("age", "20", source[0]["id"])], volume=3)
    farther["facts"] = farther["facts"][1:]
    update_file(tmp_path, "run2", [{**later, "facts": later["facts"][1:]}, farther])
    early = view(store, index, source[0]["id"], [source[0]["id"]])["characters"][0]["facts"]
    assert {f["field"] for f in early} == {"name"}  # known later in the book: not visible yet
    end = view(store, index, source[2]["id"], [source[2]["id"]])["characters"][0]["facts"]
    assert {f["field"] for f in end} == {"name", "role"}  # and a later volume's fact never appears


def test_superseded_update_files_are_ignored(tmp_path):
    source = rows("Ana waved.", "Ana is a pilot.")
    index = {r["id"]: r for r in source}
    store = manual_store(tmp_path, [engine(index, "ana", "Ana", source[0]["id"])])
    def card(*facts):
        return engine(index, "ana", "Ana", source[0]["id"], facts=list(facts))
    update_file(tmp_path, "old", [card(("role", "old", source[1]["id"]))], mtime=1_000)
    update_file(tmp_path, "new", [card(("role", "new", source[1]["id"]))], mtime=2_000)
    def values():
        return {f["value"] for f in store.load(overlay=True)["characters"][0]["facts"]}
    assert "new" in values() and "old" not in values()
    (tmp_path / "versions").mkdir()  # a book covered by the last published run counts only via its own file
    (tmp_path / "versions/last-engine.json").write_text(json.dumps({
        "run_key": "old", "candidates": {"characters": [card()]}, "retired": {}}))
    assert "old" in values() and "new" not in values()


def test_p3_uses_overlay_and_link_rules(tmp_path):
    source = rows("Ana waved.", "The Grey Heron spoke.", "The Grey Heron is really Ana.", "Ana smiled.")
    index = {r["id"]: r for r in source}
    heron = engine(index, "heron", "Grey Heron", source[1]["id"], kind="persona")
    store = manual_store(tmp_path, [engine(index, "ana", "Ana", source[0]["id"], status="approved"), heron])
    update_file(tmp_path, "run2", [{**heron, "identity": link(index, "ana", source[2]["id"], status="proposed")}])
    store = store.snapshot()
    def hint(who):
        return {"kind": "dialogue", "speaker": who, "addressee": "none", "span_labels": {},
                "quote_attribution": {}, "channel": "spoken"}
    before = context.segment_context(source[1], hint("heron"), store, index, book=BOOK, volume=1, pov="ana")
    assert [c["id"] for c in before["cards"] if c["id"] == "heron"] == ["heron"]  # ownerless card reaches P3
    assert before["personas"][0]["owner"] == "unknown"
    after = context.segment_context(source[3], hint("ana"), store, index, book=BOOK, volume=1, pov="ana")
    assert after["personas"] == []
    mid = context.segment_context(source[2], hint("heron"), store, index, book=BOOK, volume=1, pov="ana")
    assert mid["personas"][0]["owner"] == "ana"
