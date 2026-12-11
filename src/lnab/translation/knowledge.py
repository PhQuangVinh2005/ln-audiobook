"""Person-only attribution view, independent of later naming/reveal policy."""
from lnab.translation.evidence import appears, real_name_tokens, visible


def attribution_view(store, index, scene_ids, target_ids, *, book, volume):
    start = target_ids[0]
    chapter = index[start]["chapter"]
    chapter_rows = [r for r in index.values() if r["chapter"] == chapter]
    data = store.load()
    ordinary = store.visible(index, start, book=book, volume=volume, names_until=scene_ids[-1])
    views = {c["id"]: c for c in ordinary["characters"]}
    people, personas = [], []
    raw_people = {c["id"]: c for c in data["characters"] if c["entity_kind"] == "person"}
    earlier = [r for r in chapter_rows if r["ordinal"] < index[scene_ids[0]]["ordinal"]]
    previous_scene = earlier[-1].get("scene_id") if earlier else None
    previous_rows = [r for r in earlier if r.get("scene_id") == previous_scene]

    def present(card, rows):
        names = [card["label"], *(f["value"] for f in card["facts"]
                                 if f["field"] in {"name", "alias", "mention"})]
        return any(appears(n, row["text"]) for n in names for row in rows) or bool(
            set(card["mentions"]) & {row["id"] for row in rows})

    owners = set()
    for card in data["characters"]:
        link = card["identity"]
        if card["entity_kind"] != "persona" or not link or link["persona_of"] not in raw_people:
            continue
        if card["valid_from"]["volume"] > volume or not present(card, chapter_rows):
            continue
        # Ownership is an attribution fact, NOT permission to expose a name or
        # choose a reveal-dependent address form. No persona enters person enums.
        owners.add(link["persona_of"])
        personas.append({"id": card["id"], "label": card["label"], "person_id": link["persona_of"],
                         "kind": card["persona_kind"]})
    pov = index[start].get("scene_pov", {"character_id": "unknown"})
    for cid, card in raw_people.items():
        approved = card["status"] == "approved"
        if not approved and not real_name_tokens(card["label"]):
            continue  # One-off descriptive people are unlisted, not named cast IDs.
        if not visible(card, index, start, book=book, volume=volume, trusted=True):
            continue
        scene_rows = [index[sid] for sid in scene_ids]
        relevant = present(card, chapter_rows) if approved else (
            present(card, scene_rows) or present(card, previous_rows))
        relevant |= any(f["field"] == "pov" for f in card["facts"])
        if not (relevant or cid in owners or cid == pov.get("character_id")):
            continue
        view = views.get(cid)
        if not view:
            if not approved and cid not in owners:
                continue
            view = {"id": cid, "label": card["label"], "status": card["status"],
                    "entity_kind": "person", "names": [], "facts": []}
        names = view["names"] or [{"value": card["label"], "known_at": "", "evidence": []}]
        facts = [f for f in card["facts"] if visible(
            f, index, start, book=book, volume=volume, trusted=approved)]
        people.append({**view, "names": names, "facts": [
            {k: f[k] for k in ("field", "value", "status")} for f in facts
            if f["field"] not in {"mention", "question", "possible_typo"}]})
        if approved and any(f["field"] == "pov" for f in facts):
            pov = {"character_id": cid, "narration": "third_person_limited"}
    ids = {c["id"] for c in people}
    return {"characters": people, "personas": [p for p in personas if p["person_id"] in ids],
            "address": [r for r in ordinary["address"] if r["from_id"] in ids and r["to_id"] in ids],
            "relations": [r for r in ordinary["relations"] if r["from_id"] in ids and r["to_id"] in ids],
            "speech_hints": [{"person_id": c["id"], "hints": [
                f["value"] for f in c["facts"] if f["field"] == "speech_cue" and f["status"] == "approved"]}
                for c in people if any(f["field"] == "speech_cue" for f in c["facts"])],
            "cutoff": start, "names_visible_through": scene_ids[-1], "cast_size": len(people),
            "scene_pov": pov,
            "policy": "Attribute to PERSON IDs. Optional as_persona records appearance only. "
                      "Reveal cutoffs govern later naming/address, never speaker identity."}
