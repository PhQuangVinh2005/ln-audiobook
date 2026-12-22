"""Attribution cast: people, plus personas with no known owner; independent of naming/reveal policy."""
from lnab.translation.evidence import appears_cased, first_evidence, link_known, position, real_name_tokens, visible


def attribution_view(store, index, scene_ids, target_ids, *, book, volume):
    start, end = target_ids[0], scene_ids[-1]
    chapter = index[start]["chapter"]
    chapter_rows = [r for r in index.values() if r["chapter"] == chapter]
    data = store.load(overlay=True)
    ordinary = store.visible(index, start, book=book, volume=volume, names_until=end, overlay=True)
    views = {c["id"]: c for c in ordinary["characters"]}
    raw_people = {c["id"]: c for c in data["characters"] if c["entity_kind"] == "person"}
    earlier = [r for r in chapter_rows if r["ordinal"] < index[scene_ids[0]]["ordinal"]]
    previous_scene = earlier[-1].get("scene_id") if earlier else None
    previous_rows = [r for r in earlier if r.get("scene_id") == previous_scene]
    scene_rows = [index[sid] for sid in scene_ids]

    def present(card, rows):
        # Only name/alias surfaces (and the card label) count; generic mention surfaces do not.
        trusted = card["status"] == "approved"
        names = [card["label"], *(f["value"] for f in card["facts"] if f["field"] in {"name", "alias"}
                                 and visible(f, index, end, book=book, volume=volume,
                                             trusted=trusted and not f.get("overlay")))]
        return any(appears_cased(n, row["text"]) for n in names for row in rows)

    owners, personas, ownerless = set(), [], {}
    for card in data["characters"]:
        link = card["identity"]
        if card["entity_kind"] != "persona" or card["valid_from"]["volume"] > volume:
            continue
        if not (link and link["persona_of"] in raw_people and link_known(link, index, volume, start, end)):
            ownerless[card["id"]] = card  # No owner known yet: attributable under its own ID.
            continue
        if present(card, chapter_rows):
            # Ownership is an attribution fact, NOT permission to expose a name or
            # choose a reveal-dependent address form. No owned persona enters person enums.
            owners.add(link["persona_of"])
            personas.append({"id": card["id"], "label": card["label"], "person_id": link["persona_of"],
                             "kind": card["persona_kind"]})
    pov = index[start].get("scene_pov", {"character_id": "unknown"})
    people = []
    for cid, card in {**raw_people, **ownerless}.items():
        approved, persona = card["status"] == "approved", cid in ownerless
        if not approved and not persona and not real_name_tokens(card["label"]):
            continue  # One-off descriptive people are unlisted, not named cast IDs.
        if not visible(card, index, start, book=book, volume=volume, trusted=True):
            continue
        first = first_evidence(card, index, book=book, volume=volume)
        if (not approved and card["origin"] != "manual" and first is not None
                and first > position(index, end) and cid not in owners
                and cid != pov.get("character_id")):
            continue  # Proposed, and first evidenced after this scene.
        relevant = present(card, chapter_rows) if approved else (
            present(card, scene_rows) or present(card, previous_rows))
        relevant |= not persona and any(f["field"] == "pov" for f in card["facts"])
        if not (relevant or cid in owners or cid == pov.get("character_id")):
            continue
        view = views.get(cid)
        if not view:
            if not approved and cid not in owners:
                continue
            view = {"id": cid, "label": card["label"], "status": card["status"],
                    "entity_kind": card["entity_kind"], "names": [], "facts": [
                        f for f in card["facts"] if visible(f, index, start, book=book, volume=volume,
                                                            trusted=approved and not f.get("overlay"))]}
        names = view["names"] or [{"value": card["label"], "known_at": "", "evidence": []}]
        facts = []
        for f in view["facts"]:
            item = {k: f[k] for k in ("field", "value", "status", "confidence", "valid_from")}
            if f["field"] not in {"mention", "question", "possible_typo"} and item not in facts:
                facts.append(item)
        people.append({**{k: v for k, v in view.items() if k != "identity"}, "names": names, "facts": facts})
        if approved and not persona and any(f["field"] == "pov" for f in facts):
            pov = {"character_id": cid, "narration": "third_person_limited"}
    ids = {c["id"] for c in people}
    return {"characters": people, "personas": [p for p in personas if p["person_id"] in ids],
            "address": [r for r in ordinary["address"] if r["from_id"] in ids and r["to_id"] in ids],
            "relations": [r for r in ordinary["relations"] if r["from_id"] in ids and r["to_id"] in ids],
            "speech_hints": [{"person_id": c["id"], "hints": [
                f["value"] for f in c["facts"] if f["field"] == "speech_cue" and f["status"] == "approved"]}
                for c in people if any(f["field"] == "speech_cue" for f in c["facts"])],
            "cutoff": start, "names_visible_through": end, "cast_size": len(people),
            "scene_pov": pov,
            "policy": "Attribute to PERSON IDs. An avatar/alias/disguise whose owner is listed is attributed "
                      "to that person (optional as_persona records appearance); a listed persona with no "
                      "known owner is attributed under its own ID. Never infer an unrevealed owner. "
                      "Reveal cutoffs govern later naming/address."}
