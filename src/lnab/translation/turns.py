"""Conservative, auditable alternation after two people have spoken."""
from lnab.translation import cues
from lnab.translation.evidence import appears


def fill_unknown_turns(rows, index, characters):
    people = {c["id"] for c in characters if c.get("entity_kind", "person") in {"person", "persona"}}
    pair, seen, last, scene, channel = set(), set(), None, None, None
    filled = 0
    for row in rows:
        if "p2_validation_degraded" in row.get("review_flags", []):
            pair, seen, last, scene, channel = set(), set(), None, None, None
            continue
        source = index[row["id"]]
        current_scene = source.get("scene_id")
        new_person = any(c["id"] not in pair and any(appears(n["value"], source["text"])
                         for n in c["names"]) for c in characters) if pair else False
        tagged = bool(cues.candidates(source, characters))
        if current_scene != scene or row["kind"] == "scene_break" or new_person or tagged:
            pair, seen, last, channel = set(), set(), None, None
        scene = current_scene
        quotes = [q for q in row.get("quote_attribution", {}).values() if q.get("type", "speech") == "speech"]
        if len(quotes) > 1 and any(q["speaker"] == "unknown" for q in quotes):
            pair, seen, last = set(), set(), None  # Could be one continuing speaker, not alternating turns.
            continue
        if not quotes and row["kind"] in {"thought", "message"}:
            pair, seen, last, channel = set(), set(), None, None
        for quote in quotes:
            speaker, other = quote["speaker"], quote["addressee"]
            if quote["channel"] != channel:
                pair, seen, last = set(), set(), None
                channel = quote["channel"]
            named_pair = {speaker, other} if speaker in people and other in people and speaker != other else set()
            if named_pair and named_pair != pair:
                pair, seen, last = named_pair, set(), None
            if speaker not in people | {"unknown"} or other not in people | {"unknown", "none"}:
                pair, seen, last = set(), set(), None
                continue
            if speaker in people and pair and speaker not in pair or other in people and pair and other not in pair:
                pair, seen, last = set(), set(), None
            if not tagged and len(pair) == 2 and seen == pair and last in pair:
                expected = next(cid for cid in pair if cid != last)
                chosen = expected if speaker == "unknown" else speaker
                changed = []
                if speaker == "unknown" and chosen in pair:
                    quote["speaker"] = chosen
                    changed.append("speaker")
                if other == "unknown" and chosen in pair:
                    quote["addressee"] = next(cid for cid in pair if cid != chosen)
                    changed.append("addressee")
                if changed:
                    quote.update(confidence="medium", cue_type="turn_taking",
                                 postprocess={"rule": "two_established_participants", "filled": changed})
                    row["warnings"].append("turn_taking_filled")
                    filled += 1
            if quote["speaker"] in pair:
                seen.add(quote["speaker"])
                last = quote["speaker"]
        if row["kind"] in {"dialogue", "message"} and quotes:
            for field in ("speaker", "addressee"):
                values = {q[field] for q in quotes}
                if row[field] == "unknown" and len(values) == 1 and "unknown" not in values:
                    row[field] = next(iter(values))
                    row.update(confidence="medium", cue_type="turn_taking", cue="turn_taking")
    return filled
