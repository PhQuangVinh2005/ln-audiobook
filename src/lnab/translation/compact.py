"""Prompt payloads without repetition. Validators keep using the full knowledge/context.

Every function is pure: the saved context, knowledge and source stay complete, only
what is sent to the model shrinks. Rules are generic (field names, positions, status).
"""
import re

from lnab.translation import formatting
from lnab.translation.evidence import appears, appears_cased

CONTEXT_BEFORE = 40  # P2 read-only scene segments around the targets.
CONTEXT_AFTER = 20
HINT_LINES = 2       # Earlier translated lines kept per speaker/addressee pair.
HINT_CHARS = 240
HINT_RELATIONS = 4
PROPOSED_FACTS = 6   # Unapproved values per descriptive field of one character.
# Vietnamese narration/thought naming cannot change who speaks an English line.
VIETNAMESE_NAMING = {"inner_self", "narration_default", "narration_avoid", "narration_alternate"}
# Pipeline bookkeeping in style.yaml, not writing instructions.
STYLE_ADMIN = {"priority", "character_relationships_and_address_matrix", "front_matter", "afterword",
               "audio", "knowledge", "approved_edit", "retranslation"}
SELF_OR_YOU = re.compile(r"\b(?:I|me|my|mine|myself|you|your|yours|yourself)\b", re.I)
LETTER = r"[^\W\d_]"


def grouped(facts):
    result = {}
    for fact in facts:
        values = result.setdefault(fact["field"], [])
        if fact["value"] not in values:
            values.append(fact["value"])
    return result


def lasting(facts):
    """Bound unapproved description so a card does not grow with every chapter.

    A value found repeatedly comes first, then a description ("captain of the guard")
    before an event ("attacks the tower"), then the most recent. Names and approved
    facts always stay, and the original order is kept.
    """
    seen, last = {}, {}
    for at, fact in enumerate(facts):
        if fact["status"] != "approved" and fact["field"] not in {"name", "alias"}:
            key = fact["field"], fact["value"].strip().casefold()
            seen[key], last[key] = seen.get(key, 0) + 1, at
    def rank(key):
        event = re.match(r"(?:is|was|are|were|has|had|have|[a-z]+(?:[^s\W]s|ed|ing))\s", key[1])
        return -seen[key], bool(event), -last[key]
    chosen = {key for field in {k[0] for k in seen}
              for key in sorted((k for k in seen if k[0] == field), key=rank)[:PROPOSED_FACTS]}
    result, done = [], set()
    for fact in facts:
        key = fact["field"], fact["value"].strip().casefold()
        if key in seen and fact["status"] != "approved":
            if key not in chosen or key in done:
                continue
            done.add(key)
        result.append(fact)
    return result


def scene_window(scene_ids, first, last, radius, characters, index):
    """Local scene text, plus the nearest mention of anyone in the cast it leaves out."""
    low, high = max(0, first - min(radius, CONTEXT_BEFORE)), min(len(scene_ids), last + min(radius, CONTEXT_AFTER))
    chosen = set(range(low, high))
    if radius >= CONTEXT_BEFORE:
        for person in characters:
            names = {person["label"], *(n["value"] for n in person["names"])}
            def mentioned(offsets):
                return next((k for k in offsets if any(
                    appears_cased(name, index[scene_ids[k]]["text"]) for name in names)), None)
            if mentioned(range(low, high)) is None:
                nearest = mentioned(range(low - 1, -1, -1))
                if nearest is not None:
                    chosen.add(nearest)
    return [scene_ids[k] for k in sorted(chosen)]


def analysis_payload(target_ids, knowledge, prior, read_only, segments):
    people = []
    for card in knowledge["characters"]:
        usable = [f for f in card["facts"] if f["field"] not in {"name", "alias"} | VIETNAMESE_NAMING]
        # speech_cue already travels as an approved speech hint.
        approved = [f for f in usable if f["status"] == "approved" and f["field"] != "speech_cue"]
        settled = {f["field"] for f in approved}
        proposed = lasting([f for f in usable if f["status"] != "approved" and f["field"] not in settled])
        people.append({"id": card["id"], "kind": card["entity_kind"], "status": card["status"],
                       "names": list(dict.fromkeys([card["label"], *(n["value"] for n in card["names"])])),
                       **({"facts": grouped(approved)} if approved else {}),
                       **({"proposed_facts": grouped(proposed)} if proposed else {})})
    def spans(items):
        return [{"id": s["id"], "text": s["text"]} for s in items]
    return {"target_ids": target_ids,
            "knowledge": {"characters": people, "personas": knowledge["personas"],
                          "speech_hints": knowledge["speech_hints"], "scene_pov": knowledge["scene_pov"],
                          "speech_candidates": {
                              sid: [{k: c[k] for k in ("field", "character_id", "cue_type", "cue_quote")}
                                    for c in items]
                              for sid, items in knowledge["speech_candidates"].items() if items}},
            "already_labelled": prior,
            "read_only_scene": {row["id"]: row["en"] for row in read_only},
            "segments": [{"id": s["id"], "en": s["en"], "kind_hint": s["kind_hint"],
                          "quoted_spans": spans(s["quoted_spans"]), "italic_spans": spans(s["italic_spans"])}
                         for s in segments]}


def draft_payload(payload, pair_lines=None):
    """P4 view of an assembled context: every card, policy and earlier line once."""
    cards, segments, hints = {}, [], {}
    for segment in payload["segments"]:
        for card in segment["cards"]:
            if card["id"] in cards:
                continue  # First appearance only: never later knowledge than that segment may use.
            approved = [f for f in card["facts"] if f["status"] == "approved"]
            provisional = [f for f in card["facts"] if f["status"] != "approved"]
            cards[card["id"]] = {
                "id": card["id"], "label": card["label"], "kind": card["entity_kind"],
                "status": card["context_label"],
                **({"facts": grouped(approved)} if approved else {}),
                **({"provisional_facts": grouped(provisional)} if provisional else {})}
        units = []
        for unit in segment["units"]:
            address = [{k: pair[k] for k in ("self_term", "other_term", "status", "condition")}
                       for pair in unit.get("address", [])]
            units.append({"id": unit["id"], "source": unit["source"],
                          **{k: unit[k] for k in ("kind", "speaker", "addressee", "channel", "speaker_description",
                                                  "addressee_description", "as_persona") if unit.get(k)},
                          **({"address": address} if address else {}),
                          **({} if unit.get("tag") else {"whole_segment": True})})
            hint = unit.get("pair_hint")
            pair = (unit.get("speaker"), unit.get("addressee"))
            if hint and pair not in hints:
                lines = (pair_lines or {}).get("|".join(pair), [])
                hint = {**({"relations": hint["relations"]} if hint["relations"] else {}),
                        **({"earlier_lines": [{k: x[k] for k in ("en", "vi")} for x in lines]} if lines else {})}
                if hint:
                    hints[pair] = {"from": pair[0], "to": pair[1], **hint}
        analysis = {k: v for k, v in segment["analysis"].items()
                    if v and v != "neutral" and k not in {"corrections", "degradation"}}
        segments.append({"id": segment["id"], "en": segment["en"], "analysis": analysis,
                         **({"units": units} if units else {}),
                         **{k: segment[k] for k in ("protected_titles", "personas") if segment.get(k)}})
    earlier = {}
    for row in payload["recent_bilingual_sentences"]:
        item = earlier.setdefault(row["id"], {"id": row["id"], "en": row["en"], "vi": ""})
        item["vi"] = (item["vi"] + " " + row["vi"]).strip()
    memory = payload["story_memory"] or {}
    scene = memory.get("current_scene_so_far") or {}
    for row in scene.get("recent_completed_extract", []):
        # Keep inline anchors here: they show the model how anchors survive translation.
        earlier[row["id"]] = {k: row[k] for k in ("id", "en", "vi")}
    result = {"precedence_and_policy": payload["precedence_and_policy"],
              "style": {k: v for k, v in payload["style"].items() if k not in STYLE_ADMIN},
              "pov": payload["segments"][0].get("pov", "unknown") if payload["segments"] else "unknown",
              "characters": list(cards.values()),
              "recent_bilingual": [earlier[k] for k in sorted(earlier)]}
    for key in ("approved_style_rules", "glossary"):
        if payload[key]:
            result[key] = payload[key]
    if memory:
        previous = (memory.get("previous_chapter") or {}).get("scenes", [])
        result["story_memory"] = {
            **({"earlier_volume": memory["earlier_volume"]} if memory.get("earlier_volume") else {}),
            "previous_chapter": [{k: s.get(k, "") for k in ("summary_en", "summary_vi")} for s in previous],
            "current_scene": scene.get("summary") or {}, "terms": memory.get("terms", [])}
    if hints:
        result["address_hints"] = list(hints.values())
    result["segments"] = segments
    return result


def remember_pairs(pair_lines, contexts, output, ids):
    """Keep the latest translated lines per directed pair; examples only, never policy."""
    result = dict(pair_lines)
    for sid in ids:
        for unit in contexts[sid]["units"]:
            pair = unit.get("speaker"), unit.get("addressee")
            known = {c["id"] for c in contexts[sid]["cards"]}
            if (unit.get("tag") != "q" or unit["kind"] != "dialogue" or pair[0] == pair[1]
                    or not set(pair) <= known or not SELF_OR_YOU.search(unit["source"])):
                continue
            text = formatting.region(output[sid], {"tag": "q", "id": unit["id"]})
            if text and text.strip():
                line = {"id": unit["id"], "en": unit["source"][:HINT_CHARS], "vi": text.strip()[:HINT_CHARS]}
                key = "|".join(pair)
                result[key] = [*(x for x in result.get(key, []) if x["id"] != line["id"]), line][-HINT_LINES:]
    return result


def relation_hint(relations, first, second):
    """Distinct relation kinds between two people, approved then most recent first."""
    rows = [r for r in relations if {r["from_id"], r["to_id"]} == {first, second}]
    rows = sorted(reversed(rows), key=lambda r: r["status"] != "approved")
    result = []
    for row in rows:
        item = {"from": row["from_id"], "to": row["to_id"], "kind": re.sub(r"[\s_-]+", " ", row["kind"]).strip().lower()}
        if item not in result:
            result.append(item)
    return result[:HINT_RELATIONS]


def join_words(row, text):
    """Restore the space a model drops between words at an inline boundary.

    A boundary inside an English word is left alone, except between two adjacent
    spans: PDF lines split words there ("nick|name"), Vietnamese syllables do not.
    A word the English itself contains (a split name) is never separated.
    """
    source, plain = formatting.tagged(row), row["text"]
    def inside_word(token):
        at = source.index(token)
        before = formatting.TAG.sub("", source[:at])[-1:]
        after = formatting.TAG.sub("", source[at:])[:1]
        return bool(re.match(LETTER, before) and re.match(LETTER, after))
    def fix(match):
        tokens = formatting.TAG.findall(match[2])
        closing = [t for t in tokens if t.startswith("</")]
        opening = [t for t in tokens if not t.startswith("</")]
        if tokens != closing + opening or any(t not in source for t in tokens) or appears(match[1] + match[3], plain):
            return match[0]
        if not (closing and opening) and any(inside_word(t) for t in tokens):
            return match[0]
        return f"{match[1]}{''.join(closing)} {''.join(opening)}"
    return re.sub(rf"({LETTER}+)((?:</?(?:i|b|q):[^<>\s]+>)+)(?=({LETTER}+))", fix, text)
