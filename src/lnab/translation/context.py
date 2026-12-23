"""P3: private, per-segment context; approved policy > P2 > provisional hints."""
import copy
import json
import re

import yaml

from lnab.storage import ArtifactConflict
from lnab.translation import compact, cues, formatting, rich
from lnab.translation.evidence import appears, link_known, position, visible
from lnab.glossary.automatic import AutoGlossary, forms_key, prompt_entries

STAGE_VERSION = 4
POLICY = (
    "Approved policy and manual P2 overrides > literal English attribution > P2 hints "
    "> PROVISIONAL proposals. Rejected history is excluded. Person IDs identify speakers; "
    "personas are naming metadata only. Use only the name/form used in this English segment; "
    "never replace an avatar with its owner's name or reveal an identity. An owner's ordinary "
    "address pair is usable through a persona only if this speaker knows that identity now. "
    "Omit clear subjects/self/other terms naturally; do not insert pronouns just to satisfy a check. "
    "Objective narration, except source free indirect discourse. Thoughts use the focal person's "
    "inner self form, not dialogue address. Italic categories are distinct voices, not all thoughts."
)


def names(card):
    return list(dict.fromkeys([card["label"], *[f["value"] for f in card["facts"]
                            if f["field"] in {"name", "alias", "mention", "possible_typo"}]]))


def effective(row, hint, cards, pov):
    """Use saved effective P2; never the regression scoring view. Do not mutate it."""
    out = copy.deepcopy(hint)
    out["corrections"] = []
    manual = bool(hint.get("manual_override"))
    if not manual and "p2_validation_degraded" in hint.get("review_flags", []):
        return out
    people = [{"id": c["id"], "names": [{"value": n} for n in names(c)]}
              for c in cards if c["entity_kind"] == "person"]
    candidates = cues.candidates(row, people)
    qs = rich.quotes(row)
    # Only literal tags OUTSIDE quotation bodies can overrule a P2 speech hint.
    exterior = row["text"]
    for q in reversed(qs):
        exterior = exterior[:q["start"]] + " " * (q["end"] - q["start"]) + exterior[q["end"]:]
    tags = [c for c in candidates if c["field"] == "speaker" and c["kind_hint"] == "dialogue"
            and appears(c["cue_quote"], exterior)]
    speakers = {c["character_id"] for c in tags}
    if not manual and len(qs) == 1 and len(speakers) == 1:
        chosen = next(iter(speakers))
        qid = qs[0]["id"]
        quote = out.get("quote_attribution", {}).get(qid, {})
        if quote.get("type") == "speech":
            before = dict(quote)
            quote.update(speaker=chosen, channel="spoken", cue_type="speech_tag")
            if before != quote:
                out["corrections"].append({"scope": qid, "before": before, "rule": "literal_english_speech_tag"})
    # Explicit nearby narration of audible speech overrides an italic/channel guess.
    audible = re.search(r"\b(?:aloud|out loud|voice (?:was|came|echoed)|(?:he|she) (?:said|asked))\b",
                        exterior, re.I)
    if audible and not manual:
        for qid, quote in out.get("quote_attribution", {}).items():
            if quote.get("type") == "speech" and quote.get("channel") == "neurospeak":
                quote["channel"] = "spoken"
                out["corrections"].append({"scope": qid, "rule": "explicit_audible_english"})
    if not manual:
        for q in qs:
            quote = out.get("quote_attribution", {}).get(q["id"], {})
            if quote.get("type") != "speech":
                continue
            if (quote.get("channel") == "neurospeak" and quote.get("cue_quote") and not
                    rich.literal_cue(quote["cue_quote"], [row["text"]]) and not any(
                        s["start"] < q["end"] and q["start"] < s["end"] for s in rich.spans(row))):
                quote["channel"] = "spoken"
                out["corrections"].append({"scope": q["id"], "rule": "invalid_neuro_cue_plain_quotation"})
        unnamed = re.search(r"\b(?:an?|the)\s+(?:[\w-]+\s+){0,5}(?:girl|boy|woman|man|student)\b",
                            exterior, re.I)
        pronoun_tag = re.search(r"\b(?:she|he)\b.{0,200}\b(?:" + cues.VERBS + r")\b", exterior, re.I)
        if len(qs) == 1 and unnamed and pronoun_tag and not tags:
            quote = out.get("quote_attribution", {}).get(qs[0]["id"], {})
            card = next((c for c in cards if c["id"] == quote.get("speaker")), None)
            if card and not any(appears(n, exterior) for n in names(card)):
                quote.update(speaker="unlisted", speaker_description=unnamed.group(), channel="spoken")
                out["corrections"].append({"scope": qs[0]["id"], "rule": "explicit_unnamed_speaker"})
    # P2 narration/narrator parents must not steal a thought span's point of view.
    for span_id, label in out.get("span_labels", {}).items():
        if label == "thought":
            speaker = out.get("span_speakers", {}).get(span_id, "unknown")
            if speaker in {"narrator", "none", "unknown"}:
                out.setdefault("span_speakers", {})[span_id] = pov
                out["corrections"].append({"scope": span_id, "rule": "thought_span_pov"})
    return out


def knows(persona, speaker, sid, index, volume):
    link = persona.get("identity")
    if not link or link.get("status") != "approved":
        return False
    return any(k["character_id"] == speaker and (persona["valid_from"]["volume"] < volume or
               k["from_when"] in index and position(index, k["from_when"]) <= position(index, sid))
               for k in link["known_by"])


def segment_context(row, hint, store, index, *, book, volume, pov, previous=None):
    sid = row["id"]
    data = store.load(overlay=True)
    for c in data["characters"]:
        if not link_known(c["identity"], index, volume, sid):
            c["identity"] = None  # A proposed owner link exists for P3 only after its reveal.
    cards = [c for c in data["characters"] if visible(
        c, index, sid, book=book, volume=volume, trusted=c["status"] == "approved")]
    # P2 may attribute to a listed persona with no known owner; its card must reach P3 too.
    used = {hint.get(k) for k in ("speaker", "addressee")} | {
        q.get(k) for q in hint.get("quote_attribution", {}).values() for k in ("speaker", "addressee")
    } | set(hint.get("span_speakers", {}).values())
    cards += [c for c in data["characters"] if c["entity_kind"] == "persona" and c["id"] in used
              and c not in cards and c["valid_from"]["volume"] <= volume]
    hint = effective(row, hint, cards, pov)
    quotes = {q["id"]: q for q in rich.quotes(row)}
    units = []
    for qid, q in hint.get("quote_attribution", {}).items():
        if q.get("type") in {"speech", "unknown"}:
            units.append({**q, "id": qid, "tag": "q", "source": quotes[qid]["text"],
                          "kind": "dialogue" if q["type"] == "speech" else "unknown"})
    for span in rich.spans(row):
        label = hint["span_labels"][span["id"]]
        overlapping = next((q for q in units if q["id"] in quotes and quotes[q["id"]]["start"] < span["end"]
                            and span["start"] < quotes[q["id"]]["end"]), None)
        if (not hint.get("manual_override") and label in {"recalled_speech", "recorded_message"}
                and overlapping and overlapping.get("channel") == "neurospeak"
                and not re.search(r"\b(?:remembered|recalled|earlier|yesterday)\b", row["text"], re.I)):
            label = "neurospeak"
            hint["corrections"].append({"scope": span["id"], "rule": "quote_channel_voice_category"})
        if (span["text"].casefold() in {"yes", "no"} and
                re.search(r"\bget (?:an?|the)\s*$", row["text"][:span["start"]], re.I) and
                 re.match(r"\s+out\b", row["text"][span["end"]:], re.I) and not hint.get("manual_override")
                 and "p2_validation_degraded" not in hint.get("review_flags", [])):
            label = "emphasis"
            hint["corrections"].append({"scope": span["id"], "rule": "explicit_nominal_utterance"})
        speaker = hint.get("span_speakers", {}).get(span["id"], "unknown") if label == "thought" else (
            overlapping or hint).get("speaker", "unknown")
        units.append({**(overlapping or {}), "id": span["id"], "tag": "i", "source": span["text"],
                      "kind": label, "speaker": speaker,
                      "addressee": "none" if label == "thought" else (overlapping or hint).get("addressee", "unknown")})
    if not units and (hint.get("kind") in {"dialogue", "thought", "message"} or
                      "p2_validation_degraded" in hint.get("review_flags", [])):
        units.append({**hint, "id": sid, "tag": "", "source": row["text"]})
    if previous and not hint.get("manual_override") and re.search(
            r"\b(?:answered|replied|responded|unable to get (?:an?|the) (?:yes|no|answer))\b",
            row["text"], re.I):
        previous_speech = [u for u in previous["units"] if u["tag"] == "q" and u["kind"] == "dialogue"]
        if len(previous_speech) == 1 and previous_speech[0].get("speaker") == "unlisted":
            prior = previous_speech[0]
            for unit in units:
                target = next((c for c in cards if c["id"] == unit.get("addressee")), None)
                if (unit["tag"] == "q" and unit.get("speaker") == prior.get("addressee") and
                        target and not any(appears(n, row["text"]) for n in names(target))):
                    unit.update(addressee="unlisted", addressee_description=prior.get("speaker_description", ""))
                    hint["corrections"].append({"scope": unit["id"], "rule": "explicit_reply_to_unnamed_speaker"})
    present = {p for u in units for p in (u.get("speaker"), u.get("addressee"))}
    present |= {c["id"] for c in cards if any(appears(n, row["text"]) for n in names(c))}
    if pov not in {"unknown", "narrator"}:
        present.add(pov)
    personas = [c for c in cards if c["entity_kind"] == "persona" and (
        c["id"] in {u.get("as_persona") for u in units} or
        any(appears(n, row["text"]) for n in names(c)))]
    for persona in personas:
        if persona["identity"]:
            present.add(persona["identity"]["persona_of"])
    relevant = []
    for card in cards:
        if card["id"] not in present and card not in personas:
            continue
        facts = [f for f in card["facts"] if visible(
            f, index, sid, book=book, volume=volume,
            trusted=card["status"] == "approved" and not f.get("overlay"))]
        approved_fields = {f["field"] for f in facts if f["status"] == "approved"}
        facts = [f for f in facts if f["status"] == "approved" or f["field"] not in approved_fields]
        # Name/mention evidence can be enormous. Keep names once, never inject history.
        kept = []
        for f in compact.lasting(facts):
            item = {k: f[k] for k in ("field", "value", "status", "reveal")}
            if f["field"] not in {"mention", "question"} and item not in kept:
                kept.append(item)
        relevant.append({"id": card["id"], "label": card["label"], "entity_kind": card["entity_kind"],
                         "context_label": "APPROVED" if card["status"] == "approved" else "PROVISIONAL",
                         "facts": kept})
    for unit in units:
        a, b = unit.get("speaker"), unit.get("addressee")
        pairs = [p for p in data["address"] if p["from_id"] == a and p["to_id"] == b
                 and visible(p, index, sid, book=book, volume=volume)]
        active = [p for p in personas if p["identity"] and p["identity"]["persona_of"] == b]
        gated = []
        for pair in pairs:
            persona = next((p for p in cards if p["id"] == pair["persona_id"]), None)
            known = knows(persona, a, sid, index, volume) if persona else all(
                knows(p, a, sid, index, volume) for p in active)
            if (pair["knowledge_condition"] == "known" and not known or
                    pair["knowledge_condition"] == "unknown" and known or
                    active and not known and pair["knowledge_condition"] != "unknown"):
                continue
            gated.append(pair)
        approved = [p for p in gated if p["status"] == "approved"]
        unit["address"] = [{k: p[k] for k in ("id", "self_term", "other_term", "status", "condition")}
                           for p in (approved or gated)]
        # Pairs withheld by a knowledge gate stay withheld; nothing may hint around the gate.
        people = {c["id"] for c in relevant}
        if not approved and (gated or not pairs) and a != b and {a, b} <= people:
            unit["pair_hint"] = {"relations": compact.relation_hint(
                [r for r in data["relations"] if visible(r, index, sid, book=book, volume=volume)], a, b)}
    return {"id": sid, "en": formatting.tagged(row), "plain": row["text"], "pov": pov,
            "protected_titles": [quotes[qid]["text"].strip('“”"‘’')
                                 for qid, q in hint.get("quote_attribution", {}).items()
                                 if q.get("type") == "title"],
            "analysis": {**{k: hint.get(k) for k in (
                 "kind", "attitude", "emotion", "register", "notes", "corrections", "manual_override")},
                 **({k: hint[k] for k in ("review_flags", "degradation")} if hint.get("degradation") else {})},
            "units": units, "cards": relevant,
            "personas": [{"id": p["id"], "surface": p["label"],
                          "owner": p["identity"]["persona_of"] if p["identity"] else "unknown",
                          "naming": "source_surface_only",
                          "known_by_now": [c["id"] for c in cards if knows(p, c["id"], sid, index, volume)]}
                         for p in personas]}


def recent_sentences(history, limit=8):
    rows = []
    for row in history:
        sentences = re.split(r'(?<=[.!?…])\s+', formatting.plain(row["vi"]).strip())
        rows.extend({"id": row["id"], "en": row["en"], "vi": s} for s in sentences if s)
    return rows[-limit:]


def assemble(segments, *, style, style_rules=(), glossary=(), history=(), memory=None,
             adaptive_glossary=False):
    """V3.2 production payload unless the isolated V3.3 experiment opts in."""
    text = " ".join(s["plain"] for s in segments)
    entries = prompt_entries(glossary, text) if adaptive_glossary else [
        g for g in glossary if any(appears(n, text) for n in g["source"])]
    return {"precedence_and_policy": POLICY, "style": style,
            "approved_style_rules": [r for r in style_rules if r.get("status") == "approved"],
            "segments": segments,
            "glossary": entries,
            "recent_bilingual_sentences": recent_sentences(history),
            "story_memory": memory or {}, "retrieved_edit_examples": []}


def fit(client, prompt, payload, schema, *, require_glossary=False):
    """Drop lowest-priority optional memory; never truncate targets/cards/policy."""
    payload = copy.deepcopy(payload)
    dropped = []
    keys = ["retrieved_edit_examples", "address_hints", "story_memory", "recent_bilingual_sentences", "recent_bilingual"]
    if not require_glossary:
        keys.append("glossary")  # exact V3.2 production budget order
    for key in keys:
        measured = client.prompt_tokens(prompt, json.dumps(payload, ensure_ascii=False), schema)
        if measured <= client.budget.input:
            return payload, {"prompt_tokens": measured, "dropped": dropped}
        if payload.get(key):
            payload[key] = [] if key != "story_memory" else {}
            dropped.append(key)
    measured = client.prompt_tokens(prompt, json.dumps(payload, ensure_ascii=False), schema)
    if measured > client.budget.input:
        from lnab.translation.inference import OutputOverflow
        raise OutputOverflow("P3 required source/policy/cards exceed input budget; split chunk")
    return payload, {"prompt_tokens": measured, "dropped": dropped}


def load_policy(root, series, *, adaptive_glossary=False):
    def load(path, default):
        return (yaml.safe_load(path.read_text()) or default) if path.exists() else default
    # Exact V3.2 production policy: explicit legacy terms only. The automatic
    # V3.3 glossary is an explicit experiment opt-in, never a production input.
    # Terms of one private series live beside its knowledge, never in the public config.
    private = load(series / "glossary.yaml", [])
    if not isinstance(private, list) or any(
            not isinstance(g, dict) or not isinstance(g.get("source"), list) or not g["source"]
            or not all(isinstance(v, str) and v.strip() for v in [*g["source"], g.get("vi")]) for g in private):
        raise ArtifactConflict('Series glossary.yaml entries need source: ["..."] and vi: "..."')
    mine = {s.casefold() for g in private for s in g["source"]}
    legacy = [*private, *(g for g in load(root / "config/glossary.yaml", [])
                          if not mine & {s.casefold() for s in g["source"]})]
    if not adaptive_glossary:
        # Keep production payload/identity exactly V3.2: the later generic
        # glossary-policy block is inert here and must not enter P3 style bytes.
        style = load(root / "config/style.yaml", {})
        style = {key: value for key, value in style.items() if key != "glossary_policy"}
        return (style, load(series / "style_rules.yaml", []), legacy)
    adaptive = AutoGlossary(series).resolved()
    adaptive = [e for e in adaptive if not any(
        forms_key(e["source"]).intersection(forms_key(g["source"])) for g in legacy)]
    return (load(root / "config/style.yaml", {}), load(series / "style_rules.yaml", []),
            [*adaptive, *legacy])
