"""P6 deterministic flags with honest lexical/attribution coverage, not a judge."""
from collections import Counter
import re

from lnab.stages.s6_translate import quality_flags, validate_output
from lnab.translation import formatting
from lnab.translation.evidence import appears, real_name_tokens
from lnab.glossary.automatic import issues

STAGE_VERSION = 4
SELF = {"tôi", "tớ", "tao", "mình", "con", "em", "cháu"}
OTHER = {"cậu", "mày", "anh", "chị", "cô", "ông", "bà", "thầy", "mẹ", "senpai", "bạn"}
# Also reflexive, classifier or ordinary-noun words: no conflict once the approved form is present.
AMBIGUOUS = {"mình", "con", "bạn", "anh", "cô", "ông", "bà"}


def narration(source, target):
    """Exclude ALL quotation/style voices regardless of the parent kind."""
    text = target
    for span in formatting.inventory(source):
        if span["tag"] not in {"q", "i"}:
            continue
        pattern = re.escape(f"<{span['tag']}:{span['id']}>") + r".*?" + re.escape(
            f"</{span['tag']}:{span['id']}>")
        text = re.sub(pattern, " ", text, flags=re.S)
    return formatting.plain(text)


def evaluate(rows, contexts, output, *, glossary=(), calques=(), all_cards=()):
    validate_output(output, [r["id"] for r in rows])
    flags, coverage = [], Counter(segments=len(rows), exact_ids=len(rows))
    inventory_by_id = {card["id"]: card for card in all_cards}
    for row in rows:
        sid, text = row["id"], output[row["id"]]
        ctx = contexts[sid]
        clean = formatting.plain(text)
        cards = {c["id"]: c for c in ctx["cards"]}
        def flag(kind, detail, *, hard=True, scope=sid):
            item = {"id": sid, "scope": scope, "kind": kind, "detail": detail,
                    "severity": "hard" if hard else "warning"}
            if item not in flags:
                flags.append(item)
        coverage["inline_anchor_segments"] += 1
        for error in formatting.errors(row, text):
            flag("italics_or_quotes", error)
        coverage["italic_spans"] += sum(s["tag"] == "i" for s in formatting.inventory(row))
        coverage["names_terms_segments"] += 1
        for card in ctx["cards"]:
            for f in card["facts"]:
                if f["field"] == "possible_typo" and f["status"] == "approved" and appears(f["value"], clean):
                    flag("name", "approved_source_typo:" + f["value"])
            # Full source proper-name spellings only; no coercion to full canonical name.
            for name in [card["label"], *[f["value"] for f in card["facts"]
                                        if f["field"] in {"name", "alias"}]]:
                approved = [g["vi"] for g in glossary if g.get("vi") and any(
                    s.casefold() == name.casefold() for s in g["source"])]
                if real_name_tokens(name) and appears(name, row["text"]) and not any(
                        appears(form, clean) for form in [name, *approved]):
                    flag("name", "source_name_missing_or_changed:" + name)
        for term in glossary:
            if "match" in term:
                for error in issues(term, row["text"], clean):
                    flag("term", term["id"]+":"+error)
            elif any(appears(n, row["text"]) for n in term["source"]) and not appears(term["vi"], clean):
                flag("term", "glossary_term_changed:" + term["vi"])
        for title in ctx.get("protected_titles", []):
            if title and not appears(title, clean):
                flag("term", "english_title_changed:" + title)
        for honorific in set(re.findall(r"\b(?:senpai|sensei|[A-Z][\w'-]+-(?:san|kun|chan|sama|dono))\b",
                                         row["text"])):
            if not appears(honorific, clean):
                flag("term", "honorific_changed:" + honorific)
        # This gate does not infer identity equivalence or learn new aliases.
        coverage["persona_name_segments"] += 1
        for card in inventory_by_id.values():
            if card["entity_kind"] != "persona" or card.get("status") != "approved":
                continue
            if appears(card["label"], clean) and not appears(card["label"], row["text"]):
                flag("persona_reveal", "unrequested_persona_name:" + card["label"])
        for persona in ctx["personas"]:
            card = inventory_by_id.get(persona["id"], {})
            link = card.get("identity") or {}
            if link.get("status") != "approved" or link.get("persona_of") != persona["owner"]:
                continue
            owner = inventory_by_id.get(persona["owner"], {})
            approved_names = [f["value"] for f in owner.get("facts", [])
                              if f["field"] in {"name", "alias"} and f["status"] == "approved"]
            if owner.get("status") == "approved":
                approved_names.append(owner["label"])
            for name in approved_names:
                if real_name_tokens(name) and appears(name, clean) and not appears(name, row["text"]):
                    flag("persona_reveal", "owner_name_substituted_for_persona:" + name)
        prose = narration(row, text)
        # Subject attribution is intentionally narrow: explicit leading name, or
        # a leading he/she with one present person + the established focal POV.
        people = [c for c in ctx["cards"] if c["entity_kind"] == "person"]
        subjects = [c for c in people if any(re.match(
            r"^\s*" + re.escape(n) + r"(?!\w)", row["text"], re.I)
            for n in [c["label"], *[f["value"] for f in c["facts"] if f["field"] in {"name", "alias"}]])]
        if not subjects and len(people) == 1 and re.match(r"^\s*(?:He|She|His|Her)\b", row["text"], re.I):
            subjects = [c for c in people if c["id"] == ctx["pov"]]
        if prose.strip() and subjects:
            coverage["narration_subject_segments"] += 1
            for card in subjects:
                for f in card["facts"]:
                    if f["field"] == "narration_avoid" and f["status"] == "approved":
                        for term in re.split(r"\s*[,;/|]\s*", f["value"]):
                            if term and appears(term, prose):
                                # Co-reference/FID cannot be proved deterministically.
                                flag("narration_reference", f"{card['id']}:{term}", hard=False)
        for unit in ctx["units"]:
            scope = unit["id"]
            part = formatting.region(text, {"tag": unit["tag"], "id": scope}) if unit["tag"] else clean
            if part is None:
                continue
            part = formatting.plain(part)
            source = unit["source"]
            if unit["kind"] == "thought":
                coverage["thought_spans"] += 1
                card = cards.get(unit.get("speaker"), {})
                approved = [f["value"] for f in card.get("facts", [])
                            if f["field"] == "inner_self" and f["status"] == "approved"]
                if approved and re.search(r"\b(?:I|me|my|mine|myself)\b", source):
                    coverage["thought_self_eligible"] += 1
                    for term in SELF - set(approved):
                        if appears(term, part):
                            flag("thought_self", "conflicting_inner_self:" + term, scope=scope)
                continue
            pairs = [p for p in unit.get("address", []) if p["status"] == "approved"]
            coverage["speech_units"] += int(unit["kind"] in {
                "dialogue", "message", "neurospeak", "recorded_message", "recalled_speech", "dream_voice"})
            if not pairs or unit["kind"] not in {
                    "dialogue", "message", "neurospeak", "recorded_message", "recalled_speech", "dream_voice"}:
                continue
            coverage["approved_address_units"] += 1
            self_terms, other_terms = {p["self_term"] for p in pairs}, {p["other_term"] for p in pairs}
            for english, candidates, allowed, label in (
                    (r"\b(?:I|me|my|mine|myself)\b", SELF, self_terms, "self"),
                    (r"\b(?:you|your|yours|yourself)\b", OTHER, other_terms, "other")):
                if not re.search(english, source, re.I):
                    continue
                coverage["address_" + label + "_eligible"] += 1
                # If English mentions third persons, lexical pronouns are ambiguous.
                ambiguous = bool(re.search(r"\b(?:he|she|him|her|his|they|their)\b", source, re.I))
                conflicts = candidates - self_terms - other_terms
                if any(appears(term, part) for term in self_terms | other_terms):
                    conflicts -= AMBIGUOUS
                for term in conflicts:
                    if appears(term, part):
                        flag("address", f"conflicting_{label}:{term}; expected:{'/'.join(sorted(allowed))}",
                             scope=scope, hard=not ambiguous)
                if not any(appears(term, part) for term in allowed):
                    coverage["address_" + label + "_omitted_or_unresolved"] += 1
        coverage["quality_segments"] += 1
        for error in quality_flags(row["text"], clean, list(glossary)):
            flag("quality", error, hard=error in {"empty_output", "numbers_changed"})
        for calque in calques:
            if re.search(calque["pattern"], clean, re.I):
                flag("calque", calque["suggestion"], hard=False)
    return {"flags": flags, "coverage": dict(coverage),
            "counts": dict(Counter(f["kind"] for f in flags)),
            "hard": sum(f["severity"] == "hard" for f in flags),
            "limitations": [
                "Lexical flags, not semantic validation. P2/manual/source attribution can still be wrong.",
                "Narration only with explicit leading subject or sole-person focal pronoun; FID/coreference unproved.",
                "Address only approved knowledge-gated units with English self/you cues; natural omission is allowed.",
                "Names/terms only supplied cards/glossary; persona inventory checks introduced names, not all paraphrased reveals.",
                "No general hallucination, idiom, honorific or meaning-equivalence guarantee. Human blind review required."]}


def choose(before, after):
    """Keep fewer hard errors, then fewer total flags; ties retain original."""
    return (after["hard"], len(after["flags"])) < (before["hard"], len(before["flags"]))
