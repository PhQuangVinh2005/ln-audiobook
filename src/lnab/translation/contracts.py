"""V2 source, temporal evidence, editable knowledge and analysis contracts."""
from typing import Literal

from pydantic import Field, model_validator

from lnab.config import StrictModel
from lnab.translation.rich import CHANNELS, CUE_TYPES, SPAN_TYPES

Confidence = Literal["high", "medium", "low"]
Status = Literal["proposed", "approved", "rejected"]
FactField = Literal["name", "mention", "alias", "possible_typo", "gender", "age", "role", "pov",
                    "narration_default", "narration_alternate", "narration_avoid", "question",
                    "speech_cue", "inner_self", "title"]


class ValidFrom(StrictModel):
    volume: int = Field(default=1, ge=1)
    chapter: int = Field(default=1, ge=1)


class EvidenceRecord(StrictModel):
    evidence: list[str] = Field(default_factory=list)
    quote: str = ""
    confidence: Confidence = "high"
    valid_from: ValidFrom = Field(default_factory=ValidFrom)
    known_at: str = ""
    source_book: str = ""
    evidence_hashes: dict[str, str] = Field(default_factory=dict)
    origin: Literal["manual", "engine"] = "manual"
    status: Status = "proposed"
    rejection_reason: str = ""

    @model_validator(mode="before")
    @classmethod
    def provenance(cls, data):
        if isinstance(data, dict) and "origin" not in data:
            data = {**data, "origin": "engine" if data.get("source_book") or
                    data.get("evidence_hashes") else "manual"}
        return data


class Fact(EvidenceRecord):
    id: str = ""
    field: FactField
    value: str = Field(min_length=1)
    reveal: bool = False
    alias_kind: Literal["explicit", "name_part", "nickname", "vocative"] = "explicit"


class KnownBy(StrictModel):
    character_id: str
    from_when: str


class PersonaIdentity(EvidenceRecord):
    persona_of: str
    revealed_at: str
    known_by: list[KnownBy] = Field(default_factory=list)
    status: Status = "proposed"
    is_reveal: bool = True


class Character(StrictModel):
    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    status: Status = "proposed"
    facts: list[Fact] = Field(default_factory=list)
    mentions: list[str] = Field(default_factory=list)
    same_as: str | None = None
    valid_from: ValidFrom = Field(default_factory=ValidFrom)
    origin: Literal["manual", "engine"] = "manual"
    entity_kind: Literal["person", "persona", "group"] = "person"
    persona_kind: Literal["school_net_avatar", "duel_avatar", "nickname_identity",
                          "secret_identity", "unknown"] = "unknown"
    identity: PersonaIdentity | None = None
    identity_history: list[PersonaIdentity] = Field(default_factory=list)
    main: bool = False
    rejection_reason: str = ""

    @model_validator(mode="before")
    @classmethod
    def provenance(cls, data):
        if isinstance(data, dict) and "origin" not in data:
            engine = any(f.get("source_book") or f.get("origin") == "engine" for f in data.get("facts", []))
            data = {**data, "origin": "engine" if engine else "manual"}
        return data


class Relation(EvidenceRecord):
    id: str = Field(min_length=1)
    from_id: str = Field(min_length=1)
    to_id: str = Field(min_length=1)
    kind: str = "related"
    status: Status = "proposed"


class Address(Relation):
    self_term: str = Field(min_length=1)
    other_term: str = Field(min_length=1)
    condition: str = ""
    basis: str = "manual proposal"
    persona_id: str = ""
    knowledge_condition: Literal["any", "known", "unknown"] = "any"


def object_schema(properties, required=None):
    return {"type": "object", "properties": properties,
            "required": list(properties) if required is None else required,
            "additionalProperties": False}


def array_schema(items, limit=32):
    return {"type": "array", "items": items, "maxItems": limit}


def enum_schema(values):
    return {"type": "string", "enum": list(values)}


STRING = {"type": "string"}
CONFIDENCE = enum_schema(("high", "medium", "low"))


def claim_schema(ids):
    return {"evidence": {**array_schema(enum_schema(ids), 3), "minItems": 1},
            "quote": STRING, "confidence": CONFIDENCE}


def enrichment_schema(ids, registry_ids=(), scene_ids=()):
    claim = claim_schema(ids)
    fact = object_schema({"field": enum_schema(
        ("alias", "possible_typo", "gender", "age", "role", "pov", "narration_default",
         "narration_alternate", "narration_avoid", "question")), "value": STRING, **claim,
         "alias_kind": enum_schema(("explicit", "nickname", "vocative")),
         "reveal": enum_schema(("yes", "no"))},
         required=["field", "value", *claim, "alias_kind", "reveal"])
    person = object_schema({
        "ref": enum_schema([*registry_ids, "new"]),
        "name": STRING,
        "entity_kind": enum_schema(("person", "persona", "group")),
        "persona_kind": enum_schema(("school_net_avatar", "duel_avatar", "nickname_identity",
                                   "secret_identity", "unknown")),
        "mentions": {**array_schema(object_schema({"segment": enum_schema(ids), "surface": STRING}), 12),
                     "minItems": 1},
        "facts": array_schema(fact, 6)}, required=[
            "ref", "name", "entity_kind", "persona_kind", "mentions", "facts"])
    relation = {"from_name": STRING, "to_name": STRING, "kind": STRING, **claim}
    address = {**relation, "self_term": STRING, "other_term": STRING,
               "condition": STRING, "basis": STRING, "persona_name": STRING,
               "knowledge_condition": enum_schema(("any", "known", "unknown"))}
    persona = object_schema({"persona_name": STRING, "person_name": STRING,
                             "revealed_at": enum_schema(ids),
                             "known_by": array_schema(object_schema({
                                 "name": STRING, "from_when": enum_schema(ids)}), 8), **claim})
    pov = object_schema({"scene_id": enum_schema(scene_ids), "person_name": STRING,
                         "narration": enum_schema(("third_person_limited", "first_person", "omniscient", "unknown")),
                         **claim})
    return object_schema({"characters": array_schema(person, 24),
                           "relations": array_schema(object_schema(relation), 20),
                           "address": array_schema(object_schema(address, required=[
                               *relation, "self_term", "other_term", "condition", "basis"]), 20),
                           "personas": array_schema(persona, 12),
                           "scene_pov": array_schema(pov, 12)},
                         required=["characters", "relations", "address", "personas", "scene_pov"])


def analysis_schema(targets, evidence_ids, character_ids, italic_ids=None, group_ids=(), quote_ids=(),
                    persona_ids=()):
    note = object_schema({"kind": enum_schema(("idiom", "wordplay", "culture", "sfx")),
                           "text": STRING, "approach": STRING, **claim_schema(evidence_ids)})
    labels = object_schema({span_id: enum_schema(SPAN_TYPES) for span_id in (italic_ids or ())})
    compact = object_schema({
        "kind": enum_schema(("narration", "sfx", "heading", "scene_break", "unknown")),
        "notes": array_schema(note, 2), "span_labels": labels}, required=["kind"])
    def participant(extra):
        return {"anyOf": [enum_schema([*extra, *character_ids]),
                          {"type": "string", "pattern": r"^group:[^\n]{1,80}$"}]}
    def described_variants(row):
        """Encode the same unlisted-description condition enforced by P2."""
        variants = []
        for speaker_unlisted, addressee_unlisted in ((False, False), (True, False), (False, True), (True, True)):
            properties = dict(row["properties"])
            required = list(row["required"])
            for field, unlisted, special in (("speaker", speaker_unlisted, ["narrator", "unknown"]),
                                             ("addressee", addressee_unlisted, ["none", "unknown"])):
                properties[field] = enum_schema(["unlisted"]) if unlisted else participant(special)
                if unlisted:
                    properties[field+"_description"] = {**STRING, "minLength": 1}
                    required.append(field+"_description")
            variants.append({**row, "properties": properties, "required": required})
        return variants
    speech = object_schema({
        "kind": enum_schema(("thought",)),
        "speaker": participant(["narrator", "unknown", "unlisted"]),
        "addressee": participant(["none", "unknown", "unlisted"]),
        "as_persona": enum_schema(["", *persona_ids]),
        "cue_type": enum_schema(CUE_TYPES),
        "cue_quote": {**STRING, "maxLength": 180},
        "speaker_description": STRING, "addressee_description": STRING,
        "confidence": CONFIDENCE, "attitude": STRING,
        "register": enum_schema(("rude", "casual", "neutral", "polite", "formal", "unknown")),
        "emotion": STRING, "evidence": {**array_schema(enum_schema(evidence_ids), 3), "minItems": 1},
        "notes": array_schema(note, 2), "span_labels": labels}, required=[
            "kind", "speaker", "addressee", "cue_type", "confidence", "attitude",
             "register", "emotion", "evidence"])
    dialogue = {**speech, "properties": {**speech["properties"], "kind": enum_schema(("dialogue",)),
                                        "channel": enum_schema(("spoken", "neurospeak", "recalled"))},
                 "required": [*speech["required"], "channel"]}
    message = {**speech, "properties": {**speech["properties"], "kind": enum_schema(("message",)),
                                       "channel": enum_schema(("message",))},
               "required": [*speech["required"], "channel"]}
    rows = {}
    for sid in targets:
        span_schema = object_schema({span_id: enum_schema(SPAN_TYPES) for span_id in
                                     (italic_ids or ()) if span_id.startswith(sid + "-")})
        branches = []
        for row in (compact, speech, message, dialogue):
            quote_schema = object_schema({qid: {"anyOf": [*described_variants(object_schema({
                "type": enum_schema(("speech",)),
                "speaker": participant(["narrator", "unknown", "unlisted"]),
                "addressee": participant(["none", "unknown", "unlisted"]),
                "as_persona": enum_schema(["", *persona_ids]),
                "speaker_description": STRING, "addressee_description": STRING,
                "channel": enum_schema(CHANNELS), "confidence": CONFIDENCE,
                "cue_type": enum_schema(CUE_TYPES), "cue_quote": STRING},
                required=["type", "speaker", "addressee", "channel", "confidence", "cue_type"])),
                object_schema({"type": enum_schema(("scare_quote", "term", "title", "quoted_text"))})]}
                for qid in quote_ids if qid.startswith(sid + "-")})
            copy = {**row, "properties": {**row["properties"], "span_labels": span_schema},
                    "required": [*row["required"], *(["span_labels"] if span_schema["properties"] else [])]}
            copy["properties"]["quote_attribution"] = quote_schema
            if quote_schema["properties"]:
                copy["required"].append("quote_attribution")
            branches.extend([copy] if row is compact else described_variants(copy))
        rows[sid] = {"anyOf": branches}
    return object_schema({
        "segments": object_schema(rows),
        "pov": enum_schema(["narrator", "unknown", "unlisted", *character_ids])})
