"""V2 source, temporal evidence, editable knowledge and analysis contracts."""
from typing import Literal

from pydantic import Field, model_validator

from lnab.config import StrictModel

Confidence = Literal["high", "medium", "low"]
Status = Literal["proposed", "approved"]
FactField = Literal["name", "mention", "alias", "possible_typo", "gender", "age", "role", "pov",
                    "narration_default", "narration_alternate", "narration_avoid", "question"]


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


class Character(StrictModel):
    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    status: Status = "proposed"
    facts: list[Fact] = Field(default_factory=list)
    mentions: list[str] = Field(default_factory=list)
    same_as: str | None = None
    valid_from: ValidFrom = Field(default_factory=ValidFrom)
    origin: Literal["manual", "engine"] = "manual"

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


def enrichment_schema(ids, registry_ids=()):
    claim = claim_schema(ids)
    fact = object_schema({"field": enum_schema(
        ("alias", "possible_typo", "gender", "age", "role", "pov", "narration_default",
         "narration_alternate", "narration_avoid", "question")), "value": STRING, **claim})
    person = object_schema({
        "ref": enum_schema([*registry_ids, "new"]),
        "name": STRING,
        "mentions": {**array_schema(object_schema({"segment": enum_schema(ids), "surface": STRING}), 12),
                     "minItems": 1},
        "facts": array_schema(fact, 8)})
    relation = {"from_name": STRING, "to_name": STRING, "kind": STRING, **claim}
    address = {**relation, "self_term": STRING, "other_term": STRING,
               "condition": STRING, "basis": STRING}
    return object_schema({"characters": array_schema(person, 24),
                          "relations": array_schema(object_schema(relation), 20),
                          "address": array_schema(object_schema(address), 20)})


def analysis_schema(targets, evidence_ids, character_ids):
    note = object_schema({"kind": enum_schema(("idiom", "wordplay", "culture", "sfx")),
                           "text": STRING, "approach": STRING, **claim_schema(evidence_ids)})
    compact = object_schema({
        "kind": enum_schema(("narration", "sfx", "heading", "scene_break", "unknown")),
        "notes": array_schema(note, 2)}, required=["kind"])
    speech = object_schema({
        "kind": enum_schema(("dialogue", "thought", "message")),
        "speaker": enum_schema(["unknown", "unlisted", *character_ids]),
        "addressee": enum_schema(["none", "unknown", "unlisted", *character_ids]),
        "cue": {**STRING, "minLength": 1, "maxLength": 120},
        "confidence": CONFIDENCE, "attitude": STRING,
        "register": enum_schema(("rude", "casual", "neutral", "polite", "formal", "unknown")),
        "emotion": STRING, "evidence": {**array_schema(enum_schema(evidence_ids), 3), "minItems": 1},
        "notes": array_schema(note, 2)}, required=[
            "kind", "speaker", "addressee", "cue", "confidence", "attitude",
            "register", "emotion", "evidence"])
    row = {"anyOf": [compact, speech]}
    return object_schema({
        "segments": object_schema({sid: row for sid in targets}),
        "pov": enum_schema(["narrator", "unknown", "unlisted", *character_ids])})
